// KQuantSDPA primitive: vector scaled-dot-product attention for large head dims
// (e.g. 512) that stock MLX's fused vector allowlist excludes. The GPU path
// dispatches the two-pass kernels (kq_sdpa_vector_2pass_1 / _2) from the
// bundled metallib. q is row-contiguous; k/v are read in place via their
// head/seq strides so a strided KV-cache prefix needs no copy. Inference-only
// (no CPU eval).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string, kq_kvarn_bits_ok

#include "../metal/mlx/backend/metal/kernels/kq_kvarn_params.h"
#include "../metal/mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h" // contiguous
#include "mlx/utils.h" // to_stream

#ifdef _METAL_
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

enum class PoolSDPAMode { Dense, KvQ8, KVarN };

} // namespace

#ifdef _METAL_

namespace {

using mx::array;
using mx::Stream;
using mx::metal::Device;

// Eval-time layout guard. The op builders wrap q in mx::contiguous (layout
// flags are undefined on unevaluated inputs, so build-time checks can miss),
// and k/v are read in place via strides but need a contiguous head_dim; by
// the time eval_gpu runs the flags are real, so anything non-conforming here
// is a bug upstream -- fail loudly instead of reading garbage.
void kq_sdpa_check_layout(
    const char* op,
    const array& q,
    const array& k,
    const array& v) {
  if (!q.flags().row_contiguous) {
    throw std::runtime_error(
        std::string("[mlx_kquant.") + op + "] q must be row-contiguous.");
  }
  if (k.strides().back() != 1 || v.strides().back() != 1) {
    throw std::runtime_error(
        std::string("[mlx_kquant.") + op +
        "] k/v head_dim must be contiguous.");
  }
}

// The kernels read q, k, v and the KVarN stages as vectors of four
// elements (four uint32 words of a q8 cache), so each is bound from a
// boundary of four of its elements, k, v and the stages with their strides
// on such boundaries too.
array sdpa_q(const array& a, const Stream& s, const char* what) {
  return kq_x_aligned_gpu(a, s, what, 4 * static_cast<int>(a.itemsize()));
}

array sdpa_rows(const array& a, const Stream& s, const char* what) {
  return kq_strides_aligned_gpu(a, s, what, 4 * static_cast<int>(a.itemsize()));
}

// KVarN codes [B, Hkv, Gcap, words] uint32: unit last stride, non-negative
// strides, and 16-byte aligned start/strides for zero-copy views; otherwise
// copied into an encoder-scoped dense temporary.
array sdpa_kvarn_codes(const array& a, const Stream& s, const char* what) {
  if (a.size() == 0) {
    return a;
  }
  if (a.ndim() == 4 && a.strides(0) >= 0 && a.strides(1) >= 0 &&
      a.strides(2) >= 0 && a.strides(3) == 1) {
    return sdpa_rows(a, s, what);
  }
  if (kq_qmm_log_on()) {
    std::fprintf(
        stderr,
        "[kq align] %s xin=%d\n",
        what,
        static_cast<int>(a.offset() % 16));
  }
  return kq_dense_copy_gpu(a, s);
}

// KVarN axes [B, Hkv, Gcap, 3*slices, 128] float16: scalar half loads indexed
// as (b * Hkv + h) * head_stride + rec * seq_stride + sl * 384 + ... Zero-copy
// when the inner [3*slices, 128] dims are packed, offset is 2-byte aligned,
// strides are non-negative, and batch/head are contiguous.
array sdpa_kvarn_axes(const array& a, const Stream& s, const char* what) {
  if (a.size() == 0) {
    return a;
  }
  const bool ok = a.ndim() == 5 && a.offset() % 2 == 0 && a.strides(4) == 1 &&
      a.strides(3) == KQ_KVARN_GROUP && a.strides(2) >= 0 &&
      a.strides(1) >= 0 && a.strides(0) >= 0 &&
      (a.shape(0) <= 1 || a.shape(1) <= 1 ||
       a.strides(0) == static_cast<int64_t>(a.shape(1)) * a.strides(1));
  if (ok) {
    return a;
  }
  if (kq_qmm_log_on()) {
    std::fprintf(
        stderr,
        "[kq align] %s xin=%d\n",
        what,
        static_cast<int>(a.offset() % 2));
  }
  return kq_dense_copy_gpu(a, s);
}

// KVarN stage [B, Hkv, S_rows, D] float16: half4 loads indexed as
// (b * Hkv + h) * stage_head + srow * D. Zero-copy when rows are packed,
// offset and head/batch strides are 8-byte (4-half) aligned and non-negative,
// and batch/head are contiguous.
array sdpa_kvarn_stage(const array& a, const Stream& s, const char* what) {
  if (a.size() == 0) {
    return a;
  }
  const bool ok = a.ndim() == 4 && a.offset() % 8 == 0 && a.strides(3) == 1 &&
      (a.shape(2) <= 1 || a.strides(2) == static_cast<int64_t>(a.shape(3))) &&
      a.strides(1) >= 0 && a.strides(0) >= 0 &&
      (a.shape(1) <= 1 || a.strides(1) % 4 == 0) &&
      (a.shape(0) <= 1 || a.strides(0) % 4 == 0) &&
      (a.shape(0) <= 1 || a.shape(1) <= 1 ||
       a.strides(0) == static_cast<int64_t>(a.shape(1)) * a.strides(1));
  if (ok) {
    return a;
  }
  if (kq_qmm_log_on()) {
    std::fprintf(
        stderr,
        "[kq align] %s xin=%d\n",
        what,
        static_cast<int>(a.offset() % 8));
  }
  return kq_dense_copy_gpu(a, s);
}

// Mirror of the Metal-side KQKvBatch (kq_sdpa.h, buffer 30 of
// kq_sdpa_vector_2pass_1): the k and v batch strides, so a batch stride other
// than n_kv_heads * head stride reads the right rows.
struct KQKvBatch {
  uint64_t k;
  uint64_t v;
};

// Mirror of the Metal-side KQPagedRowsMeta (kq_sdpa_rows_meta.h); the
// layouts must match field for field.
struct KQPagedRowsMeta {
  int32_t N;
  int32_t n_pages;
  int32_t q_len;
  int32_t base_len;
  int32_t page_heads;
  int32_t tail_page;
  float scale;
  int32_t win;
  int32_t gqa;
  int32_t has_ends;
  uint64_t k_batch;
  uint64_t k_head;
  uint64_t k_seq;
  uint64_t v_batch;
  uint64_t v_head;
  uint64_t v_seq;
  uint64_t kt_batch;
  uint64_t kt_head;
  uint64_t kt_seq;
  uint64_t vt_batch;
  uint64_t vt_head;
  uint64_t vt_seq;
};

KQKvBatch kq_kv_batch(const array& k, const array& v) {
  return {
      static_cast<uint64_t>(k.strides(0)), static_cast<uint64_t>(v.strides(0))};
}

// The scale, axes and stage operands of quantized and KVarN caches are
// addressed as (b * n_kv_heads + h) * head stride, so their batch and head
// axes must be contiguous with each other. Quantized caches build them that
// way (checked here), while the KVarN ops read conforming views in place and
// copy non-conforming layouts in eval_gpu.
void kq_sdpa_check_batch_heads(const char* op, const array& a) {
  if (a.shape(0) > 1 && a.shape(1) > 1 &&
      a.strides(0) != static_cast<int64_t>(a.shape(1)) * a.strides(1)) {
    throw std::runtime_error(
        std::string("[mlx_kquant.") + op +
        "] quantized-KV operands need batch-contiguous heads.");
  }
}

// The scales and biases of one side of a quantized cache. The kernel reads
// both with the head and sequence strides of the scales and with a unit
// stride in the last dim, so the two need one layout. An unevaluated view
// reports dense strides to the builder, so the check runs here.
void kq_sdpa_check_q8_pair(const char* op, const array& sc, const array& bi) {
  if (sc.size() == 0) {
    return;
  }
  bool ok = sc.shape(3) == 1 || (sc.strides(3) == 1 && bi.strides(3) == 1);
  for (int i = 0; i < 3 && ok; i++) {
    ok = sc.shape(i) == 1 || sc.strides(i) == bi.strides(i);
  }
  if (!ok) {
    throw std::runtime_error(
        std::string("[mlx_kquant.") + op +
        "] quantized-KV scales and biases need one layout with a "
        "contiguous last dim.");
  }
}

// Number of key-blocks to split the reduction across. Mirrors MLX's own
// sdpa_vector_2pass heuristic: more blocks only when there are enough
// simdgroups per kv-head (n_simds = gqa_factor * qL) to justify the extra
// partials.
int kq_sdpa_blocks(int N, int n_simds, Device& d) {
  char devc = d.get_architecture().back();
  int blocks;
  if (devc == 's') {
    blocks = 64;
    if (N > 1024 && n_simds > 4) {
      if (N <= 8192) {
        blocks = 128;
      } else if (N <= 32768) {
        blocks = 256;
      } else if (N <= 65536) {
        blocks = 512;
      } else {
        blocks = 1024;
      }
    }
  } else if (devc == 'd') {
    blocks = 128;
    if (n_simds <= 2 && N > 8192) {
      blocks = 256;
    } else if (n_simds >= 6) {
      if (N >= 16384 && N < 65536) {
        blocks = 512;
      } else if (N >= 65536) {
        blocks = 1024;
      }
    }
  } else {
    blocks = (n_simds >= 4) ? 64 : 32;
  }
  return blocks;
}

// Split count for sdpa_fa_verify, and for the shared-prefix pass of
// sdpa_decode_gqa_cascade, when the caller passes 0. The grid is
// (Hkv, B, splits), so with few KV heads the decode buckets leave most of a
// large GPU idle below about 16k keys. On the architecture classes MLX's NAX
// GEMM routes as larger devices (s for Max, d for Ultra, and c) the count
// rises until about 512 simdgroups are in flight (1024 at head_dim <= 128,
// whose tiles are lighter). It never drops below the decode bucket, and from
// 512 keys up it stays at or under one split per 32 keys. Folds over 32 rows
// take 128 splits past 16k keys. Powers of two only, since each count is its
// own pipeline. Tuned on M5 Max; base and Pro chips keep the decode buckets.
int kq_fa_verify_splits(
    int B,
    int n_kv_heads,
    int n_rows,
    int D,
    int kL,
    Device& d) {
  int splits = kL <= 8192 ? 16 : kL <= 24576 ? 32 : kL <= 49152 ? 64 : 128;
  char devc = d.get_architecture().back();
  if (devc != 's' && devc != 'c' && devc != 'd') {
    return splits;
  }
  const int bq = n_rows <= 32 ? 32 : n_rows <= 48 ? 48 : 64;
  const int sg_per_tg = D == 512 ? 8 : bq / 8;
  const int fill = static_cast<int>(
      kq_fill_scaled(D >= 256 ? 512 : 1024) / (B * n_kv_heads * sg_per_tg));
  int s_fill = 1;
  while (s_fill * 2 <= fill) {
    s_fill *= 2;
  }
  splits = std::max(splits, s_fill);
  if (n_rows > 32 && kL > 16384) {
    splits = 128;
  }
  int cap = 16;
  while (cap * 2 <= kL / 32) {
    cap *= 2;
  }
  return std::min({splits, cap, 128});
}

// Split count for sdpa_fa_verify on the tensor-op pass 1 when the caller
// passes 0. That kernel runs a split in a fraction of the time of the
// simdgroup-matrix kernel, so the float32 partials and their merge weigh
// more: the count aims at about 64 threadgroups over the kv heads, at least
// 4 and at most 64, and drops while a split would hold under 64 keys. Tuned
// on M5 Max at 1 to 32 kv heads. From 80 cores the aim and the cap are 128,
// except at head_dim 256 under 32 folded rows: on an 80-core M5 Ultra 8 KV
// heads of 8 rows took 134.1 us at 32768 keys against 216.0 at the 40-core
// count, and 2 KV heads at head_dim 256 of 32 rows 89.6 against 122.4, but
// of 16 rows 39.8 at 8192 keys against 34.3.
int kq_fa_verify_nax_splits(int n_heads, int n_rows, int D, int kL) {
  int splits = 64;
  while (splits < 128 && splits * 2 <= kq_fill_scaled(64) &&
         (D < 256 || n_rows >= 32)) {
    splits *= 2;
  }
  for (int h = 1; h < n_heads && splits > 4; h *= 2) {
    splits /= 2;
  }
  while (splits > 4 && kL < 64 * splits) {
    splits /= 2;
  }
  return splits;
}

// Split count for sdpa_fa_indexed when the caller passes 0: the decode
// bucket over the M listed keys. The NAX kernel on the s, c and d classes
// writes 32 heads by 512 float32 partials per split, so once about 512
// simdgroups are in flight (32-head strips by queries by splits, 8 each)
// more splits cost more than they return. There the count drops to the
// largest power of two under that fill, never above the bucket and never
// below 2. Tuned on M5 Max at 64 heads and 2051 keys.
int kq_fa_indexed_splits(
    int n_heads,
    int n_queries,
    int M,
    bool nax,
    Device& d) {
  int splits = M <= 8192 ? 16 : M <= 24576 ? 32 : M <= 49152 ? 64 : 128;
  char devc = d.get_architecture().back();
  if (!nax || (devc != 's' && devc != 'c' && devc != 'd')) {
    return splits;
  }
  const int strips = (n_heads + 31) / 32;
  const int fill =
      static_cast<int>(kq_fill_scaled(512) / (strips * n_queries * 8));
  int s_fill = 2;
  while (s_fill * 2 <= fill) {
    s_fill *= 2;
  }
  return std::min(splits, s_fill);
}

// Split count for the tensor-op pass 1 (kq_sdpa_gqa_nax_2pass_1): the
// largest power of two that keeps (kv heads x batch x splits) at or under
// kQGqaNaxGroups threadgroups, and 1 once kv heads x batch alone passes
// that count. On M5 Max that count ran fastest for 1, 2 and
// 4 KV heads and at batch 4 from 17k keys up, 2-9% ahead of twice the splits
// and 18-24% ahead of half. At 40 cores or fewer it ignores the depth, so a
// decode run keeps one pipeline.
constexpr int kQGqaNaxGroups = 32;

// The tensor-op pass 1 takes over once (kv heads x batch x keys) reaches
// this many rows. Below it too few of its 256-key tiles hold keys, and the
// simdgroup kernel's finer splits keep more threadgroups busy: at 1024 rows
// over 4 KV heads it ran 0.83x that kernel, at 3072 rows 1.02-1.82x over 1,
// 2 and 4 KV heads on M5 Max.
constexpr size_t kQGqaNaxMinRows = 3072;

// The same at head_dim 128, where pass 1 runs on 32-key tiles. On M5 Max it
// ran faster than the simdgroup kernel at every point of a grid of batch 1
// to 8, 4 and 8 KV heads, and 16 to 67000 keys; 64 rows is the smallest
// point measured.
constexpr size_t kQGqaNax128MinRows = 64;

// Split count for the tensor-op pass 1 at head_dim 128: the largest power of
// two that keeps (kv heads x batch x splits) at or under 256 threadgroups up
// to 2048 keys and 128 above, at most 32, and at most one split per 32-key
// tile; from 16384 keys at least 4. On M5 Max over batch 1 to 8 and 4 and 8
// KV heads it ran within 1% of the fastest split count on average. Past the
// tuned core count the target is 128 at every depth, and above 2048 keys the
// cap scales by cores / 40: on an 80-core M5 Ultra 2 KV heads at 32768 keys
// took 47.2 us in 64 splits against 64.4 in 32, 8 KV heads at 2048 keys 19.4
// in 16 against 20.9 in 32, while 2 KV heads at 2048 keys ran 17.5 in 64
// against 14.9 in 32.
int kq_gqa_nax128_splits(int n_kv_heads, int B, int kL) {
  const int rows = n_kv_heads * B;
  const bool large = gpu_core_count() > kq_tuned_cores;
  const int64_t groups = large || kL > 2048 ? 128 : 256;
  const int64_t max_splits = kL > 2048 ? kq_fill_scaled(32) : 32;
  int splits = 1;
  while (splits < max_splits && splits * 2 * rows <= groups &&
         splits * 2 * 32 <= kL) {
    splits *= 2;
  }
  while (kL >= 16384 && splits < 4) {
    splits *= 2;
  }
  return splits;
}

// Past the tuned core count, above 2048 keys, the count keeps doubling to a
// target scaled by cores / 40 while each split holds at least 512 keys: on
// an 80-core M5 Ultra 4 KV heads took 97.6 us at 8192 keys in 16 splits
// against 101.4 in 8, and 2 KV heads 177.7 at 32768 keys in 32 against
// 188.0 in 16, but 64.1 at 8192 keys in 32 against 62.2 in 16.
int kq_gqa_nax_splits(int n_kv_heads, int B, int kL) {
  const int rows = n_kv_heads * B;
  int splits = 1;
  while (splits * 2 * rows <= kQGqaNaxGroups) {
    splits *= 2;
  }
  if (kL > 2048 && gpu_core_count() > kq_tuned_cores) {
    const int64_t groups = kq_fill_scaled(kQGqaNaxGroups);
    while (splits * 2 * rows <= groups && splits * 2 * 512 <= kL) {
      splits *= 2;
    }
  }
  return splits;
}

} // namespace

void KQuantSDPA::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  // q row-contiguous [B, Hq, qL, D]; k/v [B, Hkv, kL, D], D contiguous.
  kq_sdpa_check_layout("sdpa_vector", inputs[0], inputs[1], inputs[2]);
  // q, k and v are bound from vector boundaries (sdpa_q, sdpa_rows), here
  // and in the evals below.
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_vector q");
  const mx::array k = sdpa_rows(inputs[1], s, "sdpa_vector k");
  const mx::array v = sdpa_rows(inputs[2], s, "sdpa_vector v");

  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int qL = q.shape(2);
  int D = q.shape(3);
  int n_kv_heads = k.shape(1);
  int kL = k.shape(2);
  int gqa_factor = n_q_heads / n_kv_heads;
  int n_simds = gqa_factor * qL;
  int blocks = kq_sdpa_blocks(kL, n_simds, d);

  size_t k_head_stride =
      static_cast<size_t>(k.shape(1) == 1 ? k.strides(0) : k.strides(1));
  size_t k_seq_stride = static_cast<size_t>(k.strides(2));
  size_t v_head_stride =
      static_cast<size_t>(v.shape(1) == 1 ? v.strides(0) : v.strides(1));
  size_t v_seq_stride = static_cast<size_t>(v.strides(2));
  float scale = scale_;

  // Per-block partials + running max/sum, reduced by pass 2.
  mx::Shape part_shape = {B, n_q_heads, qL, blocks, D};
  mx::Shape red_shape = {B, n_q_heads, qL, blocks};
  // Un-normalized online-softmax accumulator state is unbounded by the
  // model, so a float16 store can overflow: float16 inputs get f32
  // partials. bfloat16 has the range and keeps 16-bit stores (pre-fix
  // bandwidth). Must match the PT instantiation map in kq_sdpa.metal.
  auto part_dtype = q.dtype() == mx::float16 ? mx::float32 : q.dtype();
  array partials(part_shape, part_dtype, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  std::string ts = kq_type_string(q.dtype());
  bool causal = causal_;
  mx::metal::MTLFCList fc = {
      {&causal, MTL::DataType::DataTypeBool, 0},
      {&blocks, MTL::DataType::DataTypeInt, 1},
  };

  // Pass 1: each (kv-head, batch, block) threadgroup computes a partial output.
  {
    std::string kname =
        "kq_sdpa_vector_2pass_1_" + ts + "_" + std::to_string(D);
    std::string hash =
        kname + (causal ? "_c1" : "_c0") + "_b" + std::to_string(blocks);
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    // Register-heavy pipeline: some GPUs cap it below the dispatch width, and
    // Metal turns an oversized dispatch into silent garbage, not an error.
    const size_t tg = size_t(32) * gqa_factor * qL;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_vector] threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_input_array(k, 1);
    ce.set_input_array(v, 2);
    ce.set_output_array(partials, 3);
    ce.set_output_array(sums, 4);
    ce.set_output_array(maxs, 5);
    ce.set_bytes(kL, 6);
    ce.set_bytes(k_head_stride, 7);
    ce.set_bytes(k_seq_stride, 8);
    ce.set_bytes(v_head_stride, 9);
    ce.set_bytes(v_seq_stride, 10);
    ce.set_bytes(scale, 11);
    ce.set_bytes(kq_kv_batch(k, v), 30);
    MTL::Size group_dims(32, gqa_factor, qL);
    MTL::Size grid_dims(n_kv_heads, B, blocks);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: reduce per-block partials into the final output.
  {
    std::string kname =
        "kq_sdpa_vector_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_b" + std::to_string(blocks);
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_output_array(out, 3);
    MTL::Size group_dims(1024, 1, 1);
    MTL::Size grid_dims(B * n_q_heads, qL, 1);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPAGQA::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const bool write_lse = return_lse_;
  if (write_lse) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  const bool sinks = has_sinks_;
  const bool starts = has_starts_;
  const bool kv_q8 = has_kv_q8_;
  const bool paged = paged_;
  const bool kvarn = has_kvarn_;
  const bool ends = has_ends_;
  const size_t starts_idx = 3 + (sinks ? 1 : 0);
  const size_t ends_idx = starts_idx + (starts ? 1 : 0);
  const size_t qkv_idx = ends_idx + (ends ? 1 : 0);
  if (kvarn) {
    if (!inputs[0].flags().row_contiguous) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_decode_gqa] q must be row-contiguous.");
    }
  } else {
    kq_sdpa_check_layout("sdpa_decode_gqa", inputs[0], inputs[1], inputs[2]);
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_decode_gqa q");
  const mx::array k = kvarn
      ? sdpa_kvarn_codes(inputs[1], s, "sdpa_decode_gqa codes_k")
      : sdpa_rows(inputs[1], s, "sdpa_decode_gqa k");
  const mx::array v = kvarn
      ? sdpa_kvarn_codes(inputs[2], s, "sdpa_decode_gqa codes_v")
      : sdpa_rows(inputs[2], s, "sdpa_decode_gqa v");
  // KVarN axes and stages are checked/aligned before the first kernel is set up
  // because a fallback copy dispatches on the encoder.
  const mx::array axk =
      kvarn ? sdpa_kvarn_axes(inputs[qkv_idx], s, "sdpa_decode_gqa axes_k") : q;
  const mx::array axv = kvarn
      ? sdpa_kvarn_axes(inputs[qkv_idx + 1], s, "sdpa_decode_gqa axes_v")
      : q;
  const mx::array stk = kvarn
      ? sdpa_kvarn_stage(inputs[qkv_idx + 2], s, "sdpa_decode_gqa stage_k")
      : q;
  const mx::array stv = kvarn
      ? sdpa_kvarn_stage(inputs[qkv_idx + 3], s, "sdpa_decode_gqa stage_v")
      : q;
  if (kv_q8) {
    for (int i = 0; i < 4; i++) {
      kq_sdpa_check_batch_heads("sdpa_decode_gqa", inputs[qkv_idx + i]);
    }
    for (int i = 0; i < 4; i += 2) {
      kq_sdpa_check_q8_pair(
          "sdpa_decode_gqa", inputs[qkv_idx + i], inputs[qkv_idx + i + 1]);
    }
  }

  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int qL = q.shape(2);
  int D = q.shape(3);
  int n_kv_heads = k.shape(1);
  // With kvarn the key count comes from the op (codes/stage are
  // capacity-sized), not the codes shape. A tail-merge body walks only the
  // first n_attend keys while the region map stays on the full layout.
  int kL = kvarn ? (kvarn_n_attend_ ? kvarn_n_attend_ : kvarn_n_) : k.shape(2);
  int gqa_factor = n_q_heads / n_kv_heads;
  // Auto splits: coarse buckets (a per-kL value would mint a new pipeline
  // specialization every decode step). Measured on M5 Max: more splits win as
  // depth grows; ~512-1024 keys per chunk is the sweet spot. The paged walk
  // rides the pages operand at the end of the input list and buckets on the
  // SELECTED key count, not the cache depth.
  int n_pages = 0;
  if (paged) {
    n_pages = static_cast<int>(inputs.back().shape(2));
  }
  size_t k_head_stride =
      static_cast<size_t>(k.shape(1) == 1 ? k.strides(0) : k.strides(1));
  size_t k_seq_stride = static_cast<size_t>(k.strides(2));
  size_t v_head_stride =
      static_cast<size_t>(v.shape(1) == 1 ? v.strides(0) : v.strides(1));
  size_t v_seq_stride = static_cast<size_t>(v.strides(2));
  float scale = scale_;

  // One query at head_dim 512 or 128 on NAX GPUs runs pass 1 on the matrix
  // units (kq_sdpa_nax.h) with the same partials and merge, from
  // kQGqaNaxMinRows or kQGqaNax128MinRows, with or without starts. Head dim
  // 128 runs the fa_verify kernel with the group as its rows. The rounding
  // differs from the simdgroup kernel's, and the split count follows the
  // batch size. KQ_GQA_NAX=0, read at each call, keeps the simdgroup kernel.
  const bool use_nax = kq_env_flag("KQ_GQA_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && (D == 512 || D == 128) &&
      qL == 1 && gqa_factor <= 8 && !kv_q8 && !paged && !kvarn && !ends &&
      size_t(n_kv_heads) * B * kL >=
          (D == 128 ? kQGqaNax128MinRows : kQGqaNaxMinRows) &&
      k_head_stride % 8 == 0 && k_seq_stride % 8 == 0 &&
      v_head_stride % 8 == 0 && v_seq_stride % 8 == 0 &&
      (B == 1 || (k.strides(0) % 8 == 0 && v.strides(0) % 8 == 0)) &&
      kq_is_nax_available();

  int splits = splits_;
  if (splits == 0 && use_nax) {
    splits = D == 128 ? kq_gqa_nax128_splits(n_kv_heads, B, kL)
                      : kq_gqa_nax_splits(n_kv_heads, B, kL);
  } else if (splits == 0) {
    const int span = paged ? n_pages * tile_c_ : kL;
    splits = span <= 8192 ? 16 : span <= 24576 ? 32 : span <= 49152 ? 64 : 128;
  }

  // Coarse per-split partials (float32) + running max/sum, merged by pass 2.
  mx::Shape part_shape = {B, n_q_heads, qL, splits, D};
  mx::Shape red_shape = {B, n_q_heads, qL, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  std::string ts = kq_type_string(q.dtype());
  bool has_sinks = sinks;
  bool has_starts = starts;
  bool has_kv_q8 = kv_q8;
  bool has_lse = write_lse;
  bool has_cascade = false;
  bool has_paged = paged;
  bool has_kvarn = kvarn;
  int kvarn_k_bits = kvarn_k_bits_;
  int kvarn_v_bits = kvarn_v_bits_;
  bool has_ends = ends;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&has_sinks, MTL::DataType::DataTypeBool, 3},
      {&has_starts, MTL::DataType::DataTypeBool, 4},
      {&has_kv_q8, MTL::DataType::DataTypeBool, 5},
      {&has_lse, MTL::DataType::DataTypeBool, 6},
      {&has_cascade, MTL::DataType::DataTypeBool, 7},
      {&has_paged, MTL::DataType::DataTypeBool, 8},
      {&has_kvarn, MTL::DataType::DataTypeBool, 9},
      {&kvarn_k_bits, MTL::DataType::DataTypeInt, 10},
      {&kvarn_v_bits, MTL::DataType::DataTypeInt, 11},
      {&has_ends, MTL::DataType::DataTypeBool, 12},
  };

  // Pass 1 on the matrix units at head_dim 128: two simdgroups per
  // (kv-head, batch, split), each on half the head dim.
  if (use_nax && D == 128) {
    // The tensor op takes the float P of P @ V at reduced precision.
    // KQ_GQA_NAX_SPLIT_P=1, read at each call, splits P in two parts, which
    // keeps the simdgroup kernel's error at up to 10% more time.
    std::string kname = kq_env_flag("KQ_GQA_NAX_SPLIT_P", 0) != 0
        ? "kq_sdpa_gqa_nax_2pass_1_" + ts + "_128"
        : "kq_sdpa_fa_verify_2pass_1_nax_" + ts + "_128_wm1_wn2";
    std::string hash =
        kname + "_s" + std::to_string(splits) + (has_starts ? "_st1" : "_st0");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const KQKvBatch kvb = kq_kv_batch(k, v);
    KQSdpaVerifyMeta meta{};
    meta.N = kL;
    meta.q_len = 1;
    meta.n_rows = gqa_factor;
    meta.window = 0;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    meta.k_batch_stride = kvb.k;
    meta.v_batch_stride = kvb.v;
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(starts ? inputs[starts_idx] : q, 4);
    ce.set_input_array(q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pm0, 9);
    ce.set_input_array(k, 10);
    ce.set_input_array(v, 11);
    for (int i = 12; i < 26; i++) {
      ce.set_input_array(k, i);
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B, splits), MTL::Size(32, 2, 1));
  }

  // Pass 1 on the matrix units at head_dim 512: one threadgroup of eight
  // simdgroups per (kv-head, batch, split).
  if (use_nax && D == 512) {
    std::string kname = "kq_sdpa_gqa_nax_2pass_1_" + ts;
    std::string hash =
        kname + "_s" + std::to_string(splits) + (has_starts ? "_st1" : "_st0");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    if (kernel->maxTotalThreadsPerThreadgroup() < 256) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_decode_gqa] threadgroup of 256 threads exceeds "
          "this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    const KQKvBatch kvb = kq_kv_batch(k, v);
    KQSdpaGqaNaxMeta meta{};
    meta.N = kL;
    meta.gqa = gqa_factor;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    meta.k_batch_stride = kvb.k;
    meta.v_batch_stride = kvb.v;
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(starts ? inputs[starts_idx] : q, 4);
    ce.set_input_array(q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pm0, 9);
    ce.set_input_array(k, 10);
    ce.set_input_array(v, 11);
    for (int i = 12; i < 26; i++) {
      ce.set_input_array(k, i);
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B, splits), MTL::Size(32, 8, 1));
  }

  // Pass 1: one threadgroup per (kv-head, batch, split); the whole GQA group
  // (and, at verify width, every query pair -- the threadgroup z axis) shares
  // each staged K/V tile. qL > 1 dispatches the _p2 (two queries per
  // simdgroup) instantiation.
  if (!use_nax) {
    std::string kname = "kq_sdpa_gqa_2pass_1_" + ts + "_" + std::to_string(D) +
        "_c" + std::to_string(tile_c_) + (qL > 1 ? "_p2" : "");
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_starts ? "_st1" : "_st0") + (has_ends ? "_en1" : "") +
        (has_kv_q8 ? "_q8" : "") + (paged ? "_pg" : "") +
        (kvarn ? "_kv" + std::to_string(kvarn_k_bits_) +
                 std::to_string(kvarn_v_bits_)
               : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    // Register-heavy pipeline: some GPUs cap it below the dispatch width, and
    // Metal turns an oversized dispatch into silent garbage, not an error.
    const size_t tg =
        size_t(32) * gqa_factor * (qL > 1 ? size_t((qL + 1) / 2) : 1);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_decode_gqa] threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    const KQKvBatch kvb = kq_kv_batch(k, v);
    KQSdpaGqaMeta meta{};
    meta.N = kL;
    meta.q_len = qL;
    meta.n_pages = n_pages;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    meta.k_batch_stride = kvb.k;
    meta.v_batch_stride = kvb.v;
    if (kv_q8) {
      const auto& ksc = inputs[qkv_idx];
      const auto& vsc = inputs[qkv_idx + 2];
      meta.ks_head_stride = static_cast<uint64_t>(
          ksc.shape(1) == 1 ? ksc.strides(0) : ksc.strides(1));
      meta.ks_seq_stride = static_cast<uint64_t>(ksc.strides(2));
      meta.vs_head_stride = static_cast<uint64_t>(
          vsc.shape(1) == 1 ? vsc.strides(0) : vsc.strides(1));
      meta.vs_seq_stride = static_cast<uint64_t>(vsc.strides(2));
    } else if (kvarn) {
      meta.ks_head_stride = static_cast<uint64_t>(
          axk.shape(1) == 1 ? axk.strides(0) : axk.strides(1));
      meta.ks_seq_stride = static_cast<uint64_t>(axk.strides(2));
      meta.vs_head_stride = static_cast<uint64_t>(
          axv.shape(1) == 1 ? axv.strides(0) : axv.strides(1));
      meta.vs_seq_stride = static_cast<uint64_t>(axv.strides(2));
      const int sink_cap = stk.shape(2) - KQ_KVARN_GROUP;
      meta.sink_rows = std::min(kvarn_n_, sink_cap);
      meta.n_rec_keys =
          std::max(0, (kvarn_n_ - sink_cap) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
      meta.live_row0 = sink_cap;
      meta.full_vis = kvarn_full_vis_ ? 1 : 0;
      meta.tail_rows = kvarn_tail_rows_;
      meta.stage_k_head = static_cast<uint64_t>(
          stk.shape(1) == 1 ? stk.strides(0) : stk.strides(1));
      meta.stage_v_head = static_cast<uint64_t>(
          stv.shape(1) == 1 ? stv.strides(0) : stv.strides(1));
    }
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(starts ? inputs[starts_idx] : q, 4);
    ce.set_input_array(ends ? inputs[ends_idx] : q, 5);
    ce.set_input_array(paged ? inputs.back() : q, 6);
    ce.set_bytes(meta, 7);
    ce.set_input_array(q, 8);
    ce.set_input_array(q, 9);
    ce.set_bytes(pm0, 10);
    if (kv_q8) {
      for (int i = 0; i < 4; i++) {
        ce.set_input_array(inputs[qkv_idx + i], 11 + i);
      }
    } else if (kvarn) {
      ce.set_input_array(axk, 11);
      ce.set_input_array(axv, 12);
      ce.set_input_array(stk, 13);
      ce.set_input_array(stv, 14);
    } else {
      for (int i = 11; i <= 14; i++) {
        ce.set_input_array(q, i);
      }
    }
    ce.set_input_array(k, 15);
    ce.set_input_array(v, 16);
    for (int i = 17; i < 31; i++) {
      ce.set_input_array(k, i);
    }
    MTL::Size group_dims(32, gqa_factor, qL > 1 ? (qL + 1) / 2 : 1);
    MTL::Size grid_dims(n_kv_heads, B, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: merge the per-split partials; sinks fold into the denominator.
  // Grid z is the query axis.
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_sinks ? "_k1" : "_k0") + (write_lse ? "_lse" : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    // Metal wants every buffer bound; without sinks, rebind sums as a dummy
    // (the read is compiled out via the function constant).
    ce.set_input_array(sinks ? inputs[3] : sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_heads, 5);
    if (write_lse) {
      ce.set_output_array(outputs[1], 6);
    } else {
      ce.set_input_array(sums, 6);
    }
    // Cascade compiled out: dummy second-set bindings.
    const int czero = 0;
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(czero, 10);
    ce.set_bytes(czero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_heads, B, qL);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPAFAVerify::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const bool write_lse = return_lse_;
  if (write_lse) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  // q is the GQA-folded query tile [B, Hkv * q_chunks, n_rows, D],
  // row-contiguous; k/v [B, Hkv, kL, D] are read in place via their strides.
  const bool kvarn = has_kvarn_;
  if (kvarn) {
    if (!inputs[0].flags().row_contiguous) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_fa_verify] q must be row-contiguous.");
    }
  } else {
    kq_sdpa_check_layout("sdpa_fa_verify", inputs[0], inputs[1], inputs[2]);
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_fa_verify q");
  mx::array k = kvarn ? sdpa_kvarn_codes(inputs[1], s, "sdpa_fa_verify codes_k")
                      : sdpa_rows(inputs[1], s, "sdpa_fa_verify k");
  mx::array v = kvarn ? sdpa_kvarn_codes(inputs[2], s, "sdpa_fa_verify codes_v")
                      : sdpa_rows(inputs[2], s, "sdpa_fa_verify v");

  // With kvarn, k/v are the code slabs and the key count comes from the
  // op; a tail-merge body walks only the first n_attend keys while the
  // region map stays on the full layout (as sdpa_decode_gqa).
  const mx::array axk =
      kvarn ? sdpa_kvarn_axes(inputs[3], s, "sdpa_fa_verify axes_k") : q;
  const mx::array axv =
      kvarn ? sdpa_kvarn_axes(inputs[4], s, "sdpa_fa_verify axes_v") : q;
  const mx::array stk =
      kvarn ? sdpa_kvarn_stage(inputs[5], s, "sdpa_fa_verify stage_k") : q;
  const mx::array stv =
      kvarn ? sdpa_kvarn_stage(inputs[6], s, "sdpa_fa_verify stage_v") : q;
  int B = q.shape(0);
  int n_q_groups = q.shape(1);
  int n_kv_heads = k.shape(1);
  int q_chunks = n_q_groups / n_kv_heads;
  int n_rows = q.shape(2);
  int D = q.shape(3);
  int kL = kvarn ? (kvarn_n_attend_ ? kvarn_n_attend_ : kvarn_n_) : k.shape(2);
  int q_len = q_len_;
  // Key bounds (plain K/V only) follow q, k, v in the inputs.
  const bool bounded = has_starts_ || has_ends_;
  const mx::array& starts_arr = has_starts_ ? inputs[3] : q;
  const mx::array& ends_arr = has_ends_ ? inputs[3 + int(has_starts_)] : q;
  // Pass 1 on the tensor-op units (kq_sdpa_fa_verify_2pass_1_nax) at
  // head_dim 128 and 256 on plain K/V: a 16-row strip of the fold per
  // simdgroup row group, the head dim split over WN simdgroups. It writes
  // the partials of the simdgroup-matrix kernel below. WN is 2 at 128, and
  // at 256 it is 4 for folds of up to 32 rows and 2 above.
  // KQ_FA_VERIFY_NAX=0 keeps that kernel, and KQ_FA_VERIFY_NAX_WN sets WN
  // (2 or 4 at 256, 1 or 2 at 128). Both are read per call.
  const bool nax_pass1 = !kvarn && (D == 256 || D == 128) && n_rows <= 64 &&
      kq_env_flag("KQ_FA_VERIFY_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();
  // The simdgroup-matrix pass addresses batch b as (b * n_kv_heads + h) *
  // head_stride; copy when a batched view has a different batch stride.
  if (!nax_pass1 && B > 1 && n_kv_heads > 1) {
    if (k.strides(0) != static_cast<int64_t>(n_kv_heads) * k.strides(1)) {
      k = kq_dense_copy_gpu(k, s);
    }
    if (v.strides(0) != static_cast<int64_t>(n_kv_heads) * v.strides(1)) {
      v = kq_dense_copy_gpu(v, s);
    }
  }
  int splits = splits_;
  if (splits == 0) {
    splits = nax_pass1 ? kq_fa_verify_nax_splits(B * n_q_groups, n_rows, D, kL)
                       : kq_fa_verify_splits(B, n_q_groups, n_rows, D, kL, d);
  }

  size_t k_head_stride =
      static_cast<size_t>(k.shape(1) == 1 ? k.strides(0) : k.strides(1));
  size_t k_seq_stride = static_cast<size_t>(k.strides(2));
  size_t v_head_stride =
      static_cast<size_t>(v.shape(1) == 1 ? v.strides(0) : v.strides(1));
  size_t v_seq_stride = static_cast<size_t>(v.strides(2));
  float scale = scale_;

  // Coarse per-split partials (float32) + running max/sum; the folded row
  // axis flattens identically to the unfolded [B, Hq, qL] layout, so the
  // kq_sdpa_gqa merge pass is reused unchanged.
  mx::Shape part_shape = {B, n_q_groups, n_rows, splits, D};
  mx::Shape red_shape = {B, n_q_groups, n_rows, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  std::string ts = kq_type_string(q.dtype());
  bool has_sinks = false;
  bool has_starts = has_starts_;
  bool has_lse = write_lse;
  bool has_cascade = false;
  bool no_q8 = false;
  bool has_kvarn = kvarn;
  int kvarn_k_bits = kvarn_k_bits_;
  int kvarn_v_bits = kvarn_v_bits_;
  bool has_ends = has_ends_;
  bool has_window = window_ > 0 && window_ < kL;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&has_sinks, MTL::DataType::DataTypeBool, 3},
      {&has_starts, MTL::DataType::DataTypeBool, 4},
      {&no_q8, MTL::DataType::DataTypeBool, 5},
      {&has_lse, MTL::DataType::DataTypeBool, 6},
      {&has_cascade, MTL::DataType::DataTypeBool, 7},
      {&has_kvarn, MTL::DataType::DataTypeBool, 9},
      {&kvarn_k_bits, MTL::DataType::DataTypeInt, 10},
      {&kvarn_v_bits, MTL::DataType::DataTypeInt, 11},
      {&has_starts, MTL::DataType::DataTypeBool, 13},
      {&has_ends, MTL::DataType::DataTypeBool, 14},
      {&has_window, MTL::DataType::DataTypeBool, 15},
      {&q_chunks, MTL::DataType::DataTypeInt, 16},
  };
  std::string bounds_tag;
  if (bounded) {
    bounds_tag = std::string("_st") + (has_starts ? "1" : "0") + "_en" +
        (has_ends ? "1" : "0");
  }
  if (has_window) {
    bounds_tag += "_w1";
  }
  if (q_chunks > 1) {
    bounds_tag += "_qc" + std::to_string(q_chunks);
  }

  // Pass 1: one threadgroup per (kv-head, batch, split) streams its key
  // chunk through the simdgroup-matrix tile. head_dim 256 runs a simdgroup
  // per 8 tile rows ((BQ/8)*32 threads, BQ the smallest of 32, 48, 64 that
  // holds the fold); 512 runs the 256-thread d-split variant (BQ 32 only,
  // capped at the op).
  // Pass 1 on the tensor-op units, set up above.
  if (nax_pass1) {
    const int wm = (n_rows + 15) / 16;
    int wn = D == 128 ? 2 : wm <= 2 ? 4 : 2;
    // Another value warns once and keeps the default.
    static const std::vector<std::string> wn_128 = {"1", "2"};
    static const std::vector<std::string> wn_256 = {"2", "4"};
    const auto& wn_set = D == 128 ? wn_128 : wn_256;
    const int wn_env = kq_env_choice("KQ_FA_VERIFY_NAX_WN", wn_set, -1);
    if (wn_env >= 0) {
      wn = std::stoi(wn_set[wn_env]);
    }
    std::string kname = "kq_sdpa_fa_verify_2pass_1_nax_" + ts + "_" +
        std::to_string(D) + "_wm" + std::to_string(wm) + "_wn" +
        std::to_string(wn);
    std::string hash = kname + "_s" + std::to_string(splits) + bounds_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg = size_t(32 * wm * wn);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_fa_verify] NAX threadgroup of " +
          std::to_string(tg) + " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    const KQKvBatch kvb = kq_kv_batch(k, v);
    KQSdpaVerifyMeta meta{};
    meta.N = kL;
    meta.q_len = q_len;
    meta.n_rows = n_rows;
    meta.window = window_;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    meta.k_batch_stride = kvb.k;
    meta.v_batch_stride = kvb.v;
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pm0, 9);
    ce.set_input_array(k, 10);
    ce.set_input_array(v, 11);
    for (int i = 12; i < 26; i++) {
      ce.set_input_array(k, i);
    }
    MTL::Size group_dims(32, wm * wn, 1);
    MTL::Size grid_dims(n_q_groups, B, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
  if (!nax_pass1) {
    const int bq = n_rows <= 32 ? 32 : n_rows <= 48 ? 48 : 64;
    std::string kname = "kq_sdpa_fa_verify_2pass_1_" + ts + "_" +
        std::to_string(D) + "_bq" + std::to_string(bq);
    std::string hash = kname + "_s" + std::to_string(splits) +
        (kvarn ? "_kv" + std::to_string(kvarn_k_bits_) +
                 std::to_string(kvarn_v_bits_)
               : "") +
        bounds_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    // Register-heavy pipeline: some GPUs cap it below the dispatch width, and
    // Metal turns an oversized dispatch into silent garbage, not an error.
    const size_t tg = D == 512 ? 256 : (bq / 8) * 32;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_fa_verify] threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaVerifyMeta meta{};
    meta.N = kL;
    meta.q_len = q_len;
    meta.n_rows = n_rows;
    meta.window = window_;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    if (kvarn) {
      meta.ks_head_stride = static_cast<uint64_t>(
          axk.shape(1) == 1 ? axk.strides(0) : axk.strides(1));
      meta.ks_seq_stride = static_cast<uint64_t>(axk.strides(2));
      meta.vs_head_stride = static_cast<uint64_t>(
          axv.shape(1) == 1 ? axv.strides(0) : axv.strides(1));
      meta.vs_seq_stride = static_cast<uint64_t>(axv.strides(2));
      const int sink_cap = stk.shape(2) - KQ_KVARN_GROUP;
      meta.sink_rows = std::min(kvarn_n_, sink_cap);
      meta.n_rec_keys =
          std::max(0, (kvarn_n_ - sink_cap) / KQ_KVARN_GROUP) * KQ_KVARN_GROUP;
      meta.live_row0 = sink_cap;
      meta.full_vis = kvarn_full_vis_ ? 1 : 0;
      meta.stage_k_head = static_cast<uint64_t>(
          stk.shape(1) == 1 ? stk.strides(0) : stk.strides(1));
      meta.stage_v_head = static_cast<uint64_t>(
          stv.shape(1) == 1 ? stv.strides(0) : stv.strides(1));
    }
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pm0, 9);
    if (kvarn) {
      ce.set_input_array(axk, 10);
      ce.set_input_array(axv, 11);
      ce.set_input_array(stk, 12);
      ce.set_input_array(stv, 13);
    } else {
      for (int i = 10; i <= 13; i++) {
        ce.set_input_array(q, i);
      }
    }
    ce.set_input_array(k, 14);
    ce.set_input_array(v, 15);
    for (int i = 16; i < 30; i++) {
      ce.set_input_array(k, i);
    }
    MTL::Size group_dims(32, tg / 32, 1);
    MTL::Size grid_dims(n_q_groups, B, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: the shared kq_sdpa_gqa merge; grid z is the folded row axis.
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0" +
        (write_lse ? "_lse" : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    // No sinks: rebind sums as a dummy (the read is compiled out via the
    // function constant).
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_groups, 5);
    if (write_lse) {
      ce.set_output_array(outputs[1], 6);
    } else {
      ce.set_input_array(sums, 6);
    }
    // Cascade compiled out: dummy second-set bindings.
    const int czero = 0;
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(czero, 10);
    ce.set_bytes(czero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_groups, B, n_rows);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPAFAIndexed::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  // q [1, Hq, Q, D] row-contiguous; kv [1, 1, N, D] read in place through
  // its seq stride; idx [Q, M] int32 row-contiguous.
  kq_sdpa_check_layout("sdpa_fa_indexed", inputs[0], inputs[1], inputs[1]);
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_fa_indexed q");
  const mx::array kv = sdpa_rows(inputs[1], s, "sdpa_fa_indexed kv");
  const auto& idx = inputs[2];

  int n_heads = q.shape(1);
  int n_queries = q.shape(2);
  int D = q.shape(3);
  int kv_len = kv.shape(2);
  int M = idx.shape(1);

  // Tensor-op hardware runs the NAX kernel (eight simdgroups per 32-head
  // strip); otherwise the simdgroup kernel, one threadgroup per (32-head
  // strip, query, split). KQ_SDPA_IDX_NAX=0 forces the simdgroup kernel on
  // any GPU.
  const bool nax_env = kq_env_flag("KQ_SDPA_IDX_NAX", 1) != 0;
  const bool use_nax =
      nax_env && kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();

  int splits = splits_;
  if (splits == 0) {
    splits = kq_fa_indexed_splits(n_heads, n_queries, M, use_nax, d);
  }
  size_t kv_seq_stride = static_cast<size_t>(kv.strides(2));
  float scale = scale_;

  // Partials at row h * Q + j: the unfolded [1, Hq, Q] layout the shared
  // merge writes straight into out.
  mx::Shape part_shape = {n_heads, n_queries, splits, D};
  mx::Shape red_shape = {n_heads, n_queries, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  std::string ts = kq_type_string(q.dtype());
  bool has_sinks = false;
  bool has_lse = false;
  bool has_cascade = false;
  bool no_q8 = false;
  bool no_kvarn = false;
  int zero_bits = 0;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&has_sinks, MTL::DataType::DataTypeBool, 3},
      {&no_q8, MTL::DataType::DataTypeBool, 5},
      {&has_lse, MTL::DataType::DataTypeBool, 6},
      {&has_cascade, MTL::DataType::DataTypeBool, 7},
      {&no_kvarn, MTL::DataType::DataTypeBool, 9},
      {&zero_bits, MTL::DataType::DataTypeInt, 10},
      {&zero_bits, MTL::DataType::DataTypeInt, 11},
  };

  // Pass 1.
  {
    constexpr int strip = 32;
    std::string kname;
    size_t tg;
    if (use_nax) {
      kname = "kq_sdpa_fa_indexed_nax_2pass_1_" + ts;
      tg = 256;
    } else {
      kname = "kq_sdpa_fa_indexed_2pass_1_" + ts + "_" + std::to_string(D) +
          "_bq" + std::to_string(strip);
      tg = (strip / 8) * 2 * 32;
    }
    std::string hash = kname + "_s" + std::to_string(splits);
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_fa_indexed] threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaFaIndexedMeta meta{};
    meta.N = M;
    meta.kv_len = kv_len;
    meta.scale = scale;
    meta.n_heads = n_heads;
    meta.n_queries = n_queries;
    meta.has_ends = 0;
    meta.kv_seq_stride = static_cast<uint64_t>(kv_seq_stride);
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_input_array(idx, 1);
    ce.set_output_array(partials, 2);
    ce.set_output_array(sums, 3);
    ce.set_output_array(maxs, 4);
    ce.set_input_array(q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pm0, 9);
    for (int i = 10; i < 26; i++) {
      ce.set_input_array(kv, i);
    }
    MTL::Size group_dims(32, tg / 32, 1);
    MTL::Size grid_dims((n_heads + strip - 1) / strip, n_queries, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: the shared kq_sdpa_gqa merge over (head, 1, query).
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_heads, 5);
    ce.set_input_array(sums, 6);
    const int czero = 0;
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(czero, 10);
    ce.set_bytes(czero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_heads, 1, n_queries);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPACascade::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const bool write_lse = return_lse_;
  if (write_lse) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  kq_sdpa_check_layout(
      "sdpa_decode_gqa_cascade", inputs[0], inputs[4], inputs[5]);
  kq_sdpa_check_layout(
      "sdpa_decode_gqa_cascade", inputs[1], inputs[2], inputs[3]);
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_decode_gqa_cascade q");
  const mx::array qf = sdpa_q(inputs[1], s, "sdpa_decode_gqa_cascade q_folded");
  const mx::array k_sh =
      sdpa_rows(inputs[2], s, "sdpa_decode_gqa_cascade k_shared");
  const mx::array v_sh =
      sdpa_rows(inputs[3], s, "sdpa_decode_gqa_cascade v_shared");
  const mx::array k_pr = sdpa_rows(inputs[4], s, "sdpa_decode_gqa_cascade k");
  const mx::array v_pr = sdpa_rows(inputs[5], s, "sdpa_decode_gqa_cascade v");
  const bool starts = has_starts_;
  const bool kv_q8 = has_kv_q8_;
  // Optional trailing inputs: [starts], then the eight q8 scale/bias
  // arrays (shared k/v pairs first, then private).
  const int q8_base = 6 + int(starts);
  if (kv_q8) {
    for (int i = 4; i < 8; i++) {
      kq_sdpa_check_batch_heads("sdpa_decode_gqa_cascade", inputs[q8_base + i]);
    }
    for (int i = 0; i < 8; i += 2) {
      kq_sdpa_check_q8_pair(
          "sdpa_decode_gqa_cascade",
          inputs[q8_base + i],
          inputs[q8_base + i + 1]);
    }
  }

  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int D = q.shape(3);
  int n_kv_heads = k_sh.shape(1);
  int gqa_factor = n_q_heads / n_kv_heads;
  int P = k_sh.shape(2);
  int Sp = k_pr.shape(2);
  int qL = q.shape(2);
  int n_rows = B * gqa_factor * qL;
  float scale = scale_;

  // The shared pass is the fa verify tile on a (Hkv, 1, splits) grid.
  int s_sh = splits_shared_;
  if (s_sh == 0) {
    s_sh = kq_fa_verify_splits(1, n_kv_heads, n_rows, D, P, d);
  }
  int s_pr = splits_priv_;
  if (s_pr == 0) {
    s_pr = Sp <= 8192 ? 16 : Sp <= 24576 ? 32 : Sp <= 49152 ? 64 : 128;
  }

  std::string ts = kq_type_string(q.dtype());
  auto& ce = mx::metal::get_command_encoder(s);

  // Private-region partials (decode layout) + shared-region partials (fa
  // folded layout); one merge pass folds both.
  mx::Shape p1_shape = {B, n_q_heads, qL, s_pr, D};
  mx::Shape r1_shape = {B, n_q_heads, qL, s_pr};
  array partials1(p1_shape, mx::float32, nullptr, {});
  array sums1(r1_shape, mx::float32, nullptr, {});
  array maxs1(r1_shape, mx::float32, nullptr, {});
  mx::Shape p2_shape = {1, n_kv_heads, n_rows, s_sh, D};
  mx::Shape r2_shape = {1, n_kv_heads, n_rows, s_sh};
  array partials2(p2_shape, mx::float32, nullptr, {});
  array sums2(r2_shape, mx::float32, nullptr, {});
  array maxs2(r2_shape, mx::float32, nullptr, {});
  for (array* a : {&partials1, &sums1, &maxs1, &partials2, &sums2, &maxs2}) {
    a->set_data(mx::allocator::malloc(a->nbytes()));
    ce.add_temporary(*a);
  }

  // Pass 1a: private suffixes through the decode-gqa kernel (per-row grid,
  // starts honored).
  {
    bool f = false;
    bool has_starts = starts;
    bool q8 = kv_q8;
    mx::metal::MTLFCList fc = {
        {&s_pr, MTL::DataType::DataTypeInt, 2},
        {&f, MTL::DataType::DataTypeBool, 3},
        {&has_starts, MTL::DataType::DataTypeBool, 4},
        {&q8, MTL::DataType::DataTypeBool, 5},
        {&f, MTL::DataType::DataTypeBool, 8},
    };
    std::string kname = "kq_sdpa_gqa_2pass_1_" + ts + "_" + std::to_string(D) +
        "_c" + std::to_string(tile_c_) + (qL > 1 ? "_p2" : "");
    std::string hash = kname + "_s" + std::to_string(s_pr) +
        (has_starts ? "_st1" : "_st0") + (q8 ? "_q8" : "") + "_casc";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg =
        size_t(32) * gqa_factor * (qL > 1 ? size_t((qL + 1) / 2) : 1);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_decode_gqa_cascade] threadgroup of " +
          std::to_string(tg) + " threads exceeds this GPU's pipeline limit.");
    }
    size_t k_head_stride = static_cast<size_t>(
        k_pr.shape(1) == 1 ? k_pr.strides(0) : k_pr.strides(1));
    size_t k_seq_stride = static_cast<size_t>(k_pr.strides(2));
    size_t v_head_stride = static_cast<size_t>(
        v_pr.shape(1) == 1 ? v_pr.strides(0) : v_pr.strides(1));
    size_t v_seq_stride = static_cast<size_t>(v_pr.strides(2));
    const KQKvBatch kvb = kq_kv_batch(k_pr, v_pr);
    KQSdpaGqaMeta meta{};
    meta.N = Sp;
    meta.q_len = qL;
    meta.n_pages = 0;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    meta.k_batch_stride = kvb.k;
    meta.v_batch_stride = kvb.v;
    if (kv_q8) {
      const auto& ksc = inputs[q8_base + 4];
      const auto& vsc = inputs[q8_base + 6];
      meta.ks_head_stride = static_cast<uint64_t>(
          ksc.shape(1) == 1 ? ksc.strides(0) : ksc.strides(1));
      meta.ks_seq_stride = static_cast<uint64_t>(ksc.strides(2));
      meta.vs_head_stride = static_cast<uint64_t>(
          vsc.shape(1) == 1 ? vsc.strides(0) : vsc.strides(1));
      meta.vs_seq_stride = static_cast<uint64_t>(vsc.strides(2));
    }
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials1, 1);
    ce.set_output_array(sums1, 2);
    ce.set_output_array(maxs1, 3);
    ce.set_input_array(starts ? inputs[6] : q, 4);
    ce.set_input_array(q, 5);
    ce.set_input_array(q, 6);
    ce.set_bytes(meta, 7);
    ce.set_input_array(q, 8);
    ce.set_input_array(q, 9);
    ce.set_bytes(pm0, 10);
    if (kv_q8) {
      for (int i = 0; i < 4; i++) {
        ce.set_input_array(inputs[q8_base + 4 + i], 11 + i);
      }
    } else {
      for (int i = 11; i <= 14; i++) {
        ce.set_input_array(q, i);
      }
    }
    ce.set_input_array(k_pr, 15);
    ce.set_input_array(v_pr, 16);
    for (int i = 17; i < 31; i++) {
      ce.set_input_array(k_pr, i);
    }
    MTL::Size group_dims(32, gqa_factor, qL > 1 ? (qL + 1) / 2 : 1);
    MTL::Size grid_dims(n_kv_heads, B, s_pr);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 1b: the shared prefix through the fa row-tile kernel -- one KV walk
  // serves all B*gqa folded rows.
  {
    bool f = false;
    bool q8 = kv_q8;
    mx::metal::MTLFCList fc = {
        {&s_sh, MTL::DataType::DataTypeInt, 2},
        {&f, MTL::DataType::DataTypeBool, 3},
        {&q8, MTL::DataType::DataTypeBool, 5},
    };
    const int bq = n_rows <= 32 ? 32 : n_rows <= 48 ? 48 : 64;
    std::string kname = "kq_sdpa_fa_verify_2pass_1_" + ts + "_" +
        std::to_string(D) + "_bq" + std::to_string(bq);
    std::string hash =
        kname + "_s" + std::to_string(s_sh) + (q8 ? "_q8" : "") + "_casc";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg = D == 512 ? 256 : (bq / 8) * 32;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_decode_gqa_cascade] threadgroup of " +
          std::to_string(tg) + " threads exceeds this GPU's pipeline limit.");
    }
    size_t k_head_stride = static_cast<size_t>(
        k_sh.shape(1) == 1 ? k_sh.strides(0) : k_sh.strides(1));
    size_t k_seq_stride = static_cast<size_t>(k_sh.strides(2));
    size_t v_head_stride = static_cast<size_t>(
        v_sh.shape(1) == 1 ? v_sh.strides(0) : v_sh.strides(1));
    size_t v_seq_stride = static_cast<size_t>(v_sh.strides(2));
    KQSdpaVerifyMeta meta{};
    meta.N = P;
    meta.q_len = 1; // unclamped: verify rows see the whole prefix
    meta.n_rows = n_rows;
    meta.window = 0;
    meta.scale = scale;
    meta.k_head_stride = k_head_stride;
    meta.k_seq_stride = k_seq_stride;
    meta.v_head_stride = v_head_stride;
    meta.v_seq_stride = v_seq_stride;
    if (kv_q8) {
      const auto& ksc = inputs[q8_base + 0];
      const auto& vsc = inputs[q8_base + 2];
      meta.ks_head_stride = static_cast<uint64_t>(
          ksc.shape(1) == 1 ? ksc.strides(0) : ksc.strides(1));
      meta.ks_seq_stride = static_cast<uint64_t>(ksc.strides(2));
      meta.vs_head_stride = static_cast<uint64_t>(
          vsc.shape(1) == 1 ? vsc.strides(0) : vsc.strides(1));
      meta.vs_seq_stride = static_cast<uint64_t>(vsc.strides(2));
    }
    const KQPoolSDPAMeta pm0{};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(qf, 0);
    ce.set_output_array(partials2, 1);
    ce.set_output_array(sums2, 2);
    ce.set_output_array(maxs2, 3);
    ce.set_input_array(qf, 4);
    ce.set_input_array(qf, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(qf, 7);
    ce.set_input_array(qf, 8);
    ce.set_bytes(pm0, 9);
    if (kv_q8) {
      for (int i = 0; i < 4; i++) {
        ce.set_input_array(inputs[q8_base + i], 10 + i);
      }
    } else {
      for (int i = 10; i <= 13; i++) {
        ce.set_input_array(qf, i);
      }
    }
    ce.set_input_array(k_sh, 14);
    ce.set_input_array(v_sh, 15);
    for (int i = 16; i < 30; i++) {
      ce.set_input_array(k_sh, i);
    }
    MTL::Size group_dims(32, tg / 32, 1);
    MTL::Size grid_dims(n_kv_heads, 1, s_sh);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: one merge over both partial sets (the LSE merge).
  {
    bool f = false;
    bool t = true;
    bool has_lse = write_lse;
    mx::metal::MTLFCList fc = {
        {&s_pr, MTL::DataType::DataTypeInt, 2},
        {&f, MTL::DataType::DataTypeBool, 3},
        {&has_lse, MTL::DataType::DataTypeBool, 6},
        {&t, MTL::DataType::DataTypeBool, 7},
    };
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(s_pr) + "_k0_casc" +
        std::to_string(s_sh) + (write_lse ? "_lse" : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials1, 0);
    ce.set_input_array(sums1, 1);
    ce.set_input_array(maxs1, 2);
    ce.set_input_array(sums1, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_heads, 5);
    if (write_lse) {
      ce.set_output_array(outputs[1], 6);
    } else {
      ce.set_input_array(sums1, 6);
    }
    ce.set_input_array(partials2, 7);
    ce.set_input_array(sums2, 8);
    ce.set_input_array(maxs2, 9);
    ce.set_bytes(s_sh, 10);
    ce.set_bytes(gqa_factor, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_heads, B, qL);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

namespace {

// Queries per window of the shared-tile form, or 0 for the per-query form.
// -1 picks by query count: the per-query form at 1 query and, on the
// simdgroup-matrix form, at 2; past that windows of at most 4 as even as
// the count allows (3 + 3 at 6). Fitted on M5 Max at head dim 256, 12
// query heads a kv head and 4-row pages, where a wider window computes more
// masked keys than it saves in loads.
// KQ_PAGED_ROWS_WINDOW (read per dispatch) replaces the pick. A window is
// cut to fit the 32 mask bits and a threadgroup of 256 rows (128 on the
// tensor-op form); head dim 512 has no shared-tile kernel.
int kq_paged_rows_window(int window, int qL, int gqa, int D, bool nax) {
  int w = window;
  if (w < 0) {
    if (const char* e = kq_getenv("KQ_PAGED_ROWS_WINDOW")) {
      w = std::max(0, std::atoi(e));
    } else if (qL <= (nax ? 1 : 2)) {
      w = 0;
    } else {
      const int n_win = (qL + 3) / 4;
      w = (qL + n_win - 1) / n_win;
    }
  }
  if (w == 0 || D == 512) {
    return 0;
  }
  return std::max(1, std::min({w, qL, 32, (nax ? 128 : 256) / gqa}));
}

// Key splits of the shared-tile form: about 64 threadgroups over the
// (batch, kv head, window) grid.
int kq_paged_rows_union_splits(int qL, int win, int heads) {
  const int n_win = (qL + win - 1) / win;
  const int cells = std::max(1, heads * n_win);
  return std::min(128, std::max(4, (64 + cells - 1) / cells));
}

} // namespace

void KQuantSDPAPagedRows::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  kq_sdpa_check_layout("sdpa_paged_rows", inputs[0], inputs[1], inputs[2]);
  const bool tails = has_tails_;
  if (tails &&
      (inputs[5].strides().back() != 1 || inputs[6].strides().back() != 1)) {
    throw std::runtime_error(
        "[mlx_kquant.sdpa_paged_rows] k_tail/v_tail head_dim must be "
        "contiguous.");
  }
  // A copy dispatches on the encoder, so each operand is bound before the
  // first kernel is set up.
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_paged_rows q");
  const mx::array k = sdpa_rows(inputs[1], s, "sdpa_paged_rows k");
  const mx::array v = sdpa_rows(inputs[2], s, "sdpa_paged_rows v");
  const mx::array kt =
      tails ? sdpa_rows(inputs[5], s, "sdpa_paged_rows k_tail") : k;
  const mx::array vt =
      tails ? sdpa_rows(inputs[6], s, "sdpa_paged_rows v_tail") : v;
  const mx::array& pages = inputs[3];
  const mx::array& ends = inputs[4];

  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int n_kv_heads = k.shape(1);
  const int gqa_factor = n_q_heads / n_kv_heads;
  const int n_pages = pages.shape(-1);

  const bool patched = tails && param_slot_ >= 0;
  const int base_len =
      patched ? kq_param_value(inputs.back(), param_slot_) : base_len_;
  // The base holds S rows: a base_len past them reads past the buffer.
  const int S = static_cast<int>(k.shape(2));
  if (patched && (base_len < 0 || base_len > S)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_paged_rows] base_len must be in [0, S] with "
        "tails.");
  }
  const int N = tails ? base_len + static_cast<int>(kt.shape(2)) : S;
  // Where the parameter sits in the meta bytes of pass 1.
  auto pm_sites = [&] {
    if (patched) {
      kq_param_site(
          6,
          offsetof(KQPagedRowsMeta, N),
          param_slot_,
          1,
          static_cast<int>(kt.shape(2)),
          0,
          S);
      kq_param_site(
          6, offsetof(KQPagedRowsMeta, base_len), param_slot_, 1, 0, 0, S);
    }
  };
  // The form and the split count never depend on the key capacity N: a
  // cache read as a base and a tail with spare rows gives the bits of the
  // same rows in one buffer.
  // The shared-tile form runs on the tensor-op units where the GPU has
  // them (kq_sdpa_paged_rows_u_nax); KQ_PAGED_ROWS_NAX=0, read per call,
  // keeps the simdgroup-matrix kernel.
  const bool nax = D <= 256 && gqa_factor <= 128 &&
      kq_env_flag("KQ_PAGED_ROWS_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();
  std::string ts = kq_type_string(q.dtype());

  const bool auto_win =
      window_ < 0 && kq_getenv("KQ_PAGED_ROWS_WINDOW") == nullptr;

  // Head-dim-split block-mask-skipping NAX FlashAttention for moderate-context
  // contiguous prefill (N <= 7168, D=256, PR=4): builds a 1-byte/tile bitmask
  // + 2-byte union/full meta and runs at full coalesced NAX speed. Above 7168,
  // the single-pass page-union kernel below skips unselected blocks in O(topk).
  if (nax && !tails && D == 256 && page_rows_ == 4 && N > 0 && N <= 7168 &&
      qL >= 64 && (splits_ == 0 || splits_ == 1) && auto_win &&
      kq_env_flag("KQ_PAGED_ROWS_BMASK", 1) != 0) {
    auto kbuild = kq_get_kernel(d, "kq_qsa_block_mask_build");
    const std::string kbname = "kq_sdpa_qsa_bmask_nax_" + ts + "_256";
    int ext0 = 0;
    mx::metal::MTLFCList bfc0 = {
        {&ext0, MTL::DataType::DataTypeInt, 17},
    };
    auto kb = kq_get_kernel(d, kbname, kbname, bfc0);
    if (kbuild->maxTotalThreadsPerThreadgroup() >= 128 &&
        kb->maxTotalThreadsPerThreadgroup() >= 64) {
      const int n_tiles = (N + 31) / 32;
      const int n_qsg = (qL + 15) / 16;
      const int p_heads = pages.ndim() == 4 ? n_kv_heads : 1;
      const int tail_i = tail_page_ ? 1 : 0;

      array tile_mask({B * p_heads, qL, n_tiles}, mx::uint8, nullptr, {});
      array sg_meta({B * p_heads, n_qsg, n_tiles}, mx::uint16, nullptr, {});
      tile_mask.set_data(mx::allocator::malloc(tile_mask.nbytes()));
      sg_meta.set_data(mx::allocator::malloc(sg_meta.nbytes()));

      KQPagedRowsMeta pm = {};
      pm.N = N;
      pm.n_pages = n_pages;
      pm.q_len = qL;
      pm.base_len = N;
      pm.page_heads = p_heads;
      pm.tail_page = tail_i;
      pm.scale = scale_;
      pm.win = 0;
      pm.gqa = gqa_factor;
      pm.has_ends = 1;
      pm.k_batch = static_cast<uint64_t>(k.strides(0));
      pm.k_head = static_cast<uint64_t>(k.strides(1));
      pm.k_seq = static_cast<uint64_t>(k.strides(2));
      pm.v_batch = static_cast<uint64_t>(v.strides(0));
      pm.v_head = static_cast<uint64_t>(v.strides(1));
      pm.v_seq = static_cast<uint64_t>(v.strides(2));
      const KQPoolSDPAMeta pool_meta0{};

      auto& ce = mx::metal::get_command_encoder(s);
      ce.add_temporary(tile_mask);
      ce.add_temporary(sg_meta);

      ce.set_compute_pipeline_state(kbuild);
      ce.set_input_array(pages, 0);
      ce.set_input_array(ends, 1);
      ce.set_output_array(tile_mask, 2);
      ce.set_output_array(sg_meta, 3);
      ce.set_bytes(qL, 4);
      ce.set_bytes(n_pages, 5);
      ce.set_bytes(N, 6);
      ce.set_bytes(n_tiles, 7);
      ce.set_bytes(p_heads, 8);
      ce.set_bytes(tail_i, 9);
      ce.dispatch_threadgroups(
          MTL::Size(n_qsg, static_cast<size_t>(B) * p_heads, 1),
          MTL::Size(128, 1, 1));

      ce.set_compute_pipeline_state(kb);
      ce.set_input_array(q, 0);
      ce.set_output_array(out, 1);
      ce.set_input_array(tile_mask, 2);
      ce.set_input_array(sg_meta, 3);
      ce.set_input_array(ends, 4);
      ce.set_bytes(pm, 5);
      ce.set_input_array(q, 6);
      ce.set_input_array(q, 7);
      ce.set_bytes(pool_meta0, 8);
      ce.set_input_array(k, 9);
      ce.set_input_array(v, 10);
      for (int i = 11; i < 25; ++i) {
        ce.set_input_array(k, i);
      }
      ce.dispatch_threadgroups(
          MTL::Size(n_qsg, n_q_heads, B), MTL::Size(32, 2, 1));
      return;
    }
  }

  // Single-pass NAX prefill fast path (WN=2, 2 simdgroups/TG, no partials or
  // pass-2 merge): activates when the (B, n_kv_heads, n_win) grid saturates the
  // GPU on its own and the window's page union fits in ubuf[2052].
  if (nax && D == 256 && page_rows_ == 4 && gqa_factor <= 16 &&
      (splits_ == 0 || splits_ == 1) && auto_win &&
      kq_env_flag("KQ_PAGED_ROWS_1PASS", 1) != 0) {
    int win1 = std::min(4, std::max(1, 16 / gqa_factor));
    const int max_by_pages = 2048 / std::max(1, n_pages);
    if (max_by_pages >= 1) {
      win1 = std::min({win1, qL, max_by_pages});
      const int n_win1 = (qL + win1 - 1) / win1;
      const int max_N = tails ? (S + static_cast<int>(kt.shape(2))) : N;
      const int NP = max_N > 0 ? ((max_N - 1) / page_rows_ + 1) : 0;
      if (B * n_kv_heads * n_win1 >= std::max(32, gpu_core_count()) &&
          win1 * n_pages + win1 <= 2052 && NP < (1 << 27)) {
        KQPagedRowsMeta pm = {};
        pm.N = N;
        pm.n_pages = n_pages;
        pm.q_len = qL;
        pm.base_len = tails ? base_len : pm.N;
        pm.page_heads = pages.ndim() == 4 ? n_kv_heads : 1;
        pm.tail_page = tail_page_ ? 1 : 0;
        pm.scale = scale_;
        pm.win = win1;
        pm.gqa = gqa_factor;
        pm.has_ends = 1;
        pm.k_batch = static_cast<uint64_t>(k.strides(0));
        pm.k_head = static_cast<uint64_t>(k.strides(1));
        pm.k_seq = static_cast<uint64_t>(k.strides(2));
        pm.v_batch = static_cast<uint64_t>(v.strides(0));
        pm.v_head = static_cast<uint64_t>(v.strides(1));
        pm.v_seq = static_cast<uint64_t>(v.strides(2));
        pm.kt_batch = static_cast<uint64_t>(kt.strides(0));
        pm.kt_head = static_cast<uint64_t>(kt.strides(1));
        pm.kt_seq = static_cast<uint64_t>(kt.strides(2));
        pm.vt_batch = static_cast<uint64_t>(vt.strides(0));
        pm.vt_head = static_cast<uint64_t>(vt.strides(1));
        pm.vt_seq = static_cast<uint64_t>(vt.strides(2));
        const KQPoolSDPAMeta pool_meta0{};

        const std::string k1name =
            "kq_sdpa_paged_rows_1pass_nax_" + ts + "_256_p4";
        int ext0 = 0;
        mx::metal::MTLFCList fc1 = {
            {&ext0, MTL::DataType::DataTypeInt, 17},
        };
        auto k1 = kq_get_kernel(d, k1name, k1name, fc1);
        if (k1->maxTotalThreadsPerThreadgroup() >= 64) {
          auto& ce = mx::metal::get_command_encoder(s);
          ce.set_compute_pipeline_state(k1);
          ce.set_input_array(q, 0);
          ce.set_output_array(out, 1);
          ce.set_input_array(pages, 2);
          ce.set_input_array(ends, 3);
          ce.set_bytes(pm, 4);
          ce.set_input_array(q, 5);
          ce.set_input_array(q, 6);
          ce.set_bytes(pool_meta0, 7);
          ce.set_input_array(k, 8);
          ce.set_input_array(v, 9);
          ce.set_input_array(kt, 10);
          ce.set_input_array(vt, 11);
          for (int i = 12; i < 24; ++i) {
            ce.set_input_array(k, i);
          }
          if (patched) {
            kq_param_site(
                4,
                offsetof(KQPagedRowsMeta, N),
                param_slot_,
                1,
                static_cast<int>(kt.shape(2)),
                0,
                S);
            kq_param_site(
                4,
                offsetof(KQPagedRowsMeta, base_len),
                param_slot_,
                1,
                0,
                0,
                S);
          }
          ce.dispatch_threadgroups(
              MTL::Size(n_kv_heads, static_cast<size_t>(B) * n_win1, 1),
              MTL::Size(32, 2, 1));
          return;
        }
      }
    }
  }

  int win = kq_paged_rows_window(window_, qL, gqa_factor, D, nax);
  int splits = splits_;
  if (win > 0 && splits == 0) {
    splits = kq_paged_rows_union_splits(qL, win, B * n_kv_heads);
  }
  bool off = false;
  int zero = 0;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&off, MTL::DataType::DataTypeBool, 3},
      {&off, MTL::DataType::DataTypeBool, 4},
      {&off, MTL::DataType::DataTypeBool, 5},
      {&off, MTL::DataType::DataTypeBool, 6},
      {&off, MTL::DataType::DataTypeBool, 7},
      {&off, MTL::DataType::DataTypeBool, 8},
      {&off, MTL::DataType::DataTypeBool, 9},
      {&zero, MTL::DataType::DataTypeInt, 10},
      {&zero, MTL::DataType::DataTypeInt, 11},
      {&off, MTL::DataType::DataTypeBool, 12},
  };
  // Simdgroups of the shared-tile form. Simdgroup form: at least 8 stage
  // the tiles; those past the rows do no MMA. Tensor-op form: one per 16
  // rows and half the head dim.
  const int strips = win == 0 ? 0
      : nax                   ? 2 * ((gqa_factor * win + 15) / 16)
                              : std::max(8, (gqa_factor * win + 7) / 8);
  MTL::ComputePipelineState* ukernel = nullptr;
  if (win > 0) {
    std::string kname =
        std::string(
            nax ? "kq_sdpa_paged_rows_u_nax_" : "kq_sdpa_paged_rows_u_") +
        ts + "_" + std::to_string(D) + "_p" + std::to_string(page_rows_);
    ukernel =
        kq_get_kernel(d, kname, kname + "_s" + std::to_string(splits), fc);
    if (size_t(32) * strips > ukernel->maxTotalThreadsPerThreadgroup()) {
      // A window past this GPU's threadgroup limit: the per-query form.
      win = 0;
      splits = splits_;
      ukernel = nullptr;
    }
  }
  if (win == 0 && splits == 0) {
    const int span = (n_pages + (tail_page_ ? 1 : 0)) * page_rows_;
    splits = span <= 8192 ? 16 : span <= 24576 ? 32 : span <= 49152 ? 64 : 128;
  }
  const bool shared = win > 0;

  KQPagedRowsMeta pm = {};
  pm.N = N;
  pm.n_pages = n_pages;
  pm.q_len = qL;
  pm.base_len = tails ? base_len : pm.N;
  pm.page_heads = pages.ndim() == 4 ? n_kv_heads : 1;
  pm.tail_page = tail_page_ ? 1 : 0;
  pm.scale = scale_;
  pm.win = shared ? win : 0;
  pm.gqa = gqa_factor;
  pm.has_ends = 1;
  pm.k_batch = static_cast<uint64_t>(k.strides(0));
  pm.k_head = static_cast<uint64_t>(k.strides(1));
  pm.k_seq = static_cast<uint64_t>(k.strides(2));
  pm.v_batch = static_cast<uint64_t>(v.strides(0));
  pm.v_head = static_cast<uint64_t>(v.strides(1));
  pm.v_seq = static_cast<uint64_t>(v.strides(2));
  pm.kt_batch = static_cast<uint64_t>(kt.strides(0));
  pm.kt_head = static_cast<uint64_t>(kt.strides(1));
  pm.kt_seq = static_cast<uint64_t>(kt.strides(2));
  pm.vt_batch = static_cast<uint64_t>(vt.strides(0));
  pm.vt_head = static_cast<uint64_t>(vt.strides(1));
  pm.vt_seq = static_cast<uint64_t>(vt.strides(2));
  const KQPoolSDPAMeta pool_meta0{};

  // Coarse per-split partials (float32) + running max/sum, merged by the
  // decode kernel's pass 2.
  mx::Shape part_shape = {B, n_q_heads, qL, splits, D};
  mx::Shape red_shape = {B, n_q_heads, qL, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  if (shared) {
    // Pass 1, shared tiles: one threadgroup per (kv head, window, split).
    const int n_win = (qL + win - 1) / win;
    ce.set_compute_pipeline_state(ukernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(pages, 4);
    ce.set_input_array(ends, 5);
    ce.set_bytes(pm, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pool_meta0, 9);
    ce.set_input_array(k, 10);
    ce.set_input_array(v, 11);
    ce.set_input_array(kt, 12);
    ce.set_input_array(vt, 13);
    for (int i = 14; i < 26; ++i) {
      ce.set_input_array(k, i);
    }
    pm_sites();
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B * n_win, splits), MTL::Size(32, strips, 1));
  } else {
    // Pass 1: one threadgroup per (kv head, query, split).
    std::string kname = "kq_sdpa_paged_rows_1_" + ts + "_" + std::to_string(D) +
        "_p" + std::to_string(page_rows_);
    std::string hash = kname + "_s" + std::to_string(splits);
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    // Metal turns an oversized dispatch into silent garbage, not an error.
    const size_t tg = size_t(32) * gqa_factor;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[mlx_kquant.sdpa_paged_rows] threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(pages, 4);
    ce.set_input_array(ends, 5);
    ce.set_bytes(pm, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.set_bytes(pool_meta0, 9);
    ce.set_input_array(k, 10);
    ce.set_input_array(v, 11);
    ce.set_input_array(kt, 12);
    ce.set_input_array(vt, 13);
    for (int i = 14; i < 26; ++i) {
      ce.set_input_array(k, i);
    }
    pm_sites();
    MTL::Size group_dims(32, gqa_factor, 1);
    MTL::Size grid_dims(n_kv_heads, B * qL, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: the decode kernel's merge; grid z is the query axis.
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_heads, 5);
    ce.set_input_array(sums, 6);
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(zero, 10);
    ce.set_bytes(zero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_heads, B, qL);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPABSPrefill::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  kq_sdpa_check_layout(
      "sdpa_prefill_block_sparse", inputs[0], inputs[1], inputs[2]);
  // q folded [1, Hkv, n_qt, 48, D].
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_prefill_block_sparse q");
  const mx::array k = sdpa_rows(inputs[1], s, "sdpa_prefill_block_sparse k");
  const mx::array v = sdpa_rows(inputs[2], s, "sdpa_prefill_block_sparse v");
  const auto& pages = inputs[3];
  const auto& pmask = inputs[4];
  const auto& counts = inputs[5];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  int n_kv_heads = q.shape(1);
  int n_qt = q.shape(2);
  int D = q.shape(4);
  int S = k.shape(2);
  int max_pages = pages.shape(1);

  size_t k_head_stride =
      static_cast<size_t>(k.shape(1) == 1 ? k.strides(0) : k.strides(1));
  size_t k_seq_stride = static_cast<size_t>(k.strides(2));
  size_t v_head_stride =
      static_cast<size_t>(v.shape(1) == 1 ? v.strides(0) : v.strides(1));
  size_t v_seq_stride = static_cast<size_t>(v.strides(2));
  float scale = scale_;
  int offset = offset_;

  // Few windows over long page lists leave most of the GPU idle: split each
  // list into runs of whole 32-key tiles (grid z) and merge the partials.
  // KQ_SDPA_BS_SPLITS, read per call: 0 picks, 1 is one pass, N splits. The
  // default picks on GPUs with the tensor-op units (the GPUs the splits were
  // timed on) and is one pass elsewhere.
  int splits =
      kq_env_lever_from("KQ_SDPA_BS_SPLITS", kq_is_nax_available() ? 0 : 1, 0);
  if (splits == 0) {
    // Causal lists grow along the chunk: size splits by the mean list (at
    // least 8 tiles a split), not the padded width.
    const int tgs = n_kv_heads * n_qt;
    const int mean_pages = std::min(max_pages, (offset_ + n_qt * 2) / 4 + 2);
    const int tiles = (mean_pages + 7) / 8;
    splits = tgs >= 512 ? 1 : std::min(8, (1024 + tgs - 1) / tgs);
    splits = std::max(1, std::min(splits, tiles / 8));
  }
  splits = std::min(splits, 128);

  std::string ts = kq_type_string(q.dtype());
  std::string kname =
      std::string(
          splits > 1 ? "kq_sdpa_bs_prefill_split_" : "kq_sdpa_bs_prefill_") +
      ts + "_" + std::to_string(D);
  auto kernel = kq_get_kernel(d, kname, kname, {});
  const size_t tg = (48 / 8) * 32;
  if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
    throw std::runtime_error(
        "[mlx_kquant.sdpa_prefill_block_sparse] threadgroup of " +
        std::to_string(tg) + " threads exceeds this GPU's pipeline limit (" +
        std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
  }
  auto& ce = mx::metal::get_command_encoder(s);
  const int rows = n_kv_heads * n_qt * 48;
  if (splits > 1) {
    mx::array partials({rows, splits, D}, mx::float32, nullptr, {});
    mx::array sums({rows, splits}, mx::float32, nullptr, {});
    mx::array maxs({rows, splits}, mx::float32, nullptr, {});
    partials.set_data(mx::allocator::malloc(partials.nbytes()));
    sums.set_data(mx::allocator::malloc(sums.nbytes()));
    maxs.set_data(mx::allocator::malloc(maxs.nbytes()));
    ce.add_temporary(partials);
    ce.add_temporary(sums);
    ce.add_temporary(maxs);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_input_array(k, 1);
    ce.set_input_array(v, 2);
    ce.set_input_array(q, 3);
    ce.set_bytes(S, 4);
    ce.set_bytes(k_head_stride, 5);
    ce.set_bytes(k_seq_stride, 6);
    ce.set_bytes(v_head_stride, 7);
    ce.set_bytes(v_seq_stride, 8);
    ce.set_bytes(scale, 9);
    ce.set_bytes(offset, 10);
    ce.set_bytes(max_pages, 11);
    ce.set_input_array(pages, 12);
    ce.set_input_array(pmask, 13);
    ce.set_input_array(counts, 14);
    ce.set_output_array(partials, 15);
    ce.set_output_array(sums, 16);
    ce.set_output_array(maxs, 17);
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, n_qt, splits), MTL::Size(32, tg / 32, 1));

    // The decode merge over the folded rows: 48 rows a window as its "heads",
    // the windows of every kv head as its batch, so it writes the folded
    // output in place of the single pass.
    bool off = false;
    int zero = 0;
    mx::metal::MTLFCList fc = {
        {&splits, MTL::DataType::DataTypeInt, 2},
        {&off, MTL::DataType::DataTypeBool, 3},
        {&off, MTL::DataType::DataTypeBool, 4},
        {&off, MTL::DataType::DataTypeBool, 5},
        {&off, MTL::DataType::DataTypeBool, 6},
        {&off, MTL::DataType::DataTypeBool, 7},
        {&off, MTL::DataType::DataTypeBool, 8},
        {&off, MTL::DataType::DataTypeBool, 9},
        {&zero, MTL::DataType::DataTypeInt, 10},
        {&zero, MTL::DataType::DataTypeInt, 11},
        {&off, MTL::DataType::DataTypeBool, 12},
    };
    std::string mname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = mname + "_s" + std::to_string(splits) + "_k0";
    auto merge = kq_get_kernel(d, mname, hash, fc);
    const int heads = 48;
    ce.set_compute_pipeline_state(merge);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(heads, 5);
    ce.set_input_array(sums, 6);
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(zero, 10);
    ce.set_bytes(zero, 11);
    ce.dispatch_threadgroups(
        MTL::Size(heads, n_kv_heads * n_qt, 1), MTL::Size(32, 1, 1));
    return;
  }
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(v, 2);
  ce.set_output_array(out, 3);
  ce.set_bytes(S, 4);
  ce.set_bytes(k_head_stride, 5);
  ce.set_bytes(k_seq_stride, 6);
  ce.set_bytes(v_head_stride, 7);
  ce.set_bytes(v_seq_stride, 8);
  ce.set_bytes(scale, 9);
  ce.set_bytes(offset, 10);
  ce.set_bytes(max_pages, 11);
  ce.set_input_array(pages, 12);
  ce.set_input_array(pmask, 13);
  ce.set_input_array(counts, 14);
  // The split partials' slots, unread by the single pass.
  for (int i = 15; i <= 17; i++) {
    ce.set_input_array(counts, i);
  }
  MTL::Size group_dims(32, tg / 32, 1);
  MTL::Size grid_dims(n_kv_heads, n_qt, 1);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

void KQuantSDPAWindow::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  // q, k and v are read through their strides with a unit head_dim stride.
  const mx::array q = sdpa_rows(inputs[0], s, "sdpa_prefill_window q");
  const mx::array k = sdpa_rows(inputs[1], s, "sdpa_prefill_window k");
  const mx::array v = sdpa_rows(inputs[2], s, "sdpa_prefill_window v");
  auto& out = outputs[0];

  int B = q.shape(0);
  int H = q.shape(1);
  int qL = q.shape(2);
  int D = q.shape(3);
  int kL = k.shape(2);
  int gqa = H / k.shape(1);
  int window = window_;
  int has_sinks = has_sinks_ ? 1 : 0;
  int has_starts = has_starts_ ? 1 : 0;
  float scale = scale_;

  // [B, H, qL, D] stored as [B, qL, H, D], so the caller's transpose to
  // [B, qL, H * D] is a view.
  const int64_t str_h = D;
  const int64_t str_l = static_cast<int64_t>(H) * D;
  const int64_t str_b = static_cast<int64_t>(qL) * str_l;
  mx::array::Flags flags{
      /* bool contiguous = */ 1,
      /* bool row_contiguous = */ 0,
      /* bool col_contiguous = */ 0,
  };
  out.set_data(
      mx::allocator::malloc(out.nbytes()),
      out.size(),
      {str_b, str_h, str_l, 1},
      flags);

  std::vector<int64_t> strides = {
      q.strides(0),
      q.strides(1),
      q.strides(2),
      k.strides(0),
      k.strides(1),
      k.strides(2),
      v.strides(0),
      v.strides(1),
      v.strides(2),
      str_b,
      str_h,
      str_l};

  // Head dim 256 with a key head per query head and no starts takes the
  // column-block kernel: 32 query rows a threadgroup, four simdgroups of 64
  // columns. KQ_SDPA_WINDOW_CB, read per call: 0 keeps the kernel below.
  if (D == 256 && gqa == 1 && !has_starts_ &&
      kq_env_flag("KQ_SDPA_WINDOW_CB", -1) != 0) {
    std::string cname = "kq_sdpa_window_cb_nax_" + kq_type_string(q.dtype());
    auto ckernel = kq_get_kernel(d, cname, cname, {});
    auto& cce = mx::metal::get_command_encoder(s);
    cce.set_compute_pipeline_state(ckernel);
    cce.set_input_array(q, 0);
    cce.set_input_array(k, 1);
    cce.set_input_array(v, 2);
    cce.set_output_array(out, 3);
    cce.set_input_array(has_sinks_ ? inputs[3] : q, 4);
    cce.set_vector_bytes(strides, 5);
    cce.set_bytes(qL, 6);
    cce.set_bytes(kL, 7);
    cce.set_bytes(window, 9);
    cce.set_bytes(has_sinks, 10);
    cce.set_bytes(scale, 11);
    MTL::Size cgroup(32, 4, 1);
    MTL::Size cgrid((qL + 31) / 32, H, B);
    kq_log_dispatch(cname, q, out, cgrid, cgroup);
    cce.dispatch_threadgroups(cgrid, cgroup);
    return;
  }

  std::string kname = "kq_sdpa_window_nax_" + kq_type_string(q.dtype()) + "_" +
      std::to_string(D);
  auto kernel = kq_get_kernel(d, kname, kname, {});
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(v, 2);
  ce.set_output_array(out, 3);
  ce.set_input_array(has_sinks_ ? inputs[3] : q, 4);
  ce.set_vector_bytes(strides, 5);
  ce.set_bytes(qL, 6);
  ce.set_bytes(kL, 7);
  ce.set_bytes(gqa, 8);
  ce.set_bytes(window, 9);
  ce.set_bytes(has_sinks, 10);
  ce.set_bytes(scale, 11);
  // starts follows sinks in the inputs; q stands in when absent.
  ce.set_input_array(has_starts_ ? inputs[3 + int(has_sinks_)] : q, 12);
  ce.set_bytes(has_starts, 13);
  MTL::Size group_dims(128, 1, 1);
  MTL::Size grid_dims((qL + 63) / 64, H, B);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

namespace {

int kq_pool_extent_class(size_t n_extents) {
  if (n_extents <= 1) {
    return 1;
  }
  if (n_extents <= 4) {
    return 4;
  }
  return 16;
}

KQPoolSDPAMeta make_pool_sdpa_meta(
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    int pool_page_rows,
    const mx::array& table,
    int row_slot,
    int len_slot,
    PoolSDPAMode mode) {
  const size_t n_extents = extent_pages.size();
  KQPoolSDPAMeta pm{};
  for (size_t e = 0; e < 16; ++e) {
    const size_t ei = std::min(e, n_extents - 1);
    if (mode == PoolSDPAMode::Dense) {
      pm.k_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 2 + 0]);
      pm.v_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 2 + 1]);
      pm.extent_rows[e] = static_cast<uint64_t>(extent_pages[ei]) *
          static_cast<uint64_t>(pool_page_rows);
    } else if (mode == PoolSDPAMode::KvQ8) {
      pm.k_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 0]);
      pm.ks_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 1]);
      pm.kb_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 2]);
      pm.v_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 3]);
      pm.vs_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 4]);
      pm.vb_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 6 + 5]);
      pm.extent_rows[e] = static_cast<uint64_t>(extent_pages[ei]) *
          static_cast<uint64_t>(pool_page_rows);
    } else {
      pm.k_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 4 + 0]);
      pm.ks_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 4 + 1]);
      pm.v_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 4 + 2]);
      pm.vs_region_offsets[e] =
          static_cast<uint64_t>(region_offsets[ei * 4 + 3]);
      pm.extent_rows[e] = static_cast<uint64_t>(extent_pages[ei]) *
          static_cast<uint64_t>(pool_page_rows / KQ_KVARN_GROUP);
    }
    pm.extent_pages[e] = static_cast<uint64_t>(extent_pages[ei]);
  }
  pm.pool_page_rows = pool_page_rows;
  pm.table_rows = table.shape(0);
  pm.table_cols = table.shape(1);
  pm.row_slot = row_slot;
  pm.len_slot = len_slot;
  pm.n_extents = static_cast<int32_t>(n_extents);
  return pm;
}

bool check_pool_sdpa_slabs_gpu(
    const std::vector<mx::array>& inputs,
    size_t n_extents,
    const std::vector<int64_t>& region_offsets,
    size_t itemsize,
    PoolSDPAMode mode,
    const char* op) {
  const size_t min_align =
      mode == PoolSDPAMode::Dense ? 4 * itemsize : size_t(16);
  bool nax_aligned = mode == PoolSDPAMode::Dense;
  for (size_t e = 0; e < n_extents; ++e) {
    const auto& sl = inputs[1 + e];
    kq_check_row_major(sl, std::string(op) + " slab");
    if (sl.offset() % min_align != 0) {
      if (mode == PoolSDPAMode::Dense) {
        throw std::invalid_argument(
            std::string(op) +
            " slab byte offset must be aligned to 4 * itemsize.");
      }
      throw std::invalid_argument(
          std::string(op) + " slab byte offset must be aligned to 16 bytes.");
    }
    if (nax_aligned &&
        (sl.offset() % 16 != 0 || region_offsets[e * 2 + 0] % 16 != 0 ||
         region_offsets[e * 2 + 1] % 16 != 0)) {
      nax_aligned = false;
    }
  }
  return nax_aligned;
}

} // namespace

void KQuantSDPAGQAPool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = has_kvarn_ ? "[mlx_kquant.sdpa_decode_gqa_kvarn_pool]"
                              : "[mlx_kquant.sdpa_decode_gqa_pool]";
  const PoolSDPAMode mode = has_kvarn_ ? PoolSDPAMode::KVarN
      : has_kv_q8_                     ? PoolSDPAMode::KvQ8
                                       : PoolSDPAMode::Dense;
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const bool write_lse = return_lse_;
  if (write_lse) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  const size_t n_extents = extent_pages_.size();
  if (!inputs[0].flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_decode_gqa_pool q");
  const bool nax_aligned = check_pool_sdpa_slabs_gpu(
      inputs, n_extents, region_offsets_, q.itemsize(), mode, op);
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");

  size_t opt_idx = 3 + n_extents;
  const mx::array& sinks_arr = has_sinks_ ? inputs[opt_idx++] : q;
  const mx::array& starts_arr = has_starts_ ? inputs[opt_idx++] : q;
  const mx::array& ends_arr = has_ends_ ? inputs[opt_idx++] : q;
  const mx::array& pages_arr = has_pages_ ? inputs[opt_idx++] : q;
  const mx::array stk = has_kvarn_
      ? sdpa_kvarn_stage(
            inputs[opt_idx++], s, "sdpa_decode_gqa_kvarn_pool stage_k")
      : q;
  const mx::array stv = has_kvarn_
      ? sdpa_kvarn_stage(
            inputs[opt_idx++], s, "sdpa_decode_gqa_kvarn_pool stage_v")
      : q;

  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int n_kv_heads = n_kv_heads_;
  const int gqa_factor = n_q_heads / n_kv_heads;
  const int kL = max_kv_len_;
  const int n_pages = has_pages_ ? static_cast<int>(pages_arr.shape(2)) : 0;
  const float scale = scale_;
  const int ext_class = kq_pool_extent_class(n_extents);

  const bool use_nax = kL > 0 && nax_aligned && !has_kv_q8_ && !has_kvarn_ &&
      kq_env_flag("KQ_GQA_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && (D == 512 || D == 128) &&
      qL == 1 && gqa_factor <= 8 && !has_pages_ &&
      size_t(n_kv_heads) * B * kL >=
          (D == 128 ? kQGqaNax128MinRows : kQGqaNaxMinRows) &&
      kq_is_nax_available();

  int splits = splits_;
  if (splits == 0) {
    if (kL == 0 && !has_pages_) {
      splits = 1;
    } else if (use_nax) {
      splits = D == 128 ? kq_gqa_nax128_splits(n_kv_heads, B, kL)
                        : kq_gqa_nax_splits(n_kv_heads, B, kL);
    } else {
      const int span = has_pages_ ? n_pages * tile_c_ : kL;
      splits = span <= 8192 ? 16
          : span <= 24576   ? 32
          : span <= 49152   ? 64
                            : 128;
    }
  }

  mx::Shape part_shape = {B, n_q_heads, qL, splits, D};
  mx::Shape red_shape = {B, n_q_heads, qL, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  const KQPoolSDPAMeta pm = make_pool_sdpa_meta(
      extent_pages_,
      region_offsets_,
      pool_page_rows_,
      table,
      row_slot_,
      len_slot_,
      mode);

  std::string ts = kq_type_string(q.dtype());
  bool has_sinks = has_sinks_;
  bool has_starts = has_starts_;
  bool has_kv_q8 = has_kv_q8_;
  bool has_lse = write_lse;
  bool has_cascade = false;
  bool has_paged = has_pages_;
  bool has_kvarn = has_kvarn_;
  int kvarn_k_bits = has_kvarn_ ? kvarn_k_bits_ : 0;
  int kvarn_v_bits = has_kvarn_ ? kvarn_v_bits_ : 0;
  bool has_ends = has_ends_;
  int ext_c = ext_class;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&has_sinks, MTL::DataType::DataTypeBool, 3},
      {&has_starts, MTL::DataType::DataTypeBool, 4},
      {&has_kv_q8, MTL::DataType::DataTypeBool, 5},
      {&has_lse, MTL::DataType::DataTypeBool, 6},
      {&has_cascade, MTL::DataType::DataTypeBool, 7},
      {&has_paged, MTL::DataType::DataTypeBool, 8},
      {&has_kvarn, MTL::DataType::DataTypeBool, 9},
      {&kvarn_k_bits, MTL::DataType::DataTypeInt, 10},
      {&kvarn_v_bits, MTL::DataType::DataTypeInt, 11},
      {&has_ends, MTL::DataType::DataTypeBool, 12},
      {&has_ends, MTL::DataType::DataTypeBool, 14},
      {&ext_c, MTL::DataType::DataTypeInt, 17},
  };
  const std::string pool_tag = "_pe" + std::to_string(ext_class);

  if (use_nax && D == 128) {
    std::string kname = kq_env_flag("KQ_GQA_NAX_SPLIT_P", 0) != 0
        ? "kq_sdpa_gqa_nax_2pass_1_" + ts + "_128"
        : "kq_sdpa_fa_verify_2pass_1_nax_" + ts + "_128_wm1_wn2";
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_starts ? "_st1" : "_st0") + (has_ends ? "_en1" : "_en0") +
        pool_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    if (kernel->maxTotalThreadsPerThreadgroup() < 64) {
      throw std::runtime_error(
          std::string(op) +
          " threadgroup of 64 threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaVerifyMeta meta{};
    meta.N = kL;
    meta.q_len = 1;
    meta.n_rows = gqa_factor;
    meta.window = 0;
    meta.scale = scale;
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pm, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B, splits), MTL::Size(32, 2, 1));
  } else if (use_nax && D == 512) {
    std::string kname = "kq_sdpa_gqa_nax_2pass_1_" + ts;
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_starts ? "_st1" : "_st0") + (has_ends ? "_en1" : "_en0") +
        pool_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    if (kernel->maxTotalThreadsPerThreadgroup() < 256) {
      throw std::runtime_error(
          std::string(op) +
          " threadgroup of 256 threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaGqaNaxMeta meta{};
    meta.N = kL;
    meta.gqa = gqa_factor;
    meta.scale = scale;
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pm, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B, splits), MTL::Size(32, 8, 1));
  } else {
    std::string kname = "kq_sdpa_gqa_2pass_1_" + ts + "_" + std::to_string(D) +
        "_c" + std::to_string(tile_c_) + (qL > 1 ? "_p2" : "");
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_starts ? "_st1" : "_st0") + (has_ends ? "_en1" : "_en0") +
        (has_kv_q8 ? "_q8" : "") + (has_paged ? "_pg" : "") +
        (has_kvarn ? "_kv" + std::to_string(kvarn_k_bits_) +
                 std::to_string(kvarn_v_bits_)
                   : "") +
        pool_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg =
        size_t(32) * gqa_factor * (qL > 1 ? size_t((qL + 1) / 2) : 1);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          std::string(op) + " threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaGqaMeta meta{};
    meta.N = kL;
    meta.q_len = qL;
    meta.n_pages = n_pages;
    meta.scale = scale;
    if (has_kvarn_) {
      const int sink_cap = stk.shape(2) - KQ_KVARN_GROUP;
      meta.live_row0 = sink_cap;
      meta.full_vis = kvarn_full_vis_ ? 1 : 0;
      meta.tail_rows = kvarn_tail_rows_;
      meta.stage_k_head = static_cast<uint64_t>(
          stk.shape(1) == 1 ? stk.strides(0) : stk.strides(1));
      meta.stage_v_head = static_cast<uint64_t>(
          stv.shape(1) == 1 ? stv.strides(0) : stv.strides(1));
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_input_array(has_paged ? pages_arr : q, 6);
    ce.set_bytes(meta, 7);
    ce.set_input_array(table, 8);
    ce.set_input_array(params, 9);
    ce.set_bytes(pm, 10);
    if (has_kvarn_) {
      ce.set_input_array(q, 11);
      ce.set_input_array(q, 12);
      ce.set_input_array(stk, 13);
      ce.set_input_array(stv, 14);
    } else {
      for (int i = 11; i <= 14; ++i) {
        ce.set_input_array(q, i);
      }
    }
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(15 + e));
    }
    MTL::Size group_dims(32, gqa_factor, qL > 1 ? (qL + 1) / 2 : 1);
    MTL::Size grid_dims(n_kv_heads, B, splits);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Pass 2: unchanged shared merge.
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) +
        (has_sinks ? "_k1" : "_k0") + (write_lse ? "_lse" : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(has_sinks ? sinks_arr : sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_heads, 5);
    if (write_lse) {
      ce.set_output_array(outputs[1], 6);
    } else {
      ce.set_input_array(sums, 6);
    }
    const int czero = 0;
    for (int i = 7; i <= 9; ++i) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(czero, 10);
    ce.set_bytes(czero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_heads, B, qL);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPAFAVerifyPool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = has_kvarn_ ? "[mlx_kquant.sdpa_fa_verify_kvarn_pool]"
                              : "[mlx_kquant.sdpa_fa_verify_pool]";
  const PoolSDPAMode mode =
      has_kvarn_ ? PoolSDPAMode::KVarN : PoolSDPAMode::Dense;
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const bool write_lse = return_lse_;
  if (write_lse) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  const size_t n_extents = extent_pages_.size();
  if (!inputs[0].flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_fa_verify_pool q");
  const bool nax_aligned = check_pool_sdpa_slabs_gpu(
      inputs, n_extents, region_offsets_, q.itemsize(), mode, op);
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");

  size_t opt_idx = 3 + n_extents;
  const mx::array& starts_arr = has_starts_ ? inputs[opt_idx++] : q;
  const mx::array& ends_arr = has_ends_ ? inputs[opt_idx++] : q;
  const mx::array stk = has_kvarn_
      ? sdpa_kvarn_stage(
            inputs[opt_idx++], s, "sdpa_fa_verify_kvarn_pool stage_k")
      : q;
  const mx::array stv = has_kvarn_
      ? sdpa_kvarn_stage(
            inputs[opt_idx++], s, "sdpa_fa_verify_kvarn_pool stage_v")
      : q;

  const int B = q.shape(0);
  const int n_q_groups = q.shape(1);
  const int n_kv_heads = n_kv_heads_;
  const int q_chunks = n_q_groups / n_kv_heads;
  const int n_rows = q.shape(2);
  const int D = q.shape(3);
  const int kL = max_kv_len_;
  const int q_len = q_len_;
  const float scale = scale_;
  const int ext_class = kq_pool_extent_class(n_extents);

  const bool nax_pass1 = kL > 0 && nax_aligned && !has_kvarn_ &&
      (D == 256 || D == 128) && n_rows <= 64 &&
      kq_env_flag("KQ_FA_VERIFY_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();

  int splits = splits_;
  if (splits == 0) {
    if (kL == 0) {
      splits = 1;
    } else {
      splits = nax_pass1
          ? kq_fa_verify_nax_splits(B * n_q_groups, n_rows, D, kL)
          : kq_fa_verify_splits(B, n_q_groups, n_rows, D, kL, d);
    }
  }

  mx::Shape part_shape = {B, n_q_groups, n_rows, splits, D};
  mx::Shape red_shape = {B, n_q_groups, n_rows, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  const KQPoolSDPAMeta pm = make_pool_sdpa_meta(
      extent_pages_,
      region_offsets_,
      pool_page_rows_,
      table,
      row_slot_,
      len_slot_,
      mode);

  std::string ts = kq_type_string(q.dtype());
  bool has_sinks = false;
  bool has_starts = has_starts_;
  bool has_lse = write_lse;
  bool has_cascade = false;
  bool no_q8 = false;
  bool has_kvarn = has_kvarn_;
  int kvarn_k_bits = has_kvarn_ ? kvarn_k_bits_ : 0;
  int kvarn_v_bits = has_kvarn_ ? kvarn_v_bits_ : 0;
  bool has_ends = has_ends_;
  bool has_window = window_ > 0 && window_ < kL;
  int ext_c = ext_class;
  int qc_fc = q_chunks;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&has_sinks, MTL::DataType::DataTypeBool, 3},
      {&has_starts, MTL::DataType::DataTypeBool, 4},
      {&no_q8, MTL::DataType::DataTypeBool, 5},
      {&has_lse, MTL::DataType::DataTypeBool, 6},
      {&has_cascade, MTL::DataType::DataTypeBool, 7},
      {&has_kvarn, MTL::DataType::DataTypeBool, 9},
      {&kvarn_k_bits, MTL::DataType::DataTypeInt, 10},
      {&kvarn_v_bits, MTL::DataType::DataTypeInt, 11},
      {&has_starts, MTL::DataType::DataTypeBool, 13},
      {&has_ends, MTL::DataType::DataTypeBool, 14},
      {&has_window, MTL::DataType::DataTypeBool, 15},
      {&qc_fc, MTL::DataType::DataTypeInt, 16},
      {&ext_c, MTL::DataType::DataTypeInt, 17},
  };
  std::string tag = std::string("_st") + (has_starts ? "1" : "0") + "_en" +
      (has_ends ? "1" : "0") + (has_window ? "_w1" : "") +
      (q_chunks > 1 ? "_qc" + std::to_string(q_chunks) : "") +
      (has_kvarn ? "_kv" + std::to_string(kvarn_k_bits_) +
               std::to_string(kvarn_v_bits_)
                 : "") +
      "_pe" + std::to_string(ext_class);

  KQSdpaVerifyMeta meta{};
  meta.N = kL;
  meta.q_len = q_len;
  meta.n_rows = n_rows;
  meta.window = window_;
  meta.scale = scale;
  if (has_kvarn_) {
    const int sink_cap = stk.shape(2) - KQ_KVARN_GROUP;
    meta.live_row0 = sink_cap;
    meta.full_vis = kvarn_full_vis_ ? 1 : 0;
    meta.tail_rows = kvarn_tail_rows_;
    meta.stage_k_head = static_cast<uint64_t>(
        stk.shape(1) == 1 ? stk.strides(0) : stk.strides(1));
    meta.stage_v_head = static_cast<uint64_t>(
        stv.shape(1) == 1 ? stv.strides(0) : stv.strides(1));
  }

  if (nax_pass1) {
    const int wm = (n_rows + 15) / 16;
    int wn = D == 128 ? 2 : wm <= 2 ? 4 : 2;
    static const std::vector<std::string> wn_128 = {"1", "2"};
    static const std::vector<std::string> wn_256 = {"2", "4"};
    const auto& wn_set = D == 128 ? wn_128 : wn_256;
    const int wn_env = kq_env_choice("KQ_FA_VERIFY_NAX_WN", wn_set, -1);
    if (wn_env >= 0) {
      wn = std::stoi(wn_set[wn_env]);
    }
    std::string kname = "kq_sdpa_fa_verify_2pass_1_nax_" + ts + "_" +
        std::to_string(D) + "_wm" + std::to_string(wm) + "_wn" +
        std::to_string(wn);
    std::string hash = kname + "_s" + std::to_string(splits) + tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg = size_t(32 * wm * wn);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          std::string(op) + " NAX threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pm, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_q_groups, B, splits), MTL::Size(32, wm * wn, 1));
  } else {
    const int bq = n_rows <= 32 ? 32 : n_rows <= 48 ? 48 : 64;
    std::string kname = "kq_sdpa_fa_verify_2pass_1_" + ts + "_" +
        std::to_string(D) + "_bq" + std::to_string(bq);
    std::string hash = kname + "_s" + std::to_string(splits) + tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg = D == 512 ? 256 : (bq / 8) * 32;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          std::string(op) + " threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(has_starts ? starts_arr : q, 4);
    ce.set_input_array(has_ends ? ends_arr : q, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pm, 9);
    if (has_kvarn_) {
      ce.set_input_array(q, 10);
      ce.set_input_array(q, 11);
      ce.set_input_array(stk, 12);
      ce.set_input_array(stv, 13);
    } else {
      for (int i = 10; i <= 13; ++i) {
        ce.set_input_array(q, i);
      }
    }
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(14 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_q_groups, B, splits), MTL::Size(32, tg / 32, 1));
  }

  // Pass 2: unchanged shared merge.
  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0" +
        (write_lse ? "_lse" : "");
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_groups, 5);
    if (write_lse) {
      ce.set_output_array(outputs[1], 6);
    } else {
      ce.set_input_array(sums, 6);
    }
    const int czero = 0;
    for (int i = 7; i <= 9; ++i) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(czero, 10);
    ce.set_bytes(czero, 11);
    MTL::Size group_dims(32, 1, 1);
    MTL::Size grid_dims(n_q_groups, B, n_rows);
    ce.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void KQuantSDPAPagedRowsPool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = "[mlx_kquant.sdpa_paged_rows_pool]";
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const size_t n_extents = extent_pages_.size();
  if (!inputs[0].flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_paged_rows_pool q");
  const bool nax_aligned = check_pool_sdpa_slabs_gpu(
      inputs,
      n_extents,
      region_offsets_,
      q.itemsize(),
      PoolSDPAMode::Dense,
      op);
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  const auto& pages = inputs[3 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");
  kq_check_row_major(pages, std::string(op) + " pages");
  const mx::array& ends = has_ends_ ? inputs[4 + n_extents] : q;
  if (has_ends_) {
    kq_check_row_major(ends, std::string(op) + " ends");
  }

  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int n_kv_heads = n_kv_heads_;
  const int gqa_factor = n_q_heads / n_kv_heads;
  const int n_pages = pages.shape(-1);
  const int N = max_kv_len_;
  const int ext_class = kq_pool_extent_class(n_extents);
  const std::string pool_tag = "_pe" + std::to_string(ext_class);

  const KQPoolSDPAMeta pool_meta = make_pool_sdpa_meta(
      extent_pages_,
      region_offsets_,
      pool_page_rows_,
      table,
      row_slot_,
      len_slot_,
      PoolSDPAMode::Dense);

  const bool nax = nax_aligned && D <= 256 && gqa_factor <= 128 &&
      kq_env_flag("KQ_PAGED_ROWS_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();
  const std::string ts = kq_type_string(q.dtype());
  const bool auto_win =
      window_ < 0 && kq_getenv("KQ_PAGED_ROWS_WINDOW") == nullptr;

  if (nax && has_ends_ && D == 256 && page_rows_ == 4 && N > 0 && N <= 7168 &&
      qL >= 64 && (splits_ == 0 || splits_ == 1) && auto_win &&
      kq_env_flag("KQ_PAGED_ROWS_BMASK", 1) != 0) {
    auto kbuild = kq_get_kernel(d, "kq_qsa_block_mask_build");
    int ext_c = ext_class;
    mx::metal::MTLFCList bfc = {
        {&ext_c, MTL::DataType::DataTypeInt, 17},
    };
    const std::string kbname = "kq_sdpa_qsa_bmask_nax_" + ts + "_256";
    auto kb = kq_get_kernel(d, kbname, kbname + pool_tag, bfc);
    if (kbuild->maxTotalThreadsPerThreadgroup() >= 128 &&
        kb->maxTotalThreadsPerThreadgroup() >= 64) {
      const int n_tiles = (N + 31) / 32;
      const int n_qsg = (qL + 15) / 16;
      const int p_heads = pages.ndim() == 4 ? n_kv_heads : 1;
      const int tail_i = tail_page_ ? 1 : 0;

      array tile_mask({B * p_heads, qL, n_tiles}, mx::uint8, nullptr, {});
      array sg_meta({B * p_heads, n_qsg, n_tiles}, mx::uint16, nullptr, {});
      tile_mask.set_data(mx::allocator::malloc(tile_mask.nbytes()));
      sg_meta.set_data(mx::allocator::malloc(sg_meta.nbytes()));

      KQPagedRowsMeta pm = {};
      pm.N = N;
      pm.n_pages = n_pages;
      pm.q_len = qL;
      pm.base_len = N;
      pm.page_heads = p_heads;
      pm.tail_page = tail_i;
      pm.scale = scale_;
      pm.win = 0;
      pm.gqa = gqa_factor;
      pm.has_ends = 1;

      auto& ce = mx::metal::get_command_encoder(s);
      ce.add_temporary(tile_mask);
      ce.add_temporary(sg_meta);

      ce.set_compute_pipeline_state(kbuild);
      ce.set_input_array(pages, 0);
      ce.set_input_array(ends, 1);
      ce.set_output_array(tile_mask, 2);
      ce.set_output_array(sg_meta, 3);
      ce.set_bytes(qL, 4);
      ce.set_bytes(n_pages, 5);
      ce.set_bytes(N, 6);
      ce.set_bytes(n_tiles, 7);
      ce.set_bytes(p_heads, 8);
      ce.set_bytes(tail_i, 9);
      ce.dispatch_threadgroups(
          MTL::Size(n_qsg, static_cast<size_t>(B) * p_heads, 1),
          MTL::Size(128, 1, 1));

      ce.set_compute_pipeline_state(kb);
      ce.set_input_array(q, 0);
      ce.set_output_array(out, 1);
      ce.set_input_array(tile_mask, 2);
      ce.set_input_array(sg_meta, 3);
      ce.set_input_array(ends, 4);
      ce.set_bytes(pm, 5);
      ce.set_input_array(table, 6);
      ce.set_input_array(params, 7);
      ce.set_bytes(pool_meta, 8);
      for (size_t e = 0; e < 16; ++e) {
        ce.set_input_array(
            inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(9 + e));
      }
      ce.dispatch_threadgroups(
          MTL::Size(n_qsg, n_q_heads, B), MTL::Size(32, 2, 1));
      return;
    }
  }

  if (nax && D == 256 && page_rows_ == 4 && gqa_factor <= 16 &&
      (splits_ == 0 || splits_ == 1) && auto_win &&
      kq_env_flag("KQ_PAGED_ROWS_1PASS", 1) != 0) {
    int win1 = std::min(4, std::max(1, 16 / gqa_factor));
    const int max_by_pages = 2048 / std::max(1, n_pages);
    if (max_by_pages >= 1) {
      win1 = std::min({win1, qL, max_by_pages});
      const int n_win1 = (qL + win1 - 1) / win1;
      const int NP = N > 0 ? ((N - 1) / page_rows_ + 1) : 0;
      if (B * n_kv_heads * n_win1 >= std::max(32, gpu_core_count()) &&
          win1 * n_pages + win1 <= 2052 && NP < (1 << 27)) {
        KQPagedRowsMeta pm = {};
        pm.N = N;
        pm.n_pages = n_pages;
        pm.q_len = qL;
        pm.base_len = N;
        pm.page_heads = pages.ndim() == 4 ? n_kv_heads : 1;
        pm.tail_page = tail_page_ ? 1 : 0;
        pm.scale = scale_;
        pm.win = win1;
        pm.gqa = gqa_factor;
        pm.has_ends = has_ends_ ? 1 : 0;

        int ext_c = ext_class;
        mx::metal::MTLFCList fc1 = {
            {&ext_c, MTL::DataType::DataTypeInt, 17},
        };
        const std::string k1name =
            "kq_sdpa_paged_rows_1pass_nax_" + ts + "_256_p4";
        auto k1 = kq_get_kernel(d, k1name, k1name + pool_tag, fc1);
        if (k1->maxTotalThreadsPerThreadgroup() >= 64) {
          auto& ce = mx::metal::get_command_encoder(s);
          ce.set_compute_pipeline_state(k1);
          ce.set_input_array(q, 0);
          ce.set_output_array(out, 1);
          ce.set_input_array(pages, 2);
          ce.set_input_array(ends, 3);
          ce.set_bytes(pm, 4);
          ce.set_input_array(table, 5);
          ce.set_input_array(params, 6);
          ce.set_bytes(pool_meta, 7);
          for (size_t e = 0; e < 16; ++e) {
            ce.set_input_array(
                inputs[1 + std::min(e, n_extents - 1)],
                static_cast<int>(8 + e));
          }
          ce.dispatch_threadgroups(
              MTL::Size(n_kv_heads, static_cast<size_t>(B) * n_win1, 1),
              MTL::Size(32, 2, 1));
          return;
        }
      }
    }
  }

  int win = kq_paged_rows_window(window_, qL, gqa_factor, D, nax);
  int splits = splits_;
  if (win > 0 && splits == 0) {
    splits = kq_paged_rows_union_splits(qL, win, B * n_kv_heads);
  }
  bool off = false;
  int zero = 0;
  int ext_c = ext_class;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&off, MTL::DataType::DataTypeBool, 3},
      {&off, MTL::DataType::DataTypeBool, 4},
      {&off, MTL::DataType::DataTypeBool, 5},
      {&off, MTL::DataType::DataTypeBool, 6},
      {&off, MTL::DataType::DataTypeBool, 7},
      {&off, MTL::DataType::DataTypeBool, 8},
      {&off, MTL::DataType::DataTypeBool, 9},
      {&zero, MTL::DataType::DataTypeInt, 10},
      {&zero, MTL::DataType::DataTypeInt, 11},
      {&off, MTL::DataType::DataTypeBool, 12},
      {&ext_c, MTL::DataType::DataTypeInt, 17},
  };
  const int strips = win == 0 ? 0
      : nax                   ? 2 * ((gqa_factor * win + 15) / 16)
                              : std::max(8, (gqa_factor * win + 7) / 8);
  MTL::ComputePipelineState* ukernel = nullptr;
  if (win > 0) {
    std::string kname =
        std::string(
            nax ? "kq_sdpa_paged_rows_u_nax_" : "kq_sdpa_paged_rows_u_") +
        ts + "_" + std::to_string(D) + "_p" + std::to_string(page_rows_);
    ukernel = kq_get_kernel(
        d, kname, kname + "_s" + std::to_string(splits) + pool_tag, fc);
    if (size_t(32) * strips > ukernel->maxTotalThreadsPerThreadgroup()) {
      win = 0;
      splits = splits_;
      ukernel = nullptr;
    }
  }
  if (win == 0 && splits == 0) {
    const int span = (n_pages + (tail_page_ ? 1 : 0)) * page_rows_;
    splits = span <= 8192 ? 16 : span <= 24576 ? 32 : span <= 49152 ? 64 : 128;
  }
  const bool shared = win > 0;

  KQPagedRowsMeta pm = {};
  pm.N = N;
  pm.n_pages = n_pages;
  pm.q_len = qL;
  pm.base_len = N;
  pm.page_heads = pages.ndim() == 4 ? n_kv_heads : 1;
  pm.tail_page = tail_page_ ? 1 : 0;
  pm.scale = scale_;
  pm.win = shared ? win : 0;
  pm.gqa = gqa_factor;
  pm.has_ends = has_ends_ ? 1 : 0;

  mx::Shape part_shape = {B, n_q_heads, qL, splits, D};
  mx::Shape red_shape = {B, n_q_heads, qL, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  if (shared) {
    const int n_win = (qL + win - 1) / win;
    ce.set_compute_pipeline_state(ukernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(pages, 4);
    ce.set_input_array(ends, 5);
    ce.set_bytes(pm, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pool_meta, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B * n_win, splits), MTL::Size(32, strips, 1));
  } else {
    std::string kname = "kq_sdpa_paged_rows_1_" + ts + "_" + std::to_string(D) +
        "_p" + std::to_string(page_rows_);
    std::string hash = kname + "_s" + std::to_string(splits) + pool_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    const size_t tg = size_t(32) * gqa_factor;
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          std::string(op) + " threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(partials, 1);
    ce.set_output_array(sums, 2);
    ce.set_output_array(maxs, 3);
    ce.set_input_array(pages, 4);
    ce.set_input_array(ends, 5);
    ce.set_bytes(pm, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pool_meta, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size(n_kv_heads, B * qL, splits), MTL::Size(32, gqa_factor, 1));
  }

  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_q_heads, 5);
    ce.set_input_array(sums, 6);
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(zero, 10);
    ce.set_bytes(zero, 11);
    ce.dispatch_threadgroups(MTL::Size(n_q_heads, B, qL), MTL::Size(32, 1, 1));
  }
}

void KQuantSDPAFAIndexedPool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = "[mlx_kquant.sdpa_fa_indexed_pool]";
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const size_t n_extents = extent_pages_.size();
  if (!inputs[0].flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const mx::array q = sdpa_q(inputs[0], s, "sdpa_fa_indexed_pool q");
  const bool nax_aligned = check_pool_sdpa_slabs_gpu(
      inputs,
      n_extents,
      region_offsets_,
      q.itemsize(),
      PoolSDPAMode::Dense,
      op);
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  const auto& idx = inputs[3 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");
  kq_check_row_major(idx, std::string(op) + " idx");
  const mx::array& ends = has_ends_ ? inputs[4 + n_extents] : q;
  if (has_ends_) {
    kq_check_row_major(ends, std::string(op) + " ends");
  }

  const int n_heads = q.shape(1);
  const int n_queries = q.shape(2);
  const int D = q.shape(3);
  const int M = idx.shape(1);
  const int ext_class = kq_pool_extent_class(n_extents);
  const std::string pool_tag = "_pe" + std::to_string(ext_class);

  const bool use_nax = nax_aligned && kq_env_flag("KQ_SDPA_IDX_NAX", 1) != 0 &&
      kq_env_flag("KQ_DISABLE_NAX", 0) == 0 && kq_is_nax_available();
  int splits = splits_;
  if (splits == 0) {
    splits = kq_fa_indexed_splits(n_heads, n_queries, M, use_nax, d);
  }

  mx::Shape part_shape = {n_heads, n_queries, splits, D};
  mx::Shape red_shape = {n_heads, n_queries, splits};
  array partials(part_shape, mx::float32, nullptr, {});
  array sums(red_shape, mx::float32, nullptr, {});
  array maxs(red_shape, mx::float32, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));
  sums.set_data(mx::allocator::malloc(sums.nbytes()));
  maxs.set_data(mx::allocator::malloc(maxs.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);
  ce.add_temporary(sums);
  ce.add_temporary(maxs);

  const KQPoolSDPAMeta pm = make_pool_sdpa_meta(
      extent_pages_,
      region_offsets_,
      pool_page_rows_,
      table,
      row_slot_,
      len_slot_,
      PoolSDPAMode::Dense);

  const std::string ts = kq_type_string(q.dtype());
  bool off = false;
  int zero = 0;
  int ext_c = ext_class;
  mx::metal::MTLFCList fc = {
      {&splits, MTL::DataType::DataTypeInt, 2},
      {&off, MTL::DataType::DataTypeBool, 3},
      {&off, MTL::DataType::DataTypeBool, 5},
      {&off, MTL::DataType::DataTypeBool, 6},
      {&off, MTL::DataType::DataTypeBool, 7},
      {&off, MTL::DataType::DataTypeBool, 9},
      {&zero, MTL::DataType::DataTypeInt, 10},
      {&zero, MTL::DataType::DataTypeInt, 11},
      {&ext_c, MTL::DataType::DataTypeInt, 17},
  };

  {
    constexpr int strip = 32;
    std::string kname;
    size_t tg;
    if (use_nax) {
      kname = "kq_sdpa_fa_indexed_nax_2pass_1_" + ts;
      tg = 256;
    } else {
      kname = "kq_sdpa_fa_indexed_2pass_1_" + ts + "_" + std::to_string(D) +
          "_bq" + std::to_string(strip);
      tg = (strip / 8) * 2 * 32;
    }
    std::string hash = kname + "_s" + std::to_string(splits) + pool_tag;
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          std::string(op) + " threadgroup of " + std::to_string(tg) +
          " threads exceeds this GPU's pipeline limit (" +
          std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
    }
    KQSdpaFaIndexedMeta meta{};
    meta.N = M;
    meta.kv_len = max_kv_len_;
    meta.scale = scale_;
    meta.n_heads = n_heads;
    meta.n_queries = n_queries;
    meta.has_ends = has_ends_ ? 1 : 0;
    meta.kv_seq_stride = 0;

    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_input_array(idx, 1);
    ce.set_output_array(partials, 2);
    ce.set_output_array(sums, 3);
    ce.set_output_array(maxs, 4);
    ce.set_input_array(ends, 5);
    ce.set_bytes(meta, 6);
    ce.set_input_array(table, 7);
    ce.set_input_array(params, 8);
    ce.set_bytes(pm, 9);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[1 + std::min(e, n_extents - 1)], static_cast<int>(10 + e));
    }
    ce.dispatch_threadgroups(
        MTL::Size((n_heads + strip - 1) / strip, n_queries, splits),
        MTL::Size(32, tg / 32, 1));
  }

  {
    std::string kname = "kq_sdpa_gqa_2pass_2_" + ts + "_" + std::to_string(D);
    std::string hash = kname + "_s" + std::to_string(splits) + "_k0";
    auto kernel = kq_get_kernel(d, kname, hash, fc);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(partials, 0);
    ce.set_input_array(sums, 1);
    ce.set_input_array(maxs, 2);
    ce.set_input_array(sums, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(n_heads, 5);
    ce.set_input_array(sums, 6);
    for (int i = 7; i <= 9; i++) {
      ce.set_input_array(sums, i);
    }
    ce.set_bytes(zero, 10);
    ce.set_bytes(zero, 11);
    ce.dispatch_threadgroups(
        MTL::Size(n_heads, 1, n_queries), MTL::Size(32, 1, 1));
  }
}

#else // !_METAL_

void KQuantSDPAPagedRowsPool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_paged_rows_pool] requires a Metal build.");
}

void KQuantSDPAFAIndexedPool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_fa_indexed_pool] requires a Metal build.");
}

void KQuantSDPAGQAPool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      std::string(
          has_kvarn_ ? "[mlx_kquant.sdpa_decode_gqa_kvarn_pool]"
                     : "[mlx_kquant.sdpa_decode_gqa_pool]") +
      " requires a Metal build.");
}

void KQuantSDPAFAVerifyPool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      std::string(
          has_kvarn_ ? "[mlx_kquant.sdpa_fa_verify_kvarn_pool]"
                     : "[mlx_kquant.sdpa_fa_verify_pool]") +
      " requires a Metal build.");
}

void KQuantSDPAWindow::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_prefill_window] requires a Metal build.");
}

void KQuantSDPA::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.sdpa_vector] requires a Metal build.");
}

void KQuantSDPAGQA::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_decode_gqa] requires a Metal build.");
}

void KQuantSDPAFAVerify::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_fa_verify] requires a Metal build.");
}

void KQuantSDPAPagedRows::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_paged_rows] requires a Metal build.");
}

void KQuantSDPABSPrefill::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_prefill_block_sparse] requires a Metal build.");
}

void KQuantSDPAFAIndexed::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_fa_indexed] requires a Metal build.");
}

void KQuantSDPACascade::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_decode_gqa_cascade] requires a Metal build.");
}

#endif

void KQuantSDPA::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_vector] has no CPU implementation.");
}

std::vector<mx::Shape> KQuantSDPA::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPA::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantSDPA&>(other);
  return scale_ == o.scale_ && causal_ == o.causal_;
}

mx::array sdpa_vector(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    bool causal,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] q, k, v must be 4-D [B, heads, L, D].");
  }
  int D = q.shape(-1);
  if (v.shape(-1) != D) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] value head dim must equal query head dim.");
  }
  if (D != 256 && D != 512) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] only head_dim 256 or 512 is supported.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] q, k, v must share a dtype.");
  }
  int n_q_heads = q.shape(1);
  int n_kv_heads = k.shape(1);
  if (n_kv_heads == 0 || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] n_q_heads must be a multiple of n_kv_heads.");
  }
  if (k.shape(0) != q.shape(0) || v.shape(0) != q.shape(0)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] k and v must have q's batch size.");
  }
  int qL = q.shape(2);
  int gqa_factor = n_q_heads / n_kv_heads;
  // pass-1 threadgroup is 32 * gqa_factor * qL threads; cap at the Metal max.
  if (32 * gqa_factor * qL > 1024) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] gqa_factor * qL exceeds the 32-wide limit.");
  }
  if (qL > k.shape(2)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_vector] query length exceeds key length.");
  }

  // q small -> contiguize if needed (cheap). k/v: only the last (head) dim must
  // be contiguous; head/seq strides are read in place, so a strided KV-cache
  // prefix is passed through without a copy.
  // Unconditional: layout flags are undefined on unevaluated inputs (a
  // lazy strided view can read as row-contiguous here), and Contiguous
  // decides at eval time, sharing the buffer when q is already packed.
  auto q_c = mx::contiguous(q, false, s);
  auto k_c = k.strides().back() == 1 ? k : mx::contiguous(k, false, s);
  auto v_c = v.strides().back() == 1 ? v : mx::contiguous(v, false, s);

  auto out_shape = q_c.shape();
  return mx::array(
      std::move(out_shape),
      dt,
      std::make_shared<KQuantSDPA>(s, scale, causal),
      {std::move(q_c), std::move(k_c), std::move(v_c)});
}

void KQuantSDPAGQA::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_decode_gqa] has no CPU implementation.");
}

std::vector<mx::Shape> KQuantSDPAGQA::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qs = inputs[0].shape();
  if (return_lse_) {
    return {qs, {qs[0], qs[1], qs[2]}};
  }
  return {qs};
}

bool KQuantSDPAGQA::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantSDPAGQA&>(other);
  return scale_ == o.scale_ && splits_ == o.splits_ && tile_c_ == o.tile_c_ &&
      has_sinks_ == o.has_sinks_ && has_starts_ == o.has_starts_ &&
      has_kv_q8_ == o.has_kv_q8_ && return_lse_ == o.return_lse_ &&
      paged_ == o.paged_ && has_kvarn_ == o.has_kvarn_ &&
      kvarn_k_bits_ == o.kvarn_k_bits_ && kvarn_v_bits_ == o.kvarn_v_bits_ &&
      kvarn_n_ == o.kvarn_n_ && kvarn_n_attend_ == o.kvarn_n_attend_ &&
      kvarn_full_vis_ == o.kvarn_full_vis_ && has_ends_ == o.has_ends_ &&
      kvarn_tail_rows_ == o.kvarn_tail_rows_;
}

static std::vector<mx::array> sdpa_decode_gqa_impl(
    bool return_lse,
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& k_scales,
    const std::optional<mx::array>& k_biases,
    const std::optional<mx::array>& v_scales,
    const std::optional<mx::array>& v_biases,
    const std::optional<mx::array>& ends,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  const int n_qkv = int(k_scales.has_value()) + int(k_biases.has_value()) +
      int(v_scales.has_value()) + int(v_biases.has_value());
  const bool kv_q8 = n_qkv == 4;
  if (n_qkv != 0 && n_qkv != 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] quantized KV needs all four of "
        "k_scales/k_biases/v_scales/v_biases.");
  }

  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] q, k, v must be 4-D [B, heads, L, D].");
  }
  int D = q.shape(-1);
  if ((D != 64 && D != 128 && D != 256 && D != 512) ||
      (!kv_q8 && (v.shape(-1) != D || k.shape(-1) != D))) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] only head_dim 64/128/256/512 is "
        "supported.");
  }
  if (kv_q8) {
    // mlx affine wire, bits 8 / group 64: packed uint32 words, one
    // scale/bias per 64-element group ([B, Hkv, S, D/64], q's dtype).
    if (k.dtype() != mx::uint32 || v.dtype() != mx::uint32 ||
        k.shape(-1) != D / 4 || v.shape(-1) != D / 4) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] quantized k/v must be uint32 wire "
          "with last dim head_dim / 4 (bits 8).");
    }
    for (const auto& a : {*k_scales, *k_biases, *v_scales, *v_biases}) {
      if (a.dtype() != q.dtype() || a.ndim() != 4 || a.shape(-1) != D / 64 ||
          a.shape(0) != q.shape(0) || a.shape(1) != k.shape(1) ||
          a.shape(2) != k.shape(2)) {
        throw std::invalid_argument(
            "[mlx_kquant.sdpa_decode_gqa] quantized KV scales/biases must "
            "be [B, n_kv_heads, S, head_dim / 64] in q's dtype (group 64).");
      }
    }
  }
  int qL = q.shape(2);
  if (qL < 1 || qL > 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] query length must be 1 (decode) "
        "to 4 (speculative-verify width).");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] q must be float16 or bfloat16.");
  }
  if (!kv_q8 && (k.dtype() != dt || v.dtype() != dt)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] q, k, v must share a dtype.");
  }
  int n_q_heads = q.shape(1);
  int n_kv_heads = k.shape(1);
  if (n_kv_heads == 0 || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] n_q_heads must be a multiple of "
        "n_kv_heads.");
  }
  if (k.shape(0) != q.shape(0) || v.shape(0) != q.shape(0)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] k and v must have q's batch size.");
  }
  int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] gqa_factor must be <= 16.");
  }
  // Pass-1 threadgroup is 32 * gqa_factor * ceil(qL / 2) threads (Metal max
  // 1024).
  if (gqa_factor * ((qL + 1) / 2) > 32) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] gqa_factor * ceil(query length / 2) "
        "must be <= 32 (1024-thread threadgroup).");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] splits must be in [0, 128].");
  }
  // The verify-width (_p2) kernels exist at one tile per head dim.
  const int p2_tile = D <= 128 ? 32 : D == 256 ? 16 : 8;
  if (tile_c == 0) {
    // One query of one row at head_dim 128 stages 16 keys: measured on M5
    // Max 4-10% faster than 32 from 17k keys at 4 KV heads, even at 8.
    tile_c = D == 128 && qL == 1 && q.shape(0) == 1 && !kv_q8 ? 16 : p2_tile;
  }
  // Instantiated (D, C) pairs: threadgroup K+V tiles cap at 16 KB so two
  // threadgroups co-reside per core (D=64/128: C 32/16; 256: 16/8; 512: 8).
  const bool tile_ok = (D <= 128 && (tile_c == 32 || tile_c == 16)) ||
      (D == 256 && (tile_c == 16 || tile_c == 8 || tile_c == 4)) ||
      (D == 512 && tile_c == 8);
  if (!tile_ok) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] tile_c not instantiated for this "
        "head_dim (0 picks the default).");
  }
  if (qL > 1 && tile_c != p2_tile) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] query length > 1 needs tile_c " +
        std::to_string(p2_tile) + " at head_dim " + std::to_string(D) +
        " (0 picks it).");
  }
  if (k.shape(2) < qL) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa] key length must be >= query length.");
  }

  // Unconditional: layout flags are undefined on unevaluated inputs (a
  // lazy strided view can read as row-contiguous here), and Contiguous
  // decides at eval time, sharing the buffer when q is already packed.
  auto q_c = mx::contiguous(q, false, s);
  auto k_c = k.strides().back() == 1 ? k : mx::contiguous(k, false, s);
  auto v_c = v.strides().back() == 1 ? v : mx::contiguous(v, false, s);

  std::vector<mx::array> inputs = {
      std::move(q_c), std::move(k_c), std::move(v_c)};
  if (sinks.has_value()) {
    auto sk = *sinks;
    if (sk.size() != static_cast<size_t>(n_q_heads)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] sinks must have n_q_heads elements.");
    }
    sk = mx::astype(mx::reshape(sk, {n_q_heads}, s), mx::float32, s);
    inputs.push_back(mx::contiguous(sk, false, s));
  }
  if (starts.has_value()) {
    auto st = *starts;
    if (st.size() != static_cast<size_t>(q.shape(0))) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] starts must have one element per "
          "batch row.");
    }
    if (st.dtype() != mx::int32) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] starts must be int32.");
    }
    st = mx::reshape(st, {q.shape(0)}, s);
    inputs.push_back(mx::contiguous(st, false, s));
  }
  if (ends.has_value()) {
    auto en = *ends;
    if (en.size() != static_cast<size_t>(q.shape(0))) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] ends must have one element per "
          "batch row.");
    }
    if (en.dtype() != mx::int32) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa] ends must be int32.");
    }
    en = mx::reshape(en, {q.shape(0)}, s);
    inputs.push_back(mx::contiguous(en, false, s));
  }
  if (kv_q8) {
    for (const auto& a : {*k_scales, *k_biases, *v_scales, *v_biases}) {
      inputs.push_back(
          a.strides().back() == 1 ? a : mx::contiguous(a, false, s));
    }
  }

  auto prim = std::make_shared<KQuantSDPAGQA>(
      s,
      scale,
      splits,
      tile_c,
      sinks.has_value(),
      starts.has_value(),
      kv_q8,
      return_lse,
      /*paged=*/false,
      /*has_kvarn=*/false,
      /*kvarn_k_bits=*/0,
      /*kvarn_v_bits=*/0,
      /*kvarn_n=*/0,
      /*kvarn_n_attend=*/0,
      /*kvarn_full_vis=*/false,
      /*has_ends=*/ends.has_value());
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {q.shape(0), q.shape(1), q.shape(2)};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_decode_gqa(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& k_scales,
    const std::optional<mx::array>& k_biases,
    const std::optional<mx::array>& v_scales,
    const std::optional<mx::array>& v_biases,
    const std::optional<mx::array>& ends,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_impl(
      false,
      std::move(q),
      std::move(k),
      std::move(v),
      scale,
      sinks,
      splits,
      tile_c,
      starts,
      k_scales,
      k_biases,
      v_scales,
      v_biases,
      ends,
      s_)[0];
}

mx::array sdpa_decode_gqa_paged(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.sdpa_decode_gqa_paged] ";
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(std::string(op) + "q/k/v must be 4-D.");
  }
  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int qL = q.shape(2);
  int D = q.shape(3);
  int n_kv_heads = k.shape(1);
  if (qL != 1) {
    throw std::invalid_argument(
        std::string(op) + "query length must be 1 (decode).");
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        std::string(op) + "only head_dim 64/128/256/512 is supported.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + "q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        std::string(op) + "q, k, v must share a dtype (no quantized KV).");
  }
  if (n_kv_heads == 0 || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        std::string(op) + "n_q_heads must be a multiple of n_kv_heads.");
  }
  int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16) {
    throw std::invalid_argument(std::string(op) + "gqa_factor must be <= 16.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(
        std::string(op) + "splits must be in [0, 128].");
  }
  // Page unit is the staged tile height: the head dim's default, or an
  // explicit smaller instantiated tile (4 at D=256 -- block-sparse
  // attention whose selection unit is 4 tokens, e.g. qwen4exp QSA).
  if (tile_c == 0) {
    tile_c = D <= 128 ? 32 : D == 256 ? 16 : 8;
  }
  const bool ptile_ok = tile_c ==
          (D <= 128       ? 32
               : D == 256 ? 16
                          : 8) ||
      (D == 256 && tile_c == 4);
  if (!ptile_ok) {
    throw std::invalid_argument(
        std::string(op) +
        "tile_c not instantiated for this head_dim (0 picks the default; "
        "4 is available at head_dim 256).");
  }
  if (pages.dtype() != mx::int32 || pages.ndim() != 3 || pages.shape(0) != B ||
      pages.shape(1) != n_kv_heads || pages.shape(2) < 1) {
    throw std::invalid_argument(
        std::string(op) +
        "pages must be int32 [B, n_kv_heads, n_pages] with n_pages >= 1 "
        "(page indices into the key axis; page size = " +
        std::to_string(tile_c) + " rows at this head_dim).");
  }

  auto q_c = mx::contiguous(q, false, s);
  auto k_c = k.strides().back() == 1 ? k : mx::contiguous(k, false, s);
  auto v_c = v.strides().back() == 1 ? v : mx::contiguous(v, false, s);
  auto p_c = mx::contiguous(pages, false, s);

  auto prim = std::make_shared<KQuantSDPAGQA>(
      s,
      scale,
      splits,
      tile_c,
      /*has_sinks=*/false,
      /*has_starts=*/starts.has_value(),
      /*has_kv_q8=*/false,
      /*return_lse=*/false,
      /*paged=*/true);
  auto out_shape = q.shape();
  std::vector<mx::array> inputs = {
      std::move(q_c), std::move(k_c), std::move(v_c)};
  if (starts.has_value()) {
    auto st = *starts;
    if (st.size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          std::string(op) + "starts must have one element per batch row.");
    }
    if (st.dtype() != mx::int32) {
      throw std::invalid_argument(std::string(op) + "starts must be int32.");
    }
    st = mx::reshape(st, {B}, s);
    inputs.push_back(mx::contiguous(st, false, s));
  }
  inputs.push_back(std::move(p_c));
  return mx::array(
      std::move(out_shape), dt, std::move(prim), std::move(inputs));
}

std::vector<mx::array> sdpa_decode_gqa_lse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& k_scales,
    const std::optional<mx::array>& k_biases,
    const std::optional<mx::array>& v_scales,
    const std::optional<mx::array>& v_biases,
    const std::optional<mx::array>& ends,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_impl(
      true,
      std::move(q),
      std::move(k),
      std::move(v),
      scale,
      sinks,
      splits,
      tile_c,
      starts,
      k_scales,
      k_biases,
      v_scales,
      v_biases,
      ends,
      s_);
}

static std::vector<mx::array> sdpa_decode_gqa_kvarn_impl(
    bool return_lse,
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    int n_attend,
    bool full_visibility,
    const std::optional<mx::array>& ends,
    int tail_rows,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  for (int bits : {k_bits, v_bits}) {
    if (!kq_kvarn_bits_ok(bits)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] k_bits/v_bits must be one of "
          "2/3/4/5/6/8, got " +
          std::to_string(bits) + ".");
    }
  }
  if (q.ndim() != 4 ||
      (q.shape(-1) != 128 && q.shape(-1) != 256 && q.shape(-1) != 512)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] q must be [B, n_q_heads, qL, "
        "D] with head_dim 128, 256 or 512.");
  }
  const int D = q.shape(3);
  const int slices = D / KQ_KVARN_GROUP;
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] q must be float16 or bfloat16.");
  }
  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int qL = q.shape(2);
  if (qL < 1 || qL > 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] query length must be 1 (decode) "
        "to 4 (speculative-verify width).");
  }
  if (codes_k.ndim() != 4 || codes_v.ndim() != 4 ||
      codes_k.dtype() != mx::uint32 || codes_v.dtype() != mx::uint32 ||
      codes_k.shape(-1) != slices * KQ_KVARN_SLICE_WORDS_PER_BIT * k_bits ||
      codes_v.shape(-1) != slices * KQ_KVARN_SLICE_WORDS_PER_BIT * v_bits) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] codes must be uint32 "
        "[B, n_kv_heads, Gcap, (D / 128) * 512 * bits] (slice-minor "
        "records).");
  }
  int n_kv_heads = codes_k.shape(1);
  int g_cap = codes_k.shape(2);
  for (const auto* a : {&codes_v, &axes_k, &axes_v, &stage_k, &stage_v}) {
    if (a->shape(0) != B || a->shape(1) != n_kv_heads) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] codes/axes/stage leading "
          "dims must agree on [B, n_kv_heads].");
    }
  }
  for (const auto* a : {&axes_k, &axes_v}) {
    if (a->ndim() != 5 || a->dtype() != mx::float16 ||
        a->shape(-2) != 3 * slices || a->shape(-1) != KQ_KVARN_GROUP) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] axes must be float16 "
          "[B, n_kv_heads, Gcap, 3 * (D / 128), 128] (one triplet per "
          "slice).");
    }
  }
  if (axes_k.shape(2) != codes_k.shape(2) ||
      axes_v.shape(2) != codes_v.shape(2) ||
      codes_v.shape(2) != codes_k.shape(2)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] codes/axes group capacities must "
        "match.");
  }
  for (const auto* a : {&stage_k, &stage_v}) {
    if (a->ndim() != 4 || a->dtype() != mx::float16 || a->shape(-1) != D) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] stage must be float16 "
          "[B, n_kv_heads, S_rows, D].");
    }
  }
  int stage_rows = stage_k.shape(2);
  if (stage_v.shape(2) != stage_rows || stage_rows < 2 * KQ_KVARN_GROUP ||
      stage_rows % KQ_KVARN_GROUP != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] stage rows must match across "
        "sides and be a multiple of 128 >= 256 (sink groups + live group).");
  }
  const int sink_cap = stage_rows - KQ_KVARN_GROUP;
  if (n < qL) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n must be >= query length.");
  }
  if (n >= sink_cap + (g_cap + 1) * KQ_KVARN_GROUP) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n exceeds the sink + record + "
        "live capacity of the operands.");
  }
  if (n_attend != 0 && (n_attend < qL || n_attend > n)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n_attend must be in "
        "[query length, n].");
  }
  if (n_attend != 0 && qL > 1 && !full_visibility) {
    // The causal clamp is measured from the walked length, so a
    // truncated walk at verify width would hide keys the queries own.
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n_attend with query length > 1 "
        "requires full_visibility.");
  }
  if (tail_rows < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] tail_rows must be >= 0.");
  }
  if (tail_rows != 0 && !ends.has_value()) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] tail_rows needs ends; a shared "
        "walk bound is n_attend.");
  }
  if (n_attend != 0 && ends.has_value()) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n_attend and ends cannot be "
        "combined; with ends the tail is tail_rows.");
  }
  if (full_visibility && ends.has_value()) {
    // Per-row body walks end at ends[b] - tail_rows; every query's causal
    // position is at or past ends[b] - qL, so the walk precedes it (and
    // every query keeps at least one tail key) when tail_rows >= qL.
    if (tail_rows < qL) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] full_visibility with ends "
          "requires tail_rows >= query length.");
    }
  } else if (full_visibility) {
    const int span = n_attend ? n_attend : n;
    if (span > n - qL + 1) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] full_visibility requires the "
          "attended span to end at or before every query's causal position "
          "(n_attend <= n - query length + 1).");
    }
  }
  if (n_kv_heads == 0 || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] n_q_heads must be a multiple of "
        "n_kv_heads.");
  }
  int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16 || gqa_factor * ((qL + 1) / 2) > 32) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] gqa_factor must be <= 16 with "
        "gqa_factor * ceil(query length / 2) <= 32.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] splits must be in [0, 128].");
  }
  if (tile_c == 0) {
    tile_c = D == 128 ? 32 : D == 256 ? 16 : 8;
  }
  const bool tile_ok = (D == 128 && (tile_c == 32 || tile_c == 16)) ||
      (D == 256 && (tile_c == 16 || tile_c == 8)) || (D == 512 && tile_c == 8);
  if (!tile_ok) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] tile_c must be 32 or 16 at "
        "head_dim 128, 16 or 8 at 256, and 8 at 512 (0 picks the default).");
  }
  const int p2_tile = D == 128 ? 32 : D == 256 ? 16 : 8;
  if (qL > 1 && tile_c != p2_tile) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_decode_gqa_kvarn] query length > 1 needs tile_c " +
        std::to_string(p2_tile) + " at head_dim " + std::to_string(D) +
        " (0 picks it).");
  }

  // Keep q row-contiguous; codes, axes, and stage pass through without copying
  // so strided single-run pool views bind zero-copy, with eval_gpu layout
  // guards copying non-conforming layouts on demand.
  auto q_c = mx::contiguous(q, false, s);

  std::vector<mx::array> inputs = {
      std::move(q_c), std::move(codes_k), std::move(codes_v)};
  if (sinks.has_value()) {
    auto sink = *sinks;
    if (sink.size() != static_cast<size_t>(n_q_heads)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] sinks must have n_q_heads "
          "elements.");
    }
    sink = mx::astype(mx::reshape(sink, {n_q_heads}, s), mx::float32, s);
    inputs.push_back(mx::contiguous(sink, false, s));
  }
  if (starts.has_value()) {
    auto st = *starts;
    if (st.size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] starts must have one element "
          "per batch row.");
    }
    if (st.dtype() != mx::int32) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] starts must be int32.");
    }
    st = mx::reshape(st, {B}, s);
    inputs.push_back(mx::contiguous(st, false, s));
  }
  if (ends.has_value()) {
    auto en = *ends;
    if (en.size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] ends must have one element "
          "per batch row.");
    }
    if (en.dtype() != mx::int32) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_decode_gqa_kvarn] ends must be int32.");
    }
    en = mx::reshape(en, {B}, s);
    inputs.push_back(mx::contiguous(en, false, s));
  }
  inputs.push_back(std::move(axes_k));
  inputs.push_back(std::move(axes_v));
  inputs.push_back(std::move(stage_k));
  inputs.push_back(std::move(stage_v));

  auto prim = std::make_shared<KQuantSDPAGQA>(
      s,
      scale,
      splits,
      tile_c,
      sinks.has_value(),
      starts.has_value(),
      false,
      return_lse,
      false,
      true,
      k_bits,
      v_bits,
      n,
      n_attend,
      full_visibility,
      ends.has_value(),
      tail_rows);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {B, n_q_heads, qL};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_decode_gqa_kvarn(
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    int n_attend,
    bool full_visibility,
    const std::optional<mx::array>& ends,
    int tail_rows,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_kvarn_impl(
      false,
      std::move(q),
      std::move(codes_k),
      std::move(axes_k),
      std::move(codes_v),
      std::move(axes_v),
      std::move(stage_k),
      std::move(stage_v),
      n,
      scale,
      k_bits,
      v_bits,
      sinks,
      splits,
      tile_c,
      starts,
      n_attend,
      full_visibility,
      ends,
      tail_rows,
      s_)[0];
}

std::vector<mx::array> sdpa_decode_gqa_kvarn_lse(
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    int n_attend,
    bool full_visibility,
    const std::optional<mx::array>& ends,
    int tail_rows,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_kvarn_impl(
      true,
      std::move(q),
      std::move(codes_k),
      std::move(axes_k),
      std::move(codes_v),
      std::move(axes_v),
      std::move(stage_k),
      std::move(stage_v),
      n,
      scale,
      k_bits,
      v_bits,
      sinks,
      splits,
      tile_c,
      starts,
      n_attend,
      full_visibility,
      ends,
      tail_rows,
      s_);
}

void KQuantSDPAFAVerify::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_fa_verify] has no CPU implementation.");
}

void KQuantSDPAWindow::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_prefill_window] has no CPU implementation.");
}

void KQuantSDPAPagedRows::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_paged_rows] has no CPU implementation.");
}

std::vector<mx::Shape> KQuantSDPAPagedRows::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPAPagedRows::is_equivalent(const mx::Primitive& other) const {
  auto& o = static_cast<const KQuantSDPAPagedRows&>(other);
  return scale_ == o.scale_ && splits_ == o.splits_ &&
      page_rows_ == o.page_rows_ && base_len_ == o.base_len_ &&
      has_tails_ == o.has_tails_ && tail_page_ == o.tail_page_ &&
      window_ == o.window_ && param_slot_ == o.param_slot_;
}

void KQuantSDPABSPrefill::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_prefill_block_sparse] has no CPU implementation.");
}

void KQuantSDPAFAIndexed::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_fa_indexed] has no CPU implementation.");
}

void KQuantSDPACascade::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_decode_gqa_cascade] has no CPU implementation.");
}

std::vector<mx::Shape> KQuantSDPACascade::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qs = inputs[0].shape();
  if (return_lse_) {
    return {qs, {qs[0], qs[1], qs[2]}};
  }
  return {qs};
}

bool KQuantSDPACascade::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantSDPACascade&>(other);
  return scale_ == o.scale_ && splits_shared_ == o.splits_shared_ &&
      splits_priv_ == o.splits_priv_ && tile_c_ == o.tile_c_ &&
      has_starts_ == o.has_starts_ && return_lse_ == o.return_lse_ &&
      has_kv_q8_ == o.has_kv_q8_;
}

std::vector<mx::array> sdpa_decode_gqa_cascade(
    mx::array q,
    mx::array k_shared,
    mx::array v_shared,
    mx::array k_priv,
    mx::array v_priv,
    float scale,
    const std::optional<mx::array>& starts,
    int splits_shared,
    int splits_priv,
    int tile_c,
    bool return_lse,
    const std::optional<mx::array>& k_shared_scales,
    const std::optional<mx::array>& k_shared_biases,
    const std::optional<mx::array>& v_shared_scales,
    const std::optional<mx::array>& v_shared_biases,
    const std::optional<mx::array>& k_priv_scales,
    const std::optional<mx::array>& k_priv_biases,
    const std::optional<mx::array>& v_priv_scales,
    const std::optional<mx::array>& v_priv_biases,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.sdpa_decode_gqa_cascade] ";

  const int n_q8 = int(k_shared_scales.has_value()) +
      int(k_shared_biases.has_value()) + int(v_shared_scales.has_value()) +
      int(v_shared_biases.has_value()) + int(k_priv_scales.has_value()) +
      int(k_priv_biases.has_value()) + int(v_priv_scales.has_value()) +
      int(v_priv_biases.has_value());
  const bool kv_q8 = n_q8 == 8;
  if (n_q8 != 0 && n_q8 != 8) {
    throw std::invalid_argument(
        std::string(op) +
        "quantized KV needs all eight scale/bias arrays (shared and "
        "private, k and v).");
  }

  if (q.ndim() != 4 || k_shared.ndim() != 4 || v_shared.ndim() != 4 ||
      k_priv.ndim() != 4 || v_priv.ndim() != 4) {
    throw std::invalid_argument(
        std::string(op) + "q, k, v must be 4-D [B, heads, L, D].");
  }
  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int D = q.shape(3);
  int n_kv_heads = k_shared.shape(1);
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + "q must be float16 or bfloat16.");
  }
  if (kv_q8) {
    if (D == 512) {
      throw std::invalid_argument(
          std::string(op) + "quantized KV is not supported at head_dim 512.");
    }
    // mlx affine wire, bits 8 / group 64: packed uint32 words, one
    // scale/bias per 64-element group in q's dtype.
    for (const auto& a : {k_shared, v_shared, k_priv, v_priv}) {
      if (a.dtype() != mx::uint32 || a.shape(3) != D / 4) {
        throw std::invalid_argument(
            std::string(op) +
            "quantized k/v must be uint32 wire with last "
            "dim head_dim / 4 (bits 8).");
      }
    }
    const mx::array* sb[8] = {
        &*k_shared_scales,
        &*k_shared_biases,
        &*v_shared_scales,
        &*v_shared_biases,
        &*k_priv_scales,
        &*k_priv_biases,
        &*v_priv_scales,
        &*v_priv_biases};
    for (int i = 0; i < 8; i++) {
      const auto& ref = i < 4 ? k_shared : k_priv;
      if (sb[i]->dtype() != dt || sb[i]->ndim() != 4 ||
          sb[i]->shape(0) != ref.shape(0) || sb[i]->shape(1) != n_kv_heads ||
          sb[i]->shape(2) != ref.shape(2) || sb[i]->shape(3) != D / 64) {
        throw std::invalid_argument(
            std::string(op) +
            "quantized KV scales/biases must be "
            "[B, n_kv_heads, S, head_dim / 64] in q's dtype (group 64), "
            "matching their region.");
      }
    }
  } else {
    for (const auto& a : {k_shared, v_shared, k_priv, v_priv}) {
      if (a.dtype() != dt || a.shape(3) != D) {
        throw std::invalid_argument(
            std::string(op) + "k/v must share q's dtype and head_dim.");
      }
    }
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        std::string(op) + "head_dim must be 64, 128, 256 or 512.");
  }
  int qL = q.shape(2);
  if (qL < 1 || qL > 8) {
    throw std::invalid_argument(std::string(op) + "q_len must be in [1, 8].");
  }
  if (k_shared.shape(0) != 1 || v_shared.shape(0) != 1 ||
      v_shared.shape(1) != n_kv_heads ||
      v_shared.shape(2) != k_shared.shape(2)) {
    throw std::invalid_argument(
        std::string(op) +
        "shared k/v must be [1, n_kv_heads, P, D] with matching P.");
  }
  if (k_priv.shape(0) != B || v_priv.shape(0) != B ||
      k_priv.shape(1) != n_kv_heads || v_priv.shape(1) != n_kv_heads ||
      v_priv.shape(2) != k_priv.shape(2)) {
    throw std::invalid_argument(
        std::string(op) +
        "private k/v must be [B, n_kv_heads, Sp, D] with matching Sp.");
  }
  if (k_priv.shape(2) < 1 || k_shared.shape(2) < 1) {
    throw std::invalid_argument(
        std::string(op) + "both key regions must be non-empty.");
  }
  if (n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        std::string(op) + "q heads must be a multiple of kv heads.");
  }
  int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16) {
    throw std::invalid_argument(std::string(op) + "gqa factor must be <= 16.");
  }
  int n_rows = B * gqa_factor * qL;
  int max_rows = D == 512 ? 32 : 64;
  if (n_rows > max_rows) {
    throw std::invalid_argument(
        std::string(op) + "B * gqa * q_len must be <= " +
        std::to_string(max_rows) + " at head_dim " + std::to_string(D) + ".");
  }
  if (qL > 1 && gqa_factor * ((qL + 1) / 2) > 32) {
    throw std::invalid_argument(
        std::string(op) + "gqa * ceil(q_len/2) must be <= 32.");
  }
  const int tile_default = D <= 128 ? 32 : D == 256 ? 16 : 8;
  if (tile_c == 0) {
    tile_c = tile_default;
  }
  const bool tile_ok = (D <= 128 && (tile_c == 32 || tile_c == 16)) ||
      (D == 256 && (tile_c == 16 || tile_c == 8 || tile_c == 4)) ||
      (D == 512 && tile_c == 8);
  if (!tile_ok) {
    throw std::invalid_argument(
        std::string(op) + "tile_c not instantiated for this head_dim.");
  }
  if (qL > 1 && tile_c != tile_default) {
    // the verify-width (_p2) private kernel exists at the default tile only
    throw std::invalid_argument(
        std::string(op) + "q_len > 1 requires the default tile_c.");
  }
  if (splits_shared < 0 || splits_shared > 128 || splits_priv < 0 ||
      splits_priv > 128) {
    throw std::invalid_argument(
        std::string(op) + "splits must be in [0, 128].");
  }

  auto q_c = mx::contiguous(q, false, s);
  // kv-head-major fold for the shared row-tile pass, query axis innermost:
  // row = (b*gqa + g)*qL + t.
  auto q_folded = mx::contiguous(
      mx::reshape(
          mx::transpose(
              mx::reshape(q_c, {B, n_kv_heads, gqa_factor, qL, D}, s),
              {1, 0, 2, 3, 4},
              s),
          {1, n_kv_heads, n_rows, D},
          s),
      false,
      s);
  auto contig_kv = [&](const mx::array& a) {
    return a.strides().back() == 1 ? a : mx::contiguous(a, false, s);
  };

  std::vector<mx::array> inputs = {
      std::move(q_c),
      std::move(q_folded),
      contig_kv(k_shared),
      contig_kv(v_shared),
      contig_kv(k_priv),
      contig_kv(v_priv)};
  if (starts.has_value()) {
    auto st = *starts;
    if (st.size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          std::string(op) + "starts must have one element per batch row.");
    }
    if (st.dtype() != mx::int32) {
      throw std::invalid_argument(std::string(op) + "starts must be int32.");
    }
    st = mx::reshape(st, {B}, s);
    inputs.push_back(mx::contiguous(st, false, s));
  }
  if (kv_q8) {
    for (const mx::array* a :
         {&*k_shared_scales,
          &*k_shared_biases,
          &*v_shared_scales,
          &*v_shared_biases,
          &*k_priv_scales,
          &*k_priv_biases,
          &*v_priv_scales,
          &*v_priv_biases}) {
      inputs.push_back(contig_kv(*a));
    }
  }

  auto prim = std::make_shared<KQuantSDPACascade>(
      s,
      scale,
      splits_shared,
      splits_priv,
      tile_c,
      starts.has_value(),
      return_lse,
      kv_q8);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {B, n_q_heads, qL};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

std::vector<mx::Shape> KQuantSDPAFAVerify::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qs = inputs[0].shape();
  if (return_lse_) {
    return {qs, {qs[0], qs[1], qs[2]}};
  }
  return {qs};
}

bool KQuantSDPAFAVerify::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantSDPAFAVerify&>(other);
  return scale_ == o.scale_ && q_len_ == o.q_len_ && splits_ == o.splits_ &&
      return_lse_ == o.return_lse_ && has_kvarn_ == o.has_kvarn_ &&
      kvarn_k_bits_ == o.kvarn_k_bits_ && kvarn_v_bits_ == o.kvarn_v_bits_ &&
      kvarn_n_ == o.kvarn_n_ && kvarn_n_attend_ == o.kvarn_n_attend_ &&
      kvarn_full_vis_ == o.kvarn_full_vis_ && has_starts_ == o.has_starts_ &&
      has_ends_ == o.has_ends_ && window_ == o.window_;
}

std::vector<mx::Shape> KQuantSDPAFAIndexed::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPAFAIndexed::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantSDPAFAIndexed&>(other);
  return scale_ == o.scale_ && splits_ == o.splits_;
}

std::vector<mx::Shape> KQuantSDPABSPrefill::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPABSPrefill::is_equivalent(const mx::Primitive& other) const {
  auto& o = static_cast<const KQuantSDPABSPrefill&>(other);
  return scale_ == o.scale_ && offset_ == o.offset_;
}

std::vector<mx::Shape> KQuantSDPAWindow::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPAWindow::is_equivalent(const mx::Primitive& other) const {
  auto& o = static_cast<const KQuantSDPAWindow&>(other);
  return scale_ == o.scale_ && window_ == o.window_ &&
      has_sinks_ == o.has_sinks_ && has_starts_ == o.has_starts_;
}

mx::array sdpa_prefill_window(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int window,
    std::optional<mx::array> sinks,
    std::optional<mx::array> starts,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_prefill_window] ";
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(op + "q, k, v must be 4-D [B, heads, L, D].");
  }
  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int qL = q.shape(2);
  int D = q.shape(3);
  int n_kv_heads = k.shape(1);
  int kL = k.shape(2);
  if (D != 64 && D != 128 && D != 256) {
    throw std::invalid_argument(
        op + "only head_dim 64, 128 or 256 is instantiated.");
  }
  if (k.shape(3) != D || v.shape(3) != D) {
    throw std::invalid_argument(op + "q, k, v must share head_dim.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(op + "q, k, v must share a dtype.");
  }
  if (k.shape(0) != B || v.shape(0) != B) {
    throw std::invalid_argument(op + "q, k, v must share a batch size.");
  }
  if (n_kv_heads < 1 || v.shape(1) != n_kv_heads ||
      n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "k and v must share a head count that divides q's.");
  }
  if (v.shape(2) != kL) {
    throw std::invalid_argument(op + "k and v must share a key length.");
  }
  if (qL < 1 || qL > kL) {
    throw std::invalid_argument(
        op + "query length must be in [1, key length].");
  }
  if (window < 1) {
    throw std::invalid_argument(op + "window must be >= 1.");
  }
  std::vector<mx::array> inputs = {std::move(q), std::move(k), std::move(v)};
  if (sinks.has_value()) {
    if (sinks->size() != static_cast<size_t>(n_q_heads)) {
      throw std::invalid_argument(
          op + "sinks must hold one logit per query head.");
    }
    inputs.push_back(mx::contiguous(
        mx::astype(mx::reshape(*sinks, {n_q_heads}, s), mx::float32, s),
        false,
        s));
  }
  if (starts.has_value()) {
    if (starts->dtype() != mx::int32 || starts->ndim() != 1 ||
        starts->shape(0) != B) {
      throw std::invalid_argument(op + "starts must be int32 [B].");
    }
    inputs.push_back(mx::contiguous(*starts, false, s));
  }
  if (!nax_available()) {
    throw std::runtime_error(
        op + "requires a GPU with tensor-op units; check nax_available().");
  }
  auto prim = std::make_shared<KQuantSDPAWindow>(
      s, scale, window, sinks.has_value(), starts.has_value());
  return mx::array(
      {B, n_q_heads, qL, D}, dt, std::move(prim), std::move(inputs));
}

mx::array sdpa_paged_rows(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    const std::optional<mx::array>& ends,
    const std::optional<mx::array>& k_tail,
    const std::optional<mx::array>& v_tail,
    int base_len,
    int splits,
    int page_rows,
    bool tail_page,
    int window,
    mx::StreamOrDevice s_,
    const std::optional<mx::array>& params,
    int base_len_slot) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_paged_rows] ";
  if (params &&
      (!k_tail || params->dtype() != mx::int32 || params->ndim() != 1 ||
       base_len_slot < 0 ||
       static_cast<size_t>(base_len_slot) >= params->size())) {
    throw std::invalid_argument(
        op +
        "params must be an int32 vector holding base_len_slot, with "
        "k_tail and v_tail.");
  }
  // base_len is read on the host when the call is encoded. The default
  // ends hold the key count of this base_len, which a block that moves it
  // would leave behind: with params the caller passes ends.
  if (params && !params->is_available()) {
    throw std::invalid_argument(op + "params must be evaluated.");
  }
  if (params && !ends) {
    throw std::invalid_argument(op + "params needs ends.");
  }
  if (window < -1 || window > 32) {
    throw std::invalid_argument(op + "window must be in [-1, 32].");
  }
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(op + "q/k/v must be 4-D.");
  }
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  const int n_kv_heads = k.shape(1);
  if (L < 1) {
    throw std::invalid_argument(op + "q needs at least one query.");
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 64/128/256/512 is supported.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        op + "q, k, v must share a dtype (no quantized KV).");
  }
  if (k.shape() != v.shape() || k.shape(0) != B || k.shape(3) != D) {
    throw std::invalid_argument(
        op + "k and v must both be [B, n_kv_heads, S, D].");
  }
  if (n_kv_heads == 0 || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "n_q_heads must be a multiple of n_kv_heads.");
  }
  if (n_q_heads / n_kv_heads > 16) {
    throw std::invalid_argument(op + "gqa_factor must be <= 16.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  const int tile = D <= 128 ? 32 : D == 256 ? 16 : 8;
  if (page_rows == 0) {
    page_rows = tile;
  }
  if (page_rows != tile && !(D == 256 && page_rows == 4)) {
    throw std::invalid_argument(
        op +
        "page_rows not instantiated for this head_dim (0 picks the default; "
        "4 is available at head_dim 256).");
  }
  const bool per_head = pages.ndim() == 4;
  if (pages.dtype() != mx::int32 || (pages.ndim() != 3 && !per_head) ||
      pages.shape(0) != B || pages.shape(-2) != L || pages.shape(-1) < 1 ||
      (per_head && pages.shape(1) != n_kv_heads)) {
    throw std::invalid_argument(
        op +
        "pages must be int32 [B, L, n_pages] or [B, n_kv_heads, L, n_pages] "
        "with n_pages >= 1 (page size = " +
        std::to_string(page_rows) + " rows).");
  }
  const bool tails = k_tail.has_value();
  if (tails != v_tail.has_value()) {
    throw std::invalid_argument(
        op + "k_tail and v_tail come together or not at all.");
  }
  if (tails) {
    const auto& kt = *k_tail;
    const auto& vt = *v_tail;
    if (kt.ndim() != 4 || kt.shape() != vt.shape() || kt.shape(0) != B ||
        kt.shape(1) != n_kv_heads || kt.shape(3) != D || kt.dtype() != dt ||
        vt.dtype() != dt) {
      throw std::invalid_argument(
          op + "k_tail and v_tail must be [B, n_kv_heads, T, D] in q's dtype.");
    }
    if (base_len < 0 || base_len > k.shape(2)) {
      throw std::invalid_argument(
          op + "base_len must be in [0, S] with tails.");
    }
  } else if (base_len != 0) {
    throw std::invalid_argument(op + "base_len needs k_tail and v_tail.");
  }
  const int N = tails ? base_len + static_cast<int>(k_tail->shape(2))
                      : static_cast<int>(k.shape(2));
  mx::array e = ends.has_value()
      ? *ends
      : mx::full({B, L}, mx::array(N, mx::int32), mx::int32, s);
  if (e.dtype() != mx::int32 || e.size() != static_cast<size_t>(B) * L) {
    throw std::invalid_argument(op + "ends must be int32 [B, L].");
  }

  auto cont = [&s](const mx::array& a) {
    return a.strides().back() == 1 ? a : mx::contiguous(a, false, s);
  };
  std::vector<mx::array> inputs = {
      mx::contiguous(q, false, s),
      cont(k),
      cont(v),
      mx::contiguous(pages, false, s),
      mx::contiguous(mx::reshape(e, {B, L}, s), false, s)};
  if (tails) {
    inputs.push_back(cont(*k_tail));
    inputs.push_back(cont(*v_tail));
  }
  if (params) {
    inputs.push_back(*params);
  }
  auto prim = std::make_shared<KQuantSDPAPagedRows>(
      s,
      scale,
      splits,
      page_rows,
      base_len,
      tails,
      tail_page,
      window,
      params ? base_len_slot : -1);
  return mx::array(q.shape(), dt, std::move(prim), std::move(inputs));
}

mx::array sdpa_prefill_block_sparse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    mx::array pages,
    mx::array pmask,
    mx::array counts,
    int offset,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.sdpa_prefill_block_sparse] ";
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(std::string(op) + "q/k/v must be 4-D.");
  }
  int B = q.shape(0);
  int n_q_heads = q.shape(1);
  int L = q.shape(2);
  int D = q.shape(3);
  int n_kv_heads = k.shape(1);
  int S = k.shape(2);
  if (B != 1 || k.shape(0) != 1 || v.shape(0) != 1) {
    throw std::invalid_argument(std::string(op) + "batch size must be 1.");
  }
  if (D != 256 || k.shape(3) != D || v.shape(3) != D) {
    throw std::invalid_argument(
        std::string(op) + "only head_dim 256 is instantiated.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + "q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        std::string(op) + "q, k, v must share a dtype.");
  }
  if (n_kv_heads == 0 || n_q_heads != 12 * n_kv_heads) {
    throw std::invalid_argument(
        std::string(op) + "gqa factor must be 12 (48-row fold).");
  }
  if (L < 4 || L % 4 != 0) {
    throw std::invalid_argument(
        std::string(op) + "query length must be a positive multiple of 4.");
  }
  if (offset < 0 || offset + L > S) {
    throw std::invalid_argument(
        std::string(op) + "offset + query length must be <= key length.");
  }
  int n_qt = L / 4;
  if (pages.dtype() != mx::int32 || pages.ndim() != 2 ||
      pages.shape(0) != n_qt || pages.shape(1) < 1) {
    throw std::invalid_argument(
        std::string(op) +
        "pages must be int32 [L / 4, max_pages] (-1 padded).");
  }
  if (pmask.dtype() != mx::uint16 || pmask.shape() != pages.shape()) {
    throw std::invalid_argument(
        std::string(op) + "pmask must be uint16 with pages' shape.");
  }
  if (counts.dtype() != mx::int32 || counts.size() != (size_t)n_qt) {
    throw std::invalid_argument(
        std::string(op) + "counts must be int32 with one entry per window.");
  }

  // Fold [1, Hq, L, D] -> [1, Hkv, n_qt, 12 * 4, D] with kv-major heads.
  auto qf = mx::reshape(q, {1, n_kv_heads, 12, n_qt, 4, D}, s);
  qf = mx::transpose(qf, {0, 1, 3, 2, 4, 5}, s);
  qf = mx::reshape(qf, {1, n_kv_heads, n_qt, 48, D}, s);
  auto q_c = mx::contiguous(qf, false, s);
  auto k_c = k.strides().back() == 1 ? k : mx::contiguous(k, false, s);
  auto v_c = v.strides().back() == 1 ? v : mx::contiguous(v, false, s);

  auto prim = std::make_shared<KQuantSDPABSPrefill>(s, scale, offset);
  std::vector<mx::array> inputs = {
      std::move(q_c),
      std::move(k_c),
      std::move(v_c),
      mx::contiguous(pages, false, s),
      mx::contiguous(pmask, false, s),
      mx::contiguous(mx::reshape(counts, {n_qt}, s), false, s)};
  mx::array folded(
      {1, n_kv_heads, n_qt, 48, D}, dt, std::move(prim), std::move(inputs));

  // Unfold back to [1, Hq, L, D].
  auto o = mx::reshape(folded, {1, n_kv_heads, n_qt, 12, 4, D}, s);
  o = mx::transpose(o, {0, 1, 3, 2, 4, 5}, s);
  return mx::reshape(o, {1, n_q_heads, L, D}, s);
}

static std::vector<mx::array> sdpa_fa_verify_impl(
    bool return_lse,
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q, k, v must be 4-D [B, heads, L, D].");
  }
  int D = q.shape(-1);
  if ((D != 64 && D != 128 && D != 256 && D != 512) || k.shape(-1) != D ||
      v.shape(-1) != D) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] only head_dim 64, 128, 256 or 512 is "
        "supported.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q must be float16 or bfloat16.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q, k, v must share a dtype.");
  }
  if (q.shape(0) < 1 || k.shape(0) != q.shape(0) || v.shape(0) != q.shape(0)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q, k, v must share a positive batch size.");
  }
  if (k.shape(1) < 1 || v.shape(1) != k.shape(1) || q.shape(1) < k.shape(1) ||
      q.shape(1) % k.shape(1) != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q must be GQA-folded: q heads must "
        "be a positive multiple of kv heads, and k and v must share kv heads.");
  }
  if (v.shape(2) != k.shape(2)) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] k and v must share a key length.");
  }
  int n_rows = q.shape(2);
  // The 64-row tile exists for the register-resident head dims (64-256);
  // the 512 d-split kernel is fixed at the 32-row tile.
  int max_rows = D == 512 ? 32 : 64;
  if (q_len < 1 || q_len > max_rows) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] q_len must be in [1, " +
        std::to_string(max_rows) + "] at head_dim " + std::to_string(D) + ".");
  }
  if (n_rows < q_len || n_rows > max_rows || n_rows % q_len != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] folded rows must be a multiple of q_len "
        "and <= " +
        std::to_string(max_rows) + " at head_dim " + std::to_string(D) + ".");
  }
  if (k.shape(2) < q_len) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] key length must be >= q_len.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] splits must be in [0, 128].");
  }
  if (window < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] window must be >= 0.");
  }
  if (window > 0 && D == 512) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_verify] window needs head_dim 64, 128 or 256.");
  }
  for (const auto* b : {&starts, &ends}) {
    if (!b->has_value()) {
      continue;
    }
    if (D == 512) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_fa_verify] starts and ends need head_dim 64, 128 "
          "or 256.");
    }
    if ((*b)->dtype() != mx::int32 || (*b)->ndim() != 1 ||
        (*b)->shape(0) != q.shape(0)) {
      throw std::invalid_argument(
          "[mlx_kquant.sdpa_fa_verify] starts and ends must be int32 [B].");
    }
  }

  // Unconditional: layout flags are undefined on unevaluated inputs (a
  // lazy strided view can read as row-contiguous here), and Contiguous
  // decides at eval time, sharing the buffer when q is already packed.
  auto q_c = mx::contiguous(q, false, s);
  auto k_c = k.strides().back() == 1 ? k : mx::contiguous(k, false, s);
  auto v_c = v.strides().back() == 1 ? v : mx::contiguous(v, false, s);

  auto prim = std::make_shared<KQuantSDPAFAVerify>(
      s,
      scale,
      q_len,
      splits,
      return_lse,
      false,
      0,
      0,
      0,
      0,
      false,
      starts.has_value(),
      ends.has_value(),
      window);
  auto out_shape = q_c.shape();
  std::vector<mx::array> inputs = {
      std::move(q_c), std::move(k_c), std::move(v_c)};
  for (const auto* b : {&starts, &ends}) {
    if (b->has_value()) {
      inputs.push_back(mx::contiguous(**b, false, s));
    }
  }
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_fa_verify(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_impl(
      false,
      std::move(q),
      std::move(k),
      std::move(v),
      scale,
      q_len,
      splits,
      starts,
      ends,
      window,
      s_)[0];
}

std::vector<mx::array> sdpa_fa_verify_lse(
    mx::array q,
    mx::array k,
    mx::array v,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_impl(
      true,
      std::move(q),
      std::move(k),
      std::move(v),
      scale,
      q_len,
      splits,
      starts,
      ends,
      window,
      s_);
}

mx::array sdpa_fa_indexed(
    mx::array q,
    mx::array kv,
    mx::array idx,
    float scale,
    int splits,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (q.ndim() != 4 || kv.ndim() != 4) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] q and kv must be 4-D [B, heads, L, D].");
  }
  int D = q.shape(-1);
  if (D != 512 || kv.shape(-1) != D) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] only head_dim 512 is supported.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] q must be float16 or bfloat16.");
  }
  if (kv.dtype() != dt) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] q and kv must share a dtype.");
  }
  if (q.shape(0) != 1 || kv.shape(0) != 1 || kv.shape(1) != 1) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] batch size must be 1 and kv must "
        "carry one head.");
  }
  if (idx.ndim() != 2 || idx.dtype() != mx::int32) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] idx must be an int32 [Q, M] array.");
  }
  if (idx.shape(0) != q.shape(2) || idx.shape(1) < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] idx rows must match the query length.");
  }
  if (q.shape(1) < 1 || kv.shape(2) < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] q needs a head and kv a key row.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(
        "[mlx_kquant.sdpa_fa_indexed] splits must be in [0, 128].");
  }

  // Unconditional contiguous on q and idx (layout flags are undefined on
  // unevaluated inputs); kv reads in place when its head dim is packed.
  auto q_c = mx::contiguous(q, false, s);
  auto idx_c = mx::contiguous(idx, false, s);
  auto kv_c = kv.strides().back() == 1 ? kv : mx::contiguous(kv, false, s);

  auto prim = std::make_shared<KQuantSDPAFAIndexed>(s, scale, splits);
  auto out_shape = q_c.shape();
  return mx::array(
      std::move(out_shape),
      dt,
      std::move(prim),
      {std::move(q_c), std::move(kv_c), std::move(idx_c)});
}

static std::vector<mx::array> sdpa_fa_verify_kvarn_impl(
    bool return_lse,
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    int q_len,
    int splits,
    int n_attend,
    bool full_visibility,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_fa_verify_kvarn] ";

  for (int bits : {k_bits, v_bits}) {
    if (!kq_kvarn_bits_ok(bits)) {
      throw std::invalid_argument(
          op + "k_bits/v_bits must be one of 2/3/4/5/6/8, got " +
          std::to_string(bits) + ".");
    }
  }
  if (q.ndim() != 4 ||
      (q.shape(-1) != 128 && q.shape(-1) != 256 && q.shape(-1) != 512)) {
    throw std::invalid_argument(
        op +
        "q must be [1, n_kv_heads, G * q_len, D] with head_dim 128, "
        "256 or 512.");
  }
  const int D = q.shape(3);
  const int slices = D / KQ_KVARN_GROUP;
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (q.shape(0) != 1) {
    throw std::invalid_argument(op + "batch size must be 1.");
  }
  if (codes_k.ndim() != 4 || codes_v.ndim() != 4 ||
      codes_k.dtype() != mx::uint32 || codes_v.dtype() != mx::uint32 ||
      codes_k.shape(-1) != slices * KQ_KVARN_SLICE_WORDS_PER_BIT * k_bits ||
      codes_v.shape(-1) != slices * KQ_KVARN_SLICE_WORDS_PER_BIT * v_bits) {
    throw std::invalid_argument(
        op +
        "codes must be uint32 [1, n_kv_heads, Gcap, (D / 128) * 512 * "
        "bits] (slice-minor records).");
  }
  const int n_kv_heads = codes_k.shape(1);
  const int g_cap = codes_k.shape(2);
  if (q.shape(1) != n_kv_heads) {
    throw std::invalid_argument(
        op + "q must be GQA-folded: q heads must equal kv heads.");
  }
  for (const auto* a :
       {&codes_k, &codes_v, &axes_k, &axes_v, &stage_k, &stage_v}) {
    if (a->shape(0) != 1 || a->shape(1) != n_kv_heads) {
      throw std::invalid_argument(
          op + "codes/axes/stage leading dims must agree on [1, n_kv_heads].");
    }
  }
  for (const auto* a : {&axes_k, &axes_v}) {
    if (a->ndim() != 5 || a->dtype() != mx::float16 ||
        a->shape(-2) != 3 * slices || a->shape(-1) != KQ_KVARN_GROUP) {
      throw std::invalid_argument(
          op +
          "axes must be float16 [1, n_kv_heads, Gcap, 3 * (D / 128), "
          "128] (one triplet per slice).");
    }
  }
  if (axes_k.shape(2) != g_cap || axes_v.shape(2) != g_cap ||
      codes_v.shape(2) != g_cap) {
    throw std::invalid_argument(op + "codes/axes group capacities must match.");
  }
  for (const auto* a : {&stage_k, &stage_v}) {
    if (a->ndim() != 4 || a->dtype() != mx::float16 || a->shape(-1) != D) {
      throw std::invalid_argument(
          op + "stage must be float16 [1, n_kv_heads, S_rows, D].");
    }
  }
  const int stage_rows = stage_k.shape(2);
  if (stage_v.shape(2) != stage_rows || stage_rows < 2 * KQ_KVARN_GROUP ||
      stage_rows % KQ_KVARN_GROUP != 0) {
    throw std::invalid_argument(
        op +
        "stage rows must match across sides and be a multiple of 128 "
        ">= 256 (sink groups + live group).");
  }
  const int sink_cap = stage_rows - KQ_KVARN_GROUP;
  if (q_len < 1 || q_len > 8) {
    throw std::invalid_argument(op + "q_len must be in [1, 8].");
  }
  const int n_rows = q.shape(2);
  const int max_rows = D == 512 ? 32 : 64;
  if (n_rows < q_len || n_rows > max_rows || n_rows % q_len != 0) {
    throw std::invalid_argument(
        op + "folded rows must be a multiple of q_len and <= " +
        std::to_string(max_rows) + " at head_dim " + std::to_string(D) + ".");
  }
  if (n < q_len) {
    throw std::invalid_argument(op + "n must be >= q_len.");
  }
  if (n >= sink_cap + (g_cap + 1) * KQ_KVARN_GROUP) {
    throw std::invalid_argument(
        op + "n exceeds the sink + record + live capacity of the operands.");
  }
  if (n_attend != 0 && (n_attend < q_len || n_attend > n)) {
    throw std::invalid_argument(op + "n_attend must be in [q_len, n].");
  }
  if (n_attend != 0 && q_len > 1 && !full_visibility) {
    throw std::invalid_argument(
        op + "n_attend with q_len > 1 requires full_visibility.");
  }
  if (full_visibility) {
    const int span = n_attend ? n_attend : n;
    if (span > n - q_len + 1) {
      throw std::invalid_argument(
          op +
          "full_visibility requires the attended span to end at or "
          "before every query's causal position (n_attend <= n - q_len + "
          "1).");
    }
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }

  // Keep q row-contiguous; codes, axes, and stage pass through without copying
  // so strided single-run pool views bind zero-copy, with eval_gpu layout
  // guards copying non-conforming layouts on demand.
  std::vector<mx::array> inputs = {
      mx::contiguous(q, false, s),
      std::move(codes_k),
      std::move(codes_v),
      std::move(axes_k),
      std::move(axes_v),
      std::move(stage_k),
      std::move(stage_v)};
  auto prim = std::make_shared<KQuantSDPAFAVerify>(
      s,
      scale,
      q_len,
      splits,
      return_lse,
      true,
      k_bits,
      v_bits,
      n,
      n_attend,
      full_visibility);
  auto out_shape = inputs[0].shape();
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_fa_verify_kvarn(
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    int q_len,
    int splits,
    int n_attend,
    bool full_visibility,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_kvarn_impl(
      false,
      std::move(q),
      std::move(codes_k),
      std::move(axes_k),
      std::move(codes_v),
      std::move(axes_v),
      std::move(stage_k),
      std::move(stage_v),
      n,
      scale,
      k_bits,
      v_bits,
      q_len,
      splits,
      n_attend,
      full_visibility,
      s_)[0];
}

std::vector<mx::array> sdpa_fa_verify_kvarn_lse(
    mx::array q,
    mx::array codes_k,
    mx::array axes_k,
    mx::array codes_v,
    mx::array axes_v,
    mx::array stage_k,
    mx::array stage_v,
    int n,
    float scale,
    int k_bits,
    int v_bits,
    int q_len,
    int splits,
    int n_attend,
    bool full_visibility,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_kvarn_impl(
      true,
      std::move(q),
      std::move(codes_k),
      std::move(axes_k),
      std::move(codes_v),
      std::move(axes_v),
      std::move(stage_k),
      std::move(stage_v),
      n,
      scale,
      k_bits,
      v_bits,
      q_len,
      splits,
      n_attend,
      full_visibility,
      s_);
}

// ============================================================================
// Paged KV Pool SDPA Ops (sdpa_decode_gqa_pool, sdpa_fa_verify_pool)
// ============================================================================

namespace {

constexpr int kSDPAPoolMaxExtents = 16;
constexpr int kSDPAPoolSlotBits = 20;
constexpr int32_t kSDPAPoolSlotMask = (1 << kSDPAPoolSlotBits) - 1;
constexpr int64_t kSDPAPoolMaxExtentPages = int64_t(1) << kSDPAPoolSlotBits;

bool sdpa_mul_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return true;
  }
  out = a * b;
  return false;
}

bool sdpa_add_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return true;
  }
  out = a + b;
  return false;
}

int validate_sdpa_pool(
    const KVPoolRef& pool,
    PoolSDPAMode mode,
    int B,
    int D,
    mx::Dtype dt,
    int k_bits,
    int v_bits,
    int sink_cap,
    int tail_rows,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    bool has_pages,
    int max_kv_len,
    int q_len,
    int window,
    const std::string& op,
    int k_stream_idx = 0,
    int v_stream_idx = 1,
    std::vector<int64_t>* out_region_offsets = nullptr,
    int ends_per_batch = 1) {
  const size_t n_extents = pool.slabs.size();
  if (n_extents == 0 || n_extents > kSDPAPoolMaxExtents) {
    throw std::invalid_argument(op + "slabs must contain 1 to 16 extents.");
  }
  if (pool.extent_pages.size() != n_extents) {
    throw std::invalid_argument(
        op + "extent_pages length must match slabs length.");
  }
  const size_t n_streams = pool.streams.size();
  if (mode == PoolSDPAMode::Dense) {
    if (n_streams == 0) {
      throw std::invalid_argument(
          op + "dense pool SDPA requires at least 1 stream.");
    }
    if (k_stream_idx < 0 || static_cast<size_t>(k_stream_idx) >= n_streams ||
        v_stream_idx < 0 || static_cast<size_t>(v_stream_idx) >= n_streams) {
      throw std::invalid_argument(
          op + "k_stream_idx and v_stream_idx must index into pool.streams.");
    }
  } else {
    const size_t expected_streams = mode == PoolSDPAMode::KvQ8 ? 6 : 4;
    if (n_streams != expected_streams) {
      if (mode == PoolSDPAMode::KvQ8) {
        throw std::invalid_argument(
            op +
            "kv8 pool SDPA requires exactly 6 streams "
            "(K_w, K_s, K_b, V_w, V_s, V_b).");
      } else {
        throw std::invalid_argument(
            op +
            "kvarn pool SDPA requires exactly 4 streams "
            "(codes_k, axes_k, codes_v, axes_v).");
      }
    }
  }
  if (pool.region_offsets.size() != n_extents * n_streams) {
    throw std::invalid_argument(
        op + "region_offsets length must equal len(slabs) * len(streams).");
  }
  if (mode == PoolSDPAMode::KVarN) {
    if (pool.pool_page_rows <= 0 || pool.pool_page_rows % KQ_KVARN_GROUP != 0) {
      throw std::invalid_argument(
          op + "pool_page_rows must be a positive multiple of 128 for kvarn.");
    }
  } else {
    if (pool.pool_page_rows <= 0 || pool.pool_page_rows % 32 != 0) {
      throw std::invalid_argument(
          op + "pool_page_rows must be a positive multiple of 32.");
    }
  }
  const int n_kv_heads =
      pool.streams[mode == PoolSDPAMode::Dense ? k_stream_idx : 0].heads;
  if (n_kv_heads <= 0) {
    throw std::invalid_argument(op + "stream heads must be positive.");
  }
  const int64_t item = static_cast<int64_t>(mx::size_of(dt));
  std::vector<size_t> checked_streams;
  std::vector<int64_t> stream_align;
  if (mode == PoolSDPAMode::Dense) {
    const int64_t min_align = 4 * item;
    checked_streams = {
        static_cast<size_t>(k_stream_idx), static_cast<size_t>(v_stream_idx)};
    stream_align = {min_align, min_align};
    for (size_t si : checked_streams) {
      const auto& st = pool.streams[si];
      if (st.heads != n_kv_heads || st.width != D || st.tokens_per_row != 1 ||
          st.dtype != dt) {
        throw std::invalid_argument(
            op +
            "K and V streams must have tokens_per_row == 1 and share heads, "
            "head_dim, and q's dtype.");
      }
    }
  } else if (mode == PoolSDPAMode::KvQ8) {
    const int w_words = D / 4;
    const int w_scales = D / 64;
    checked_streams = {0, 1, 2, 3, 4, 5};
    stream_align.resize(6, 0);
    for (size_t si = 0; si < 6; ++si) {
      const auto& st = pool.streams[si];
      const bool is_wire = (si == 0 || si == 3);
      if (st.heads != n_kv_heads || st.tokens_per_row != 1 ||
          st.dtype != (is_wire ? mx::uint32 : dt) ||
          st.width != (is_wire ? w_words : w_scales)) {
        throw std::invalid_argument(
            op +
            "kv8 streams must be [K_w, K_s, K_b, V_w, V_s, V_b] with "
            "tokens_per_row == 1, uint32 wire width D/4, and q-dtype "
            "scale/bias width D/64.");
      }
      stream_align[si] = is_wire ? 16 : item;
    }
  } else {
    const int slices = D / KQ_KVARN_GROUP;
    const int k_words = slices * KQ_KVARN_SLICE_WORDS_PER_BIT * k_bits;
    const int v_words = slices * KQ_KVARN_SLICE_WORDS_PER_BIT * v_bits;
    const int ax_width = slices * KQ_KVARN_AXES_PER_SLICE;
    checked_streams = {0, 1, 2, 3};
    stream_align.resize(4, 0);
    for (size_t si = 0; si < 4; ++si) {
      const auto& st = pool.streams[si];
      const bool is_code = (si == 0 || si == 2);
      const int exp_w = si == 0 ? k_words : si == 2 ? v_words : ax_width;
      const mx::Dtype exp_dt = is_code ? mx::uint32 : mx::float16;
      if (st.heads != n_kv_heads || st.tokens_per_row != KQ_KVARN_GROUP ||
          st.dtype != exp_dt || st.width != exp_w) {
        throw std::invalid_argument(
            op +
            "kvarn streams must be [codes_k, axes_k, codes_v, axes_v] with "
            "tokens_per_row == 128, uint32 codes width (D/128)*512*bits, "
            "and float16 axes width (D/128)*384.");
      }
      stream_align[si] = is_code ? 16 : 2;
    }
  }

  if (out_region_offsets != nullptr) {
    out_region_offsets->clear();
    out_region_offsets->reserve(n_extents * checked_streams.size());
  }

  const int64_t slab_align =
      mode == PoolSDPAMode::Dense ? 4 * item : int64_t(16);
  const int64_t rows_per_page = mode == PoolSDPAMode::KVarN
      ? (pool.pool_page_rows / KQ_KVARN_GROUP)
      : pool.pool_page_rows;
  for (size_t e = 0; e < n_extents; ++e) {
    if (pool.extent_pages[e] <= 0 ||
        pool.extent_pages[e] > kSDPAPoolMaxExtentPages) {
      throw std::invalid_argument(op + "extent_pages must be in [1, 1048576].");
    }
    const auto& sl = pool.slabs[e];
    if (kq_has_layout(sl)) {
      kq_check_row_major(sl, op + "slab");
      if (sl.offset() % slab_align != 0) {
        if (mode == PoolSDPAMode::Dense) {
          throw std::invalid_argument(
              op + "slab byte offset must be aligned to 4 * itemsize.");
        }
        throw std::invalid_argument(
            op + "slab byte offset must be aligned to 16 bytes.");
      }
    }
    int64_t ext_rows = 0;
    if (sdpa_mul_overflow_i64(pool.extent_pages[e], rows_per_page, ext_rows)) {
      throw std::invalid_argument(op + "stream region size overflows int64.");
    }
    const int64_t slab_bytes = static_cast<int64_t>(sl.nbytes());
    for (size_t ci = 0; ci < checked_streams.size(); ++ci) {
      const size_t si = checked_streams[ci];
      const auto& st = pool.streams[si];
      const int64_t st_item = static_cast<int64_t>(mx::size_of(st.dtype));
      int64_t head_stride = 0;
      int64_t elems = 0;
      int64_t rbytes = 0;
      if (sdpa_mul_overflow_i64(ext_rows, st.width, head_stride) ||
          sdpa_mul_overflow_i64(n_kv_heads, head_stride, elems) ||
          sdpa_mul_overflow_i64(elems, st_item, rbytes)) {
        throw std::invalid_argument(op + "stream region size overflows int64.");
      }
      const int64_t roff = pool.region_offsets[e * n_streams + si];
      int64_t end_bytes = 0;
      if (roff < 0 || roff % stream_align[ci] != 0) {
        if (mode == PoolSDPAMode::Dense) {
          throw std::invalid_argument(
              op +
              "region_offset must be non-negative and aligned to 4 * "
              "itemsize.");
        }
        throw std::invalid_argument(
            op + "region_offset must be non-negative and aligned to " +
            std::to_string(stream_align[ci]) + " bytes for stream " +
            std::to_string(si) + ".");
      }
      if (sdpa_add_overflow_i64(roff, rbytes, end_bytes) ||
          end_bytes > slab_bytes) {
        throw std::invalid_argument(
            op + "stream region exceeds slab byte length.");
      }
      if (out_region_offsets != nullptr) {
        out_region_offsets->push_back(roff);
      }
    }
  }
  if (pool.table.ndim() != 2 || pool.table.dtype() != mx::int32 ||
      pool.table.shape(0) <= 0 || pool.table.shape(1) <= 0) {
    throw std::invalid_argument(
        op + "table must be a non-empty 2-D int32 array [T, C].");
  }
  if (kq_has_layout(pool.table)) {
    kq_check_row_major(pool.table, op + "table");
  }
  if (pool.params.ndim() != 1 || pool.params.dtype() != mx::int32 ||
      pool.params.size() == 0) {
    throw std::invalid_argument(
        op + "params must be a non-empty 1-D int32 array.");
  }
  if (kq_has_layout(pool.params)) {
    kq_check_row_major(pool.params, op + "params");
  }
  const int64_t n_params = static_cast<int64_t>(pool.params.size());
  if (pool.row_slot < 0 || static_cast<int64_t>(pool.row_slot) + B > n_params) {
    throw std::invalid_argument(
        op + "params must hold B entries starting at row_slot.");
  }
  if (!ends.has_value()) {
    if (pool.len_slot < 0 ||
        static_cast<int64_t>(pool.len_slot) + B > n_params) {
      throw std::invalid_argument(
          op +
          "params must hold B entries starting at len_slot when ends is "
          "omitted.");
    }
  } else {
    if (pool.len_slot < -1 || pool.len_slot >= n_params) {
      throw std::invalid_argument(
          op + "len_slot must be -1 or index within params.");
    }
  }
  const int64_t C = pool.table.shape(1);
  int64_t max_tokens_i64 = 0;
  if (sdpa_mul_overflow_i64(C, pool.pool_page_rows, max_tokens_i64)) {
    max_tokens_i64 = std::numeric_limits<int32_t>::max();
  } else if (mode == PoolSDPAMode::KVarN) {
    int64_t with_sink = 0;
    if (sdpa_add_overflow_i64(
            max_tokens_i64,
            static_cast<int64_t>(sink_cap) + (KQ_KVARN_GROUP - 1),
            with_sink)) {
      max_tokens_i64 = std::numeric_limits<int32_t>::max();
    } else {
      max_tokens_i64 = with_sink;
    }
  }
  const int64_t max_tokens =
      std::min<int64_t>(max_tokens_i64, std::numeric_limits<int32_t>::max());
  if (max_kv_len < 0 || static_cast<int64_t>(max_kv_len) > max_tokens) {
    if (mode == PoolSDPAMode::KVarN) {
      throw std::invalid_argument(
          op +
          "max_kv_len must be in [0, sink_cap + table_cols * pool_page_rows "
          "+ 127].");
    }
    throw std::invalid_argument(
        op + "max_kv_len must be in [0, table_cols * pool_page_rows].");
  }

  int resolved_N = max_kv_len;
  const mx::array& len_arr = ends.has_value() ? *ends : pool.params;
  const int len_base = ends.has_value() ? 0 : pool.len_slot;
  const int per_b = ends.has_value() ? ends_per_batch : 1;
  if (resolved_N == 0) {
    if (!len_arr.is_available()) {
      throw std::invalid_argument(
          op +
          "pass max_kv_len > 0 when ends/params lengths are not evaluated.");
    }
    const int32_t* lp = len_arr.data<int32_t>();
    const bool l_contig = len_arr.flags().row_contiguous;
    int64_t max_l = 0;
    for (int b = 0; b < B; ++b) {
      for (int j = 0; j < per_b; ++j) {
        const int64_t idx = len_base + static_cast<int64_t>(b) * per_b + j;
        const int64_t v = static_cast<int64_t>(
            l_contig
                ? lp[idx]
                : lp[elem_to_loc64(idx, len_arr.shape(), len_arr.strides())]);
        if (v < 0 || v > max_tokens) {
          throw std::invalid_argument(
              op + "row length is out of table capacity bounds.");
        }
        max_l = std::max(max_l, v);
      }
    }
    resolved_N = static_cast<int>(max_l);
  }

  // Build-time host validation of row bounds and table entries in the active
  // range when metadata arrays are already evaluated. Never inspects pages
  // past the live range, and skips page checks when starts is provided but not
  // yet evaluated or when sparse pages are passed.
  if (pool.params.is_available() &&
      (!ends.has_value() || ends->is_available())) {
    const int64_t T = pool.table.shape(0);
    const int32_t* pp = pool.params.data<int32_t>();
    const int32_t* lp = len_arr.data<int32_t>();
    const bool l_contig = len_arr.flags().row_contiguous;
    const bool can_check_pages = !has_pages && pool.table.is_available() &&
        (!starts.has_value() || starts->is_available());
    const int32_t* tp = can_check_pages ? pool.table.data<int32_t>() : nullptr;
    const bool have_starts =
        can_check_pages && starts.has_value() && starts->is_available();
    const int32_t* sp = have_starts ? starts->data<int32_t>() : nullptr;
    const bool s_contig = have_starts ? starts->flags().row_contiguous : true;
    for (int b = 0; b < B; ++b) {
      const int64_t trow = static_cast<int64_t>(pp[pool.row_slot + b]);
      if (trow < 0 || trow >= T) {
        throw std::invalid_argument(
            op + "params[row_slot + " + std::to_string(b) +
            "] is out of table row bounds.");
      }
      int64_t raw_end_max = 0;
      for (int j = 0; j < per_b; ++j) {
        const int64_t lidx = len_base + static_cast<int64_t>(b) * per_b + j;
        const int64_t raw_end = static_cast<int64_t>(
            l_contig
                ? lp[lidx]
                : lp[elem_to_loc64(lidx, len_arr.shape(), len_arr.strides())]);
        if (raw_end < 0 || raw_end > max_tokens) {
          throw std::invalid_argument(
              op + "row length is out of table capacity bounds.");
        }
        if (raw_end > static_cast<int64_t>(resolved_N)) {
          throw std::invalid_argument(op + "row length exceeds max_kv_len.");
        }
        raw_end_max = std::max(raw_end_max, raw_end);
      }
      const int64_t raw_end = raw_end_max;
      if (!can_check_pages) {
        continue;
      }
      int64_t r_start = 0;
      if (have_starts) {
        const int64_t sv = static_cast<int64_t>(
            s_contig
                ? sp[b]
                : sp[elem_to_loc64(b, starts->shape(), starts->strides())]);
        r_start = std::max<int64_t>(0, sv);
      }
      if (window > 0) {
        const int64_t win_min = raw_end - static_cast<int64_t>(q_len) -
            static_cast<int64_t>(window) + 1;
        r_start = std::max(r_start, win_min);
      }
      int64_t p0 = 0;
      int64_t p1 = -1;
      if (mode == PoolSDPAMode::KVarN) {
        const int64_t sink_rows =
            std::min<int64_t>(raw_end, static_cast<int64_t>(sink_cap));
        const int64_t n_rec_keys =
            std::max<int64_t>(0, (raw_end - sink_cap) / KQ_KVARN_GROUP) *
            KQ_KVARN_GROUP;
        const int64_t rec_end = sink_rows + n_rec_keys;
        const int64_t body_end =
            std::max<int64_t>(0, raw_end - static_cast<int64_t>(tail_rows));
        const int64_t rec_lo = std::max(r_start, sink_rows);
        const int64_t rec_hi = std::min(body_end, rec_end);
        if (rec_lo < rec_hi) {
          p0 = (rec_lo - sink_rows) / pool.pool_page_rows;
          p1 = (rec_hi - 1 - sink_rows) / pool.pool_page_rows;
        }
      } else if (r_start < raw_end) {
        p0 = r_start / pool.pool_page_rows;
        p1 = (raw_end - 1) / pool.pool_page_rows;
      }
      for (int64_t p = p0; p <= p1; ++p) {
        const int32_t pid = tp[trow * C + p];
        if (pid < 0) {
          throw std::invalid_argument(
              op + "page table entry must be mapped for active row range.");
        }
        const int32_t ext = pid >> kSDPAPoolSlotBits;
        const int32_t slot = pid & kSDPAPoolSlotMask;
        if (ext < 0 || static_cast<size_t>(ext) >= n_extents || slot < 0 ||
            static_cast<int64_t>(slot) >= pool.extent_pages[ext]) {
          throw std::invalid_argument(
              op + "page table entry is out of extent bounds.");
        }
      }
    }
  }
  return resolved_N;
}

template <typename T>
void pool_sdpa_read_row_cpu(
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const int32_t* table,
    int64_t T_rows,
    int64_t C_cols,
    int pool_page_rows,
    int64_t trow,
    int64_t kv_head,
    int64_t key_idx,
    int64_t max_pages,
    int D,
    float* k_out,
    float* v_out,
    bool& ok) {
  const int64_t p = key_idx / pool_page_rows;
  const int64_t r_in_page = key_idx - p * pool_page_rows;
  if (trow < 0 || trow >= T_rows || p < 0 || p >= max_pages || p >= C_cols) {
    ok = false;
    return;
  }
  const int32_t pid = table[trow * C_cols + p];
  if (pid < 0) {
    ok = false;
    return;
  }
  const int32_t ext = pid >> kSDPAPoolSlotBits;
  const int32_t slot = pid & kSDPAPoolSlotMask;
  if (ext < 0 || static_cast<size_t>(ext) >= slab_ptrs.size() || slot < 0 ||
      static_cast<int64_t>(slot) >= extent_pages[ext]) {
    ok = false;
    return;
  }
  const int64_t ext_rows = extent_pages[ext] * pool_page_rows;
  const int64_t phys_row =
      static_cast<int64_t>(slot) * pool_page_rows + r_in_page;
  const int64_t elem_off = (kv_head * ext_rows + phys_row) * D;
  const T* kb =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 2 + 0]) +
      elem_off;
  const T* vb =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 2 + 1]) +
      elem_off;
  for (int d = 0; d < D; ++d) {
    k_out[d] = static_cast<float>(kb[d]);
    v_out[d] = static_cast<float>(vb[d]);
  }
  ok = true;
}

template <typename T>
void pool_sdpa_read_row_q8_cpu(
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const int32_t* table,
    int64_t T_rows,
    int64_t C_cols,
    int pool_page_rows,
    int64_t trow,
    int64_t kv_head,
    int64_t key_idx,
    int64_t max_pages,
    int D,
    float* k_out,
    float* v_out,
    bool& ok) {
  const int64_t p = key_idx / pool_page_rows;
  const int64_t r_in_page = key_idx - p * pool_page_rows;
  if (trow < 0 || trow >= T_rows || p < 0 || p >= max_pages || p >= C_cols) {
    ok = false;
    return;
  }
  const int32_t pid = table[trow * C_cols + p];
  if (pid < 0) {
    ok = false;
    return;
  }
  const int32_t ext = pid >> kSDPAPoolSlotBits;
  const int32_t slot = pid & kSDPAPoolSlotMask;
  if (ext < 0 || static_cast<size_t>(ext) >= slab_ptrs.size() || slot < 0 ||
      static_cast<int64_t>(slot) >= extent_pages[ext]) {
    ok = false;
    return;
  }
  const int64_t ext_rows = extent_pages[ext] * pool_page_rows;
  const int64_t phys_row =
      static_cast<int64_t>(slot) * pool_page_rows + r_in_page;
  const int64_t row_idx = kv_head * ext_rows + phys_row;
  const int64_t w_words = D / 4;
  const int64_t w_scales = D / 64;
  const uint32_t* kw = reinterpret_cast<const uint32_t*>(
                           slab_ptrs[ext] + region_offsets[ext * 6 + 0]) +
      row_idx * w_words;
  const T* ks =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 6 + 1]) +
      row_idx * w_scales;
  const T* kb =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 6 + 2]) +
      row_idx * w_scales;
  const uint32_t* vw = reinterpret_cast<const uint32_t*>(
                           slab_ptrs[ext] + region_offsets[ext * 6 + 3]) +
      row_idx * w_words;
  const T* vs =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 6 + 4]) +
      row_idx * w_scales;
  const T* vb =
      reinterpret_cast<const T*>(slab_ptrs[ext] + region_offsets[ext * 6 + 5]) +
      row_idx * w_scales;
  for (int64_t w = 0; w < w_words; ++w) {
    const int64_t g = (w * 4) / 64;
    const float ksc = static_cast<float>(ks[g]);
    const float kbi = static_cast<float>(kb[g]);
    const float vsc = static_cast<float>(vs[g]);
    const float vbi = static_cast<float>(vb[g]);
    const uint32_t kx = kw[w];
    const uint32_t vx = vw[w];
    for (int j = 0; j < 4; ++j) {
      const float kq = static_cast<float>((kx >> (8 * j)) & 0xffu);
      const float vq = static_cast<float>((vx >> (8 * j)) & 0xffu);
      k_out[w * 4 + j] = static_cast<float>(static_cast<T>(kq * ksc + kbi));
      v_out[w * 4 + j] = static_cast<float>(static_cast<T>(vq * vsc + vbi));
    }
  }
  ok = true;
}

template <typename T>
void pool_sdpa_read_row_kvarn_cpu(
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const int32_t* table,
    int64_t T_rows,
    int64_t C_cols,
    int pool_page_rows,
    const mx::array& stage_k,
    const mx::array& stage_v,
    int b,
    int64_t trow,
    int64_t kv_head,
    int64_t key_idx,
    int64_t sink_rows,
    int64_t n_rec_keys,
    int64_t live_row0,
    int64_t max_pages,
    int D,
    int k_bits,
    int v_bits,
    float* k_out,
    float* v_out,
    bool& ok) {
  const int64_t rec_end = sink_rows + n_rec_keys;
  if (key_idx < sink_rows || key_idx >= rec_end) {
    const int64_t srow =
        key_idx < sink_rows ? key_idx : live_row0 + (key_idx - rec_end);
    const auto* skp = stage_k.data<mx::float16_t>();
    const auto* svp = stage_v.data<mx::float16_t>();
    const int64_t kb0 = b * stage_k.strides(0) + kv_head * stage_k.strides(1) +
        srow * stage_k.strides(2);
    const int64_t vb0 = b * stage_v.strides(0) + kv_head * stage_v.strides(1) +
        srow * stage_v.strides(2);
    const int64_t kds = stage_k.strides(3);
    const int64_t vds = stage_v.strides(3);
    for (int d = 0; d < D; ++d) {
      k_out[d] = static_cast<float>(
          static_cast<T>(static_cast<float>(skp[kb0 + d * kds])));
      v_out[d] = static_cast<float>(
          static_cast<T>(static_cast<float>(svp[vb0 + d * vds])));
    }
    ok = true;
    return;
  }
  const int64_t rk = key_idx - sink_rows;
  const int64_t rec = rk >> KQ_KVARN_GROUP_SHIFT;
  const int64_t c = rk & (KQ_KVARN_GROUP - 1);
  const int64_t rec_per_page = pool_page_rows / KQ_KVARN_GROUP;
  const int64_t p = rec / rec_per_page;
  const int64_t rec_in_page = rec - p * rec_per_page;
  if (trow < 0 || trow >= T_rows || p < 0 || p >= max_pages || p >= C_cols) {
    ok = false;
    return;
  }
  const int32_t pid = table[trow * C_cols + p];
  if (pid < 0) {
    ok = false;
    return;
  }
  const int32_t ext = pid >> kSDPAPoolSlotBits;
  const int32_t slot = pid & kSDPAPoolSlotMask;
  if (ext < 0 || static_cast<size_t>(ext) >= slab_ptrs.size() || slot < 0 ||
      static_cast<int64_t>(slot) >= extent_pages[ext]) {
    ok = false;
    return;
  }
  const int64_t ext_recs = extent_pages[ext] * rec_per_page;
  const int64_t phys_rec =
      static_cast<int64_t>(slot) * rec_per_page + rec_in_page;
  const int64_t rec_idx = kv_head * ext_recs + phys_rec;
  const int slices = D / KQ_KVARN_GROUP;
  const int64_t k_rec_words =
      static_cast<int64_t>(slices) * KQ_KVARN_SLICE_WORDS_PER_BIT * k_bits;
  const int64_t v_rec_words =
      static_cast<int64_t>(slices) * KQ_KVARN_SLICE_WORDS_PER_BIT * v_bits;
  const int64_t ax_elems =
      static_cast<int64_t>(slices) * KQ_KVARN_AXES_PER_SLICE;
  const uint32_t* krec = reinterpret_cast<const uint32_t*>(
                             slab_ptrs[ext] + region_offsets[ext * 4 + 0]) +
      rec_idx * k_rec_words;
  const mx::float16_t* kax = reinterpret_cast<const mx::float16_t*>(
                                 slab_ptrs[ext] + region_offsets[ext * 4 + 1]) +
      rec_idx * ax_elems;
  const uint32_t* vrec = reinterpret_cast<const uint32_t*>(
                             slab_ptrs[ext] + region_offsets[ext * 4 + 2]) +
      rec_idx * v_rec_words;
  const mx::float16_t* vax = reinterpret_cast<const mx::float16_t*>(
                                 slab_ptrs[ext] + region_offsets[ext * 4 + 3]) +
      rec_idx * ax_elems;
  const uint32_t kmask = (1u << k_bits) - 1u;
  const uint32_t vmask = (1u << v_bits) - 1u;
  for (int sl = 0; sl < slices; ++sl) {
    const uint32_t* krec_s =
        krec + static_cast<int64_t>(sl) * KQ_KVARN_SLICE_WORDS_PER_BIT * k_bits;
    const mx::float16_t* kax_s =
        kax + static_cast<int64_t>(sl) * KQ_KVARN_AXES_PER_SLICE;
    const uint32_t* vrec_s =
        vrec + static_cast<int64_t>(sl) * KQ_KVARN_SLICE_WORDS_PER_BIT * v_bits;
    const mx::float16_t* vax_s =
        vax + static_cast<int64_t>(sl) * KQ_KVARN_AXES_PER_SLICE;
    const float k_other =
        static_cast<float>(kax_s[2 * KQ_KVARN_GROUP + static_cast<int>(c)]);
    const float v_sc = static_cast<float>(vax_s[static_cast<int>(c)]);
    const float v_zp =
        static_cast<float>(vax_s[KQ_KVARN_GROUP + static_cast<int>(c)]);
    for (int d_in = 0; d_in < KQ_KVARN_GROUP; ++d_in) {
      const int k_bit = (d_in * KQ_KVARN_GROUP + static_cast<int>(c)) * k_bits;
      const int kw = k_bit >> 5;
      const int ksh = k_bit & 31;
      uint32_t kq = krec_s[kw] >> ksh;
      if (ksh + k_bits > 32) {
        kq |= krec_s[kw + 1] << (32 - ksh);
      }
      const float k_val =
          (static_cast<float>(kq & kmask) * static_cast<float>(kax_s[d_in]) +
           static_cast<float>(kax_s[KQ_KVARN_GROUP + d_in])) *
          k_other;
      k_out[sl * KQ_KVARN_GROUP + d_in] =
          static_cast<float>(static_cast<T>(k_val));

      const int v_bit = (static_cast<int>(c) * KQ_KVARN_GROUP + d_in) * v_bits;
      const int vw = v_bit >> 5;
      const int vsh = v_bit & 31;
      uint32_t vq = vrec_s[vw] >> vsh;
      if (vsh + v_bits > 32) {
        vq |= vrec_s[vw + 1] << (32 - vsh);
      }
      const float v_val = (static_cast<float>(vq & vmask) * v_sc + v_zp) *
          static_cast<float>(vax_s[2 * KQ_KVARN_GROUP + d_in]);
      v_out[sl * KQ_KVARN_GROUP + d_in] =
          static_cast<float>(static_cast<T>(v_val));
    }
  }
  ok = true;
}

template <typename T>
void eval_gqa_pool_cpu_typed(
    const mx::array& q,
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const mx::array& table,
    const mx::array& params,
    const float* sinks_ptr,
    const int32_t* starts_ptr,
    const int32_t* ends_ptr,
    const int32_t* pages_ptr,
    const mx::array& stage_k,
    const mx::array& stage_v,
    PoolSDPAMode mode,
    int k_bits,
    int v_bits,
    int kvarn_tail_rows,
    bool kvarn_full_vis,
    int n_pages,
    int tile_c,
    int pool_page_rows,
    int n_kv_heads,
    int row_slot,
    int len_slot,
    int max_kv_len,
    float scale,
    mx::array& out,
    float* lse_ptr) {
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int gqa = n_q_heads / n_kv_heads;
  const int64_t T_rows = table.shape(0);
  const int64_t C_cols = table.shape(1);
  const int32_t* tp = table.data<int32_t>();
  const int32_t* pp = params.data<int32_t>();
  const T* qp = q.data<T>();
  T* op = out.data<T>();
  const int64_t live_row0 = mode == PoolSDPAMode::KVarN
      ? static_cast<int64_t>(stage_k.shape(2) - KQ_KVARN_GROUP)
      : 0;
  const int64_t cap_tok = mode == PoolSDPAMode::KVarN
      ? (live_row0 + C_cols * pool_page_rows + (KQ_KVARN_GROUP - 1))
      : (C_cols * pool_page_rows);
  const int64_t max_tok = std::min<int64_t>(max_kv_len, cap_tok);

  std::vector<float> acc(static_cast<size_t>(D));
  std::vector<float> k_row(static_cast<size_t>(D));
  std::vector<float> v_row(static_cast<size_t>(D));
  for (int b = 0; b < B; ++b) {
    const int64_t trow = static_cast<int64_t>(pp[row_slot + b]);
    const int64_t raw_end = ends_ptr ? static_cast<int64_t>(ends_ptr[b])
                                     : static_cast<int64_t>(pp[len_slot + b]);
    const bool row_len_oob =
        trow < 0 || trow >= T_rows || raw_end < 0 || raw_end > max_tok;
    const int64_t row_end = row_len_oob ? 0 : raw_end;
    const int64_t body_end = mode == PoolSDPAMode::KVarN
        ? std::max<int64_t>(0, row_end - kvarn_tail_rows)
        : row_end;
    const int64_t sink_rows =
        mode == PoolSDPAMode::KVarN ? std::min<int64_t>(row_end, live_row0) : 0;
    const int64_t n_rec_keys = mode == PoolSDPAMode::KVarN
        ? std::max<int64_t>(0, (row_end - live_row0) / KQ_KVARN_GROUP) *
            KQ_KVARN_GROUP
        : 0;
    const int64_t row_start = starts_ptr
        ? std::max<int64_t>(0, static_cast<int64_t>(starts_ptr[b]))
        : 0;
    const int64_t max_pages =
        ((mode == PoolSDPAMode::KVarN ? n_rec_keys : row_end) + pool_page_rows -
         1) /
        pool_page_rows;

    for (int qh = 0; qh < n_q_heads; ++qh) {
      const int kvh = qh / gqa;
      const int32_t* prow = pages_ptr
          ? pages_ptr + (static_cast<int64_t>(b) * n_kv_heads + kvh) * n_pages
          : nullptr;
      for (int qi = 0; qi < qL; ++qi) {
        const size_t q_base =
            ((static_cast<size_t>(b) * n_q_heads + qh) * qL + qi);
        const T* qrow = qp + q_base * D;
        const int64_t lim = (mode == PoolSDPAMode::KVarN && kvarn_full_vis)
            ? (row_end - 1)
            : (row_end - qL + qi);

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        bool saw_nan = row_len_oob;
        std::fill(acc.begin(), acc.end(), 0.0f);

        auto attend_key = [&](int64_t kg) {
          if (kg < 0 || kg >= body_end || kg > lim || kg < row_start) {
            return;
          }
          bool ok = false;
          if (mode == PoolSDPAMode::KVarN) {
            pool_sdpa_read_row_kvarn_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                tp,
                T_rows,
                C_cols,
                pool_page_rows,
                stage_k,
                stage_v,
                b,
                trow,
                kvh,
                kg,
                sink_rows,
                n_rec_keys,
                live_row0,
                max_pages,
                D,
                k_bits,
                v_bits,
                k_row.data(),
                v_row.data(),
                ok);
          } else if (mode == PoolSDPAMode::KvQ8) {
            pool_sdpa_read_row_q8_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                tp,
                T_rows,
                C_cols,
                pool_page_rows,
                trow,
                kvh,
                kg,
                max_pages,
                D,
                k_row.data(),
                v_row.data(),
                ok);
          } else {
            pool_sdpa_read_row_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                tp,
                T_rows,
                C_cols,
                pool_page_rows,
                trow,
                kvh,
                kg,
                max_pages,
                D,
                k_row.data(),
                v_row.data(),
                ok);
          }
          if (!ok) {
            saw_nan = true;
            return;
          }
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<float>(qrow[d]) * k_row[static_cast<size_t>(d)];
          }
          const float s = dot * scale;
          if (std::isnan(s)) {
            saw_nan = true;
            return;
          }
          const float new_m = std::max(m, s);
          const float factor =
              std::isinf(m) && m < 0 ? 0.0f : std::exp(m - new_m);
          const float w = std::exp(s - new_m);
          l = l * factor + w;
          for (int d = 0; d < D; ++d) {
            acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * factor +
                w * v_row[static_cast<size_t>(d)];
          }
          m = new_m;
        };

        if (prow) {
          for (int pt = 0; pt < n_pages; ++pt) {
            const int64_t kt = static_cast<int64_t>(prow[pt]) * tile_c;
            if (kt < 0 || kt >= body_end) {
              continue;
            }
            for (int r = 0; r < tile_c; ++r) {
              attend_key(kt + r);
            }
          }
        } else {
          for (int64_t kg = row_start; kg <= std::min(lim, body_end - 1);
               ++kg) {
            attend_key(kg);
          }
        }

        if (sinks_ptr && !saw_nan) {
          const float sk = sinks_ptr[qh];
          const float new_m = std::max(m, sk);
          const float factor =
              std::isinf(m) && m < 0 ? 0.0f : std::exp(m - new_m);
          l = l * factor + std::exp(sk - new_m);
          for (int d = 0; d < D; ++d) {
            acc[static_cast<size_t>(d)] *= factor;
          }
          m = new_m;
        }

        T* orow = op + q_base * D;
        if (saw_nan) {
          const float nanf = std::numeric_limits<float>::quiet_NaN();
          for (int d = 0; d < D; ++d) {
            orow[d] = static_cast<T>(nanf);
          }
          if (lse_ptr) {
            lse_ptr[q_base] = nanf;
          }
        } else {
          for (int d = 0; d < D; ++d) {
            orow[d] = static_cast<T>(
                l == 0.0f ? 0.0f : acc[static_cast<size_t>(d)] / l);
          }
          if (lse_ptr) {
            lse_ptr[q_base] = l == 0.0f
                ? -std::numeric_limits<float>::infinity()
                : (std::log(l) + m);
          }
        }
      }
    }
  }
}

template <typename T>
void eval_fa_verify_pool_cpu_typed(
    const mx::array& q,
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const mx::array& table,
    const mx::array& params,
    const int32_t* starts_ptr,
    const int32_t* ends_ptr,
    const mx::array& stage_k,
    const mx::array& stage_v,
    PoolSDPAMode mode,
    int k_bits,
    int v_bits,
    int kvarn_tail_rows,
    bool kvarn_full_vis,
    int pool_page_rows,
    int n_kv_heads,
    int row_slot,
    int len_slot,
    int max_kv_len,
    float scale,
    int q_len,
    int window,
    mx::array& out,
    float* lse_ptr) {
  const int B = q.shape(0);
  const int n_q_groups = q.shape(1);
  const int q_chunks = n_q_groups / n_kv_heads;
  const int n_rows = q.shape(2);
  const int D = q.shape(3);
  const int64_t T_rows = table.shape(0);
  const int64_t C_cols = table.shape(1);
  const int32_t* tp = table.data<int32_t>();
  const int32_t* pp = params.data<int32_t>();
  const T* qp = q.data<T>();
  T* op = out.data<T>();
  const int64_t live_row0 = mode == PoolSDPAMode::KVarN
      ? static_cast<int64_t>(stage_k.shape(2) - KQ_KVARN_GROUP)
      : 0;
  const int64_t cap_tok = mode == PoolSDPAMode::KVarN
      ? (live_row0 + C_cols * pool_page_rows + (KQ_KVARN_GROUP - 1))
      : (C_cols * pool_page_rows);
  const int64_t max_tok = std::min<int64_t>(max_kv_len, cap_tok);

  std::vector<float> acc(static_cast<size_t>(D));
  std::vector<float> k_row(static_cast<size_t>(D));
  std::vector<float> v_row(static_cast<size_t>(D));
  for (int b = 0; b < B; ++b) {
    const int64_t trow = static_cast<int64_t>(pp[row_slot + b]);
    const int64_t raw_end = ends_ptr ? static_cast<int64_t>(ends_ptr[b])
                                     : static_cast<int64_t>(pp[len_slot + b]);
    const bool row_len_oob =
        trow < 0 || trow >= T_rows || raw_end < 0 || raw_end > max_tok;
    const int64_t Ne = row_len_oob ? 0 : raw_end;
    const int64_t body_end = mode == PoolSDPAMode::KVarN
        ? std::max<int64_t>(0, Ne - kvarn_tail_rows)
        : Ne;
    const int64_t sink_rows =
        mode == PoolSDPAMode::KVarN ? std::min<int64_t>(Ne, live_row0) : 0;
    const int64_t n_rec_keys = mode == PoolSDPAMode::KVarN
        ? std::max<int64_t>(0, (Ne - live_row0) / KQ_KVARN_GROUP) *
            KQ_KVARN_GROUP
        : 0;
    const int64_t k_lo_base = starts_ptr
        ? std::max<int64_t>(0, static_cast<int64_t>(starts_ptr[b]))
        : 0;
    const int64_t max_pages =
        ((mode == PoolSDPAMode::KVarN ? n_rec_keys : Ne) + pool_page_rows - 1) /
        pool_page_rows;

    for (int qg = 0; qg < n_q_groups; ++qg) {
      const int kvh = qg / q_chunks;
      for (int r = 0; r < n_rows; ++r) {
        const size_t q_base =
            ((static_cast<size_t>(b) * n_q_groups + qg) * n_rows + r);
        const T* qrow = qp + q_base * D;
        const int64_t q_pos = Ne - q_len + (r % q_len);
        const int64_t lim =
            (mode == PoolSDPAMode::KVarN && kvarn_full_vis) ? (Ne - 1) : q_pos;
        const int64_t lim_lo = window > 0
            ? std::max<int64_t>(k_lo_base, q_pos - window + 1)
            : k_lo_base;
        const int64_t hi = std::min<int64_t>(lim, body_end - 1);

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        bool saw_nan = row_len_oob;
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (int64_t kg = lim_lo; kg <= hi; ++kg) {
          bool ok = false;
          if (mode == PoolSDPAMode::KVarN) {
            pool_sdpa_read_row_kvarn_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                tp,
                T_rows,
                C_cols,
                pool_page_rows,
                stage_k,
                stage_v,
                b,
                trow,
                kvh,
                kg,
                sink_rows,
                n_rec_keys,
                live_row0,
                max_pages,
                D,
                k_bits,
                v_bits,
                k_row.data(),
                v_row.data(),
                ok);
          } else {
            pool_sdpa_read_row_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                tp,
                T_rows,
                C_cols,
                pool_page_rows,
                trow,
                kvh,
                kg,
                max_pages,
                D,
                k_row.data(),
                v_row.data(),
                ok);
          }
          if (!ok) {
            saw_nan = true;
            break;
          }
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<float>(qrow[d]) * k_row[static_cast<size_t>(d)];
          }
          const float s = dot * scale;
          if (std::isnan(s)) {
            saw_nan = true;
            break;
          }
          const float new_m = std::max(m, s);
          const float factor =
              std::isinf(m) && m < 0 ? 0.0f : std::exp(m - new_m);
          const float w = std::exp(s - new_m);
          l = l * factor + w;
          for (int d = 0; d < D; ++d) {
            acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * factor +
                w * v_row[static_cast<size_t>(d)];
          }
          m = new_m;
        }

        T* orow = op + q_base * D;
        if (saw_nan) {
          const float nanf = std::numeric_limits<float>::quiet_NaN();
          for (int d = 0; d < D; ++d) {
            orow[d] = static_cast<T>(nanf);
          }
          if (lse_ptr) {
            lse_ptr[q_base] = nanf;
          }
        } else {
          for (int d = 0; d < D; ++d) {
            orow[d] = static_cast<T>(
                l == 0.0f ? 0.0f : acc[static_cast<size_t>(d)] / l);
          }
          if (lse_ptr) {
            lse_ptr[q_base] = l == 0.0f
                ? -std::numeric_limits<float>::infinity()
                : (std::log(l) + m);
          }
        }
      }
    }
  }
}

} // namespace

void KQuantSDPAGQAPool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = has_kvarn_ ? "[mlx_kquant.sdpa_decode_gqa_kvarn_pool]"
                              : "[mlx_kquant.sdpa_decode_gqa_pool]";
  const PoolSDPAMode mode = has_kvarn_ ? PoolSDPAMode::KVarN
      : has_kv_q8_                     ? PoolSDPAMode::KvQ8
                                       : PoolSDPAMode::Dense;
  const size_t n_extents = extent_pages_.size();
  const auto& q = inputs[0];
  if (!q.flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const size_t min_align =
      mode == PoolSDPAMode::Dense ? 4 * q.itemsize() : size_t(16);
  for (size_t e = 0; e < n_extents; ++e) {
    kq_check_row_major(inputs[1 + e], std::string(op) + " slab");
    if (inputs[1 + e].offset() % min_align != 0) {
      if (mode == PoolSDPAMode::Dense) {
        throw std::invalid_argument(
            std::string(op) +
            " slab byte offset must be aligned to 4 * itemsize.");
      }
      throw std::invalid_argument(
          std::string(op) + " slab byte offset must be aligned to 16 bytes.");
    }
  }
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");

  outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
  if (return_lse_) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[1 + e]));
  }
  size_t opt_idx = 3 + n_extents;
  mx::array sinks_w = has_sinks_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array starts_w = has_starts_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array ends_w = has_ends_ ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
                               : mx::array::unsafe_weak_copy(q);
  mx::array pages_w = has_pages_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array stage_k_w = has_kvarn_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array stage_v_w = has_kvarn_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array q_w = mx::array::unsafe_weak_copy(q);
  mx::array table_w = mx::array::unsafe_weak_copy(table);
  mx::array params_w = mx::array::unsafe_weak_copy(params);
  mx::array out_w = mx::array::unsafe_weak_copy(outputs[0]);
  mx::array lse_w = return_lse_ ? mx::array::unsafe_weak_copy(outputs[1])
                                : mx::array::unsafe_weak_copy(outputs[0]);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  const int pool_page_rows = pool_page_rows_;
  const int n_kv_heads = n_kv_heads_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int max_kv_len = max_kv_len_;
  const float scale = scale_;
  const int tile_c = tile_c_;
  const bool has_sinks = has_sinks_;
  const bool has_starts = has_starts_;
  const bool has_ends = has_ends_;
  const bool has_pages = has_pages_;
  const bool return_lse = return_lse_;
  const int kvarn_k_bits = kvarn_k_bits_;
  const int kvarn_v_bits = kvarn_v_bits_;
  const int kvarn_tail_rows = kvarn_tail_rows_;
  const bool kvarn_full_vis = kvarn_full_vis_;

  encoder.dispatch([q = std::move(q_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    sinks = std::move(sinks_w),
                    starts = std::move(starts_w),
                    ends = std::move(ends_w),
                    pages = std::move(pages_w),
                    stage_k = std::move(stage_k_w),
                    stage_v = std::move(stage_v_w),
                    out = std::move(out_w),
                    lse = std::move(lse_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    mode,
                    kvarn_k_bits,
                    kvarn_v_bits,
                    kvarn_tail_rows,
                    kvarn_full_vis,
                    pool_page_rows,
                    n_kv_heads,
                    row_slot,
                    len_slot,
                    max_kv_len,
                    scale,
                    tile_c,
                    has_sinks,
                    has_starts,
                    has_ends,
                    has_pages,
                    return_lse]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const float* sinks_ptr = has_sinks ? sinks.data<float>() : nullptr;
    const int32_t* starts_ptr = has_starts ? starts.data<int32_t>() : nullptr;
    const int32_t* ends_ptr = has_ends ? ends.data<int32_t>() : nullptr;
    const int32_t* pages_ptr = has_pages ? pages.data<int32_t>() : nullptr;
    const int n_pages = has_pages ? pages.shape(2) : 0;
    float* lse_ptr = return_lse ? lse.data<float>() : nullptr;
    if (q.dtype() == mx::float16) {
      eval_gqa_pool_cpu_typed<mx::float16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          sinks_ptr,
          starts_ptr,
          ends_ptr,
          pages_ptr,
          stage_k,
          stage_v,
          mode,
          kvarn_k_bits,
          kvarn_v_bits,
          kvarn_tail_rows,
          kvarn_full_vis,
          n_pages,
          tile_c,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          out,
          lse_ptr);
    } else {
      eval_gqa_pool_cpu_typed<mx::bfloat16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          sinks_ptr,
          starts_ptr,
          ends_ptr,
          pages_ptr,
          stage_k,
          stage_v,
          mode,
          kvarn_k_bits,
          kvarn_v_bits,
          kvarn_tail_rows,
          kvarn_full_vis,
          n_pages,
          tile_c,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          out,
          lse_ptr);
    }
  });
}

std::vector<mx::Shape> KQuantSDPAGQAPool::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qs = inputs[0].shape();
  if (return_lse_) {
    return {qs, {qs[0], qs[1], qs[2]}};
  }
  return {qs};
}

bool KQuantSDPAGQAPool::is_equivalent(const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQuantSDPAGQAPool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ && n_kv_heads_ == o->n_kv_heads_ &&
      row_slot_ == o->row_slot_ && len_slot_ == o->len_slot_ &&
      max_kv_len_ == o->max_kv_len_ && scale_ == o->scale_ &&
      splits_ == o->splits_ && tile_c_ == o->tile_c_ &&
      has_sinks_ == o->has_sinks_ && has_starts_ == o->has_starts_ &&
      has_ends_ == o->has_ends_ && has_pages_ == o->has_pages_ &&
      return_lse_ == o->return_lse_ && has_kv_q8_ == o->has_kv_q8_ &&
      has_kvarn_ == o->has_kvarn_ && kvarn_k_bits_ == o->kvarn_k_bits_ &&
      kvarn_v_bits_ == o->kvarn_v_bits_ &&
      kvarn_tail_rows_ == o->kvarn_tail_rows_ &&
      kvarn_full_vis_ == o->kvarn_full_vis_;
}

void KQuantSDPAFAVerifyPool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = has_kvarn_ ? "[mlx_kquant.sdpa_fa_verify_kvarn_pool]"
                              : "[mlx_kquant.sdpa_fa_verify_pool]";
  const PoolSDPAMode mode =
      has_kvarn_ ? PoolSDPAMode::KVarN : PoolSDPAMode::Dense;
  const size_t n_extents = extent_pages_.size();
  const auto& q = inputs[0];
  if (!q.flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const size_t min_align =
      mode == PoolSDPAMode::Dense ? 4 * q.itemsize() : size_t(16);
  for (size_t e = 0; e < n_extents; ++e) {
    kq_check_row_major(inputs[1 + e], std::string(op) + " slab");
    if (inputs[1 + e].offset() % min_align != 0) {
      if (mode == PoolSDPAMode::Dense) {
        throw std::invalid_argument(
            std::string(op) +
            " slab byte offset must be aligned to 4 * itemsize.");
      }
      throw std::invalid_argument(
          std::string(op) + " slab byte offset must be aligned to 16 bytes.");
    }
  }
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");

  outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
  if (return_lse_) {
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[1 + e]));
  }
  size_t opt_idx = 3 + n_extents;
  mx::array starts_w = has_starts_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array ends_w = has_ends_ ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
                               : mx::array::unsafe_weak_copy(q);
  mx::array stage_k_w = has_kvarn_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array stage_v_w = has_kvarn_
      ? mx::array::unsafe_weak_copy(inputs[opt_idx++])
      : mx::array::unsafe_weak_copy(q);
  mx::array q_w = mx::array::unsafe_weak_copy(q);
  mx::array table_w = mx::array::unsafe_weak_copy(table);
  mx::array params_w = mx::array::unsafe_weak_copy(params);
  mx::array out_w = mx::array::unsafe_weak_copy(outputs[0]);
  mx::array lse_w = return_lse_ ? mx::array::unsafe_weak_copy(outputs[1])
                                : mx::array::unsafe_weak_copy(outputs[0]);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  const int pool_page_rows = pool_page_rows_;
  const int n_kv_heads = n_kv_heads_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int max_kv_len = max_kv_len_;
  const float scale = scale_;
  const int q_len = q_len_;
  const int window = window_;
  const bool has_starts = has_starts_;
  const bool has_ends = has_ends_;
  const bool return_lse = return_lse_;
  const int kvarn_k_bits = kvarn_k_bits_;
  const int kvarn_v_bits = kvarn_v_bits_;
  const int kvarn_tail_rows = kvarn_tail_rows_;
  const bool kvarn_full_vis = kvarn_full_vis_;

  encoder.dispatch([q = std::move(q_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    starts = std::move(starts_w),
                    ends = std::move(ends_w),
                    stage_k = std::move(stage_k_w),
                    stage_v = std::move(stage_v_w),
                    out = std::move(out_w),
                    lse = std::move(lse_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    mode,
                    kvarn_k_bits,
                    kvarn_v_bits,
                    kvarn_tail_rows,
                    kvarn_full_vis,
                    pool_page_rows,
                    n_kv_heads,
                    row_slot,
                    len_slot,
                    max_kv_len,
                    scale,
                    q_len,
                    window,
                    has_starts,
                    has_ends,
                    return_lse]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const int32_t* starts_ptr = has_starts ? starts.data<int32_t>() : nullptr;
    const int32_t* ends_ptr = has_ends ? ends.data<int32_t>() : nullptr;
    float* lse_ptr = return_lse ? lse.data<float>() : nullptr;
    if (q.dtype() == mx::float16) {
      eval_fa_verify_pool_cpu_typed<mx::float16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          starts_ptr,
          ends_ptr,
          stage_k,
          stage_v,
          mode,
          kvarn_k_bits,
          kvarn_v_bits,
          kvarn_tail_rows,
          kvarn_full_vis,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          q_len,
          window,
          out,
          lse_ptr);
    } else {
      eval_fa_verify_pool_cpu_typed<mx::bfloat16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          starts_ptr,
          ends_ptr,
          stage_k,
          stage_v,
          mode,
          kvarn_k_bits,
          kvarn_v_bits,
          kvarn_tail_rows,
          kvarn_full_vis,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          q_len,
          window,
          out,
          lse_ptr);
    }
  });
}

std::vector<mx::Shape> KQuantSDPAFAVerifyPool::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qs = inputs[0].shape();
  if (return_lse_) {
    return {qs, {qs[0], qs[1], qs[2]}};
  }
  return {qs};
}

bool KQuantSDPAFAVerifyPool::is_equivalent(const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQuantSDPAFAVerifyPool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ && n_kv_heads_ == o->n_kv_heads_ &&
      row_slot_ == o->row_slot_ && len_slot_ == o->len_slot_ &&
      max_kv_len_ == o->max_kv_len_ && scale_ == o->scale_ &&
      q_len_ == o->q_len_ && splits_ == o->splits_ &&
      has_starts_ == o->has_starts_ && has_ends_ == o->has_ends_ &&
      window_ == o->window_ && return_lse_ == o->return_lse_ &&
      has_kvarn_ == o->has_kvarn_ && kvarn_k_bits_ == o->kvarn_k_bits_ &&
      kvarn_v_bits_ == o->kvarn_v_bits_ &&
      kvarn_tail_rows_ == o->kvarn_tail_rows_ &&
      kvarn_full_vis_ == o->kvarn_full_vis_;
}

static std::vector<mx::array> sdpa_decode_gqa_pool_impl(
    bool return_lse,
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    const std::optional<mx::array>& pages,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_decode_gqa_pool] ";
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + "q must be 4-D [B, n_q_heads, qL, D].");
  }
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  if (B < 1) {
    throw std::invalid_argument(op + "batch size must be >= 1.");
  }
  if (n_q_heads < 1) {
    throw std::invalid_argument(op + "n_q_heads must be >= 1.");
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 64/128/256/512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (qL < 1 || qL > 4) {
    throw std::invalid_argument(
        op + "query length must be 1 (decode) to 4 (verify).");
  }
  if (pages.has_value() && qL != 1) {
    throw std::invalid_argument(op + "pages requires query length 1.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  if (sinks.has_value() && sinks->size() != static_cast<size_t>(n_q_heads)) {
    throw std::invalid_argument(op + "sinks must have n_q_heads elements.");
  }
  if (starts.has_value()) {
    if (starts->size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          op + "starts must have one element per batch row.");
    }
    if (starts->dtype() != mx::int32) {
      throw std::invalid_argument(op + "starts must be int32.");
    }
  }
  if (ends.has_value()) {
    if (ends->size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          op + "ends must have one element per batch row.");
    }
    if (ends->dtype() != mx::int32) {
      throw std::invalid_argument(op + "ends must be int32.");
    }
  }

  if (pool.streams.empty()) {
    throw std::invalid_argument(op + "pool must have at least 1 stream.");
  }
  const bool dense_kv_match = pool.streams.size() >= 2 &&
      pool.streams[0].tokens_per_row == 1 &&
      pool.streams[1].tokens_per_row == 1 &&
      pool.streams[0].heads == pool.streams[1].heads &&
      pool.streams[0].width == D && pool.streams[1].width == D &&
      pool.streams[0].dtype == dt && pool.streams[1].dtype == dt;
  const bool has_kv_q8 = (k_stream_idx == 0 && v_stream_idx == 1) &&
      pool.streams.size() == 6 && !dense_kv_match &&
      (pool.streams[0].dtype == mx::uint32 ||
       (pool.streams[3].dtype == mx::uint32 && pool.streams[3].width == D / 4 &&
        pool.streams[0].width != D && pool.streams[1].width != D));
  const PoolSDPAMode mode =
      has_kv_q8 ? PoolSDPAMode::KvQ8 : PoolSDPAMode::Dense;

  std::vector<int64_t> active_region_offsets;
  const int resolved_N = validate_sdpa_pool(
      pool,
      mode,
      B,
      D,
      dt,
      /*k_bits=*/0,
      /*v_bits=*/0,
      /*sink_cap=*/0,
      /*tail_rows=*/0,
      starts,
      ends,
      pages.has_value(),
      max_kv_len,
      qL,
      0,
      op,
      k_stream_idx,
      v_stream_idx,
      &active_region_offsets);
  const int n_kv_heads = pool.streams[has_kv_q8 ? 0 : k_stream_idx].heads;
  if (n_q_heads < n_kv_heads || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "n_q_heads must be a positive multiple of stream heads.");
  }
  const int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16) {
    throw std::invalid_argument(op + "gqa_factor must be <= 16.");
  }
  if (qL > 1 && gqa_factor * ((qL + 1) / 2) > 32) {
    throw std::invalid_argument(
        op + "gqa_factor * ceil(query length / 2) must be <= 32.");
  }
  const int default_tile = D <= 128 ? 32 : D == 256 ? 16 : 8;
  if (tile_c == 0) {
    tile_c = (D == 128 && qL == 1 && B == 1 && !has_kv_q8 && !pages.has_value())
        ? 16
        : default_tile;
  }
  const bool tile_ok = (D <= 128 && (tile_c == 32 || tile_c == 16)) ||
      (D == 256 && (tile_c == 16 || tile_c == 8 || tile_c == 4)) ||
      (D == 512 && tile_c == 8);
  if (!tile_ok) {
    throw std::invalid_argument(
        op + "tile_c not instantiated for this head_dim.");
  }
  if (qL > 1 && tile_c != default_tile) {
    throw std::invalid_argument(
        op + "query length > 1 needs tile_c " + std::to_string(default_tile) +
        " at this head_dim.");
  }
  if (pages.has_value()) {
    const bool ptile_ok = tile_c == default_tile || (D == 256 && tile_c == 4);
    if (!ptile_ok) {
      throw std::invalid_argument(
          op + "pages requires default tile_c (or 4 at head_dim 256).");
    }
    if (pages->dtype() != mx::int32 || pages->ndim() != 3 ||
        pages->shape(0) != B || pages->shape(1) != n_kv_heads ||
        pages->shape(2) < 1) {
      throw std::invalid_argument(
          op +
          "pages must be int32 [B, n_kv_heads, n_pages] with n_pages >= 1.");
    }
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 7);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  if (sinks.has_value()) {
    mx::array sk = mx::reshape(*sinks, {n_q_heads}, s);
    if (sk.dtype() != mx::float32) {
      sk = mx::astype(sk, mx::float32, s);
    }
    inputs.push_back(mx::contiguous(sk, false, s));
  }
  if (starts.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*starts, {B}, s), false, s));
  }
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*ends, {B}, s), false, s));
  }
  if (pages.has_value()) {
    inputs.push_back(mx::contiguous(*pages, false, s));
  }

  auto prim = std::make_shared<KQuantSDPAGQAPool>(
      s,
      pool.extent_pages,
      std::move(active_region_offsets),
      pool.pool_page_rows,
      n_kv_heads,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      splits,
      tile_c,
      sinks.has_value(),
      starts.has_value(),
      ends.has_value(),
      pages.has_value(),
      return_lse,
      has_kv_q8);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_decode_gqa_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    const std::optional<mx::array>& pages,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_pool_impl(
      false,
      std::move(q),
      pool,
      scale,
      sinks,
      splits,
      tile_c,
      starts,
      ends,
      pages,
      max_kv_len,
      k_stream_idx,
      v_stream_idx,
      s_)[0];
}

std::vector<mx::array> sdpa_decode_gqa_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    const std::optional<mx::array>& pages,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_pool_impl(
      true,
      std::move(q),
      pool,
      scale,
      sinks,
      splits,
      tile_c,
      starts,
      ends,
      pages,
      max_kv_len,
      k_stream_idx,
      v_stream_idx,
      s_);
}

static std::vector<mx::array> sdpa_fa_verify_pool_impl(
    bool return_lse,
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_fa_verify_pool] ";
  if (q.ndim() != 4) {
    throw std::invalid_argument(
        op + "q must be 4-D [B, n_kv_heads * q_chunks, n_rows, D].");
  }
  const int B = q.shape(0);
  const int n_q_groups = q.shape(1);
  const int n_rows = q.shape(2);
  const int D = q.shape(3);
  if (B < 1) {
    throw std::invalid_argument(op + "batch size must be >= 1.");
  }
  if (n_q_groups < 1) {
    throw std::invalid_argument(op + "q heads must be >= 1.");
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 64, 128, 256 or 512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  const int max_rows = D == 512 ? 32 : 64;
  if (q_len < 1 || q_len > max_rows) {
    throw std::invalid_argument(
        op + "q_len must be in [1, " + std::to_string(max_rows) +
        "] at head_dim " + std::to_string(D) + ".");
  }
  if (n_rows < q_len || n_rows > max_rows || n_rows % q_len != 0) {
    throw std::invalid_argument(
        op + "folded rows must be a multiple of q_len and <= " +
        std::to_string(max_rows) + " at head_dim " + std::to_string(D) + ".");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  if (window < 0) {
    throw std::invalid_argument(op + "window must be >= 0.");
  }
  for (const auto* b_opt : {&starts, &ends}) {
    if (!b_opt->has_value()) {
      continue;
    }
    if ((*b_opt)->dtype() != mx::int32 || (*b_opt)->ndim() != 1 ||
        (*b_opt)->shape(0) != B) {
      throw std::invalid_argument(op + "starts and ends must be int32 [B].");
    }
  }

  std::vector<int64_t> kv_region_offsets;
  const int resolved_N = validate_sdpa_pool(
      pool,
      PoolSDPAMode::Dense,
      B,
      D,
      dt,
      /*k_bits=*/0,
      /*v_bits=*/0,
      /*sink_cap=*/0,
      /*tail_rows=*/0,
      starts,
      ends,
      false,
      max_kv_len,
      q_len,
      window,
      op,
      k_stream_idx,
      v_stream_idx,
      &kv_region_offsets);
  const int n_kv_heads = pool.streams[k_stream_idx].heads;
  if (n_q_groups < n_kv_heads || n_q_groups % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "q heads must be a positive multiple of stream kv heads.");
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 5);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  if (starts.has_value()) {
    inputs.push_back(mx::contiguous(*starts, false, s));
  }
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(*ends, false, s));
  }

  auto prim = std::make_shared<KQuantSDPAFAVerifyPool>(
      s,
      pool.extent_pages,
      std::move(kv_region_offsets),
      pool.pool_page_rows,
      n_kv_heads,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      q_len,
      splits,
      starts.has_value(),
      ends.has_value(),
      window,
      return_lse);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_fa_verify_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_pool_impl(
      false,
      std::move(q),
      pool,
      scale,
      q_len,
      splits,
      starts,
      ends,
      window,
      max_kv_len,
      k_stream_idx,
      v_stream_idx,
      s_)[0];
}

std::vector<mx::array> sdpa_fa_verify_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    int q_len,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int max_kv_len,
    int k_stream_idx,
    int v_stream_idx,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_pool_impl(
      true,
      std::move(q),
      pool,
      scale,
      q_len,
      splits,
      starts,
      ends,
      window,
      max_kv_len,
      k_stream_idx,
      v_stream_idx,
      s_);
}

static std::vector<mx::array> sdpa_decode_gqa_kvarn_pool_impl(
    bool return_lse,
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_decode_gqa_kvarn_pool] ";
  for (int bits : {k_bits, v_bits}) {
    if (!kq_kvarn_bits_ok(bits)) {
      throw std::invalid_argument(
          op + "k_bits/v_bits must be one of 2/3/4/5/6/8, got " +
          std::to_string(bits) + ".");
    }
  }
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + "q must be 4-D [B, n_q_heads, qL, D].");
  }
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  if (B < 1) {
    throw std::invalid_argument(op + "batch size must be >= 1.");
  }
  if (n_q_heads < 1) {
    throw std::invalid_argument(op + "n_q_heads must be >= 1.");
  }
  if (D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 128, 256 or 512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (qL < 1 || qL > 4) {
    throw std::invalid_argument(
        op + "query length must be 1 (decode) to 4 (verify).");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  if (tail_rows < 0) {
    throw std::invalid_argument(op + "tail_rows must be >= 0.");
  }
  if (full_visibility && tail_rows < qL - 1) {
    throw std::invalid_argument(
        op + "full_visibility requires tail_rows >= query length - 1.");
  }
  for (const auto* a : {&stage_k, &stage_v}) {
    if (a->ndim() != 4 || a->dtype() != mx::float16 || a->shape(0) != B ||
        a->shape(3) != D) {
      throw std::invalid_argument(
          op + "stage must be float16 [B, n_kv_heads, S_rows, D].");
    }
  }
  const int stage_rows = stage_k.shape(2);
  if (stage_v.shape(2) != stage_rows || stage_rows < 2 * KQ_KVARN_GROUP ||
      stage_rows % KQ_KVARN_GROUP != 0) {
    throw std::invalid_argument(
        op +
        "stage rows must match across sides and be a multiple of 128 >= 256 "
        "(sink groups + live group).");
  }
  const int sink_cap = stage_rows - KQ_KVARN_GROUP;
  if (sinks.has_value() && sinks->size() != static_cast<size_t>(n_q_heads)) {
    throw std::invalid_argument(op + "sinks must have n_q_heads elements.");
  }
  if (starts.has_value()) {
    if (starts->size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          op + "starts must have one element per batch row.");
    }
    if (starts->dtype() != mx::int32) {
      throw std::invalid_argument(op + "starts must be int32.");
    }
  }
  if (ends.has_value()) {
    if (ends->size() != static_cast<size_t>(B)) {
      throw std::invalid_argument(
          op + "ends must have one element per batch row.");
    }
    if (ends->dtype() != mx::int32) {
      throw std::invalid_argument(op + "ends must be int32.");
    }
  }

  const int resolved_N = validate_sdpa_pool(
      pool,
      PoolSDPAMode::KVarN,
      B,
      D,
      dt,
      k_bits,
      v_bits,
      sink_cap,
      tail_rows,
      starts,
      ends,
      /*has_pages=*/false,
      max_kv_len,
      qL,
      0,
      op);
  const int n_kv_heads = pool.streams[0].heads;
  if (stage_k.shape(1) != n_kv_heads || stage_v.shape(1) != n_kv_heads) {
    throw std::invalid_argument(
        op + "stage kv heads must match pool stream heads.");
  }
  if (n_q_heads < n_kv_heads || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "n_q_heads must be a positive multiple of stream heads.");
  }
  const int gqa_factor = n_q_heads / n_kv_heads;
  if (gqa_factor > 16 || gqa_factor * ((qL + 1) / 2) > 32) {
    throw std::invalid_argument(
        op +
        "gqa_factor must be <= 16 with gqa_factor * ceil(query length / 2) "
        "<= 32.");
  }
  const int default_tile = D == 128 ? 32 : D == 256 ? 16 : 8;
  if (tile_c == 0) {
    tile_c = default_tile;
  }
  const bool tile_ok = (D == 128 && (tile_c == 32 || tile_c == 16)) ||
      (D == 256 && (tile_c == 16 || tile_c == 8)) || (D == 512 && tile_c == 8);
  if (!tile_ok) {
    throw std::invalid_argument(
        op +
        "tile_c must be 32 or 16 at head_dim 128, 16 or 8 at 256, and 8 at "
        "512 (0 picks the default).");
  }
  if (qL > 1 && tile_c != default_tile) {
    throw std::invalid_argument(
        op + "query length > 1 needs tile_c " + std::to_string(default_tile) +
        " at head_dim " + std::to_string(D) + " (0 picks it).");
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 8);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  if (sinks.has_value()) {
    mx::array sk = mx::reshape(*sinks, {n_q_heads}, s);
    if (sk.dtype() != mx::float32) {
      sk = mx::astype(sk, mx::float32, s);
    }
    inputs.push_back(mx::contiguous(sk, false, s));
  }
  if (starts.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*starts, {B}, s), false, s));
  }
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*ends, {B}, s), false, s));
  }
  inputs.push_back(std::move(stage_k));
  inputs.push_back(std::move(stage_v));

  auto prim = std::make_shared<KQuantSDPAGQAPool>(
      s,
      pool.extent_pages,
      pool.region_offsets,
      pool.pool_page_rows,
      n_kv_heads,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      splits,
      tile_c,
      sinks.has_value(),
      starts.has_value(),
      ends.has_value(),
      /*has_pages=*/false,
      return_lse,
      /*has_kv_q8=*/false,
      /*has_kvarn=*/true,
      k_bits,
      v_bits,
      tail_rows,
      full_visibility);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_decode_gqa_kvarn_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_kvarn_pool_impl(
      false,
      std::move(q),
      pool,
      std::move(stage_k),
      std::move(stage_v),
      scale,
      k_bits,
      v_bits,
      sinks,
      splits,
      tile_c,
      starts,
      ends,
      tail_rows,
      full_visibility,
      max_kv_len,
      s_)[0];
}

std::vector<mx::array> sdpa_decode_gqa_kvarn_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int k_bits,
    int v_bits,
    const std::optional<mx::array>& sinks,
    int splits,
    int tile_c,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  return sdpa_decode_gqa_kvarn_pool_impl(
      true,
      std::move(q),
      pool,
      std::move(stage_k),
      std::move(stage_v),
      scale,
      k_bits,
      v_bits,
      sinks,
      splits,
      tile_c,
      starts,
      ends,
      tail_rows,
      full_visibility,
      max_kv_len,
      s_);
}

static std::vector<mx::array> sdpa_fa_verify_kvarn_pool_impl(
    bool return_lse,
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int q_len,
    int k_bits,
    int v_bits,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_fa_verify_kvarn_pool] ";
  for (int bits : {k_bits, v_bits}) {
    if (!kq_kvarn_bits_ok(bits)) {
      throw std::invalid_argument(
          op + "k_bits/v_bits must be one of 2/3/4/5/6/8, got " +
          std::to_string(bits) + ".");
    }
  }
  if (q.ndim() != 4) {
    throw std::invalid_argument(
        op + "q must be 4-D [B, n_kv_heads * q_chunks, n_rows, D].");
  }
  const int B = q.shape(0);
  const int n_q_groups = q.shape(1);
  const int n_rows = q.shape(2);
  const int D = q.shape(3);
  if (B < 1) {
    throw std::invalid_argument(op + "batch size must be >= 1.");
  }
  if (n_q_groups < 1) {
    throw std::invalid_argument(op + "q heads must be >= 1.");
  }
  if (D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 128, 256 or 512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  const int max_rows = D == 512 ? 32 : 64;
  if (q_len < 1 || q_len > max_rows) {
    throw std::invalid_argument(
        op + "q_len must be in [1, " + std::to_string(max_rows) +
        "] at head_dim " + std::to_string(D) + ".");
  }
  if (n_rows < q_len || n_rows > max_rows || n_rows % q_len != 0) {
    throw std::invalid_argument(
        op + "folded rows must be a multiple of q_len and <= " +
        std::to_string(max_rows) + " at head_dim " + std::to_string(D) + ".");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  if (window < 0) {
    throw std::invalid_argument(op + "window must be >= 0.");
  }
  if (tail_rows < 0) {
    throw std::invalid_argument(op + "tail_rows must be >= 0.");
  }
  if (full_visibility && tail_rows < q_len - 1) {
    throw std::invalid_argument(
        op + "full_visibility requires tail_rows >= q_len - 1.");
  }
  for (const auto* a : {&stage_k, &stage_v}) {
    if (a->ndim() != 4 || a->dtype() != mx::float16 || a->shape(0) != B ||
        a->shape(3) != D) {
      throw std::invalid_argument(
          op + "stage must be float16 [B, n_kv_heads, S_rows, D].");
    }
  }
  const int stage_rows = stage_k.shape(2);
  if (stage_v.shape(2) != stage_rows || stage_rows < 2 * KQ_KVARN_GROUP ||
      stage_rows % KQ_KVARN_GROUP != 0) {
    throw std::invalid_argument(
        op +
        "stage rows must match across sides and be a multiple of 128 >= 256 "
        "(sink groups + live group).");
  }
  const int sink_cap = stage_rows - KQ_KVARN_GROUP;
  for (const auto* b_opt : {&starts, &ends}) {
    if (!b_opt->has_value()) {
      continue;
    }
    if ((*b_opt)->dtype() != mx::int32 || (*b_opt)->ndim() != 1 ||
        (*b_opt)->shape(0) != B) {
      throw std::invalid_argument(op + "starts and ends must be int32 [B].");
    }
  }

  const int resolved_N = validate_sdpa_pool(
      pool,
      PoolSDPAMode::KVarN,
      B,
      D,
      dt,
      k_bits,
      v_bits,
      sink_cap,
      tail_rows,
      starts,
      ends,
      /*has_pages=*/false,
      max_kv_len,
      q_len,
      window,
      op);
  const int n_kv_heads = pool.streams[0].heads;
  if (stage_k.shape(1) != n_kv_heads || stage_v.shape(1) != n_kv_heads) {
    throw std::invalid_argument(
        op + "stage kv heads must match pool stream heads.");
  }
  if (n_q_groups < n_kv_heads || n_q_groups % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "q heads must be a positive multiple of stream kv heads.");
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 7);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  if (starts.has_value()) {
    inputs.push_back(mx::contiguous(*starts, false, s));
  }
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(*ends, false, s));
  }
  inputs.push_back(std::move(stage_k));
  inputs.push_back(std::move(stage_v));

  auto prim = std::make_shared<KQuantSDPAFAVerifyPool>(
      s,
      pool.extent_pages,
      pool.region_offsets,
      pool.pool_page_rows,
      n_kv_heads,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      q_len,
      splits,
      starts.has_value(),
      ends.has_value(),
      window,
      return_lse,
      /*has_kvarn=*/true,
      k_bits,
      v_bits,
      tail_rows,
      full_visibility);
  auto out_shape = q.shape();
  if (return_lse) {
    mx::Shape lse_shape = {out_shape[0], out_shape[1], out_shape[2]};
    return mx::array::make_arrays(
        {std::move(out_shape), std::move(lse_shape)},
        {dt, mx::float32},
        std::move(prim),
        std::move(inputs));
  }
  return {
      mx::array(std::move(out_shape), dt, std::move(prim), std::move(inputs))};
}

mx::array sdpa_fa_verify_kvarn_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int q_len,
    int k_bits,
    int v_bits,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_kvarn_pool_impl(
      false,
      std::move(q),
      pool,
      std::move(stage_k),
      std::move(stage_v),
      scale,
      q_len,
      k_bits,
      v_bits,
      splits,
      starts,
      ends,
      window,
      tail_rows,
      full_visibility,
      max_kv_len,
      s_)[0];
}

std::vector<mx::array> sdpa_fa_verify_kvarn_pool_lse(
    mx::array q,
    const KVPoolRef& pool,
    mx::array stage_k,
    mx::array stage_v,
    float scale,
    int q_len,
    int k_bits,
    int v_bits,
    int splits,
    const std::optional<mx::array>& starts,
    const std::optional<mx::array>& ends,
    int window,
    int tail_rows,
    bool full_visibility,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  return sdpa_fa_verify_kvarn_pool_impl(
      true,
      std::move(q),
      pool,
      std::move(stage_k),
      std::move(stage_v),
      scale,
      q_len,
      k_bits,
      v_bits,
      splits,
      starts,
      ends,
      window,
      tail_rows,
      full_visibility,
      max_kv_len,
      s_);
}

namespace {

template <typename T>
void eval_paged_rows_pool_cpu_typed(
    const mx::array& q,
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const mx::array& table,
    const mx::array& params,
    const mx::array& pages,
    const int32_t* ends_ptr,
    int pool_page_rows,
    int n_kv_heads,
    int row_slot,
    int len_slot,
    int max_kv_len,
    float scale,
    int page_rows,
    bool tail_page,
    mx::array& out) {
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int gqa = n_q_heads / n_kv_heads;
  const int page_heads = pages.ndim() == 4 ? n_kv_heads : 1;
  const int n_pages = pages.shape(-1);
  const int64_t T_rows = table.shape(0);
  const int64_t C_cols = table.shape(1);
  const int32_t* table_p = table.data<int32_t>();
  const int32_t* params_p = params.data<int32_t>();
  const int32_t* pages_p = pages.data<int32_t>();
  const T* q_p = q.data<T>();
  T* out_p = out.data<T>();
  const int64_t max_tok = std::min<int64_t>(
      static_cast<int64_t>(max_kv_len), C_cols * pool_page_rows);
  const float nan_val = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> k_buf(D);
  std::vector<float> v_buf(D);
  std::vector<float> acc(static_cast<size_t>(gqa) * D);
  std::vector<float> max_s(gqa);
  std::vector<float> sum_e(gqa);
  std::vector<int64_t> uniq_pages;
  uniq_pages.reserve(static_cast<size_t>(n_pages) + 1);

  const int64_t NP =
      (static_cast<int64_t>(max_kv_len) + page_rows - 1) / page_rows;

  for (int b = 0; b < B; ++b) {
    const int64_t trow = static_cast<int64_t>(params_p[row_slot + b]);
    const bool trow_oob = trow < 0 || trow >= T_rows;
    for (int l = 0; l < qL; ++l) {
      const int64_t raw_end = static_cast<int64_t>(
          ends_ptr != nullptr ? ends_ptr[static_cast<int64_t>(b) * qL + l]
                              : params_p[len_slot + b]);
      const bool row_oob = trow_oob || raw_end < 0 || raw_end > max_tok;
      const int64_t end = row_oob ? 0 : raw_end;
      const int64_t max_pages =
          end > 0 ? (end + pool_page_rows - 1) / pool_page_rows : 0;
      const int64_t n_all = n_pages + (tail_page ? 1 : 0);
      const int64_t tail_pg = end / page_rows;

      for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
        if (row_oob) {
          for (int g = 0; g < gqa; ++g) {
            const int qh = kvh * gqa + g;
            T* op = out_p +
                ((static_cast<int64_t>(b) * n_q_heads + qh) * qL + l) * D;
            for (int d = 0; d < D; ++d) {
              op[d] = static_cast<T>(nan_val);
            }
          }
          continue;
        }
        const int ph = page_heads > 1 ? kvh : 0;
        const int32_t* plist = pages_p +
            ((static_cast<int64_t>(b) * page_heads + ph) * qL + l) * n_pages;

        uniq_pages.clear();
        for (int64_t pi = 0; pi < n_all; ++pi) {
          const int64_t pg =
              pi < n_pages ? static_cast<int64_t>(plist[pi]) : tail_pg;
          if (pg < 0 || pg >= NP || pg * page_rows >= end) {
            continue;
          }
          uniq_pages.push_back(pg);
        }
        std::sort(uniq_pages.begin(), uniq_pages.end());
        uniq_pages.erase(
            std::unique(uniq_pages.begin(), uniq_pages.end()),
            uniq_pages.end());

        std::fill(acc.begin(), acc.end(), 0.0f);
        std::fill(
            max_s.begin(),
            max_s.end(),
            -std::numeric_limits<float>::infinity());
        std::fill(sum_e.begin(), sum_e.end(), 0.0f);
        bool bad_page = false;

        for (size_t ui = 0; ui < uniq_pages.size() && !bad_page; ++ui) {
          const int64_t pg = uniq_pages[ui];
          const int64_t r0 = pg * page_rows;
          const int64_t r1 = std::min<int64_t>(r0 + page_rows, end);
          for (int64_t key_idx = r0; key_idx < r1; ++key_idx) {
            bool ok = false;
            pool_sdpa_read_row_cpu<T>(
                slab_ptrs,
                extent_pages,
                region_offsets,
                table_p,
                T_rows,
                C_cols,
                pool_page_rows,
                trow,
                kvh,
                key_idx,
                max_pages,
                D,
                k_buf.data(),
                v_buf.data(),
                ok);
            if (!ok) {
              bad_page = true;
              break;
            }
            for (int g = 0; g < gqa; ++g) {
              const int qh = kvh * gqa + g;
              const T* qp = q_p +
                  ((static_cast<int64_t>(b) * n_q_heads + qh) * qL + l) * D;
              float score = 0.0f;
              for (int d = 0; d < D; ++d) {
                score += static_cast<float>(qp[d]) * k_buf[d];
              }
              score *= scale;
              const float nm = std::max(max_s[g], score);
              const float factor =
                  sum_e[g] > 0.0f ? std::exp(max_s[g] - nm) : 0.0f;
              const float e = std::exp(score - nm);
              max_s[g] = nm;
              sum_e[g] = sum_e[g] * factor + e;
              float* ag = acc.data() + static_cast<size_t>(g) * D;
              for (int d = 0; d < D; ++d) {
                ag[d] = ag[d] * factor + e * v_buf[d];
              }
            }
          }
        }

        for (int g = 0; g < gqa; ++g) {
          const int qh = kvh * gqa + g;
          T* op =
              out_p + ((static_cast<int64_t>(b) * n_q_heads + qh) * qL + l) * D;
          if (bad_page) {
            for (int d = 0; d < D; ++d) {
              op[d] = static_cast<T>(nan_val);
            }
          } else {
            const float inv = sum_e[g] > 0.0f ? (1.0f / sum_e[g]) : 0.0f;
            const float* ag = acc.data() + static_cast<size_t>(g) * D;
            for (int d = 0; d < D; ++d) {
              op[d] = static_cast<T>(ag[d] * inv);
            }
          }
        }
      }
    }
  }
}

template <typename T>
void eval_fa_indexed_pool_cpu_typed(
    const mx::array& q,
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const mx::array& table,
    const mx::array& params,
    const mx::array& idx,
    const int32_t* ends_ptr,
    int pool_page_rows,
    int row_slot,
    int len_slot,
    int max_kv_len,
    float scale,
    mx::array& out) {
  const int n_heads = q.shape(1);
  const int n_queries = q.shape(2);
  const int D = q.shape(3);
  const int M = idx.shape(1);
  const int64_t T_rows = table.shape(0);
  const int64_t C_cols = table.shape(1);
  const int32_t* table_p = table.data<int32_t>();
  const int32_t* params_p = params.data<int32_t>();
  const int32_t* idx_p = idx.data<int32_t>();
  const T* q_p = q.data<T>();
  T* out_p = out.data<T>();
  const float nan_val = std::numeric_limits<float>::quiet_NaN();

  const int64_t trow = static_cast<int64_t>(params_p[row_slot]);
  const int64_t raw_end = static_cast<int64_t>(
      ends_ptr != nullptr ? ends_ptr[0] : params_p[len_slot]);
  const int64_t max_tok = std::min<int64_t>(
      static_cast<int64_t>(max_kv_len), C_cols * pool_page_rows);
  const bool row_oob =
      trow < 0 || trow >= T_rows || raw_end < 0 || raw_end > max_tok;
  if (row_oob) {
    const size_t total = out.size();
    for (size_t i = 0; i < total; ++i) {
      out_p[i] = static_cast<T>(nan_val);
    }
    return;
  }
  const int64_t kv_len = raw_end;
  const int64_t max_pages =
      kv_len > 0 ? (kv_len + pool_page_rows - 1) / pool_page_rows : 0;

  std::vector<float> k_buf(D);
  std::vector<float> v_buf(D);
  std::vector<float> acc(static_cast<size_t>(n_heads) * D);
  std::vector<float> max_s(n_heads);
  std::vector<float> sum_e(n_heads);

  for (int j = 0; j < n_queries; ++j) {
    const int32_t* idx_row = idx_p + static_cast<int64_t>(j) * M;
    std::fill(acc.begin(), acc.end(), 0.0f);
    std::fill(
        max_s.begin(), max_s.end(), -std::numeric_limits<float>::infinity());
    std::fill(sum_e.begin(), sum_e.end(), 0.0f);
    bool bad_page = false;

    for (int m = 0; m < M; ++m) {
      const int64_t r = static_cast<int64_t>(idx_row[m]);
      if (r < 0 || r >= kv_len) {
        continue;
      }
      bool ok = false;
      pool_sdpa_read_row_cpu<T>(
          slab_ptrs,
          extent_pages,
          region_offsets,
          table_p,
          T_rows,
          C_cols,
          pool_page_rows,
          trow,
          /*kv_head=*/0,
          r,
          max_pages,
          D,
          k_buf.data(),
          v_buf.data(),
          ok);
      if (!ok) {
        bad_page = true;
        break;
      }
      for (int h = 0; h < n_heads; ++h) {
        const T* qp = q_p + (static_cast<int64_t>(h) * n_queries + j) * D;
        float score = 0.0f;
        for (int d = 0; d < D; ++d) {
          score += static_cast<float>(qp[d]) * k_buf[d];
        }
        score *= scale;
        const float nm = std::max(max_s[h], score);
        const float factor = sum_e[h] > 0.0f ? std::exp(max_s[h] - nm) : 0.0f;
        const float e = std::exp(score - nm);
        max_s[h] = nm;
        sum_e[h] = sum_e[h] * factor + e;
        float* ah = acc.data() + static_cast<size_t>(h) * D;
        for (int d = 0; d < D; ++d) {
          ah[d] = ah[d] * factor + e * v_buf[d];
        }
      }
    }

    for (int h = 0; h < n_heads; ++h) {
      T* op = out_p + (static_cast<int64_t>(h) * n_queries + j) * D;
      if (bad_page) {
        for (int d = 0; d < D; ++d) {
          op[d] = static_cast<T>(nan_val);
        }
      } else {
        const float inv = sum_e[h] > 0.0f ? (1.0f / sum_e[h]) : 0.0f;
        const float* ah = acc.data() + static_cast<size_t>(h) * D;
        for (int d = 0; d < D; ++d) {
          op[d] = static_cast<T>(ah[d] * inv);
        }
      }
    }
  }
}

} // namespace

void KQuantSDPAPagedRowsPool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = "[mlx_kquant.sdpa_paged_rows_pool]";
  const size_t n_extents = extent_pages_.size();
  const auto& q = inputs[0];
  if (!q.flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const size_t min_align = 4 * q.itemsize();
  for (size_t e = 0; e < n_extents; ++e) {
    kq_check_row_major(inputs[1 + e], std::string(op) + " slab");
    if (inputs[1 + e].offset() % min_align != 0) {
      throw std::invalid_argument(
          std::string(op) +
          " slab byte offset must be aligned to 4 * itemsize.");
    }
  }
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  const auto& pages = inputs[3 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");
  kq_check_row_major(pages, std::string(op) + " pages");
  if (has_ends_) {
    kq_check_row_major(inputs[4 + n_extents], std::string(op) + " ends");
  }

  outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(outputs[0]);

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[1 + e]));
  }
  mx::array q_w = mx::array::unsafe_weak_copy(q);
  mx::array table_w = mx::array::unsafe_weak_copy(table);
  mx::array params_w = mx::array::unsafe_weak_copy(params);
  mx::array pages_w = mx::array::unsafe_weak_copy(pages);
  mx::array ends_w = has_ends_
      ? mx::array::unsafe_weak_copy(inputs[4 + n_extents])
      : mx::array::unsafe_weak_copy(q);
  mx::array out_w = mx::array::unsafe_weak_copy(outputs[0]);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  const int pool_page_rows = pool_page_rows_;
  const int n_kv_heads = n_kv_heads_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int max_kv_len = max_kv_len_;
  const float scale = scale_;
  const int page_rows = page_rows_;
  const bool tail_page = tail_page_;
  const bool has_ends = has_ends_;

  encoder.dispatch([q = std::move(q_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    pages = std::move(pages_w),
                    ends = std::move(ends_w),
                    out = std::move(out_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    pool_page_rows,
                    n_kv_heads,
                    row_slot,
                    len_slot,
                    max_kv_len,
                    scale,
                    page_rows,
                    tail_page,
                    has_ends]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const int32_t* ends_ptr = has_ends ? ends.data<int32_t>() : nullptr;
    if (q.dtype() == mx::float16) {
      eval_paged_rows_pool_cpu_typed<mx::float16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          pages,
          ends_ptr,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          page_rows,
          tail_page,
          out);
    } else {
      eval_paged_rows_pool_cpu_typed<mx::bfloat16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          pages,
          ends_ptr,
          pool_page_rows,
          n_kv_heads,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          page_rows,
          tail_page,
          out);
    }
  });
}

std::vector<mx::Shape> KQuantSDPAPagedRowsPool::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPAPagedRowsPool::is_equivalent(const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQuantSDPAPagedRowsPool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ && n_kv_heads_ == o->n_kv_heads_ &&
      row_slot_ == o->row_slot_ && len_slot_ == o->len_slot_ &&
      max_kv_len_ == o->max_kv_len_ && scale_ == o->scale_ &&
      splits_ == o->splits_ && page_rows_ == o->page_rows_ &&
      tail_page_ == o->tail_page_ && window_ == o->window_ &&
      has_ends_ == o->has_ends_;
}

mx::array sdpa_paged_rows_pool(
    mx::array q,
    const KVPoolRef& pool,
    float scale,
    mx::array pages,
    const std::optional<mx::array>& ends,
    int splits,
    int page_rows,
    bool tail_page,
    int window,
    int k_stream_idx,
    int v_stream_idx,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_paged_rows_pool] ";
  if (window < -1 || window > 32) {
    throw std::invalid_argument(op + "window must be in [-1, 32].");
  }
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + "q must be 4-D [B, n_q_heads, L, D].");
  }
  const int B = q.shape(0);
  const int n_q_heads = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  if (B < 1 || n_q_heads < 1 || L < 1) {
    throw std::invalid_argument(
        op + "q needs positive batch, heads, and query length.");
  }
  if (D != 64 && D != 128 && D != 256 && D != 512) {
    throw std::invalid_argument(
        op + "only head_dim 64/128/256/512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  const int tile = D <= 128 ? 32 : D == 256 ? 16 : 8;
  if (page_rows == 0) {
    page_rows = tile;
  }
  if (page_rows != tile && !(D == 256 && page_rows == 4)) {
    throw std::invalid_argument(
        op +
        "page_rows not instantiated for this head_dim (0 picks the default; "
        "4 is available at head_dim 256).");
  }
  if (ends.has_value()) {
    if (ends->dtype() != mx::int32 ||
        ends->size() != static_cast<size_t>(B) * L) {
      throw std::invalid_argument(op + "ends must be int32 [B, L].");
    }
  }

  std::vector<int64_t> kv_region_offsets;
  const int resolved_N = validate_sdpa_pool(
      pool,
      PoolSDPAMode::Dense,
      B,
      D,
      dt,
      /*k_bits=*/0,
      /*v_bits=*/0,
      /*sink_cap=*/0,
      /*tail_rows=*/0,
      std::nullopt,
      ends,
      /*has_pages=*/true,
      max_kv_len,
      L,
      0,
      op,
      k_stream_idx,
      v_stream_idx,
      &kv_region_offsets,
      /*ends_per_batch=*/L);
  const int n_kv_heads = pool.streams[k_stream_idx].heads;
  if (n_q_heads < n_kv_heads || n_q_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        op + "n_q_heads must be a positive multiple of stream heads.");
  }
  if (n_q_heads / n_kv_heads > 16) {
    throw std::invalid_argument(op + "gqa_factor must be <= 16.");
  }
  const bool per_head = pages.ndim() == 4;
  if (pages.dtype() != mx::int32 || (pages.ndim() != 3 && !per_head) ||
      pages.shape(0) != B || pages.shape(-2) != L || pages.shape(-1) < 1 ||
      (per_head && pages.shape(1) != n_kv_heads)) {
    throw std::invalid_argument(
        op +
        "pages must be int32 [B, L, n_pages] or [B, n_kv_heads, L, n_pages] "
        "with n_pages >= 1.");
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 5);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  inputs.push_back(mx::contiguous(pages, false, s));
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*ends, {B, L}, s), false, s));
  }

  auto prim = std::make_shared<KQuantSDPAPagedRowsPool>(
      s,
      pool.extent_pages,
      std::move(kv_region_offsets),
      pool.pool_page_rows,
      n_kv_heads,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      splits,
      page_rows,
      tail_page,
      window,
      ends.has_value());
  return mx::array(q.shape(), dt, std::move(prim), std::move(inputs));
}

void KQuantSDPAFAIndexedPool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const char* op = "[mlx_kquant.sdpa_fa_indexed_pool]";
  const size_t n_extents = extent_pages_.size();
  const auto& q = inputs[0];
  if (!q.flags().row_contiguous) {
    throw std::runtime_error(std::string(op) + " q must be row-contiguous.");
  }
  const size_t min_align = 4 * q.itemsize();
  for (size_t e = 0; e < n_extents; ++e) {
    kq_check_row_major(inputs[1 + e], std::string(op) + " slab");
    if (inputs[1 + e].offset() % min_align != 0) {
      throw std::invalid_argument(
          std::string(op) +
          " slab byte offset must be aligned to 4 * itemsize.");
    }
  }
  const auto& table = inputs[1 + n_extents];
  const auto& params = inputs[2 + n_extents];
  const auto& idx = inputs[3 + n_extents];
  kq_check_row_major(table, std::string(op) + " table");
  kq_check_row_major(params, std::string(op) + " params");
  kq_check_row_major(idx, std::string(op) + " idx");
  if (has_ends_) {
    kq_check_row_major(inputs[4 + n_extents], std::string(op) + " ends");
  }

  outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(outputs[0]);

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[1 + e]));
  }
  mx::array q_w = mx::array::unsafe_weak_copy(q);
  mx::array table_w = mx::array::unsafe_weak_copy(table);
  mx::array params_w = mx::array::unsafe_weak_copy(params);
  mx::array idx_w = mx::array::unsafe_weak_copy(idx);
  mx::array ends_w = has_ends_
      ? mx::array::unsafe_weak_copy(inputs[4 + n_extents])
      : mx::array::unsafe_weak_copy(q);
  mx::array out_w = mx::array::unsafe_weak_copy(outputs[0]);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  const int pool_page_rows = pool_page_rows_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int max_kv_len = max_kv_len_;
  const float scale = scale_;
  const bool has_ends = has_ends_;

  encoder.dispatch([q = std::move(q_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    idx = std::move(idx_w),
                    ends = std::move(ends_w),
                    out = std::move(out_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    pool_page_rows,
                    row_slot,
                    len_slot,
                    max_kv_len,
                    scale,
                    has_ends]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const int32_t* ends_ptr = has_ends ? ends.data<int32_t>() : nullptr;
    if (q.dtype() == mx::float16) {
      eval_fa_indexed_pool_cpu_typed<mx::float16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          idx,
          ends_ptr,
          pool_page_rows,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          out);
    } else {
      eval_fa_indexed_pool_cpu_typed<mx::bfloat16_t>(
          q,
          slab_ptrs,
          extent_pages,
          region_offsets,
          table,
          params,
          idx,
          ends_ptr,
          pool_page_rows,
          row_slot,
          len_slot,
          max_kv_len,
          scale,
          out);
    }
  });
}

std::vector<mx::Shape> KQuantSDPAFAIndexedPool::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

bool KQuantSDPAFAIndexedPool::is_equivalent(const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQuantSDPAFAIndexedPool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ && row_slot_ == o->row_slot_ &&
      len_slot_ == o->len_slot_ && max_kv_len_ == o->max_kv_len_ &&
      scale_ == o->scale_ && splits_ == o->splits_ && has_ends_ == o->has_ends_;
}

mx::array sdpa_fa_indexed_pool(
    mx::array q,
    const KVPoolRef& pool,
    mx::array idx,
    float scale,
    int splits,
    const std::optional<mx::array>& ends,
    int kv_stream_idx,
    int max_kv_len,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.sdpa_fa_indexed_pool] ";
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + "q must be 4-D [1, n_heads, Q, 512].");
  }
  if (q.shape(0) != 1 || q.shape(1) < 1 || q.shape(2) < 1) {
    throw std::invalid_argument(
        op + "batch size must be 1 with at least one head and one query.");
  }
  if (q.shape(3) != 512) {
    throw std::invalid_argument(op + "only head_dim 512 is supported.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + "q must be float16 or bfloat16.");
  }
  if (idx.ndim() != 2 || idx.dtype() != mx::int32 ||
      idx.shape(0) != q.shape(2) || idx.shape(1) < 1) {
    throw std::invalid_argument(
        op + "idx must be an int32 [Q, M] array with M >= 1.");
  }
  if (splits < 0 || splits > 128) {
    throw std::invalid_argument(op + "splits must be in [0, 128].");
  }
  if (ends.has_value()) {
    if (ends->dtype() != mx::int32 || ends->size() != 1) {
      throw std::invalid_argument(
          op + "ends must be an int32 array of size 1.");
    }
  }

  std::vector<int64_t> kv_region_offsets;
  const int resolved_N = validate_sdpa_pool(
      pool,
      PoolSDPAMode::Dense,
      /*B=*/1,
      /*D=*/512,
      dt,
      /*k_bits=*/0,
      /*v_bits=*/0,
      /*sink_cap=*/0,
      /*tail_rows=*/0,
      std::nullopt,
      ends,
      /*has_pages=*/true,
      max_kv_len,
      /*q_len=*/1,
      /*window=*/0,
      op,
      kv_stream_idx,
      kv_stream_idx,
      &kv_region_offsets);
  if (pool.streams[kv_stream_idx].heads != 1) {
    throw std::invalid_argument(
        op + "kv_stream_idx stream must carry exactly 1 head.");
  }

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 5);
  inputs.push_back(mx::contiguous(q, false, s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  inputs.push_back(mx::contiguous(idx, false, s));
  if (ends.has_value()) {
    inputs.push_back(mx::contiguous(mx::reshape(*ends, {1}, s), false, s));
  }

  auto prim = std::make_shared<KQuantSDPAFAIndexedPool>(
      s,
      pool.extent_pages,
      std::move(kv_region_offsets),
      pool.pool_page_rows,
      pool.row_slot,
      pool.len_slot,
      resolved_N,
      scale,
      splits,
      ends.has_value());
  return mx::array(q.shape(), dt, std::move(prim), std::move(inputs));
}

} // namespace mlx_kquant

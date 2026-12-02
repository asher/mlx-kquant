// KQDsaIndexerScores / KQDsaTopKIndices primitives: the DeepSeek-V4-Flash
// lightning indexer -- a steel GEMM producing per-(query, pooled-token)
// relevance scores (sum_h relu(q_h . k) * w_h) and a one-threadgroup-per-row
// 2-pass radix arg-select picking the top-k score columns. The selected
// indices feed dsa_sparse_attention's gathered-pooled tiles.
// Ported from omlx glm_moe_dsa dsa_indexer.cpp; the kq build fetches both
// kernels from the AOT metallib with function constants (300 causal,
// 301 weights-lh, 302 bucketed emission). Inference-only (no CPU eval).
// omlx is Apache-2.0: see mlx_kquant/licenses/omlx-LICENSE.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string

#include "mlx/ops.h" // astype, contiguous, result_type
#include "mlx/utils.h" // to_stream

#ifdef _METAL_
#include "../metal/mlx/backend/metal/kernels/kq_dsa_params.h"
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels/steel/gemm/params.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

#ifdef _METAL_

namespace {

// Tensor-op MMA arm of the indexer score GEMM (kq_dsa_indexer_mma.h).
// Default on tensor-op hardware; KQ_DISABLE_INDEXER_MMA=1 falls back to
// the simdgroup steel kernel without a rebuild (read per dispatch: the
// getenv cost is negligible on the prefill path).
bool kq_indexer_mma_enabled() {
  return kq_is_nax_available() &&
      kq_getenv("KQ_DISABLE_INDEXER_MMA") == nullptr;
}

constexpr int kq_indexer_mma_bm = 64;
constexpr int kq_indexer_mma_bn = 32;
constexpr int kq_indexer_mma_threads = 128;

} // namespace

void KQDsaIndexerScores::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  const auto& q = inputs[0];
  const auto& k = inputs[1];
  const auto& weights = inputs[2];
  auto& out = outputs[0];

  out.set_data(mx::allocator::malloc(out.nbytes()));

  // Head weights in fp32 take the _wf kernels.
  const std::string wf = weights.dtype() == mx::float32 ? "_wf" : "";
  // Row 0's causal offset: -1 stands for N - M at a ratio of 1.
  const int q_offset = (causal_ratio_ == 1 && causal_q_offset_ < 0)
      ? k.shape(2) - q.shape(2)
      : causal_q_offset_;

  if (kq_indexer_mma_enabled()) {
    const int B = q.shape(0);
    const int H = q.shape(1);
    const int M = q.shape(2);
    const int N = k.shape(2);

    bool do_causal = causal_;
    bool use_weights_lh = weights_lh_;
    mx::metal::MTLFCList func_consts = {
        {&do_causal, MTL::DataType::DataTypeBool, 310},
        {&use_weights_lh, MTL::DataType::DataTypeBool, 311},
    };

    const std::string kname =
        "kq_dsa_indexer_score_mma_" + kq_type_string(q.dtype()) + wf;
    const std::string hash_name = kname + "_causal_" + (do_causal ? 't' : 'n') +
        "_wlh_" + (use_weights_lh ? 't' : 'n');

    auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
    auto& ce = mx::metal::get_command_encoder(s);
    ce.set_compute_pipeline_state(kernel);

    ce.set_input_array(q, 0);
    ce.set_input_array(k, 1);
    ce.set_input_array(weights, 2);
    ce.set_output_array(out, 3);
    ce.set_bytes(M, 4);
    ce.set_bytes(N, 5);
    ce.set_bytes(H, 6);
    ce.set_bytes(unused_causal_prefix_topk_, 7);
    ce.set_bytes(skip_causal_future_store_, 8);
    ce.set_bytes(q_offset, 9);
    ce.set_bytes(causal_ratio_, 10);

    MTL::Size group_dims(kq_indexer_mma_threads, 1, 1);
    MTL::Size grid_dims(N / kq_indexer_mma_bn, M / kq_indexer_mma_bm, B);
    ce.dispatch_threadgroups(grid_dims, group_dims);
    return;
  }

  constexpr int bm = 64;
  constexpr int bn = 64;
  constexpr int bk = 16;
  constexpr int wm = 2;
  constexpr int wn = 2;

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int M = q.shape(2);
  const int N = k.shape(2);
  const int D = q.shape(3);
  const int tiles_m = (M + bm - 1) / bm;
  const int tiles_n = (N + bn - 1) / bn;

  mlx::steel::GEMMParams params{
      /* const int M = */ M,
      /* const int N = */ N,
      /* const int K = */ D,
      /* const int lda = */ D,
      /* const int ldb = */ D,
      /* const int ldd = */ N,
      /* const int tiles_n = */ tiles_n,
      /* const int tiles_m = */ tiles_m,
      /* const int64_t batch_stride_a = */ int64_t(H) * M * D,
      /* const int64_t batch_stride_b = */ int64_t(N) * D,
      /* const int64_t batch_stride_d = */ int64_t(M) * N,
      /* const int swizzle_log = */ 0,
      /* const int gemm_k_iterations_aligned = */ D / bk,
      /* const int batch_ndim = */ 1};

  bool do_causal = causal_;
  bool use_weights_lh = weights_lh_;
  mx::metal::MTLFCList func_consts = {
      {&do_causal, MTL::DataType::DataTypeBool, 300},
      {&use_weights_lh, MTL::DataType::DataTypeBool, 301},
  };

  const std::string kname = "kq_dsa_indexer_score_" +
      kq_type_string(q.dtype()) + "_bm64_bn64_bk16_wm2_wn2" + wf;
  const std::string hash_name = kname + "_causal_" + (do_causal ? 't' : 'n') +
      "_wlh_" + (use_weights_lh ? 't' : 'n');

  auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(weights, 2);
  ce.set_output_array(out, 3);
  // The struct's tail padding holds what was on the stack: pass a copy with
  // it zeroed, so a recording of the call sees the same bytes each time.
  std::array<uint8_t, sizeof(params)> pbytes{};
  std::memcpy(
      pbytes.data(),
      &params,
      offsetof(mlx::steel::GEMMParams, batch_ndim) + sizeof(int));
  ce.set_bytes(pbytes.data(), int(pbytes.size()), 4);
  ce.set_bytes(H, 5);
  ce.set_bytes(unused_causal_prefix_topk_, 6);
  ce.set_bytes(skip_causal_future_store_, 7);
  ce.set_bytes(q_offset, 8);
  ce.set_bytes(causal_ratio_, 9);

  MTL::Size group_dims(wm * wn * 32, 1, 1);
  MTL::Size grid_dims(tiles_n, tiles_m, B);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

void KQDsaIndexerScoresQ::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  const auto& qc = inputs[0];
  const auto& sq = inputs[1];
  const auto& kc = inputs[2];
  const auto& sk = inputs[3];
  const auto& weights = inputs[4];
  auto& out = outputs[0];

  if (!kq_is_nax_available()) {
    throw std::runtime_error(
        "[mlx_kquant.dsa_indexer_scores_q] requires tensor-op (NAX) "
        "hardware; use dsa_indexer_scores on the dequantized codes.");
  }

  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = qc.shape(0);
  const int H = qc.shape(1);
  const int M = qc.shape(2);
  const int N = kc.shape(2);

  bool do_causal = causal_;
  bool use_weights_lh = weights_lh_;
  mx::metal::MTLFCList func_consts = {
      {&do_causal, MTL::DataType::DataTypeBool, 310},
      {&use_weights_lh, MTL::DataType::DataTypeBool, 311},
  };

  const std::string kname =
      "kq_dsa_indexer_score_i8mx_" + kq_type_string(out.dtype());
  const std::string hash_name = kname + "_causal_" + (do_causal ? 't' : 'n') +
      "_wlh_" + (use_weights_lh ? 't' : 'n');

  auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  ce.set_input_array(qc, 0);
  ce.set_input_array(sq, 1);
  ce.set_input_array(kc, 2);
  ce.set_input_array(sk, 3);
  ce.set_input_array(weights, 4);
  ce.set_output_array(out, 5);
  ce.set_bytes(M, 6);
  ce.set_bytes(N, 7);
  ce.set_bytes(H, 8);
  ce.set_bytes(unused_causal_prefix_topk_, 9);
  ce.set_bytes(skip_causal_future_store_, 10);
  ce.set_bytes(causal_q_offset_ >= 0 ? causal_q_offset_ : N - M, 11);

  MTL::Size group_dims(kq_indexer_mma_threads, 1, 1);
  MTL::Size grid_dims(N / kq_indexer_mma_bn, M / kq_indexer_mma_bm, B);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

void KQDsaIndexerScoreDecode::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  // q and k are read as 8-wide vectors.
  const int align = 8 * static_cast<int>(inputs[0].itemsize());
  const mx::array q =
      kq_x_aligned_gpu(inputs[0], s, "dsa_indexer_score_decode q", align);
  // [B, P * D], the row-major key block. A batch is row-major from the
  // builder. One sequence comes through a reshape that can keep a view
  // with an element stride other than 1, which is copied here, as is a
  // view whose start or batch stride is off the vector alignment.
  const mx::array k =
      kq_strides_aligned_gpu(inputs[1], s, "dsa_indexer_score_decode k", align);
  const auto& weights = inputs[2];
  auto& out = outputs[0];

  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int QL = q.shape(2);
  const int P = k.shape(1) / q.shape(3);
  // The tail segment continues the key rows (k again and 0 rows without).
  const mx::array kt = tail_ ? kq_strides_aligned_gpu(
                                   inputs[cand_ ? 4 : 3],
                                   s,
                                   "dsa_indexer_score_decode keys_tail",
                                   align)
                             : k;
  const int PT = tail_ ? kt.shape(1) / q.shape(3) : 0;
  // Columns scored per query: the candidate list's width, else every row.
  const mx::array& cand = cand_ ? inputs[3] : q;
  const int NC = cand_ ? cand.shape(2) : P + PT;

  const bool wf = weights.dtype() == mx::float32;
  // 4 heads fill half a query tile, so 2 to 4 query rows go two to a tile
  // and share one read of the keys. KQ_DSA_SCORE_PAIR=0 keeps one row per
  // tile and one pass over the keys per row.
  const char* pair_env = kq_getenv("KQ_DSA_SCORE_PAIR");
  const bool pair =
      H == 4 && QL > 1 && !cand_ && !(pair_env && std::string(pair_env) == "0");
  const std::string kname = "kq_dsa_indexer_score_decode_" +
      (H == 64 && !wf ? std::string() : "h" + std::to_string(H) + "_") +
      std::string(wf ? "wf_" : "") + kq_type_string(q.dtype()) + "_ql" +
      std::to_string(QL) + (cand_ ? "_cand" : "") + (pair ? "_pair" : "");

  // Keys per threadgroup: a multiple of the kernel's SGS x 8 rows, at
  // least 128 and sized for about 512 threadgroups (the query staging
  // amortizes past 128; the plateau holds to 512 on M3 Max).
  // The candidate arm stages every block per simdgroup, so it runs 4
  // simdgroups to fit the threadgroup memory. Past the tuned core count
  // the floor is 64 and the threadgroups scale by cores / 40: on an
  // 80-core M5 Ultra 8 queries over 1024 keys took 27.4 us at 64 keys a
  // threadgroup against 41.0 at 128, and over 65536 keys 179.9 against
  // 198.1.
  const int sgs = cand_ ? 4 : 8;
  const int rows = sgs * 8;
  int kpt = std::max(128, (NC + 511) / 512);
  if (gpu_core_count() > kq_tuned_cores) {
    const int64_t fill = kq_fill_scaled(512);
    kpt = static_cast<int>(std::max<int64_t>(64, (NC + fill - 1) / fill));
  }
  kpt = (kpt + rows - 1) / rows * rows;

  auto kernel = kq_get_kernel(d, kname, kname, {});
  ce.set_compute_pipeline_state(kernel);

  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(weights, 2);
  ce.set_output_array(out, 3);
  ce.set_bytes(P, 4);
  if (param_slot_ >= 0) {
    ce.set_bytes(kq_param_value(inputs.back(), param_slot_), 5);
    // q_offset is a position: never negative.
    kq_param_site(5, 0, param_slot_, 1, 0, 0);
  } else {
    ce.set_bytes(q_offset_, 5);
  }
  ce.set_bytes(ratio_, 6);
  ce.set_bytes(kpt, 7);
  ce.set_input_array(cand, 8);
  ce.set_bytes(NC, 9);
  ce.set_input_array(kt, 10);
  ce.set_bytes(PT, 11);

  MTL::Size group_dims(32, sgs, 1);
  MTL::Size grid_dims((NC + kpt - 1) / kpt, 1, B);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

namespace {

// Threadgroups one row of the top-k select is split over: 1, 2, 4, 8 or
// 16. One threadgroup runs on one GPU core, so a long row in one
// threadgroup is bound by that core however few rows there are; split, the
// row costs three dispatches and uses the idle cores. 1 keeps the
// one-dispatch kernel: short rows, where the extra dispatches cost more
// than the scan, and many rows, which fill the cores without a split.
// Fitted with benchmarks/bench_dsa_topk_chunks.py. The 64 threadgroups past
// which rows of under 8000 keys a chunk halve scale with the core count
// (kq_fill_scaled): on an 80-core M5 Ultra 8 rows of 65536 keys took 16.4 us
// at 16 chunks against 19.9 at 8. KQ_DSA_TOPK_CHUNKS forces a count, rounded
// down to a power of two.
int kq_dsa_topk_chunks(int rows, int K) {
  constexpr int max_chunks = 16;
  if (const char* e = kq_getenv("KQ_DSA_TOPK_CHUNKS")) {
    const int v = std::atoi(e);
    if (v >= 1) {
      int g = 1;
      while (2 * g <= std::min(v, max_chunks)) {
        g *= 2;
      }
      return g;
    }
  }
  if (K < 12288 || rows > 128) {
    return 1;
  }
  int g = 1;
  while (g < max_chunks && K / (2 * g) >= 1024) {
    g *= 2;
  }
  const int64_t fill = kq_fill_scaled(64);
  while (g > 1 && rows * g > fill && K / g < 8000) {
    g /= 2;
  }
  return g;
}

} // namespace

void KQDsaTopKIndices::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  const auto& scores = inputs[0];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  constexpr int threads = 512;

  const int B = scores.shape(0);
  const int L = scores.shape(2);
  const int K = scores.shape(3);
  const int rows = B * L;
  const int chunks = kq_dsa_topk_chunks(rows, K);

  KQDsaTopKParams params{
      /* int rows = */ rows,
      /* int L = */ L,
      /* int K = */ K,
      /* int topk = */ topk_,
      /* bool causal_valid_prefix = */ causal_valid_prefix_};

  auto& ce = mx::metal::get_command_encoder(s);
  MTL::Size group_dims(threads, 1, 1);
  const std::string tail = kq_type_string(scores.dtype()) + "_c" +
      std::to_string(chunks) + "_t" + std::to_string(threads);

  if (chunks == 1) {
    const std::string kname = "kq_dsa_topk_indices_" +
        kq_type_string(scores.dtype()) + "_topk" + std::to_string(topk_) +
        "_t" + std::to_string(threads);

    bool bucketed = bucketed_;
    mx::metal::MTLFCList func_consts = {
        {&bucketed, MTL::DataType::DataTypeBool, 302},
    };
    const std::string hash_name = kname + "_bucketed_" + (bucketed ? 't' : 'n');

    auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(scores, 0);
    ce.set_output_array(out, 1);
    ce.set_bytes(params, 2);
    ce.dispatch_threadgroups(MTL::Size(rows, 1, 1), group_dims);
    return;
  }

  // Per-chunk histograms the three dispatches hand on. Every word a later
  // dispatch reads is written by the one before it.
  mx::array hist_hi({rows, chunks, 256}, mx::uint32, nullptr, {});
  mx::array hist_lo(
      {rows, chunks, KQ_DSA_TOPK_LO_STRIDE}, mx::uint32, nullptr, {});
  hist_hi.set_data(mx::allocator::malloc(hist_hi.nbytes()));
  hist_lo.set_data(mx::allocator::malloc(hist_lo.nbytes()));
  ce.add_temporary(hist_hi);
  ce.add_temporary(hist_lo);
  MTL::Size grid_dims(size_t(rows) * chunks, 1, 1);

  ce.set_compute_pipeline_state(
      kq_get_kernel(d, "kq_dsa_topk_hist_hi_" + tail));
  ce.set_input_array(scores, 0);
  ce.set_output_array(hist_hi, 1);
  ce.set_bytes(params, 2);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  ce.set_compute_pipeline_state(
      kq_get_kernel(d, "kq_dsa_topk_hist_lo_" + tail));
  ce.set_input_array(scores, 0);
  ce.set_input_array(hist_hi, 1);
  ce.set_output_array(hist_lo, 2);
  ce.set_bytes(params, 3);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  ce.set_compute_pipeline_state(kq_get_kernel(d, "kq_dsa_topk_emit_" + tail));
  ce.set_input_array(scores, 0);
  ce.set_input_array(hist_lo, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(params, 3);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

#else // !_METAL_

void KQDsaIndexerScores::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_scores] requires a Metal build.");
}

void KQDsaIndexerScoreDecode::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_score_decode] requires a Metal build.");
}

void KQDsaIndexerScoresQ::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_scores_q] requires a Metal build.");
}

void KQDsaTopKIndices::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_topk_indices] requires a Metal build.");
}

#endif

void KQDsaIndexerScores::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_scores] has no CPU implementation.");
}

void KQDsaTopKIndices::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_topk_indices] has no CPU implementation.");
}

void KQDsaIndexerScoreDecode::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_score_decode] has no CPU implementation.");
}

void KQDsaIndexerScoresQ::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_scores_q] has no CPU implementation.");
}

std::vector<mx::Shape> KQDsaIndexerScores::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  const auto& k = inputs[1];
  return {mx::Shape{q.shape(0), 1, q.shape(2), k.shape(2)}};
}

std::vector<mx::Shape> KQDsaTopKIndices::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& scores = inputs[0];
  return {mx::Shape{scores.shape(0), 1, scores.shape(2), topk_}};
}

bool KQDsaIndexerScores::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQDsaIndexerScores&>(other);
  return causal_ == o.causal_ && weights_lh_ == o.weights_lh_ &&
      unused_causal_prefix_topk_ == o.unused_causal_prefix_topk_ &&
      skip_causal_future_store_ == o.skip_causal_future_store_ &&
      causal_q_offset_ == o.causal_q_offset_ &&
      causal_ratio_ == o.causal_ratio_;
}

bool KQDsaTopKIndices::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQDsaTopKIndices&>(other);
  return topk_ == o.topk_ && bucketed_ == o.bucketed_ &&
      causal_valid_prefix_ == o.causal_valid_prefix_;
}

std::vector<mx::Shape> KQDsaIndexerScoresQ::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& qc = inputs[0];
  const auto& kc = inputs[2];
  return {mx::Shape{qc.shape(0), 1, qc.shape(2), kc.shape(2)}};
}

bool KQDsaIndexerScoresQ::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQDsaIndexerScoresQ&>(other);
  return causal_ == o.causal_ && weights_lh_ == o.weights_lh_ &&
      unused_causal_prefix_topk_ == o.unused_causal_prefix_topk_ &&
      skip_causal_future_store_ == o.skip_causal_future_store_ &&
      causal_q_offset_ == o.causal_q_offset_;
}

std::vector<mx::Shape> KQDsaIndexerScoreDecode::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  const auto& k = inputs[1];
  // k and the tail come flattened to [B, rows * D].
  const int D = q.shape(3);
  const int cols = cand_
      ? inputs[3].shape(2)
      : k.shape(1) / D + (tail_ ? inputs[3].shape(1) / D : 0);
  return {mx::Shape{q.shape(0), 1, q.shape(2), cols}};
}

bool KQDsaIndexerScoreDecode::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQDsaIndexerScoreDecode&>(other);
  return q_offset_ == o.q_offset_ && ratio_ == o.ratio_ && cand_ == o.cand_ &&
      tail_ == o.tail_ && param_slot_ == o.param_slot_;
}

mx::array dsa_indexer_score_decode(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    int q_offset,
    int ratio,
    const std::optional<mx::array>& cand,
    const std::optional<mx::array>& keys_tail,
    mx::StreamOrDevice s_,
    const std::optional<mx::array>& params,
    int q_offset_slot) {
  auto s = mx::to_stream(s_);

  if (params &&
      (params->dtype() != mx::int32 || params->ndim() != 1 ||
       q_offset_slot < 0 || q_offset_slot >= params->size())) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_score_decode] params must be an int32 "
        "vector holding q_offset_slot.");
  }
  // q_offset is read on the host when the call is encoded.
  if (params && !params->is_available()) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_score_decode] params must be evaluated.");
  }
  if (queries.ndim() != 4 || keys.ndim() != 3 || weights.ndim() != 3) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] expected q rank 4, keys "
        << "rank 3 and weights rank 3, got " << queries.shape() << ", "
        << keys.shape() << ", " << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  const int B = queries.shape(0);
  const int H = queries.shape(1);
  const int QL = queries.shape(2);
  if ((H != 64 && H != 32 && H != 16 && H != 4) || queries.shape(3) != 128) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] expected 4, 16, 32 or 64 "
        << "indexer heads of dim 128, got " << queries.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (QL < 1 || QL > 8) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] qL must be in [1, 8], got "
        << QL << " (use dsa_indexer_scores for prefill widths).";
    throw std::invalid_argument(msg.str());
  }
  if (keys.shape(0) != B || keys.shape(1) < 1 || keys.shape(2) != 128 ||
      weights.shape(0) != B || weights.shape(1) != QL ||
      weights.shape(2) != H) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] incompatible q, keys, "
        << "weights shapes: " << queries.shape() << ", " << keys.shape() << ", "
        << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (q_offset < 0 || ratio < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_score_decode] q_offset must be >= 0 and "
        "ratio >= 1.");
  }
  if (cand &&
      (cand->ndim() != 3 || cand->shape(0) != B || cand->shape(1) != QL ||
       cand->shape(2) < 1 ||
       (cand->dtype() != mx::int32 && cand->dtype() != mx::uint32))) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] cand must be int32 or "
        << "uint32 [B, qL, NC], got " << cand->shape() << " " << cand->dtype()
        << ".";
    throw std::invalid_argument(msg.str());
  }

  if (keys_tail &&
      (keys_tail->ndim() != 3 || keys_tail->shape(0) != B ||
       keys_tail->shape(1) < 1 || keys_tail->shape(2) != 128 ||
       keys_tail->dtype() != keys.dtype())) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] keys_tail must be [B, PT, "
        << "128] in the keys' dtype, got " << keys_tail->shape() << " "
        << keys_tail->dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  // fp32 head weights are read as fp32 (the wf kernel arm); anything else
  // follows the q/k dtype. Scores always emit in the q/k dtype.
  const bool weights_f32 = weights.dtype() == mx::float32;
  auto final_type = mx::result_type(std::vector<mx::array>{queries, keys});
  if (final_type != mx::float16 && final_type != mx::bfloat16) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] expected fp16 or bf16 "
        << "queries and keys, got " << final_type << ".";
    throw std::invalid_argument(msg.str());
  }

  // See dsa_indexer_scores: pre-eval flags are unreliable, contiguous is
  // a no-op at eval when the input already is. At B == 1 the keys go
  // through a reshape to [1, P * D] instead: a cache's prefix slice is a
  // row-contiguous view that Reshape keeps as a view at eval, while
  // Contiguous would copy it (its buffer is larger than the view).
  // Reshape keeps other views too, and the eval copies one whose rows
  // are not dense. The kernel steps batches by P * D, so a batch of
  // slices still needs the contiguous copy.
  auto q = mx::contiguous(mx::astype(queries, final_type, s), false, s);
  auto k = mx::reshape(
      mx::astype(keys, final_type, s),
      {keys.shape(0), keys.shape(1) * keys.shape(2)},
      s);
  if (keys.shape(0) > 1) {
    k = mx::contiguous(k, false, s);
  }
  auto w = mx::contiguous(
      mx::astype(weights, weights_f32 ? mx::float32 : final_type, s), false, s);

  const int tail_rows = keys_tail ? keys_tail->shape(1) : 0;
  mx::Shape out_shape{
      B, 1, QL, cand ? cand->shape(2) : keys.shape(1) + tail_rows};
  std::vector<mx::array> inputs = {std::move(q), std::move(k), std::move(w)};
  if (cand) {
    inputs.push_back(mx::contiguous(mx::astype(*cand, mx::int32, s), false, s));
  }
  if (keys_tail) {
    auto kt = mx::reshape(
        mx::astype(*keys_tail, final_type, s),
        {B, keys_tail->shape(1) * keys_tail->shape(2)},
        s);
    if (B > 1) {
      kt = mx::contiguous(kt, false, s);
    }
    inputs.push_back(std::move(kt));
  }
  if (params) {
    inputs.push_back(*params);
  }
  return mx::array(
      std::move(out_shape),
      final_type,
      std::make_shared<KQDsaIndexerScoreDecode>(
          s,
          q_offset,
          ratio,
          cand.has_value(),
          keys_tail.has_value(),
          params ? q_offset_slot : -1),
      std::move(inputs));
}

mx::array dsa_indexer_scores(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    bool causal,
    int unused_causal_prefix_topk,
    bool skip_causal_future_store,
    int causal_q_offset,
    int causal_ratio,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (queries.ndim() != 4 || keys.ndim() != 4 ||
      (weights.ndim() != 3 && weights.ndim() != 4)) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] expected q/k rank 4 and weights "
        << "rank 3 or 4, got " << queries.shape() << ", " << keys.shape()
        << ", " << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  const bool weights_lh = weights.ndim() == 3;
  bool weights_match = false;
  if (weights_lh) {
    weights_match = weights.shape(1) == queries.shape(2) &&
        weights.shape(2) == queries.shape(1);
  } else {
    weights_match = weights.shape(1) == queries.shape(1) &&
        weights.shape(2) == queries.shape(2) && weights.shape(3) == 1;
  }
  if (queries.shape(0) != keys.shape(0) ||
      queries.shape(0) != weights.shape(0) || !weights_match ||
      keys.shape(1) != 1 || queries.shape(3) != keys.shape(3)) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] incompatible q, k, weights "
        << "shapes: " << queries.shape() << ", " << keys.shape() << ", "
        << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if ((queries.shape(1) != 16 && queries.shape(1) != 32 &&
       queries.shape(1) != 64) ||
      queries.shape(3) != 128) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] expected 16, 32 or 64 indexer "
        << "heads of dim 128, got " << queries.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (queries.shape(2) % 64 != 0 || keys.shape(2) % 64 != 0 ||
      keys.shape(2) < 64) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] M and N must be positive "
        << "multiples of 64, got M " << queries.shape(2) << ", N "
        << keys.shape(2) << ".";
    throw std::invalid_argument(msg.str());
  }
  if (unused_causal_prefix_topk < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_scores] unused_causal_prefix_topk must be "
        "non-negative.");
  }
  if (causal_q_offset < -1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_scores] causal_q_offset must be -1 or "
        "non-negative.");
  }
  if (causal_ratio < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_scores] causal_ratio must be positive.");
  }

  // fp32 head weights stay fp32 and the scores take the type of q and k.
  const bool wf32 = weights.dtype() == mx::float32;
  auto final_type = wf32
      ? mx::result_type(std::vector<mx::array>{queries, keys})
      : mx::result_type(std::vector<mx::array>{queries, keys, weights});
  if (final_type != mx::float16 && final_type != mx::bfloat16) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] expected fp16 or bf16 inputs, "
        << "got " << final_type << ".";
    throw std::invalid_argument(msg.str());
  }

  // Unconditional contiguous: flags()/strides() on lazy graph arrays are
  // unreliable before eval (a broadcast input can read as row-contiguous),
  // and Contiguous no-op-donates at eval when the input already is.
  auto q = mx::contiguous(mx::astype(queries, final_type, s), false, s);
  auto k = mx::contiguous(mx::astype(keys, final_type, s), false, s);
  auto w = mx::contiguous(
      wf32 ? weights : mx::astype(weights, final_type, s), false, s);

  mx::Shape out_shape{q.shape(0), 1, q.shape(2), k.shape(2)};
  std::vector<mx::array> inputs = {std::move(q), std::move(k), std::move(w)};
  return mx::array(
      std::move(out_shape),
      final_type,
      std::make_shared<KQDsaIndexerScores>(
          s,
          causal,
          weights_lh,
          unused_causal_prefix_topk,
          skip_causal_future_store,
          causal_q_offset,
          causal_ratio),
      std::move(inputs));
}

mx::array dsa_indexer_scores_q(
    mx::array codes_q,
    mx::array scales_q,
    mx::array codes_k,
    mx::array scales_k,
    mx::array weights,
    bool causal,
    int unused_causal_prefix_topk,
    bool skip_causal_future_store,
    int causal_q_offset,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (codes_q.ndim() != 4 || codes_k.ndim() != 4 || scales_q.ndim() != 4 ||
      scales_k.ndim() != 4 || (weights.ndim() != 3 && weights.ndim() != 4)) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] expected codes/scales rank 4 "
        << "and weights rank 3 or 4, got " << codes_q.shape() << ", "
        << scales_q.shape() << ", " << codes_k.shape() << ", "
        << scales_k.shape() << ", " << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (codes_q.dtype() != mx::int8 || codes_k.dtype() != mx::int8 ||
      scales_q.dtype() != mx::float32 || scales_k.dtype() != mx::float32) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] expected int8 codes and "
        << "float32 scales (dsa_indexer_qat_quant wire form), got "
        << codes_q.dtype() << "/" << scales_q.dtype() << " and "
        << codes_k.dtype() << "/" << scales_k.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  const bool weights_lh = weights.ndim() == 3;
  bool weights_match = false;
  if (weights_lh) {
    weights_match = weights.shape(1) == codes_q.shape(2) &&
        weights.shape(2) == codes_q.shape(1);
  } else {
    weights_match = weights.shape(1) == codes_q.shape(1) &&
        weights.shape(2) == codes_q.shape(2) && weights.shape(3) == 1;
  }
  const int B = codes_q.shape(0);
  const int H = codes_q.shape(1);
  const int M = codes_q.shape(2);
  const int N = codes_k.shape(2);
  if (codes_k.shape(0) != B || weights.shape(0) != B || !weights_match ||
      codes_k.shape(1) != 1 || codes_q.shape(3) != 128 ||
      codes_k.shape(3) != 128 || scales_q.shape() != mx::Shape{B, H, M, 4} ||
      scales_k.shape() != mx::Shape{B, 1, N, 4}) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] incompatible codes, scales, "
        << "weights shapes: " << codes_q.shape() << ", " << scales_q.shape()
        << ", " << codes_k.shape() << ", " << scales_k.shape() << ", "
        << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (H != 32 && H != 64) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] expected 32 or 64 indexer "
        << "heads, got " << H << ".";
    throw std::invalid_argument(msg.str());
  }
  if (M % 64 != 0 || N % 64 != 0 || N < 64) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] M and N must be positive "
        << "multiples of 64, got M " << M << ", N " << N << ".";
    throw std::invalid_argument(msg.str());
  }
  if (unused_causal_prefix_topk < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_scores_q] unused_causal_prefix_topk must "
        "be non-negative.");
  }
  if (causal_q_offset < -1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_scores_q] causal_q_offset must be -1 or "
        "non-negative.");
  }
  if (weights.dtype() != mx::float16 && weights.dtype() != mx::bfloat16 &&
      weights.dtype() != mx::float32) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores_q] expected fp16/bf16/fp32 "
        << "weights, got " << weights.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  auto out_type = weights.dtype() == mx::bfloat16 ? mx::bfloat16 : mx::float16;

  // See dsa_indexer_scores: pre-eval flags are unreliable, contiguous is
  // a no-op at eval when the input already is. The kernel reads weights
  // as f32 regardless of layout.
  auto qc = mx::contiguous(codes_q, false, s);
  auto sq = mx::contiguous(scales_q, false, s);
  auto kc = mx::contiguous(codes_k, false, s);
  auto sk = mx::contiguous(scales_k, false, s);
  auto w = mx::contiguous(mx::astype(weights, mx::float32, s), false, s);

  mx::Shape out_shape{B, 1, M, N};
  std::vector<mx::array> inputs = {
      std::move(qc), std::move(sq), std::move(kc), std::move(sk), std::move(w)};
  return mx::array(
      std::move(out_shape),
      out_type,
      std::make_shared<KQDsaIndexerScoresQ>(
          s,
          causal,
          weights_lh,
          unused_causal_prefix_topk,
          skip_causal_future_store,
          causal_q_offset),
      std::move(inputs));
}

mx::array dsa_topk_indices(
    mx::array scores,
    int topk,
    bool bucketed,
    bool causal_valid_prefix,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (scores.ndim() != 4 || scores.shape(1) != 1) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_topk_indices] expected scores with shape "
        << "[B, 1, L, K], got " << scores.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (topk != 511 && topk != 512 && topk != 2048) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_topk_indices] topk must be 511, 512 or 2048, got "
        << topk << ".";
    throw std::invalid_argument(msg.str());
  }
  if (scores.shape(3) < topk) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_topk_indices] scores row length " << scores.shape(3)
        << " is smaller than topk " << topk << ".";
    throw std::invalid_argument(msg.str());
  }
  if (scores.dtype() != mx::float16 && scores.dtype() != mx::bfloat16) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_topk_indices] expected fp16 or bf16 scores, got "
        << scores.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  // See dsa_indexer_scores: pre-eval flags are unreliable, contiguous is
  // a no-op at eval when the input already is.
  auto sc = mx::contiguous(scores, false, s);

  mx::Shape out_shape{sc.shape(0), 1, sc.shape(2), topk};
  std::vector<mx::array> inputs = {std::move(sc)};
  return mx::array(
      std::move(out_shape),
      mx::uint32,
      std::make_shared<KQDsaTopKIndices>(
          s, topk, bucketed, causal_valid_prefix),
      std::move(inputs));
}

} // namespace mlx_kquant

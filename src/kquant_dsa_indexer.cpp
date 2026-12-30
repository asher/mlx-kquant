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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h" // astype, contiguous, result_type
#include "mlx/utils.h" // to_stream

#ifdef _METAL_
#include "../metal/mlx/backend/metal/kernels/kq_dsa_params.h"
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels/steel/gemm/params.h"
static_assert(
    sizeof(KQDsaTopKParams) == 20,
    "KQDsaTopKParams size must stay 20 bytes.");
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

// Dispatch one indexer score slab (NAX MMA or steel fallback).
// q: [B, H, M_pad, 128], k: [B, 1, k_batch_rows, 128], w: [B, M_pad, H] or
// [B, H, M_pad, 1], out: [B, 1, m_live, n_pad].
void dispatch_indexer_scores_slab(
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce,
    const mx::array& q,
    const mx::array& k,
    const mx::array& weights,
    mx::array& out,
    int m_live,
    int n_pad,
    int n_live,
    int col_offset,
    int k_batch_rows,
    int k_col_base,
    bool causal,
    bool weights_lh,
    int unused_causal_prefix_topk,
    bool skip_causal_future_store,
    int q_offset,
    int causal_ratio) {
  const std::string wf = weights.dtype() == mx::float32 ? "_wf" : "";
  const int B = q.shape(0);
  const int H = q.shape(1);
  const int M_pad = q.shape(2);

  if (kq_indexer_mma_enabled()) {
    bool do_causal = causal;
    bool use_weights_lh = weights_lh;
    mx::metal::MTLFCList func_consts = {
        {&do_causal, MTL::DataType::DataTypeBool, 310},
        {&use_weights_lh, MTL::DataType::DataTypeBool, 311},
    };

    const std::string kname =
        "kq_dsa_indexer_score_mma_" + kq_type_string(q.dtype()) + wf;
    const std::string hash_name = kname + "_causal_" + (do_causal ? 't' : 'n') +
        "_wlh_" + (use_weights_lh ? 't' : 'n');

    auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
    ce.set_compute_pipeline_state(kernel);

    ce.set_input_array(q, 0);
    ce.set_input_array(k, 1);
    ce.set_input_array(weights, 2);
    ce.set_output_array(out, 3);
    ce.set_bytes(M_pad, 4);
    ce.set_bytes(n_pad, 5);
    ce.set_bytes(H, 6);
    ce.set_bytes(unused_causal_prefix_topk, 7);
    ce.set_bytes(skip_causal_future_store, 8);
    ce.set_bytes(q_offset, 9);
    ce.set_bytes(causal_ratio, 10);
    ce.set_bytes(col_offset, 11);
    ce.set_bytes(n_live, 12);
    ce.set_bytes(m_live, 13);
    ce.set_bytes(k_batch_rows, 14);
    ce.set_bytes(k_col_base, 15);

    MTL::Size group_dims(kq_indexer_mma_threads, 1, 1);
    MTL::Size grid_dims(
        n_pad / kq_indexer_mma_bn,
        (m_live + kq_indexer_mma_bm - 1) / kq_indexer_mma_bm,
        B);
    ce.dispatch_threadgroups(grid_dims, group_dims);
    return;
  }

  constexpr int bm = 64;
  constexpr int bn = 64;
  constexpr int bk = 16;
  constexpr int wm = 2;
  constexpr int wn = 2;

  const int D = q.shape(3);
  const int tiles_m = (m_live + bm - 1) / bm;
  const int tiles_n = (n_pad + bn - 1) / bn;

  mlx::steel::GEMMParams params{
      /* const int M = */ M_pad,
      /* const int N = */ n_pad,
      /* const int K = */ D,
      /* const int lda = */ D,
      /* const int ldb = */ D,
      /* const int ldd = */ n_pad,
      /* const int tiles_n = */ tiles_n,
      /* const int tiles_m = */ tiles_m,
      /* const int64_t batch_stride_a = */ int64_t(H) * M_pad * D,
      /* const int64_t batch_stride_b = */ int64_t(k_batch_rows) * D,
      /* const int64_t batch_stride_d = */ int64_t(m_live) * n_pad,
      /* const int swizzle_log = */ 0,
      /* const int gemm_k_iterations_aligned = */ D / bk,
      /* const int batch_ndim = */ 1};

  bool do_causal = causal;
  bool use_weights_lh = weights_lh;
  mx::metal::MTLFCList func_consts = {
      {&do_causal, MTL::DataType::DataTypeBool, 300},
      {&use_weights_lh, MTL::DataType::DataTypeBool, 301},
  };

  const std::string kname = "kq_dsa_indexer_score_" +
      kq_type_string(q.dtype()) + "_bm64_bn64_bk16_wm2_wn2" + wf;
  const std::string hash_name = kname + "_causal_" + (do_causal ? 't' : 'n') +
      "_wlh_" + (use_weights_lh ? 't' : 'n');

  auto kernel = kq_get_kernel(d, kname, hash_name, func_consts);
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
  ce.set_bytes(unused_causal_prefix_topk, 6);
  ce.set_bytes(skip_causal_future_store, 7);
  ce.set_bytes(q_offset, 8);
  ce.set_bytes(causal_ratio, 9);
  ce.set_bytes(col_offset, 10);
  ce.set_bytes(n_live, 11);
  ce.set_bytes(m_live, 12);
  ce.set_bytes(k_batch_rows, 13);
  ce.set_bytes(k_col_base, 14);

  MTL::Size group_dims(wm * wn * 32, 1, 1);
  MTL::Size grid_dims(tiles_n, tiles_m, B);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

} // namespace

void KQDsaIndexerScores::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  const mx::array q =
      kq_x_aligned_gpu(inputs[0], s, "dsa_indexer_scores q", 16);
  const mx::array k =
      kq_x_aligned_gpu(inputs[1], s, "dsa_indexer_scores k", 16);
  const mx::array weights = kq_x_aligned_gpu(
      inputs[2],
      s,
      "dsa_indexer_scores weights",
      static_cast<int>(inputs[2].itemsize()));
  auto& out = outputs[0];

  out.set_data(mx::allocator::malloc(out.nbytes()));

  // Row 0's causal offset: -1 stands for N - M at a ratio of 1.
  const int q_offset = (causal_ratio_ == 1 && causal_q_offset_ < 0)
      ? k.shape(2) - q.shape(2)
      : causal_q_offset_;

  auto& ce = mx::metal::get_command_encoder(s);
  dispatch_indexer_scores_slab(
      d,
      ce,
      q,
      k,
      weights,
      out,
      q.shape(2),
      k.shape(2),
      k.shape(2),
      0,
      k.shape(2),
      0,
      causal_,
      weights_lh_,
      unused_causal_prefix_topk_,
      skip_causal_future_store_,
      q_offset,
      causal_ratio_);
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

  KQDsaTopKParams params{};
  params.rows = rows;
  params.L = L;
  params.K = K;
  params.topk = topk_;
  params.causal_valid_prefix = causal_valid_prefix_;
  params.nan_poison = 0;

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

namespace {

void dispatch_topk_select(
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce,
    const mx::array& scores,
    mx::array& out,
    int B,
    int L,
    int K,
    int topk,
    int64_t scores_byte_off = 0,
    int64_t out_byte_off = 0,
    bool force_single_chunk = false,
    bool nan_poison = false) {
  constexpr int threads = 512;
  const int rows = B * L;
  const int chunks = force_single_chunk ? 1 : kq_dsa_topk_chunks(rows, K);

  KQDsaTopKParams params{};
  params.rows = rows;
  params.L = L;
  params.K = K;
  params.topk = topk;
  params.causal_valid_prefix = false;
  params.nan_poison = nan_poison ? 1 : 0;

  MTL::Size group_dims(threads, 1, 1);
  const std::string tail = kq_type_string(scores.dtype()) + "_c" +
      std::to_string(chunks) + "_t" + std::to_string(threads);

  if (chunks == 1) {
    const std::string kname = "kq_dsa_topk_indices_" +
        kq_type_string(scores.dtype()) + "_topk" + std::to_string(topk) + "_t" +
        std::to_string(threads);
    bool bucketed = true;
    mx::metal::MTLFCList func_consts = {
        {&bucketed, MTL::DataType::DataTypeBool, 302},
    };
    auto kernel = kq_get_kernel(d, kname, kname + "_bucketed_t", func_consts);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(scores, 0, scores_byte_off);
    ce.set_output_array(out, 1, out_byte_off);
    ce.set_bytes(params, 2);
    ce.dispatch_threadgroups(MTL::Size(rows, 1, 1), group_dims);
    return;
  }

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
  ce.set_input_array(scores, 0, scores_byte_off);
  ce.set_output_array(hist_hi, 1);
  ce.set_bytes(params, 2);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  ce.set_compute_pipeline_state(
      kq_get_kernel(d, "kq_dsa_topk_hist_lo_" + tail));
  ce.set_input_array(scores, 0, scores_byte_off);
  ce.set_input_array(hist_hi, 1);
  ce.set_output_array(hist_lo, 2);
  ce.set_bytes(params, 3);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  ce.set_compute_pipeline_state(kq_get_kernel(d, "kq_dsa_topk_emit_" + tail));
  ce.set_input_array(scores, 0, scores_byte_off);
  ce.set_input_array(hist_lo, 1);
  ce.set_output_array(out, 2, out_byte_off);
  ce.set_bytes(params, 3);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

} // namespace

void KQDsaIndexerTopK::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  const mx::array q = kq_x_aligned_gpu(inputs[0], s, "dsa_indexer_topk q", 16);
  const mx::array k = kq_x_aligned_gpu(inputs[1], s, "dsa_indexer_topk k", 16);
  const mx::array weights = kq_x_aligned_gpu(
      inputs[2],
      s,
      "dsa_indexer_topk weights",
      static_cast<int>(inputs[2].itemsize()));
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = q.shape(0);
  const int M = m_live_;
  const int N = k.shape(2);
  const int rows = B * M;

  const int q_offset =
      (causal_ratio_ == 1 && causal_q_offset_ < 0) ? N - M : causal_q_offset_;

  // Causal upper bound on visible key columns across all queries in this call.
  int n_eff = N;
  if (causal_) {
    const int64_t max_qpos = int64_t(q_offset) + M;
    const int64_t max_seen = max_qpos <= 0 ? 0 : (max_qpos / causal_ratio_);
    n_eff = static_cast<int>(
        std::min<int64_t>(N, std::max<int64_t>(topk_, max_seen)));
  }

  // Pick slab width (multiple of 64, >= max(1024, topk_)).
  int64_t slab64 = slab_cols_;
  if (slab64 <= 0) {
    constexpr int64_t kBudgetBytes = 128LL * 1024 * 1024;
    const int64_t by_mem =
        kBudgetBytes / std::max<int64_t>(1, int64_t(rows) * 2);
    slab64 = std::min<int64_t>(16384, (by_mem / 64) * 64);
  }
  slab64 = std::min<int64_t>(slab64, n_eff);
  slab64 = ((slab64 + 63) / 64) * 64;
  const int slab =
      static_cast<int>(std::max<int64_t>(slab64, std::max(1024, topk_)));

  const bool single_slab = n_eff <= slab;
  const int first_pad =
      std::max(topk_, ((std::min(n_eff, slab) + 63) / 64) * 64);

  // One reusable score scratch buffer sized for the widest slab.
  mx::array slab_scores({B, 1, M, first_pad}, q.dtype(), nullptr, {});
  slab_scores.set_data(mx::allocator::malloc(slab_scores.nbytes()));
  ce.add_temporary(slab_scores);

  auto pad_k_slab = [&](int col0, int n_live, int n_pad) -> mx::array {
    mx::array kp({B, 1, n_pad, 128}, k.dtype(), nullptr, {});
    kp.set_data(mx::allocator::malloc(kp.nbytes()));
    ce.add_temporary(kp);
    auto pk = kq_get_kernel(d, "kq_dsa_copy_pad_k");
    ce.set_compute_pipeline_state(pk);
    ce.set_input_array(k, 0);
    ce.set_output_array(kp, 1);
    ce.set_bytes(N, 2);
    ce.set_bytes(col0, 3);
    ce.set_bytes(n_live, 4);
    ce.set_bytes(n_pad, 5);
    const size_t gx = size_t(n_pad) * 16;
    const size_t tgx =
        std::min<size_t>({gx, 256, pk->maxTotalThreadsPerThreadgroup()});
    ce.dispatch_threads(MTL::Size(gx, B, 1), MTL::Size(tgx, 1, 1));
    return kp;
  };

  if (single_slab) {
    const bool direct_k = first_pad <= N;
    const mx::array k_use = direct_k ? k : pad_k_slab(0, n_eff, first_pad);
    dispatch_indexer_scores_slab(
        d,
        ce,
        q,
        k_use,
        weights,
        slab_scores,
        M,
        first_pad,
        n_eff,
        0,
        direct_k ? N : first_pad,
        0,
        causal_,
        weights_lh_,
        0,
        false,
        q_offset,
        causal_ratio_);
    dispatch_topk_select(d, ce, slab_scores, out, B, M, first_pad, topk_);
    return;
  }

  // Multi-slab online top-k: reuse slab_scores, slab_idx and best_keys across
  // all slabs; out holds the running global top-k indices directly.
  mx::array slab_idx({B, 1, M, topk_}, mx::uint32, nullptr, {});
  mx::array best_keys({B, M, topk_}, mx::uint16, nullptr, {});
  slab_idx.set_data(mx::allocator::malloc(slab_idx.nbytes()));
  best_keys.set_data(mx::allocator::malloc(best_keys.nbytes()));
  ce.add_temporary(slab_idx);
  ce.add_temporary(best_keys);

  const std::string merge_name =
      "kq_dsa_topk_merge_topk" + std::to_string(topk_);
  auto merge_k = kq_get_kernel(d, merge_name);
  const int merge_threads = topk_ == 2048 ? 512 : 256;
  if (size_t(merge_threads) > merge_k->maxTotalThreadsPerThreadgroup()) {
    throw std::runtime_error(
        "[mlx_kquant.dsa_indexer_topk] merge threadgroup " +
        std::to_string(merge_threads) + " exceeds pipeline limit " +
        std::to_string(merge_k->maxTotalThreadsPerThreadgroup()) + ".");
  }

  for (int col0 = 0; col0 < n_eff; col0 += slab) {
    const int n_live = std::min(slab, n_eff - col0);
    const int n_pad = std::max(topk_, ((n_live + 63) / 64) * 64);
    const bool direct_k = col0 + n_pad <= N;
    const mx::array k_use = direct_k ? k : pad_k_slab(col0, n_live, n_pad);

    dispatch_indexer_scores_slab(
        d,
        ce,
        q,
        k_use,
        weights,
        slab_scores,
        M,
        n_pad,
        n_live,
        col0,
        direct_k ? N : n_pad,
        direct_k ? col0 : 0,
        causal_,
        weights_lh_,
        0,
        false,
        q_offset,
        causal_ratio_);

    dispatch_topk_select(d, ce, slab_scores, slab_idx, B, M, n_pad, topk_);

    const bool is_init = (col0 == 0);
    ce.set_compute_pipeline_state(merge_k);
    ce.set_input_array(slab_scores, 0);
    ce.set_input_array(slab_idx, 1);
    ce.set_output_array(best_keys, 2);
    ce.set_output_array(out, 3);
    ce.set_bytes(rows, 4);
    ce.set_bytes(n_pad, 5);
    ce.set_bytes(col0, 6);
    ce.set_bytes(n_live, 7);
    ce.set_bytes(is_init, 8);
    ce.dispatch_threadgroups(
        MTL::Size(rows, 1, 1), MTL::Size(merge_threads, 1, 1));
  }
}

void KQQsaBatchSparseSelect::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  const int align = 8 * static_cast<int>(inputs[0].itemsize());
  const mx::array q =
      kq_x_aligned_gpu(inputs[0], s, "qsa_batch_sparse_select q", align);
  const auto& weights = inputs[1];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int QL = q.shape(2);
  const int itemsize = static_cast<int>(q.itemsize());
  const int w_itemsize = static_cast<int>(weights.itemsize());

  std::vector<mx::array> bbs;
  std::vector<mx::array> bts;
  std::vector<int> ps(B);
  std::vector<int> pts(B);
  std::vector<int64_t> score_byte_off(B);
  bbs.reserve(B);
  bts.reserve(B);

  int64_t total_score_elems = 0;
  for (int b = 0; b < B; ++b) {
    const auto& bb_in = inputs[2 + b];
    const auto& bt_in = inputs[2 + B + b];
    ps[b] = bb_in.shape(1);
    pts[b] = bt_in.shape(1);
    bbs.push_back(
        ps[b] > 0
            ? kq_x_aligned_gpu(bb_in, s, "qsa_batch_sparse_select bb", align)
            : bb_in);
    bts.push_back(
        pts[b] > 0
            ? kq_x_aligned_gpu(bt_in, s, "qsa_batch_sparse_select bt", align)
            : bt_in);
    score_byte_off[b] = total_score_elems * itemsize;
    const int64_t elems = int64_t(QL) * (int64_t(ps[b]) + pts[b]);
    total_score_elems += ((elems + 7) / 8) * 8;
  }

  if (total_score_elems / 8 > std::numeric_limits<int>::max()) {
    throw std::overflow_error(
        "[mlx_kquant.qsa_batch_sparse_select] scratch score buffer exceeds "
        "int32 shape limit.");
  }
  mx::array scores_buf(
      {static_cast<int>(total_score_elems / 8), 8}, q.dtype(), nullptr, {});
  scores_buf.set_data(mx::allocator::malloc(scores_buf.nbytes()));
  ce.add_temporary(scores_buf);

  const bool wf = weights.dtype() == mx::float32;
  const char* pair_env = kq_getenv("KQ_DSA_SCORE_PAIR");
  const bool pair =
      H == 4 && QL > 1 && !(pair_env && std::string(pair_env) == "0");
  const std::string score_kname = "kq_dsa_indexer_score_decode_" +
      (H == 64 && !wf ? std::string() : "h" + std::to_string(H) + "_") +
      std::string(wf ? "wf_" : "") + kq_type_string(q.dtype()) + "_ql" +
      std::to_string(QL) + (pair ? "_pair" : "");
  auto score_kernel = kq_get_kernel(d, score_kname, score_kname, {});
  constexpr int sgs = 8;
  constexpr int rows_per_tg = sgs * 8;
  const int64_t fill_per_row =
      std::max<int64_t>(1, kq_fill_scaled(512) / std::max(1, B));

  // Phase 1: score all B rows concurrently against their independent caches.
  {
    auto cc = ce.start_concurrent();
    for (int b = 0; b < B; ++b) {
      const int P = ps[b];
      const int PT = pts[b];
      const int PA = P + PT;
      const mx::array& k_use = P > 0 ? bbs[b] : bts[b];
      const mx::array& kt_use = (P > 0 && PT > 0) ? bts[b] : k_use;
      const int P_arg = P > 0 ? P : PT;
      const int PT_arg = P > 0 ? PT : 0;

      int kpt = static_cast<int>(std::max<int64_t>(
          gpu_core_count() > kq_tuned_cores ? 64 : 128,
          (PA + fill_per_row - 1) / fill_per_row));
      kpt = ((kpt + rows_per_tg - 1) / rows_per_tg) * rows_per_tg;

      ce.set_compute_pipeline_state(score_kernel);
      ce.set_input_array(q, 0, int64_t(b) * H * QL * 128 * itemsize);
      ce.set_input_array(k_use, 1);
      ce.set_input_array(weights, 2, int64_t(b) * QL * H * w_itemsize);
      ce.set_output_array(scores_buf, 3, score_byte_off[b]);
      ce.set_bytes(P_arg, 4);
      ce.set_bytes(q_offsets_[b], 5);
      ce.set_bytes(ratio_, 6);
      ce.set_bytes(kpt, 7);
      ce.set_input_array(q, 8);
      ce.set_bytes(PA, 9);
      ce.set_input_array(kt_use, 10);
      ce.set_bytes(PT_arg, 11);
      ce.dispatch_threadgroups(
          MTL::Size((PA + kpt - 1) / kpt, 1, 1), MTL::Size(32, sgs, 1));
    }
  }

  // Phase 2: radix top-k over all B rows concurrently. Split-chunk rows scale
  // chunks to fill the GPU (kq_dsa_topk_chunks(B * QL, PA)) and execute their
  // three radix phases concurrently across all split rows so wide deep batches
  // (e.g. B=8..16 at 128k..256k context) saturate all cores in 3 passes.
  constexpr int topk_threads = 512;
  const MTL::Size topk_group(topk_threads, 1, 1);
  struct SplitRow {
    int b;
    int PA;
    int chunks;
    int64_t hi_off;
    int64_t lo_off;
  };
  std::vector<int> single_rows;
  std::vector<SplitRow> split_rows;
  single_rows.reserve(B);
  split_rows.reserve(B);
  int64_t total_hi_elems = 0;
  int64_t total_lo_elems = 0;
  const bool force_chunks_env = kq_getenv("KQ_DSA_TOPK_CHUNKS") != nullptr;
  for (int b = 0; b < B; ++b) {
    const int PA = ps[b] + pts[b];
    // Wide batches (B * QL >= 8) already occupy multiple cores per row, so
    // the 3-dispatch split path only beats single-chunk past PA >= 49152.
    const bool allow_split = force_chunks_env || (B * QL < 8) || (PA >= 49152);
    const int chunks = allow_split ? kq_dsa_topk_chunks(B * QL, PA) : 1;
    if (chunks <= 1) {
      single_rows.push_back(b);
    } else {
      const int64_t hi_off = total_hi_elems * int64_t(sizeof(uint32_t));
      const int64_t lo_off = total_lo_elems * int64_t(sizeof(uint32_t));
      total_hi_elems += int64_t(QL) * chunks * 256;
      const int64_t lo_row = int64_t(QL) * chunks * KQ_DSA_TOPK_LO_STRIDE;
      total_lo_elems += ((lo_row + 15) / 16) * 16;
      split_rows.push_back({b, PA, chunks, hi_off, lo_off});
    }
  }

  if (split_rows.empty()) {
    auto cc = ce.start_concurrent();
    for (int b : single_rows) {
      const int PA = ps[b] + pts[b];
      const int64_t out_off = int64_t(b) * QL * topk_ * sizeof(int32_t);
      dispatch_topk_select(
          d,
          ce,
          scores_buf,
          out,
          1,
          QL,
          PA,
          topk_,
          score_byte_off[b],
          out_off,
          true,
          /*nan_poison=*/false);
    }
    return;
  }

  if (total_hi_elems > std::numeric_limits<int>::max() ||
      total_lo_elems > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "[mlx_kquant.qsa_batch_sparse_select] split histogram buffer exceeds "
        "INT_MAX elements.");
  }

  mx::array hist_hi(
      {static_cast<int>(total_hi_elems)}, mx::uint32, nullptr, {});
  mx::array hist_lo(
      {static_cast<int>(total_lo_elems)}, mx::uint32, nullptr, {});
  hist_hi.set_data(mx::allocator::malloc(hist_hi.nbytes()));
  hist_lo.set_data(mx::allocator::malloc(hist_lo.nbytes()));
  ce.add_temporary(hist_hi);
  ce.add_temporary(hist_lo);

  const std::string score_t = kq_type_string(scores_buf.dtype());

  // Pass 2a: single-chunk rows + split-row hist_hi concurrently.
  {
    auto cc = ce.start_concurrent();
    for (int b : single_rows) {
      const int PA = ps[b] + pts[b];
      const int64_t out_off = int64_t(b) * QL * topk_ * sizeof(int32_t);
      dispatch_topk_select(
          d,
          ce,
          scores_buf,
          out,
          1,
          QL,
          PA,
          topk_,
          score_byte_off[b],
          out_off,
          true,
          /*nan_poison=*/false);
    }
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params{};
      params.rows = QL;
      params.L = QL;
      params.K = sr.PA;
      params.topk = topk_;
      params.causal_valid_prefix = false;
      params.nan_poison = 0;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      ce.set_compute_pipeline_state(
          kq_get_kernel(d, "kq_dsa_topk_hist_hi_" + tail));
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_output_array(hist_hi, 1, sr.hi_off);
      ce.set_bytes(params, 2);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }

  // Pass 2b: split-row hist_lo concurrently.
  {
    auto cc = ce.start_concurrent();
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params{};
      params.rows = QL;
      params.L = QL;
      params.K = sr.PA;
      params.topk = topk_;
      params.causal_valid_prefix = false;
      params.nan_poison = 0;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      ce.set_compute_pipeline_state(
          kq_get_kernel(d, "kq_dsa_topk_hist_lo_" + tail));
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_input_array(hist_hi, 1, sr.hi_off);
      ce.set_output_array(hist_lo, 2, sr.lo_off);
      ce.set_bytes(params, 3);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }

  // Pass 2c: split-row emit concurrently.
  {
    auto cc = ce.start_concurrent();
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params{};
      params.rows = QL;
      params.L = QL;
      params.K = sr.PA;
      params.topk = topk_;
      params.causal_valid_prefix = false;
      params.nan_poison = 0;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      const int64_t out_off = int64_t(sr.b) * QL * topk_ * sizeof(int32_t);
      ce.set_compute_pipeline_state(
          kq_get_kernel(d, "kq_dsa_topk_emit_" + tail));
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_input_array(hist_lo, 1, sr.lo_off);
      ce.set_output_array(out, 2, out_off);
      ce.set_bytes(params, 3);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }
}

namespace {

struct KqDsaPoolDecodeMeta {
  int64_t region_offsets[16];
  int64_t extent_pages[16];
  int32_t pool_page_rows;
  int32_t stream_page_rows;
  int32_t tokens_per_row;
  int32_t n_extents;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t len_slot;
  int32_t q_offset_slot;
  int32_t q_offset;
  int32_t ratio;
  int32_t ql;
  int32_t max_kv_len;
  int32_t ncol;
  int32_t keys_per_tg;
  int32_t _pad0;
};

int kq_dsa_pool_ext_class(size_t n_extents) {
  if (n_extents <= 1) {
    return 1;
  }
  if (n_extents <= 4) {
    return 4;
  }
  return 16;
}

void check_pool_indexer_inputs_gpu(
    const std::vector<mx::array>& inputs,
    size_t n_extents,
    const std::string& op) {
  for (size_t e = 0; e < n_extents; ++e) {
    const auto& sl = inputs[2 + e];
    kq_check_row_major(sl, op + " slab");
    if (sl.offset() % 16 != 0) {
      throw std::invalid_argument(
          op + " slab byte offset must be aligned to 16 bytes.");
    }
  }
  kq_check_row_major(inputs[2 + n_extents], op + " table");
  kq_check_row_major(inputs[3 + n_extents], op + " params");
}

void dispatch_dsa_score_decode_pool_gpu(
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce,
    const mx::array& q,
    const mx::array& w,
    mx::array& out,
    const mx::array& cand,
    const std::vector<mx::array>& inputs,
    size_t n_extents,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const mx::array& table,
    const mx::array& params,
    int pool_page_rows,
    int tokens_per_row,
    int row_slot,
    int len_slot,
    int q_offset_slot,
    int q_offset,
    int ratio,
    int ql,
    int max_kv_len,
    int ncol,
    int batch_grid,
    bool has_cand,
    int64_t q_byte_off,
    int64_t w_byte_off,
    int64_t out_byte_off,
    int64_t fill_target) {
  if (ncol <= 0) {
    return;
  }
  const int H = q.shape(1);
  const int sgs_max = H <= 32 ? 8 : 4;
  int ext_class = kq_dsa_pool_ext_class(n_extents);
  bool cand_fc = has_cand;
  bool wf32_fc = w.dtype() == mx::float32;
  mx::metal::MTLFCList fc = {
      {&ext_class, MTL::DataType::DataTypeInt, 303},
      {&cand_fc, MTL::DataType::DataTypeBool, 304},
      {&wf32_fc, MTL::DataType::DataTypeBool, 305},
  };
  const std::string kname = "kq_dsa_indexer_score_decode_pool_h" +
      std::to_string(H) + "_" + kq_type_string(q.dtype());
  const std::string hash = kname + "_pe" + std::to_string(ext_class) + "_c" +
      (cand_fc ? "1" : "0") + "_wf" + (wf32_fc ? "1" : "0");
  auto kernel = kq_get_kernel(d, kname, hash, fc);

  const int max_sgs =
      static_cast<int>(kernel->maxTotalThreadsPerThreadgroup() / 32);
  const int sgs = std::max(1, std::min(sgs_max, max_sgs));
  const int rows_per_tg = sgs * 8;
  const int64_t fill = std::max<int64_t>(1, fill_target);
  const int min_kpt = gpu_core_count() > kq_tuned_cores ? 64 : 128;
  int kpt = static_cast<int>(
      std::max<int64_t>(min_kpt, (int64_t(ncol) + fill - 1) / fill));
  kpt = ((kpt + rows_per_tg - 1) / rows_per_tg) * rows_per_tg;

  KqDsaPoolDecodeMeta meta{};
  for (size_t e = 0; e < 16; ++e) {
    const size_t ei = std::min(e, n_extents - 1);
    meta.region_offsets[e] = region_offsets[ei];
    meta.extent_pages[e] = extent_pages[ei];
  }
  meta.pool_page_rows = pool_page_rows;
  meta.stream_page_rows = pool_page_rows / tokens_per_row;
  meta.tokens_per_row = tokens_per_row;
  meta.n_extents = static_cast<int32_t>(n_extents);
  meta.table_rows = table.shape(0);
  meta.table_cols = table.shape(1);
  meta.row_slot = row_slot;
  meta.len_slot = len_slot;
  meta.q_offset_slot = q_offset_slot;
  meta.q_offset = q_offset;
  meta.ratio = ratio;
  meta.ql = ql;
  meta.max_kv_len = max_kv_len;
  meta.ncol = ncol;
  meta.keys_per_tg = kpt;

  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(q, 0, q_byte_off);
  ce.set_input_array(w, 1, w_byte_off);
  ce.set_output_array(out, 2, out_byte_off);
  ce.set_input_array(has_cand ? cand : q, 3);
  ce.set_input_array(table, 4);
  ce.set_input_array(params, 5);
  ce.set_bytes(meta, 6);
  for (size_t e = 0; e < 16; ++e) {
    ce.set_input_array(
        inputs[2 + std::min(e, n_extents - 1)], static_cast<int>(7 + e));
  }
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((int64_t(ncol) + kpt - 1) / kpt),
          1,
          static_cast<size_t>(batch_grid)),
      MTL::Size(32, static_cast<size_t>(sgs), 1));
}

void check_topk_pipeline_limit(
    MTL::ComputePipelineState* kernel,
    int threads,
    const std::string& op) {
  if (kernel->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(threads)) {
    throw std::runtime_error(
        op + " top-k threadgroup of " + std::to_string(threads) +
        " threads exceeds pipeline limit (" +
        std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
  }
}

} // namespace

void KQDsaIndexerScoreDecodePool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.dsa_indexer_score_decode_pool]";
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  const size_t n_extents = extent_pages_.size();
  const int align = 8 * static_cast<int>(inputs[0].itemsize());
  const mx::array q =
      kq_x_aligned_gpu(inputs[0], s, "dsa_indexer_score_decode_pool q", align);
  const mx::array w = kq_x_aligned_gpu(
      inputs[1],
      s,
      "dsa_indexer_score_decode_pool weights",
      static_cast<int>(inputs[1].itemsize()));
  check_pool_indexer_inputs_gpu(inputs, n_extents, op);
  const auto& table = inputs[2 + n_extents];
  const auto& params = inputs[3 + n_extents];
  const mx::array cand = has_cand_
      ? kq_x_aligned_gpu(
            inputs[4 + n_extents], s, "dsa_indexer_score_decode_pool cand", 4)
      : q;

  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const int ncol = out.shape(3);
  if (ncol == 0) {
    return;
  }

  const int B = q.shape(0);
  const int QL = q.shape(2);
  const int64_t fill =
      gpu_core_count() > kq_tuned_cores ? kq_fill_scaled(512) : int64_t(512);
  dispatch_dsa_score_decode_pool_gpu(
      d,
      ce,
      q,
      w,
      out,
      cand,
      inputs,
      n_extents,
      extent_pages_,
      region_offsets_,
      table,
      params,
      pool_page_rows_,
      tokens_per_row_,
      row_slot_,
      len_slot_,
      q_offset_slot_,
      q_offset_,
      ratio_,
      QL,
      max_kv_len_,
      ncol,
      B,
      has_cand_,
      0,
      0,
      0,
      fill);
}

void KQQsaBatchSparseSelectPool::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.qsa_batch_sparse_select_pool]";
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  const size_t n_extents = extent_pages_.size();
  const int align = 8 * static_cast<int>(inputs[0].itemsize());
  const mx::array q =
      kq_x_aligned_gpu(inputs[0], s, "qsa_batch_sparse_select_pool q", align);
  const mx::array w = kq_x_aligned_gpu(
      inputs[1],
      s,
      "qsa_batch_sparse_select_pool weights",
      static_cast<int>(inputs[1].itemsize()));
  check_pool_indexer_inputs_gpu(inputs, n_extents, op);
  const auto& table = inputs[2 + n_extents];
  const auto& params = inputs[3 + n_extents];

  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int QL = q.shape(2);
  const int itemsize = static_cast<int>(q.itemsize());
  const int w_itemsize = static_cast<int>(w.itemsize());
  const bool force_chunks_env = kq_getenv("KQ_DSA_TOPK_CHUNKS") != nullptr;
  constexpr int topk_threads = 512;

  if (per_row_blocks_.empty()) {
    // Uniform max_kv_len mode (lazy params or direct-replay safe).
    const int max_blocks = max_kv_len_ / tokens_per_row_;
    const int64_t total_elems = int64_t(B) * int64_t(QL) * int64_t(max_blocks);
    if (total_elems > std::numeric_limits<int>::max()) {
      throw std::overflow_error(
          op + " scratch score buffer exceeds int32 shape limit.");
    }
    mx::array scores_buf({B, 1, QL, max_blocks}, q.dtype(), nullptr, {});
    scores_buf.set_data(mx::allocator::malloc(scores_buf.nbytes()));
    ce.add_temporary(scores_buf);

    if (q_offset_slot_ >= 0 || B == 1) {
      const int64_t fill = gpu_core_count() > kq_tuned_cores
          ? kq_fill_scaled(512)
          : int64_t(512);
      dispatch_dsa_score_decode_pool_gpu(
          d,
          ce,
          q,
          w,
          scores_buf,
          q,
          inputs,
          n_extents,
          extent_pages_,
          region_offsets_,
          table,
          params,
          pool_page_rows_,
          tokens_per_row_,
          row_slot_,
          len_slot_,
          q_offset_slot_,
          q_offset_slot_ >= 0 ? 0 : q_offsets_[0],
          ratio_,
          QL,
          max_kv_len_,
          max_blocks,
          B,
          false,
          0,
          0,
          0,
          fill);
    } else {
      const int64_t fill_per_row =
          std::max<int64_t>(1, kq_fill_scaled(512) / std::max(1, B));
      auto cc = ce.start_concurrent();
      for (int b = 0; b < B; ++b) {
        dispatch_dsa_score_decode_pool_gpu(
            d,
            ce,
            q,
            w,
            scores_buf,
            q,
            inputs,
            n_extents,
            extent_pages_,
            region_offsets_,
            table,
            params,
            pool_page_rows_,
            tokens_per_row_,
            row_slot_ + b,
            len_slot_ + b,
            -1,
            q_offsets_[b],
            ratio_,
            QL,
            max_kv_len_,
            max_blocks,
            1,
            false,
            int64_t(b) * H * QL * 128 * itemsize,
            int64_t(b) * QL * H * w_itemsize,
            int64_t(b) * QL * max_blocks * itemsize,
            fill_per_row);
      }
    }

    const bool allow_split =
        force_chunks_env || (B * QL < 8) || (max_blocks >= 49152);
    const int chunks = allow_split ? kq_dsa_topk_chunks(B * QL, max_blocks) : 1;
    if (chunks == 1) {
      const std::string kname = "kq_dsa_topk_indices_" +
          kq_type_string(scores_buf.dtype()) + "_topk" + std::to_string(topk_) +
          "_t" + std::to_string(topk_threads);
      bool bucketed = true;
      mx::metal::MTLFCList func_consts = {
          {&bucketed, MTL::DataType::DataTypeBool, 302},
      };
      auto kernel = kq_get_kernel(d, kname, kname + "_bucketed_t", func_consts);
      check_topk_pipeline_limit(kernel, topk_threads, op);
    } else {
      const std::string tail = kq_type_string(scores_buf.dtype()) + "_c" +
          std::to_string(chunks) + "_t" + std::to_string(topk_threads);
      check_topk_pipeline_limit(
          kq_get_kernel(d, "kq_dsa_topk_hist_hi_" + tail), topk_threads, op);
      check_topk_pipeline_limit(
          kq_get_kernel(d, "kq_dsa_topk_hist_lo_" + tail), topk_threads, op);
      check_topk_pipeline_limit(
          kq_get_kernel(d, "kq_dsa_topk_emit_" + tail), topk_threads, op);
    }
    dispatch_topk_select(
        d,
        ce,
        scores_buf,
        out,
        B,
        QL,
        max_blocks,
        topk_,
        0,
        0,
        chunks <= 1,
        /*nan_poison=*/true);
    return;
  }

  // Tight per-row mode (max_kv_len == 0 with evaluated params): size each
  // row's scratch and top-k to its exact block count so mixed-depth batches
  // never score or scan padding columns.
  std::vector<int64_t> score_byte_off(B);
  int64_t total_score_elems = 0;
  for (int b = 0; b < B; ++b) {
    score_byte_off[b] = total_score_elems * itemsize;
    const int64_t elems = int64_t(QL) * int64_t(per_row_blocks_[b]);
    total_score_elems += ((elems + 7) / 8) * 8;
  }
  if (total_score_elems / 8 > std::numeric_limits<int>::max()) {
    throw std::overflow_error(
        op + " scratch score buffer exceeds int32 shape limit.");
  }
  mx::array scores_buf(
      {static_cast<int>(total_score_elems / 8), 8}, q.dtype(), nullptr, {});
  scores_buf.set_data(mx::allocator::malloc(scores_buf.nbytes()));
  ce.add_temporary(scores_buf);

  const int64_t fill_per_row =
      std::max<int64_t>(1, kq_fill_scaled(512) / std::max(1, B));
  {
    auto cc = ce.start_concurrent();
    for (int b = 0; b < B; ++b) {
      dispatch_dsa_score_decode_pool_gpu(
          d,
          ce,
          q,
          w,
          scores_buf,
          q,
          inputs,
          n_extents,
          extent_pages_,
          region_offsets_,
          table,
          params,
          pool_page_rows_,
          tokens_per_row_,
          row_slot_ + b,
          len_slot_ + b,
          q_offset_slot_ >= 0 ? q_offset_slot_ + b : -1,
          q_offset_slot_ >= 0 ? 0 : q_offsets_[b],
          ratio_,
          QL,
          per_row_max_tok_[b],
          per_row_blocks_[b],
          1,
          false,
          int64_t(b) * H * QL * 128 * itemsize,
          int64_t(b) * QL * H * w_itemsize,
          score_byte_off[b],
          fill_per_row);
    }
  }

  const MTL::Size topk_group(topk_threads, 1, 1);
  struct SplitRow {
    int b;
    int PA;
    int chunks;
    int64_t hi_off;
    int64_t lo_off;
  };
  std::vector<int> single_rows;
  std::vector<SplitRow> split_rows;
  single_rows.reserve(B);
  split_rows.reserve(B);
  int64_t total_hi_elems = 0;
  int64_t total_lo_elems = 0;
  for (int b = 0; b < B; ++b) {
    const int PA = per_row_blocks_[b];
    const bool allow_split = force_chunks_env || (B * QL < 8) || (PA >= 49152);
    const int chunks = allow_split ? kq_dsa_topk_chunks(B * QL, PA) : 1;
    if (chunks <= 1) {
      single_rows.push_back(b);
    } else {
      const int64_t hi_off = total_hi_elems * int64_t(sizeof(uint32_t));
      const int64_t lo_off = total_lo_elems * int64_t(sizeof(uint32_t));
      total_hi_elems += int64_t(QL) * chunks * 256;
      const int64_t lo_row = int64_t(QL) * chunks * KQ_DSA_TOPK_LO_STRIDE;
      total_lo_elems += ((lo_row + 15) / 16) * 16;
      split_rows.push_back({b, PA, chunks, hi_off, lo_off});
    }
  }

  if (!single_rows.empty()) {
    const std::string kname = "kq_dsa_topk_indices_" +
        kq_type_string(scores_buf.dtype()) + "_topk" + std::to_string(topk_) +
        "_t" + std::to_string(topk_threads);
    bool bucketed = true;
    mx::metal::MTLFCList func_consts = {
        {&bucketed, MTL::DataType::DataTypeBool, 302},
    };
    auto kernel = kq_get_kernel(d, kname, kname + "_bucketed_t", func_consts);
    check_topk_pipeline_limit(kernel, topk_threads, op);
  }

  if (split_rows.empty()) {
    auto cc = ce.start_concurrent();
    for (int b : single_rows) {
      const int PA = per_row_blocks_[b];
      const int64_t out_off = int64_t(b) * QL * topk_ * sizeof(int32_t);
      dispatch_topk_select(
          d,
          ce,
          scores_buf,
          out,
          1,
          QL,
          PA,
          topk_,
          score_byte_off[b],
          out_off,
          true,
          /*nan_poison=*/true);
    }
    return;
  }

  if (total_hi_elems > std::numeric_limits<int>::max() ||
      total_lo_elems > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        op + " split histogram buffer exceeds INT_MAX elements.");
  }

  mx::array hist_hi(
      {static_cast<int>(total_hi_elems)}, mx::uint32, nullptr, {});
  mx::array hist_lo(
      {static_cast<int>(total_lo_elems)}, mx::uint32, nullptr, {});
  hist_hi.set_data(mx::allocator::malloc(hist_hi.nbytes()));
  hist_lo.set_data(mx::allocator::malloc(hist_lo.nbytes()));
  ce.add_temporary(hist_hi);
  ce.add_temporary(hist_lo);

  const std::string score_t = kq_type_string(scores_buf.dtype());

  {
    auto cc = ce.start_concurrent();
    for (int b : single_rows) {
      const int PA = per_row_blocks_[b];
      const int64_t out_off = int64_t(b) * QL * topk_ * sizeof(int32_t);
      dispatch_topk_select(
          d,
          ce,
          scores_buf,
          out,
          1,
          QL,
          PA,
          topk_,
          score_byte_off[b],
          out_off,
          true,
          /*nan_poison=*/true);
    }
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params_tk{};
      params_tk.rows = QL;
      params_tk.L = QL;
      params_tk.K = sr.PA;
      params_tk.topk = topk_;
      params_tk.causal_valid_prefix = false;
      params_tk.nan_poison = 1;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      auto k = kq_get_kernel(d, "kq_dsa_topk_hist_hi_" + tail);
      check_topk_pipeline_limit(k, topk_threads, op);
      ce.set_compute_pipeline_state(k);
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_output_array(hist_hi, 1, sr.hi_off);
      ce.set_bytes(params_tk, 2);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }

  {
    auto cc = ce.start_concurrent();
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params_tk{};
      params_tk.rows = QL;
      params_tk.L = QL;
      params_tk.K = sr.PA;
      params_tk.topk = topk_;
      params_tk.causal_valid_prefix = false;
      params_tk.nan_poison = 1;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      auto k = kq_get_kernel(d, "kq_dsa_topk_hist_lo_" + tail);
      check_topk_pipeline_limit(k, topk_threads, op);
      ce.set_compute_pipeline_state(k);
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_input_array(hist_hi, 1, sr.hi_off);
      ce.set_output_array(hist_lo, 2, sr.lo_off);
      ce.set_bytes(params_tk, 3);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }

  {
    auto cc = ce.start_concurrent();
    for (const auto& sr : split_rows) {
      KQDsaTopKParams params_tk{};
      params_tk.rows = QL;
      params_tk.L = QL;
      params_tk.K = sr.PA;
      params_tk.topk = topk_;
      params_tk.causal_valid_prefix = false;
      params_tk.nan_poison = 1;
      const std::string tail = score_t + "_c" + std::to_string(sr.chunks) +
          "_t" + std::to_string(topk_threads);
      const int64_t out_off = int64_t(sr.b) * QL * topk_ * sizeof(int32_t);
      auto k = kq_get_kernel(d, "kq_dsa_topk_emit_" + tail);
      check_topk_pipeline_limit(k, topk_threads, op);
      ce.set_compute_pipeline_state(k);
      ce.set_input_array(scores_buf, 0, score_byte_off[sr.b]);
      ce.set_input_array(hist_lo, 1, sr.lo_off);
      ce.set_output_array(out, 2, out_off);
      ce.set_bytes(params_tk, 3);
      ce.dispatch_threadgroups(
          MTL::Size(size_t(QL) * sr.chunks, 1, 1), topk_group);
    }
  }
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

void KQDsaIndexerScoreDecodePool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_score_decode_pool] requires a Metal build.");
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

void KQDsaIndexerTopK::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_topk] requires a Metal build.");
}

void KQQsaBatchSparseSelect::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qsa_batch_sparse_select] requires a Metal build.");
}

void KQQsaBatchSparseSelectPool::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qsa_batch_sparse_select_pool] requires a Metal build.");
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

void KQDsaIndexerTopK::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.dsa_indexer_topk] has no CPU implementation.");
}

void KQQsaBatchSparseSelect::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qsa_batch_sparse_select] has no CPU implementation.");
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

std::vector<mx::Shape> KQDsaIndexerTopK::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  return {mx::Shape{q.shape(0), 1, m_live_, topk_}};
}

bool KQDsaIndexerTopK::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQDsaIndexerTopK&>(other);
  return m_live_ == o.m_live_ && topk_ == o.topk_ && causal_ == o.causal_ &&
      weights_lh_ == o.weights_lh_ && causal_q_offset_ == o.causal_q_offset_ &&
      causal_ratio_ == o.causal_ratio_ && slab_cols_ == o.slab_cols_;
}

std::vector<mx::Shape> KQQsaBatchSparseSelect::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  return {mx::Shape{q.shape(0), q.shape(2), topk_}};
}

bool KQQsaBatchSparseSelect::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQQsaBatchSparseSelect&>(other);
  return q_offsets_ == o.q_offsets_ && ratio_ == o.ratio_ && topk_ == o.topk_;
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
       q_offset_slot < 0 ||
       static_cast<size_t>(q_offset_slot) >= params->size())) {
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
  if ((H != 64 && H != 32 && H != 16 && H != 8 && H != 4) ||
      queries.shape(3) != 128) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_score_decode] expected 4, 8, 16, 32 or 64 "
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
  if ((queries.shape(1) != 4 && queries.shape(1) != 8 &&
       queries.shape(1) != 16 && queries.shape(1) != 32 &&
       queries.shape(1) != 64) ||
      queries.shape(3) != 128) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_scores] expected 4, 8, 16, 32 or 64 indexer "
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

  // Use kq_row_major so a single-run kv_pool_view (row-contiguous view over a
  // larger slab buffer) passes through without a copy. eval_gpu checks 16-byte
  // vector alignment for q and k.
  auto q = kq_row_major(mx::astype(queries, final_type, s), s);
  auto k = kq_row_major(mx::astype(keys, final_type, s), s);
  auto w = kq_row_major(wf32 ? weights : mx::astype(weights, final_type, s), s);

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

mx::array dsa_indexer_topk(
    mx::array queries,
    mx::array keys,
    mx::array weights,
    int topk,
    bool causal,
    int causal_q_offset,
    int causal_ratio,
    int slab_cols,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);

  if (s.device != mx::Device::gpu) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_topk] runs on GPU only (no CPU path).");
  }

  if (queries.ndim() != 4 || keys.ndim() != 4 ||
      (weights.ndim() != 3 && weights.ndim() != 4)) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] expected q/k rank 4 and weights "
        << "rank 3 or 4, got " << queries.shape() << ", " << keys.shape()
        << ", " << weights.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  const bool weights_lh = weights.ndim() == 3;
  const bool weights_match = weights_lh
      ? (weights.shape(1) == queries.shape(2) &&
         weights.shape(2) == queries.shape(1))
      : (weights.shape(1) == queries.shape(1) &&
         weights.shape(2) == queries.shape(2) && weights.shape(3) == 1);
  if (queries.shape(0) != keys.shape(0) ||
      queries.shape(0) != weights.shape(0) || !weights_match ||
      keys.shape(1) != 1 || queries.shape(3) != keys.shape(3)) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] incompatible q, k, weights shapes: "
        << queries.shape() << ", " << keys.shape() << ", " << weights.shape()
        << ".";
    throw std::invalid_argument(msg.str());
  }
  const int H = queries.shape(1);
  const int M = queries.shape(2);
  const int N = keys.shape(2);
  if ((H != 4 && H != 8 && H != 16 && H != 32 && H != 64) ||
      queries.shape(3) != 128) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] expected 4, 8, 16, 32 or 64 indexer "
        << "heads of dim 128, got " << queries.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (queries.shape(0) < 1 || M < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_topk] batch size B and query length M "
        "must be positive.");
  }
  if (topk != 512 && topk != 2048) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] topk must be 512 or 2048, got "
        << topk << ".";
    throw std::invalid_argument(msg.str());
  }
  if (N < topk) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] key count N " << N
        << " is smaller than topk " << topk << ".";
    throw std::invalid_argument(msg.str());
  }
  if (causal_q_offset < -1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_topk] causal_q_offset must be -1 or "
        "non-negative.");
  }
  if (causal_ratio < 1) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_topk] causal_ratio must be positive.");
  }
  if (slab_cols < 0) {
    throw std::invalid_argument(
        "[mlx_kquant.dsa_indexer_topk] slab_cols must be non-negative.");
  }

  const bool wf32 = weights.dtype() == mx::float32;
  auto final_type = wf32
      ? mx::result_type(std::vector<mx::array>{queries, keys})
      : mx::result_type(std::vector<mx::array>{queries, keys, weights});
  if (final_type != mx::float16 && final_type != mx::bfloat16) {
    std::ostringstream msg;
    msg << "[mlx_kquant.dsa_indexer_topk] expected fp16 or bf16 inputs, got "
        << final_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto q = mx::astype(queries, final_type, s);
  auto k = kq_row_major(mx::astype(keys, final_type, s), s);
  auto w = wf32 ? weights : mx::astype(weights, final_type, s);
  const int m_pad = ((M + 63) / 64) * 64;
  if (m_pad != M) {
    const int pad_m = m_pad - M;
    q = mx::pad(
        q,
        {{0, 0}, {0, 0}, {0, pad_m}, {0, 0}},
        mx::array(0, final_type),
        "constant",
        s);
    if (weights_lh) {
      w = mx::pad(
          w,
          {{0, 0}, {0, pad_m}, {0, 0}},
          mx::array(0, w.dtype()),
          "constant",
          s);
    } else {
      w = mx::pad(
          w,
          {{0, 0}, {0, 0}, {0, pad_m}, {0, 0}},
          mx::array(0, w.dtype()),
          "constant",
          s);
    }
  }
  q = kq_row_major(q, s);
  w = kq_row_major(w, s);

  mx::Shape out_shape{q.shape(0), 1, M, topk};
  std::vector<mx::array> inputs = {std::move(q), std::move(k), std::move(w)};
  return mx::array(
      std::move(out_shape),
      mx::uint32,
      std::make_shared<KQDsaIndexerTopK>(
          s,
          M,
          topk,
          causal,
          weights_lh,
          causal_q_offset,
          causal_ratio,
          slab_cols),
      std::move(inputs));
}

mx::array qsa_batch_sparse_select(
    mx::array queries,
    std::vector<mx::array> bbs,
    std::vector<mx::array> bts,
    mx::array weights,
    std::vector<int> q_offsets,
    int ratio,
    int topk,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.qsa_batch_sparse_select]";
  if (s.device != mx::Device::gpu) {
    throw std::invalid_argument(op + " runs on GPU only (no CPU path).");
  }
  if (queries.ndim() != 4) {
    throw std::invalid_argument(op + " queries must be [B, H, L, 128].");
  }
  const int B = queries.shape(0);
  const int H = queries.shape(1);
  const int QL = queries.shape(2);
  const int D = queries.shape(3);
  if (B <= 0 || QL < 1 || QL > 8 || D != 128 ||
      (H != 4 && H != 8 && H != 16 && H != 32 && H != 64)) {
    throw std::invalid_argument(
        op + " expected B>0, H in {4,8,16,32,64}, 1<=L<=8 and D=128.");
  }
  if (queries.dtype() != mx::float16 && queries.dtype() != mx::bfloat16) {
    throw std::invalid_argument(op + " queries must be float16 or bfloat16.");
  }
  if (weights.ndim() != 3 || weights.shape(0) != B || weights.shape(1) != QL ||
      weights.shape(2) != H ||
      (weights.dtype() != queries.dtype() && weights.dtype() != mx::float32)) {
    throw std::invalid_argument(
        op + " weights must be [B, L, H] in query dtype or float32.");
  }
  if (static_cast<int>(bbs.size()) != B || static_cast<int>(bts.size()) != B ||
      static_cast<int>(q_offsets.size()) != B) {
    throw std::invalid_argument(
        op + " bbs, bts and q_offsets must each have length B.");
  }
  if (ratio < 1) {
    throw std::invalid_argument(op + " ratio must be positive.");
  }
  if (topk != 511 && topk != 512 && topk != 2048) {
    throw std::invalid_argument(op + " topk must be 511, 512 or 2048.");
  }
  const mx::Dtype qdt = queries.dtype();
  for (int b = 0; b < B; ++b) {
    auto check_blk = [&](const mx::array& a, const char* name) {
      if (a.ndim() != 3 || a.shape(0) != 1 || a.shape(2) != 128 ||
          a.dtype() != qdt) {
        throw std::invalid_argument(
            op + " " + name + " must be [1, P, 128] in query dtype.");
      }
    };
    check_blk(bbs[b], "bb");
    check_blk(bts[b], "bt");
    const int64_t pa = int64_t(bbs[b].shape(1)) + bts[b].shape(1);
    if (pa < topk) {
      throw std::invalid_argument(
          op + " each row must have at least topk blocks.");
    }
    if (pa > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(
          op + " total blocks per row exceeds INT_MAX.");
    }
    if (q_offsets[b] < 0) {
      throw std::invalid_argument(op + " q_offsets must be non-negative.");
    }
  }
  auto q_in = mx::contiguous(queries, false, s);
  auto w_in = mx::contiguous(weights, false, s);
  std::vector<mx::array> inputs;
  inputs.reserve(2 + 2 * B);
  inputs.push_back(std::move(q_in));
  inputs.push_back(std::move(w_in));
  for (auto& a : bbs) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : bts) {
    inputs.push_back(std::move(a));
  }
  return mx::array(
      mx::Shape{B, QL, topk},
      mx::int32,
      std::make_shared<KQQsaBatchSparseSelect>(
          s, std::move(q_offsets), ratio, topk),
      std::move(inputs));
}

namespace {

constexpr int kDsaPoolCpuMaxExtents = 16;
constexpr int kDsaPoolCpuSlotBits = 20;
constexpr int32_t kDsaPoolCpuSlotMask = (1 << kDsaPoolCpuSlotBits) - 1;
constexpr int64_t kDsaPoolCpuMaxExtentPages = int64_t(1) << kDsaPoolCpuSlotBits;

bool indexer_mul_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return true;
  }
  out = a * b;
  return false;
}

bool indexer_add_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return true;
  }
  out = a + b;
  return false;
}

template <typename T>
T dsa_pool_finite_min() {
  static_assert(sizeof(T) == 2);
  const uint16_t bits =
      std::is_same_v<T, mx::float16_t> ? uint16_t(0xFBFFu) : uint16_t(0xFF7Fu);
  T out{};
  std::memcpy(&out, &bits, sizeof(T));
  return out;
}

uint16_t dsa_ordered_key_16_cpu(uint16_t bits) {
  return (bits & 0x8000u) ? static_cast<uint16_t>((~bits) & 0xFFFFu)
                          : static_cast<uint16_t>(bits | 0x8000u);
}

template <typename U>
inline U dsa_load_unaligned(const char* base, size_t idx) {
  U val{};
  std::memcpy(&val, base + idx * sizeof(U), sizeof(U));
  return val;
}

template <typename T>
void score_decode_pool_row_cpu(
    const char* q_row_base,
    const char* w_row_base,
    bool weights_f32,
    const char* cand_row_base,
    bool has_cand,
    const std::vector<const char*>& slab_ptrs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const int32_t* table,
    int64_t T_rows,
    int64_t C_cols,
    const int32_t* params,
    int pool_page_rows,
    int tokens_per_row,
    int row_slot,
    int len_slot,
    int q_offset_slot,
    int q_offset_scalar,
    int ratio,
    int H,
    int QL,
    int max_kv_len,
    int ncol,
    T* out_row_base) {
  const int64_t trow = static_cast<int64_t>(params[row_slot]);
  const int64_t raw_end_tok = static_cast<int64_t>(params[len_slot]);
  const int64_t q_off = q_offset_slot >= 0
      ? static_cast<int64_t>(params[q_offset_slot])
      : static_cast<int64_t>(q_offset_scalar);
  const int64_t cap_tok = C_cols * static_cast<int64_t>(pool_page_rows);
  const int64_t max_tok = std::min<int64_t>(max_kv_len, cap_tok);
  const T nan_v = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
  const T fmin_v = dsa_pool_finite_min<T>();

  if (trow < 0 || trow >= T_rows || raw_end_tok < 0 || raw_end_tok > max_tok ||
      q_off < 0) {
    for (int j = 0; j < QL; ++j) {
      for (int c = 0; c < ncol; ++c) {
        out_row_base[static_cast<size_t>(j) * ncol + c] = nan_v;
      }
    }
    return;
  }

  const int64_t spr = pool_page_rows / tokens_per_row;
  const int64_t row_end_rows = raw_end_tok / tokens_per_row;
  const int64_t live_pages = (row_end_rows + spr - 1) / spr;
  const size_t n_extents = slab_ptrs.size();

  std::vector<float> q_f(static_cast<size_t>(H) * 128);
  std::vector<float> w_f(static_cast<size_t>(H));

  for (int j = 0; j < QL; ++j) {
    for (int h = 0; h < H; ++h) {
      const char* qh =
          q_row_base + (static_cast<size_t>(h) * QL + j) * 128 * sizeof(T);
      float* dst = q_f.data() + static_cast<size_t>(h) * 128;
      for (int d = 0; d < 128; ++d) {
        dst[d] = static_cast<float>(
            dsa_load_unaligned<T>(qh, static_cast<size_t>(d)));
      }
      if (weights_f32) {
        w_f[static_cast<size_t>(h)] = dsa_load_unaligned<float>(
            w_row_base, static_cast<size_t>(j) * H + h);
      } else {
        w_f[static_cast<size_t>(h)] = static_cast<float>(
            dsa_load_unaligned<T>(w_row_base, static_cast<size_t>(j) * H + h));
      }
    }
    const int64_t vlim = QL == 1
        ? row_end_rows
        : std::min<int64_t>(row_end_rows, (q_off + j + 1) / ratio);
    const char* cj = has_cand
        ? (cand_row_base + static_cast<size_t>(j) * ncol * sizeof(int32_t))
        : nullptr;
    T* oj = out_row_base + static_cast<size_t>(j) * ncol;

    for (int col = 0; col < ncol; ++col) {
      const int64_t kr = has_cand
          ? static_cast<int64_t>(
                dsa_load_unaligned<int32_t>(cj, static_cast<size_t>(col)))
          : col;
      if (kr < 0 || kr >= vlim) {
        oj[col] = fmin_v;
        continue;
      }
      const int64_t p = kr / spr;
      const int64_t r_in_page = kr - p * spr;
      if (p < 0 || p >= live_pages) {
        oj[col] = nan_v;
        continue;
      }
      const int32_t pid = table[trow * C_cols + p];
      if (pid < 0) {
        oj[col] = nan_v;
        continue;
      }
      const int32_t ext = pid >> kDsaPoolCpuSlotBits;
      const int32_t slot = pid & kDsaPoolCpuSlotMask;
      if (ext < 0 || static_cast<size_t>(ext) >= n_extents || slot < 0 ||
          static_cast<int64_t>(slot) >= extent_pages[ext]) {
        oj[col] = nan_v;
        continue;
      }
      const int64_t phys_row = static_cast<int64_t>(slot) * spr + r_in_page;
      const int64_t byte_off = region_offsets[ext] +
          phys_row * 128 * static_cast<int64_t>(sizeof(T));
      const T* kptr = reinterpret_cast<const T*>(slab_ptrs[ext] + byte_off);
      float k_f[128];
      for (int d = 0; d < 128; ++d) {
        k_f[d] = static_cast<float>(kptr[d]);
      }
      float acc = 0.0f;
      for (int h = 0; h < H; ++h) {
        const float* qh = q_f.data() + static_cast<size_t>(h) * 128;
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) {
          dot += qh[d] * k_f[d];
        }
        const float relu = std::isnan(dot) ? dot : std::max(dot, 0.0f);
        acc += relu * w_f[static_cast<size_t>(h)];
      }
      oj[col] = static_cast<T>(acc);
    }
  }
}

template <typename T>
void dsa_topk_select_row_cpu(
    const T* scores,
    int K,
    int topk,
    int32_t* out_idx,
    bool nan_poison = false) {
  if (nan_poison) {
    for (int i = 0; i < K; ++i) {
      if (std::isnan(static_cast<float>(scores[i]))) {
        std::fill_n(out_idx, topk, -1);
        return;
      }
    }
  }
  std::vector<uint16_t> keys(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, scores + i, sizeof(uint16_t));
    keys[static_cast<size_t>(i)] = dsa_ordered_key_16_cpu(bits);
  }
  std::vector<uint16_t> sorted_keys = keys;
  std::nth_element(
      sorted_keys.begin(),
      sorted_keys.begin() + (topk - 1),
      sorted_keys.end(),
      std::greater<uint16_t>());
  const uint16_t thresh = sorted_keys[static_cast<size_t>(topk - 1)];

  int out_pos = 0;
  for (int i = 0; i < K; ++i) {
    if (keys[static_cast<size_t>(i)] > thresh) {
      out_idx[out_pos++] = i;
    }
  }
  for (int i = 0; i < K && out_pos < topk; ++i) {
    if (keys[static_cast<size_t>(i)] == thresh) {
      out_idx[out_pos++] = i;
    }
  }
}

void check_pool_indexer_inputs_cpu(
    const std::vector<mx::array>& inputs,
    size_t n_extents,
    bool has_cand,
    const std::string& op) {
  kq_check_row_major(inputs[0], op + " q");
  kq_check_row_major(inputs[1], op + " weights");
  for (size_t e = 0; e < n_extents; ++e) {
    const auto& sl = inputs[2 + e];
    kq_check_row_major(sl, op + " slab");
    if (sl.offset() % 16 != 0) {
      throw std::invalid_argument(
          op + " slab byte offset must be aligned to 16 bytes.");
    }
  }
  kq_check_row_major(inputs[2 + n_extents], op + " table");
  kq_check_row_major(inputs[3 + n_extents], op + " params");
  if (has_cand && inputs[4 + n_extents].size() > 1) {
    kq_check_row_major(inputs[4 + n_extents], op + " cand");
  }
}

struct ValidatedIndexerPool {
  int resolved_max_kv_len{0};
  int tokens_per_row{1};
  std::vector<int64_t> stream_region_offsets;
  std::vector<int> per_row_max_tok;
  std::vector<int> per_row_blocks;
};

ValidatedIndexerPool validate_indexer_pool(
    const KVPoolRef& pool,
    int stream_idx,
    int B,
    mx::Dtype q_dt,
    int max_kv_len,
    int q_offset_slot,
    int min_blocks,
    bool check_active_pages,
    const std::string& op) {
  const size_t n_extents = pool.slabs.size();
  if (n_extents == 0 || n_extents > kDsaPoolCpuMaxExtents) {
    throw std::invalid_argument(op + " slabs must contain 1 to 16 extents.");
  }
  if (pool.extent_pages.size() != n_extents) {
    throw std::invalid_argument(
        op + " extent_pages length must match slabs length.");
  }
  const size_t n_streams = pool.streams.size();
  if (n_streams == 0) {
    throw std::invalid_argument(op + " streams must be non-empty.");
  }
  if (stream_idx < 0 || static_cast<size_t>(stream_idx) >= n_streams) {
    throw std::invalid_argument(
        op + " stream_idx must index within pool.streams.");
  }
  if (pool.region_offsets.size() != n_extents * n_streams) {
    throw std::invalid_argument(
        op + " region_offsets length must equal len(slabs) * len(streams).");
  }
  if (pool.pool_page_rows <= 0) {
    throw std::invalid_argument(op + " pool_page_rows must be positive.");
  }

  const auto& st = pool.streams[static_cast<size_t>(stream_idx)];
  if (st.heads != 1 || st.width != 128 || st.tokens_per_row <= 0 ||
      pool.pool_page_rows % st.tokens_per_row != 0 || st.dtype != q_dt) {
    throw std::invalid_argument(
        op +
        " selected key stream must have heads=1, width=128, positive "
        "tokens_per_row dividing pool_page_rows, and query dtype.");
  }

  const int64_t spr = pool.pool_page_rows / st.tokens_per_row;
  const int64_t item = static_cast<int64_t>(mx::size_of(q_dt));
  std::vector<int64_t> stream_roffs;
  stream_roffs.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    if (pool.extent_pages[e] <= 0 ||
        pool.extent_pages[e] > kDsaPoolCpuMaxExtentPages) {
      throw std::invalid_argument(
          op + " extent_pages must be in [1, 1048576].");
    }
    const auto& sl = pool.slabs[e];
    if (kq_has_layout(sl)) {
      kq_check_row_major(sl, op + " slab");
      if (sl.offset() % 16 != 0) {
        throw std::invalid_argument(
            op + " slab byte offset must be aligned to 16 bytes.");
      }
    }
    int64_t ext_rows = 0;
    int64_t elems = 0;
    int64_t rbytes = 0;
    if (indexer_mul_overflow_i64(pool.extent_pages[e], spr, ext_rows) ||
        indexer_mul_overflow_i64(ext_rows, 128, elems) ||
        indexer_mul_overflow_i64(elems, item, rbytes)) {
      throw std::invalid_argument(op + " stream region size overflows int64.");
    }
    const int64_t roff =
        pool.region_offsets[e * n_streams + static_cast<size_t>(stream_idx)];
    int64_t end_bytes = 0;
    if (roff < 0 || roff % 16 != 0) {
      throw std::invalid_argument(
          op + " region_offset must be non-negative and 16-byte aligned.");
    }
    if (indexer_add_overflow_i64(roff, rbytes, end_bytes) ||
        end_bytes > static_cast<int64_t>(sl.nbytes())) {
      throw std::invalid_argument(
          op + " stream region exceeds slab byte length.");
    }
    stream_roffs.push_back(roff);
  }

  if (pool.table.ndim() != 2 || pool.table.dtype() != mx::int32 ||
      pool.table.shape(0) <= 0 || pool.table.shape(1) <= 0) {
    throw std::invalid_argument(
        op + " table must be a non-empty 2-D int32 array [T, C].");
  }
  if (kq_has_layout(pool.table)) {
    kq_check_row_major(pool.table, op + " table");
  }
  if (pool.params.ndim() != 1 || pool.params.dtype() != mx::int32 ||
      pool.params.size() == 0) {
    throw std::invalid_argument(
        op + " params must be a non-empty 1-D int32 array.");
  }
  if (kq_has_layout(pool.params)) {
    kq_check_row_major(pool.params, op + " params");
  }
  const int64_t n_params = static_cast<int64_t>(pool.params.size());
  if (pool.row_slot < 0 || static_cast<int64_t>(pool.row_slot) + B > n_params) {
    throw std::invalid_argument(
        op + " params must hold B entries starting at row_slot.");
  }
  if (pool.len_slot < 0 || static_cast<int64_t>(pool.len_slot) + B > n_params) {
    throw std::invalid_argument(
        op + " params must hold B entries starting at len_slot.");
  }
  if (q_offset_slot < -1 ||
      (q_offset_slot >= 0 &&
       static_cast<int64_t>(q_offset_slot) + B > n_params)) {
    throw std::invalid_argument(
        op + " q_offset_slot must be -1 or leave B entries within params.");
  }

  const int64_t C = pool.table.shape(1);
  int64_t cap_tok_i64 = 0;
  if (indexer_mul_overflow_i64(C, pool.pool_page_rows, cap_tok_i64)) {
    cap_tok_i64 = std::numeric_limits<int32_t>::max();
  }
  const int64_t max_tokens =
      std::min<int64_t>(cap_tok_i64, std::numeric_limits<int32_t>::max());
  if (max_kv_len < 0 || static_cast<int64_t>(max_kv_len) > max_tokens) {
    throw std::invalid_argument(
        op + " max_kv_len must be in [0, table_cols * pool_page_rows].");
  }

  ValidatedIndexerPool res;
  res.tokens_per_row = st.tokens_per_row;
  res.stream_region_offsets = std::move(stream_roffs);

  int resolved_N = max_kv_len;
  if (resolved_N == 0) {
    if (!pool.params.is_available()) {
      throw std::invalid_argument(
          op + " pass max_kv_len > 0 when params lengths are not evaluated.");
    }
    const int32_t* pp = pool.params.data<int32_t>();
    int64_t max_l = 0;
    for (int b = 0; b < B; ++b) {
      const int64_t v = static_cast<int64_t>(pp[pool.len_slot + b]);
      if (v < 0 || v > max_tokens) {
        throw std::invalid_argument(
            op + " row length is out of table capacity bounds.");
      }
      max_l = std::max(max_l, v);
    }
    resolved_N = static_cast<int>(max_l);
  }
  res.resolved_max_kv_len = resolved_N;

  if (min_blocks > 0 && (resolved_N / st.tokens_per_row) < min_blocks) {
    throw std::invalid_argument(
        op + " max_kv_len yields fewer than topk blocks.");
  }

  if (pool.params.is_available()) {
    const int64_t T = pool.table.shape(0);
    const int32_t* pp = pool.params.data<int32_t>();
    const bool can_check_pages =
        check_active_pages && pool.table.is_available();
    const int32_t* tp = can_check_pages ? pool.table.data<int32_t>() : nullptr;
    if (max_kv_len == 0) {
      res.per_row_max_tok.reserve(static_cast<size_t>(B));
      res.per_row_blocks.reserve(static_cast<size_t>(B));
    }
    for (int b = 0; b < B; ++b) {
      const int64_t trow = static_cast<int64_t>(pp[pool.row_slot + b]);
      if (trow < 0 || trow >= T) {
        throw std::invalid_argument(
            op + " params[row_slot + " + std::to_string(b) +
            "] is out of table row bounds.");
      }
      const int64_t raw_end = static_cast<int64_t>(pp[pool.len_slot + b]);
      if (raw_end < 0 || raw_end > max_tokens) {
        throw std::invalid_argument(
            op + " row length is out of table capacity bounds.");
      }
      if (raw_end > static_cast<int64_t>(resolved_N)) {
        throw std::invalid_argument(op + " row length exceeds max_kv_len.");
      }
      if (q_offset_slot >= 0) {
        const int64_t q_off = static_cast<int64_t>(pp[q_offset_slot + b]);
        if (q_off < 0) {
          throw std::invalid_argument(
              op + " params[q_offset_slot + " + std::to_string(b) +
              "] must be >= 0.");
        }
      }
      const int64_t row_blocks = raw_end / st.tokens_per_row;
      if (min_blocks > 0 && row_blocks < min_blocks) {
        throw std::invalid_argument(
            op + " each row must have at least topk blocks.");
      }
      if (max_kv_len == 0) {
        res.per_row_max_tok.push_back(static_cast<int>(raw_end));
        res.per_row_blocks.push_back(static_cast<int>(row_blocks));
      }
      if (can_check_pages) {
        const int64_t live_pages = (row_blocks + spr - 1) / spr;
        for (int64_t p = 0; p < live_pages; ++p) {
          const int32_t pid = tp[trow * C + p];
          if (pid < 0) {
            throw std::invalid_argument(
                op + " page table entry must be mapped for active row range.");
          }
          const int32_t ext = pid >> kDsaPoolCpuSlotBits;
          const int32_t slot = pid & kDsaPoolCpuSlotMask;
          if (ext < 0 || static_cast<size_t>(ext) >= n_extents || slot < 0 ||
              static_cast<int64_t>(slot) >= pool.extent_pages[ext]) {
            throw std::invalid_argument(
                op + " page table entry is out of extent bounds.");
          }
        }
      }
    }
  }
  return res;
}

} // namespace

void KQDsaIndexerScoreDecodePool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.dsa_indexer_score_decode_pool]";
  const size_t n_extents = extent_pages_.size();
  check_pool_indexer_inputs_cpu(inputs, n_extents, has_cand_, op);

  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(out);

  mx::array q_w = mx::array::unsafe_weak_copy(inputs[0]);
  mx::array w_w = mx::array::unsafe_weak_copy(inputs[1]);
  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[2 + e]));
  }
  mx::array table_w = mx::array::unsafe_weak_copy(inputs[2 + n_extents]);
  mx::array params_w = mx::array::unsafe_weak_copy(inputs[3 + n_extents]);
  mx::array cand_w = has_cand_
      ? mx::array::unsafe_weak_copy(inputs[4 + n_extents])
      : mx::array::unsafe_weak_copy(inputs[0]);
  mx::array out_w = mx::array::unsafe_weak_copy(out);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  const int pool_page_rows = pool_page_rows_;
  const int tokens_per_row = tokens_per_row_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int q_offset_slot = q_offset_slot_;
  const int q_offset = q_offset_;
  const int ratio = ratio_;
  const int max_kv_len = max_kv_len_;
  const bool has_cand = has_cand_;

  encoder.dispatch([q = std::move(q_w),
                    w = std::move(w_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    cand = std::move(cand_w),
                    out = std::move(out_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    pool_page_rows,
                    tokens_per_row,
                    row_slot,
                    len_slot,
                    q_offset_slot,
                    q_offset,
                    ratio,
                    max_kv_len,
                    has_cand]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const int B = q.shape(0);
    const int H = q.shape(1);
    const int QL = q.shape(2);
    const int ncol = out.shape(3);
    const int64_t T_rows = table.shape(0);
    const int64_t C_cols = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    const char* cp = has_cand ? cand.data<char>() : nullptr;
    const bool wf32 = w.dtype() == mx::float32;
    const size_t w_item = w.itemsize();

    for (int b = 0; b < B; ++b) {
      const char* wb =
          w.data<char>() + static_cast<size_t>(b) * QL * H * w_item;
      const char* cb = has_cand
          ? (cp + static_cast<size_t>(b) * QL * ncol * sizeof(int32_t))
          : nullptr;
      if (q.dtype() == mx::float16) {
        score_decode_pool_row_cpu<mx::float16_t>(
            q.data<char>() +
                static_cast<size_t>(b) * H * QL * 128 * sizeof(mx::float16_t),
            wb,
            wf32,
            cb,
            has_cand,
            slab_ptrs,
            extent_pages,
            region_offsets,
            tp,
            T_rows,
            C_cols,
            pp,
            pool_page_rows,
            tokens_per_row,
            row_slot + b,
            len_slot + b,
            q_offset_slot >= 0 ? q_offset_slot + b : -1,
            q_offset,
            ratio,
            H,
            QL,
            max_kv_len,
            ncol,
            out.data<mx::float16_t>() + static_cast<size_t>(b) * QL * ncol);
      } else {
        score_decode_pool_row_cpu<mx::bfloat16_t>(
            q.data<char>() +
                static_cast<size_t>(b) * H * QL * 128 * sizeof(mx::bfloat16_t),
            wb,
            wf32,
            cb,
            has_cand,
            slab_ptrs,
            extent_pages,
            region_offsets,
            tp,
            T_rows,
            C_cols,
            pp,
            pool_page_rows,
            tokens_per_row,
            row_slot + b,
            len_slot + b,
            q_offset_slot >= 0 ? q_offset_slot + b : -1,
            q_offset,
            ratio,
            H,
            QL,
            max_kv_len,
            ncol,
            out.data<mx::bfloat16_t>() + static_cast<size_t>(b) * QL * ncol);
      }
    }
  });
}

std::vector<mx::Shape> KQDsaIndexerScoreDecodePool::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  const int cols = has_cand_ ? inputs[4 + extent_pages_.size()].shape(2)
                             : (max_kv_len_ / tokens_per_row_);
  return {mx::Shape{q.shape(0), 1, q.shape(2), cols}};
}

bool KQDsaIndexerScoreDecodePool::is_equivalent(
    const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQDsaIndexerScoreDecodePool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ &&
      tokens_per_row_ == o->tokens_per_row_ && row_slot_ == o->row_slot_ &&
      len_slot_ == o->len_slot_ && q_offset_slot_ == o->q_offset_slot_ &&
      q_offset_ == o->q_offset_ && ratio_ == o->ratio_ &&
      max_kv_len_ == o->max_kv_len_ && has_cand_ == o->has_cand_;
}

void KQQsaBatchSparseSelectPool::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.qsa_batch_sparse_select_pool]";
  const size_t n_extents = extent_pages_.size();
  check_pool_indexer_inputs_cpu(inputs, n_extents, false, op);

  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(out);

  mx::array q_w = mx::array::unsafe_weak_copy(inputs[0]);
  mx::array w_w = mx::array::unsafe_weak_copy(inputs[1]);
  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[2 + e]));
  }
  mx::array table_w = mx::array::unsafe_weak_copy(inputs[2 + n_extents]);
  mx::array params_w = mx::array::unsafe_weak_copy(inputs[3 + n_extents]);
  mx::array out_w = mx::array::unsafe_weak_copy(out);

  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  auto q_offsets = q_offsets_;
  auto per_row_max_tok = per_row_max_tok_;
  auto per_row_blocks = per_row_blocks_;
  const int pool_page_rows = pool_page_rows_;
  const int tokens_per_row = tokens_per_row_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int q_offset_slot = q_offset_slot_;
  const int ratio = ratio_;
  const int topk = topk_;
  const int max_kv_len = max_kv_len_;

  encoder.dispatch([q = std::move(q_w),
                    w = std::move(w_w),
                    slabs = std::move(slabs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    out = std::move(out_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    q_offsets = std::move(q_offsets),
                    per_row_max_tok = std::move(per_row_max_tok),
                    per_row_blocks = std::move(per_row_blocks),
                    pool_page_rows,
                    tokens_per_row,
                    row_slot,
                    len_slot,
                    q_offset_slot,
                    ratio,
                    topk,
                    max_kv_len]() mutable {
    std::vector<const char*> slab_ptrs(slabs.size());
    for (size_t e = 0; e < slabs.size(); ++e) {
      slab_ptrs[e] = slabs[e].data<char>();
    }
    const int B = q.shape(0);
    const int H = q.shape(1);
    const int QL = q.shape(2);
    const int64_t T_rows = table.shape(0);
    const int64_t C_cols = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    const bool wf32 = w.dtype() == mx::float32;
    const size_t w_item = w.itemsize();
    int32_t* out_p = out.data<int32_t>();
    const int uniform_blocks = max_kv_len / tokens_per_row;

    for (int b = 0; b < B; ++b) {
      const int K = per_row_blocks.empty() ? uniform_blocks : per_row_blocks[b];
      const int row_max_tok =
          per_row_max_tok.empty() ? max_kv_len : per_row_max_tok[b];
      const int q_off_scalar = q_offset_slot >= 0 ? 0 : q_offsets[b];
      const char* wb =
          w.data<char>() + static_cast<size_t>(b) * QL * H * w_item;
      if (q.dtype() == mx::float16) {
        std::vector<mx::float16_t> scores(static_cast<size_t>(QL) * K);
        score_decode_pool_row_cpu<mx::float16_t>(
            q.data<char>() +
                static_cast<size_t>(b) * H * QL * 128 * sizeof(mx::float16_t),
            wb,
            wf32,
            nullptr,
            false,
            slab_ptrs,
            extent_pages,
            region_offsets,
            tp,
            T_rows,
            C_cols,
            pp,
            pool_page_rows,
            tokens_per_row,
            row_slot + b,
            len_slot + b,
            q_offset_slot >= 0 ? q_offset_slot + b : -1,
            q_off_scalar,
            ratio,
            H,
            QL,
            row_max_tok,
            K,
            scores.data());
        for (int j = 0; j < QL; ++j) {
          dsa_topk_select_row_cpu<mx::float16_t>(
              scores.data() + static_cast<size_t>(j) * K,
              K,
              topk,
              out_p + (static_cast<size_t>(b) * QL + j) * topk,
              /*nan_poison=*/true);
        }
      } else {
        std::vector<mx::bfloat16_t> scores(static_cast<size_t>(QL) * K);
        score_decode_pool_row_cpu<mx::bfloat16_t>(
            q.data<char>() +
                static_cast<size_t>(b) * H * QL * 128 * sizeof(mx::bfloat16_t),
            wb,
            wf32,
            nullptr,
            false,
            slab_ptrs,
            extent_pages,
            region_offsets,
            tp,
            T_rows,
            C_cols,
            pp,
            pool_page_rows,
            tokens_per_row,
            row_slot + b,
            len_slot + b,
            q_offset_slot >= 0 ? q_offset_slot + b : -1,
            q_off_scalar,
            ratio,
            H,
            QL,
            row_max_tok,
            K,
            scores.data());
        for (int j = 0; j < QL; ++j) {
          dsa_topk_select_row_cpu<mx::bfloat16_t>(
              scores.data() + static_cast<size_t>(j) * K,
              K,
              topk,
              out_p + (static_cast<size_t>(b) * QL + j) * topk,
              /*nan_poison=*/true);
        }
      }
    }
  });
}

std::vector<mx::Shape> KQQsaBatchSparseSelectPool::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  return {mx::Shape{q.shape(0), q.shape(2), topk_}};
}

bool KQQsaBatchSparseSelectPool::is_equivalent(
    const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQQsaBatchSparseSelectPool*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      region_offsets_ == o->region_offsets_ &&
      pool_page_rows_ == o->pool_page_rows_ &&
      tokens_per_row_ == o->tokens_per_row_ && row_slot_ == o->row_slot_ &&
      len_slot_ == o->len_slot_ && q_offset_slot_ == o->q_offset_slot_ &&
      q_offsets_ == o->q_offsets_ && ratio_ == o->ratio_ && topk_ == o->topk_ &&
      max_kv_len_ == o->max_kv_len_ &&
      per_row_max_tok_ == o->per_row_max_tok_ &&
      per_row_blocks_ == o->per_row_blocks_;
}

mx::array dsa_indexer_score_decode_pool(
    mx::array queries,
    const KVPoolRef& pool,
    mx::array weights,
    int q_offset,
    int ratio,
    int stream_idx,
    const std::optional<mx::array>& cand,
    int max_kv_len,
    int q_offset_slot,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.dsa_indexer_score_decode_pool]";

  if (queries.ndim() != 4 || weights.ndim() != 3) {
    throw std::invalid_argument(
        op + " queries must be [B, H, QL, 128] and weights [B, QL, H].");
  }
  const int B = queries.shape(0);
  const int H = queries.shape(1);
  const int QL = queries.shape(2);
  const int D = queries.shape(3);
  if (B < 1 || QL < 1 || QL > 8 || D != 128 ||
      (H != 4 && H != 8 && H != 16 && H != 32 && H != 64)) {
    throw std::invalid_argument(
        op + " expected B>=1, H in {4,8,16,32,64}, 1<=QL<=8 and D=128.");
  }
  const auto q_dt = queries.dtype();
  if (q_dt != mx::float16 && q_dt != mx::bfloat16) {
    throw std::invalid_argument(op + " queries must be float16 or bfloat16.");
  }
  if (weights.shape(0) != B || weights.shape(1) != QL ||
      weights.shape(2) != H ||
      (weights.dtype() != q_dt && weights.dtype() != mx::float32)) {
    throw std::invalid_argument(
        op + " weights must be [B, QL, H] in query dtype or float32.");
  }
  if (ratio < 1) {
    throw std::invalid_argument(op + " ratio must be >= 1.");
  }
  if (q_offset_slot < 0 && q_offset < 0) {
    throw std::invalid_argument(
        op + " q_offset must be >= 0 when q_offset_slot is not set.");
  }
  if (cand &&
      (cand->ndim() != 3 || cand->shape(0) != B || cand->shape(1) != QL ||
       cand->shape(2) < 1 ||
       (cand->dtype() != mx::int32 && cand->dtype() != mx::uint32))) {
    throw std::invalid_argument(
        op + " cand must be int32 or uint32 [B, QL, NC] with NC >= 1.");
  }

  auto v = validate_indexer_pool(
      pool,
      stream_idx,
      B,
      q_dt,
      max_kv_len,
      q_offset_slot,
      /*min_blocks=*/0,
      /*check_active_pages=*/!cand.has_value(),
      op);

  const int out_cols =
      cand ? cand->shape(2) : (v.resolved_max_kv_len / v.tokens_per_row);

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 5);
  inputs.push_back(kq_row_major(std::move(queries), s));
  inputs.push_back(kq_row_major(std::move(weights), s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  if (cand) {
    inputs.push_back(kq_row_major(mx::astype(*cand, mx::int32, s), s));
  }

  return mx::array(
      mx::Shape{B, 1, QL, out_cols},
      q_dt,
      std::make_shared<KQDsaIndexerScoreDecodePool>(
          s,
          pool.extent_pages,
          std::move(v.stream_region_offsets),
          pool.pool_page_rows,
          v.tokens_per_row,
          pool.row_slot,
          pool.len_slot,
          q_offset_slot,
          q_offset,
          ratio,
          v.resolved_max_kv_len,
          cand.has_value()),
      std::move(inputs));
}

mx::array qsa_batch_sparse_select_pool(
    mx::array queries,
    const KVPoolRef& pool,
    mx::array weights,
    std::vector<int> q_offsets,
    int ratio,
    int topk,
    int stream_idx,
    int max_kv_len,
    int q_offset_slot,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.qsa_batch_sparse_select_pool]";

  if (queries.ndim() != 4 || weights.ndim() != 3) {
    throw std::invalid_argument(
        op + " queries must be [B, H, L, 128] and weights [B, L, H].");
  }
  const int B = queries.shape(0);
  const int H = queries.shape(1);
  const int QL = queries.shape(2);
  const int D = queries.shape(3);
  if (B < 1 || QL < 1 || QL > 8 || D != 128 ||
      (H != 4 && H != 8 && H != 16 && H != 32 && H != 64)) {
    throw std::invalid_argument(
        op + " expected B>=1, H in {4,8,16,32,64}, 1<=L<=8 and D=128.");
  }
  const auto q_dt = queries.dtype();
  if (q_dt != mx::float16 && q_dt != mx::bfloat16) {
    throw std::invalid_argument(op + " queries must be float16 or bfloat16.");
  }
  if (weights.shape(0) != B || weights.shape(1) != QL ||
      weights.shape(2) != H ||
      (weights.dtype() != q_dt && weights.dtype() != mx::float32)) {
    throw std::invalid_argument(
        op + " weights must be [B, L, H] in query dtype or float32.");
  }
  if (ratio < 1) {
    throw std::invalid_argument(op + " ratio must be >= 1.");
  }
  if (topk != 511 && topk != 512 && topk != 2048) {
    throw std::invalid_argument(op + " topk must be 511, 512 or 2048.");
  }
  if (q_offset_slot >= 0) {
    if (!q_offsets.empty()) {
      throw std::invalid_argument(
          op + " pass either q_offsets or q_offset_slot, not both.");
    }
  } else {
    if (static_cast<int>(q_offsets.size()) != B) {
      throw std::invalid_argument(
          op + " q_offsets must have length B when q_offset_slot is not set.");
    }
    for (int b = 0; b < B; ++b) {
      if (q_offsets[b] < 0) {
        throw std::invalid_argument(op + " q_offsets must be non-negative.");
      }
    }
  }

  auto v = validate_indexer_pool(
      pool,
      stream_idx,
      B,
      q_dt,
      max_kv_len,
      q_offset_slot,
      /*min_blocks=*/topk,
      /*check_active_pages=*/true,
      op);

  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 4);
  inputs.push_back(kq_row_major(std::move(queries), s));
  inputs.push_back(kq_row_major(std::move(weights), s));
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);

  return mx::array(
      mx::Shape{B, QL, topk},
      mx::int32,
      std::make_shared<KQQsaBatchSparseSelectPool>(
          s,
          pool.extent_pages,
          std::move(v.stream_region_offsets),
          pool.pool_page_rows,
          v.tokens_per_row,
          pool.row_slot,
          pool.len_slot,
          q_offset_slot,
          std::move(q_offsets),
          ratio,
          topk,
          v.resolved_max_kv_len,
          std::move(v.per_row_max_tok),
          std::move(v.per_row_blocks)),
      std::move(inputs));
}

} // namespace mlx_kquant

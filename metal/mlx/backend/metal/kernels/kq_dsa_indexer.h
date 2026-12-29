// DeepSeek-V4-Flash lightning-indexer kernels, ported from omlx glm_moe_dsa
// steel_dsa_indexer_score.h (also (c) 2026 Apple Inc.) with the kernels
// renamed into the kq_ namespace and the top-k params struct self-hosted
// (kq_dsa_params.h). omlx is Apache-2.0: see mlx_kquant/licenses/
// omlx-LICENSE. Two kernels:
//
//  * kq_dsa_indexer_score -- steel GEMM computing, per query row m and key
//    column n, sum_h relu(q[h,m] . k[n]) * w[h,m]: the indexer relevance
//    score whose per-row top-k picks the pooled tokens the sparse-attention
//    kernel gathers. Function constants select causal masking (300) and the
//    [L, H] weights layout (301).
//
//  * kq_dsa_topk_indices_16bit -- one-threadgroup-per-row 2-pass radix
//    select over the 16-bit orderable transform of fp16/bf16 scores,
//    emitting TOPK uint32 indices per row. Ties at the threshold key are
//    admitted lowest-index-first, matching argpartition's index-order
//    tie-break; the order inside the row is not sorted. Function constant
//    302 is accepted for ABI parity and has no effect.
//
//  * kq_dsa_topk_hist_hi, kq_dsa_topk_hist_lo, kq_dsa_topk_emit -- the same
//    select with each row split over CHUNKS threadgroups, one dispatch
//    per kernel. CHUNKS is a template constant: read at run time, the
//    chunk arithmetic costs more than a short row's scan. The emitted array is
//    the one-threadgroup array bit for bit.
//
// The score kernel is omlx's with the renames, a head weight type of its
// own (WT, the score type or float) and a pool ratio in the causal rule.
// The top-k emission is intentionally not omlx's: omlx compacts through
// atomic counters, which is nondeterministic under 16-bit tie pileup; do
// not re-take it on an omlx sync.

#pragma once

#include "mlx/backend/metal/kernels/kq_dsa_params.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"

using namespace mlx::steel;

constant bool kq_dsa_do_causal [[function_constant(300)]];
constant bool kq_dsa_weights_lh [[function_constant(301)]];
constant bool kq_dsa_bucketed_topk [[function_constant(302)]];
constant int kq_dsa_pool_ext_class_fc [[function_constant(303)]];
constant int kq_dsa_pool_ext_class =
    is_function_constant_defined(kq_dsa_pool_ext_class_fc)
    ? kq_dsa_pool_ext_class_fc
    : 1;
constant bool kq_dsa_pool_cand_fc [[function_constant(304)]];
constant bool kq_dsa_pool_cand =
    is_function_constant_defined(kq_dsa_pool_cand_fc) ? kq_dsa_pool_cand_fc
                                                      : false;
constant bool kq_dsa_pool_wf32_fc [[function_constant(305)]];
constant bool kq_dsa_pool_wf32 =
    is_function_constant_defined(kq_dsa_pool_wf32_fc) ? kq_dsa_pool_wf32_fc
                                                      : false;

template <typename T>
METAL_FUNC uint kq_dsa_ordered_key_16(T x) {
  const ushort bits = as_type<ushort>(x);
  return (bits & 0x8000) ? uint((~bits) & 0xffff) : uint(bits | 0x8000);
}

// Raw-bit NaN checks (immune to Metal fast-math).
METAL_FUNC bool kq_dsa_is_nan_16(half x) {
  return (as_type<ushort>(x) & 0x7FFFu) > 0x7C00u;
}

METAL_FUNC bool kq_dsa_is_nan_16(bfloat16_t x) {
  return (as_type<ushort>(x) & 0x7FFFu) > 0x7F80u;
}

// The index range one thread scans. A row is cut into `chunks`
// contiguous chunks, one per threadgroup, and a chunk into one contiguous
// range per thread, so ranges in (chunk, thread) order are index order.
// The select reads the row three times, and a strided walk would touch
// every cache line of it from every thread. `valid` is the scan limit of
// the row. `prefix` marks a causal row at or under topk: it has no select
// to run and emits its valid prefix.
struct KQDsaTopKRange {
  int lo;
  int hi;
  int valid;
  bool prefix;
};

METAL_FUNC KQDsaTopKRange kq_dsa_topk_range(
    const constant KQDsaTopKParams* params,
    uint row,
    uint chunk,
    uint otid,
    int chunks,
    int threads) {
  KQDsaTopKRange r;
  r.valid = params->K;
  r.prefix = false;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    r.valid =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    r.prefix = r.valid <= params->topk;
  }
  const int span = (r.valid + chunks - 1) / chunks;
  const int c0 = metal::min(r.valid, int(chunk) * span);
  const int c1 = metal::min(r.valid, c0 + span);
  const int per = (c1 - c0 + threads - 1) / threads;
  r.lo = metal::min(c1, c0 + int(otid) * per);
  r.hi = metal::min(c1, r.lo + per);
  return r;
}

// Running sum of v over the first 256 threads in thread order, this thread
// included, for two counters at once. Holds one barrier. Thread t carries
// histogram bin 255 - t, so the sum counts keys from the top bin down and
// the one thread whose bin crosses topk knows the threshold: no thread
// walks the bins alone.
METAL_FUNC uint2 kq_dsa_topk_scan(
    uint2 v,
    threadgroup uint2* sg_run,
    uint otid,
    uint simd_lane,
    uint simd_group) {
  uint2 run = simd_prefix_inclusive_sum(v);
  if (otid < 256 && simd_lane == 31) {
    sg_run[simd_group] = run;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (otid < 256) {
    for (uint g = 0; g < simd_group; ++g) {
      run += sg_run[g];
    }
  }
  return run;
}

// Stable index-ordered compaction, so the emitted array is bitwise
// reproducible. Keys above the threshold fill [0, greater), threshold ties
// fill [greater, topk) lowest-index-first. A thread counts its range, takes
// its output position from the counts of the threads before it, then
// writes: one barrier for a range of any length. gt_base and tie_base are
// the positions of the first thread of this threadgroup.
template <typename T, typename O>
METAL_FUNC void kq_dsa_topk_compact(
    const device T* row_scores,
    device O* row_out,
    int lo,
    int hi,
    uint threshold_key,
    uint gt_base,
    uint tie_base,
    uint topk,
    threadgroup uint2* sg_cnt,
    uint simd_lane,
    uint simd_group) {
  uint2 n = uint2(0);
  for (int i = lo; i < hi; ++i) {
    const uint key = kq_dsa_ordered_key_16(row_scores[i]);
    n += uint2(uint(key > threshold_key), uint(key == threshold_key));
  }
  uint2 pos = simd_prefix_exclusive_sum(n);
  if (simd_lane == 31) {
    sg_cnt[simd_group] = pos + n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pos += uint2(gt_base, tie_base);
  for (uint g = 0; g < simd_group; ++g) {
    pos += sg_cnt[g];
  }
  if (n.x + n.y != 0) {
    for (int i = lo; i < hi; ++i) {
      const uint key = kq_dsa_ordered_key_16(row_scores[i]);
      if (key > threshold_key) {
        row_out[pos.x++] = O(i);
      } else if (key == threshold_key) {
        if (pos.y < topk) {
          row_out[pos.y] = O(i);
        }
        ++pos.y;
      }
    }
  }
}

template <typename T, typename O, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void
kq_dsa_topk_indices_16bit(
    const device T* scores [[buffer(0)]],
    device O* out [[buffer(1)]],
    const constant KQDsaTopKParams* params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (row >= uint(params->rows)) {
    return;
  }

  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint has_nan;
  threadgroup uint2 sg_run[8];
  threadgroup uint2 sg_cnt[THREADS / 32];
  threadgroup uint state[4];

  const uint otid = simd_group * 32 + simd_lane;
  const int bin = 255 - int(otid);
  if (otid < 256) {
    atomic_store_explicit(&hist[otid], 0, memory_order_relaxed);
  }
  if (otid == 0) {
    atomic_store_explicit(&has_nan, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* row_scores = scores + size_t(row) * params->K;
  device O* row_out = out + size_t(row) * TOPK;

  const KQDsaTopKRange r = kq_dsa_topk_range(params, row, 0, otid, 1, THREADS);
  if (r.prefix) {
    if (params->nan_poison) {
      bool saw_nan = false;
      for (int i = r.lo; i < r.hi; ++i) {
        saw_nan |= kq_dsa_is_nan_16(row_scores[i]);
      }
      if (simd_any(saw_nan) && simd_lane == 0) {
        atomic_store_explicit(&has_nan, 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (atomic_load_explicit(&has_nan, memory_order_relaxed) != 0u) {
        for (int i = int(tid); i < TOPK; i += THREADS) {
          row_out[i] = O(0xFFFFFFFFu);
        }
        return;
      }
    }
    for (int i = int(tid); i < TOPK; i += THREADS) {
      row_out[i] = O(i < r.valid ? i : 0);
    }
    return;
  }

  if (params->nan_poison) {
    bool saw_nan = false;
    for (int i = r.lo; i < r.hi; ++i) {
      const T sv = row_scores[i];
      saw_nan |= kq_dsa_is_nan_16(sv);
      const uint key = kq_dsa_ordered_key_16(sv);
      atomic_fetch_add_explicit(&hist[key >> 8], 1, memory_order_relaxed);
    }
    if (simd_any(saw_nan) && simd_lane == 0) {
      atomic_store_explicit(&has_nan, 1u, memory_order_relaxed);
    }
  } else {
    for (int i = r.lo; i < r.hi; ++i) {
      const uint key = kq_dsa_ordered_key_16(row_scores[i]);
      atomic_fetch_add_explicit(&hist[key >> 8], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (params->nan_poison &&
      atomic_load_explicit(&has_nan, memory_order_relaxed) != 0u) {
    for (int i = int(tid); i < TOPK; i += THREADS) {
      row_out[i] = O(0xFFFFFFFFu);
    }
    return;
  }

  uint2 v = uint2(0);
  if (otid < 256) {
    v.x = atomic_load_explicit(&hist[bin], memory_order_relaxed);
  }
  uint2 run = kq_dsa_topk_scan(v, sg_run, otid, simd_lane, simd_group);
  if (otid < 256) {
    if (run.x >= uint(TOPK) && run.x - v.x < uint(TOPK)) {
      state[0] = uint(bin);
      state[1] = run.x - v.x;
    }
    atomic_store_explicit(&hist[otid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint threshold_hi = state[0];
  for (int i = r.lo; i < r.hi; ++i) {
    const uint key = kq_dsa_ordered_key_16(row_scores[i]);
    if ((key >> 8) == threshold_hi) {
      atomic_fetch_add_explicit(&hist[key & 0xff], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  v = uint2(0);
  if (otid < 256) {
    v.x = atomic_load_explicit(&hist[bin], memory_order_relaxed);
  }
  run = kq_dsa_topk_scan(v, sg_run, otid, simd_lane, simd_group);
  if (otid < 256) {
    const uint above = state[1] + run.x - v.x;
    if (above + v.x >= uint(TOPK) && above < uint(TOPK)) {
      state[2] = (threshold_hi << 8) | uint(bin);
      state[3] = above;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  kq_dsa_topk_compact(
      row_scores,
      row_out,
      r.lo,
      r.hi,
      state[2],
      0u,
      state[3],
      uint(TOPK),
      sg_cnt,
      simd_lane,
      simd_group);
  (void)kq_dsa_bucketed_topk; // unused: emission is identical in both modes
}

// Split select, dispatch 1 of 3: the high-byte histogram of one chunk.
// hist_hi is [rows, CHUNKS, 256].
template <typename T, int CHUNKS, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void kq_dsa_topk_hist_hi(
    const device T* scores [[buffer(0)]],
    device uint* hist_hi [[buffer(1)]],
    const constant KQDsaTopKParams* params [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg / uint(CHUNKS);
  const uint chunk = tg % uint(CHUNKS);
  if (row >= uint(params->rows)) {
    return;
  }

  threadgroup atomic_uint hist[256];
  const uint otid = simd_group * 32 + simd_lane;
  if (otid < 256) {
    atomic_store_explicit(&hist[otid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const KQDsaTopKRange r =
      kq_dsa_topk_range(params, row, chunk, otid, CHUNKS, THREADS);
  if (r.prefix) {
    return;
  }
  const device T* row_scores = scores + size_t(row) * params->K;
  for (int i = r.lo; i < r.hi; ++i) {
    const uint key = kq_dsa_ordered_key_16(row_scores[i]);
    atomic_fetch_add_explicit(&hist[key >> 8], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (otid < 256) {
    hist_hi[(size_t(row) * CHUNKS + chunk) * 256 + otid] =
        atomic_load_explicit(&hist[otid], memory_order_relaxed);
  }
}

// Split select, dispatch 2 of 3: every threadgroup sums the high-byte
// histograms of the row, finds the threshold high byte, and counts the low
// bytes of its chunk inside that bucket. hist_lo is
// [rows, CHUNKS, KQ_DSA_TOPK_LO_STRIDE]: 256 low-byte counts, then the
// threshold high byte, the keys of the row above it, and the keys above it
// in the chunks before this one.
template <typename T, int CHUNKS, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void kq_dsa_topk_hist_lo(
    const device T* scores [[buffer(0)]],
    const device uint* hist_hi [[buffer(1)]],
    device uint* hist_lo [[buffer(2)]],
    const constant KQDsaTopKParams* params [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg / uint(CHUNKS);
  const uint chunk = tg % uint(CHUNKS);
  if (row >= uint(params->rows)) {
    return;
  }

  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint has_nan;
  threadgroup uint2 sg_run[8];
  threadgroup uint state[3];

  const uint otid = simd_group * 32 + simd_lane;
  const int bin = 255 - int(otid);
  const KQDsaTopKRange r =
      kq_dsa_topk_range(params, row, chunk, otid, CHUNKS, THREADS);
  const size_t row_base = size_t(row) * CHUNKS;
  if (r.prefix) {
    if (params->nan_poison) {
      if (otid == 0) {
        atomic_store_explicit(&has_nan, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const device T* row_scores = scores + size_t(row) * params->K;
      bool saw_nan = false;
      for (int i = r.lo; i < r.hi; ++i) {
        saw_nan |= kq_dsa_is_nan_16(row_scores[i]);
      }
      if (simd_any(saw_nan) && simd_lane == 0) {
        atomic_store_explicit(&has_nan, 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (otid == 0) {
        hist_lo[(row_base + chunk) * KQ_DSA_TOPK_LO_STRIDE + 259] =
            atomic_load_explicit(&has_nan, memory_order_relaxed);
      }
    }
    return;
  }
  const uint topk = uint(params->topk);

  // x: the bin over the whole row. y: the bin over the chunks before this.
  uint2 v = uint2(0);
  if (otid < 256) {
    for (int c = 0; c < CHUNKS; ++c) {
      const uint n = hist_hi[(row_base + c) * 256 + bin];
      v.x += n;
      v.y += c < int(chunk) ? n : 0u;
    }
    atomic_store_explicit(&hist[otid], 0, memory_order_relaxed);
  }
  if (otid == 0) {
    atomic_store_explicit(&has_nan, 0u, memory_order_relaxed);
  }
  const uint2 run = kq_dsa_topk_scan(v, sg_run, otid, simd_lane, simd_group);
  if (otid < 256 && run.x >= topk && run.x - v.x < topk) {
    state[0] = uint(bin);
    state[1] = run.x - v.x;
    state[2] = run.y - v.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint threshold_hi = state[0];
  const device T* row_scores = scores + size_t(row) * params->K;
  if (params->nan_poison) {
    bool saw_nan = false;
    for (int i = r.lo; i < r.hi; ++i) {
      const T sv = row_scores[i];
      saw_nan |= kq_dsa_is_nan_16(sv);
      const uint key = kq_dsa_ordered_key_16(sv);
      if ((key >> 8) == threshold_hi) {
        atomic_fetch_add_explicit(&hist[key & 0xff], 1, memory_order_relaxed);
      }
    }
    if (simd_any(saw_nan) && simd_lane == 0) {
      atomic_store_explicit(&has_nan, 1u, memory_order_relaxed);
    }
  } else {
    for (int i = r.lo; i < r.hi; ++i) {
      const uint key = kq_dsa_ordered_key_16(row_scores[i]);
      if ((key >> 8) == threshold_hi) {
        atomic_fetch_add_explicit(&hist[key & 0xff], 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint* o = hist_lo + (row_base + chunk) * KQ_DSA_TOPK_LO_STRIDE;
  if (otid < 256) {
    o[otid] = atomic_load_explicit(&hist[otid], memory_order_relaxed);
  }
  if (otid < 3) {
    o[256 + otid] = state[otid];
  }
  if (otid == 0) {
    o[259] = params->nan_poison
        ? atomic_load_explicit(&has_nan, memory_order_relaxed)
        : 0u;
  }
}

// Split select, dispatch 3 of 3: every threadgroup sums the low-byte
// histograms of the row, finds the threshold key and where its chunk
// starts in the output, and compacts its chunk.
template <typename T, typename O, int CHUNKS, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void kq_dsa_topk_emit(
    const device T* scores [[buffer(0)]],
    const device uint* hist_lo [[buffer(1)]],
    device O* out [[buffer(2)]],
    const constant KQDsaTopKParams* params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg / uint(CHUNKS);
  const uint chunk = tg % uint(CHUNKS);
  if (row >= uint(params->rows)) {
    return;
  }

  threadgroup uint2 sg_run[8];
  threadgroup uint2 sg_cnt[THREADS / 32];
  threadgroup uint state[3];

  const uint otid = simd_group * 32 + simd_lane;
  const int bin = 255 - int(otid);
  const uint topk = uint(params->topk);
  device O* row_out = out + size_t(row) * params->topk;
  const KQDsaTopKRange r =
      kq_dsa_topk_range(params, row, chunk, otid, CHUNKS, THREADS);
  const size_t row_base = size_t(row) * CHUNKS;
  if (params->nan_poison) {
    uint row_nan = 0u;
    for (int c = 0; c < CHUNKS; ++c) {
      row_nan |= hist_lo[(row_base + c) * KQ_DSA_TOPK_LO_STRIDE + 259];
    }
    if (row_nan != 0u) {
      if (chunk == 0) {
        for (int i = int(tid); i < params->topk; i += THREADS) {
          row_out[i] = O(0xFFFFFFFFu);
        }
      }
      return;
    }
  }
  if (r.prefix) {
    if (chunk == 0) {
      for (int i = int(tid); i < params->topk; i += THREADS) {
        row_out[i] = O(i < r.valid ? i : 0);
      }
    }
    return;
  }
  const device uint* mine =
      hist_lo + (row_base + chunk) * KQ_DSA_TOPK_LO_STRIDE;

  uint2 v = uint2(0);
  if (otid < 256) {
    for (int c = 0; c < CHUNKS; ++c) {
      const uint n = hist_lo[(row_base + c) * KQ_DSA_TOPK_LO_STRIDE + bin];
      v.x += n;
      v.y += c < int(chunk) ? n : 0u;
    }
  }
  const uint2 run = kq_dsa_topk_scan(v, sg_run, otid, simd_lane, simd_group);
  if (otid < 256) {
    const uint above = mine[257] + run.x - v.x;
    if (above + v.x >= topk && above < topk) {
      state[0] = (mine[256] << 8) | uint(bin);
      state[1] = mine[258] + run.y - v.y;
      state[2] = above + v.y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  kq_dsa_topk_compact(
      scores + size_t(row) * params->K,
      row_out,
      r.lo,
      r.hi,
      state[0],
      state[1],
      state[2],
      topk,
      sg_cnt,
      simd_lane,
      simd_group);
}

template <typename T, typename WT, int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void
kq_dsa_indexer_score(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device WT* W [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant GEMMParams* params [[buffer(4)]],
    const constant int& H [[buffer(5)]],
    const constant int& unused_causal_prefix_topk [[buffer(6)]],
    const constant bool& skip_causal_future_store [[buffer(7)]],
    const constant int& q_offset [[buffer(8)]],
    const constant int& causal_ratio [[buffer(9)]],
    const constant int& col_offset [[buffer(10)]],
    const constant int& n_live [[buffer(11)]],
    const constant int& m_live [[buffer(12)]],
    const constant int& k_batch_rows [[buffer(13)]],
    const constant int& k_col_base [[buffer(14)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  (void)lid;

  using gemm_kernel =
      GEMMKernel<T, T, BM, BN, BK, WM, WN, false, true, true, true, float>;

  using loader_a_t = typename gemm_kernel::loader_a_t;
  using loader_b_t = typename gemm_kernel::loader_b_t;
  using mma_t = typename gemm_kernel::mma_t;

  const int tid_y = ((tid.y) << params->swizzle_log) +
      ((tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = (tid.x) >> params->swizzle_log;

  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }

  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  if (c_row >= m_live) {
    return;
  }

  const int M = params->M;
  const int N = params->N;
  const int D = params->K;
  constexpr int THREADS = WM * WN * 32;
  const int thread_idx = int(simd_group_id) * 32 + int(simd_lane_id);
  // A key column stands for causal_ratio positions: row m sees the
  // columns under (q_offset + m + 1) / causal_ratio. `seen` is that
  // count for the tile's last row.
  const int qpos_lim = q_offset + metal::min(c_row + BM, m_live);
  const int seen = qpos_lim <= 0 ? 0 : qpos_lim / causal_ratio;

  if (kq_dsa_do_causal) {
    if (col_offset + c_col >= seen) {
      if (skip_causal_future_store) {
        return;
      }
      device T* Dst =
          O + size_t(tid.z) * m_live * N + size_t(c_row) * params->ldd + c_col;
      for (int e = thread_idx; e < BM * BN; e += THREADS) {
        const int row = e / BN;
        const int col = e - row * BN;
        if (c_row + row < m_live && c_col + col < N) {
          Dst[size_t(row) * params->ldd + col] = static_cast<T>(-INFINITY);
        }
      }
      return;
    }
  }

  if (kq_dsa_do_causal && unused_causal_prefix_topk > 0 && col_offset == 0) {
    if (seen <= unused_causal_prefix_topk) {
      return;
    }
  }

  Q += size_t(tid.z) * H * M * D;
  K += (size_t(tid.z) * k_batch_rows + size_t(k_col_base)) * D;
  W += size_t(tid.z) * H * M;
  O += size_t(tid.z) * m_live * N + size_t(c_row) * params->ldd + c_col;

  threadgroup T As[gemm_kernel::tgp_mem_size_a];
  threadgroup T Bs[gemm_kernel::tgp_mem_size_b];

  thread mma_t mma_op(simd_group_id, simd_lane_id);

  float accum[decltype(mma_op.Ctile)::kElemsPerTile];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; ++i) {
    accum[i] = 0.0f;
  }

  for (int h = 0; h < H; ++h) {
    mma_op.Ctile.clear();

    const device T* A = Q + size_t(h) * M * D + size_t(c_row) * D;
    const device T* B = K + size_t(c_col) * D;

    thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);

    for (int d = 0; d < params->gemm_k_iterations_aligned; ++d) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();

      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);

      loader_a.next();
      loader_b.next();
    }

    threadgroup_barrier(mem_flags::mem_none);

    short ai = 0;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
      const int row = c_row + mma_op.sm + i * mma_t::TM_stride;
      const float weight = kq_dsa_weights_lh
          ? static_cast<float>(W[size_t(row) * H + h])
          : static_cast<float>(W[size_t(h) * M + row]);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
        thread const auto& frag = mma_op.Ctile.frag_at(i, j);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
          accum[ai++] += max(frag[e], 0.0f) * weight;
        }
      }
    }
  }

  device T* Dst = O + size_t(mma_op.sm) * params->ldd + mma_op.sn;
  short ai = 0;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
    const int row = c_row + mma_op.sm + i * mma_t::TM_stride;
    const int qpos = q_offset + row + 1;
    const int row_seen = qpos <= 0 ? 0 : qpos / causal_ratio;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
      const int col_base = c_col + mma_op.sn + j * mma_t::TN_stride;
      const int out_base =
          (i * decltype(mma_op.Ctile)::kFragRows) * WM * params->ldd +
          (j * decltype(mma_op.Ctile)::kFragCols) * WN;
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
        const int col = col_base + e;
        const bool future =
            col >= n_live || (kq_dsa_do_causal && col_offset + col >= row_seen);
        const T value =
            future ? static_cast<T>(-INFINITY) : static_cast<T>(accum[ai]);
        if (row < m_live) {
          Dst[out_base + e] = value;
        }
        ai++;
      }
    }
  }
}

// Copy a ragged key slab [B, n_live, 128] of 16-bit elements from src
// (batch stride k_batch_rows, starting at col0) into zero-padded
// dst [B, n_pad, 128]. 16 threads per row (16 bytes / 8 ushorts per thread).
[[kernel]] void kq_dsa_copy_pad_k(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    const constant int& k_batch_rows [[buffer(2)]],
    const constant int& col0 [[buffer(3)]],
    const constant int& n_live [[buffer(4)]],
    const constant int& n_pad [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int row = int(gid.x) >> 4;
  const int vec = int(gid.x) & 15;
  if (row >= n_pad) {
    return;
  }
  const int b = int(gid.y);
  device uint4* dp =
      (device uint4*)(dst + (size_t(b) * n_pad + size_t(row)) * 128) + vec;
  if (row < n_live) {
    const device uint4* sp =
        (const device uint4*)(src +
                              (size_t(b) * k_batch_rows + size_t(col0 + row)) *
                                  128) +
        vec;
    *dp = *sp;
  } else {
    *dp = uint4(0);
  }
}

// Merge one slab's top-K indices into the running global top-K per row.
// When init is true (first slab), gathers the slab's ordered keys and global
// indices into (best_keys, best_idx). Otherwise bitonic-sorts the 2 * TOPK
// union descending by score (lowest index first on ties) and keeps the top K.
template <int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void kq_dsa_topk_merge(
    const device ushort* slab_scores [[buffer(0)]],
    const device uint* slab_idx [[buffer(1)]],
    device ushort* best_keys [[buffer(2)]],
    device uint* best_idx [[buffer(3)]],
    const constant int& rows [[buffer(4)]],
    const constant int& s_stride [[buffer(5)]],
    const constant int& col_offset [[buffer(6)]],
    const constant int& n_live [[buffer(7)]],
    const constant bool& init [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (int(row) >= rows) {
    return;
  }
  const device ushort* rs = slab_scores + size_t(row) * s_stride;
  const device uint* si = slab_idx + size_t(row) * TOPK;
  device ushort* bk = best_keys + size_t(row) * TOPK;
  device uint* bi = best_idx + size_t(row) * TOPK;

  if (init) {
    for (int i = int(tid); i < TOPK; i += THREADS) {
      const uint li = si[i];
      const uint key =
          li < uint(n_live) ? max(1u, kq_dsa_ordered_key_16(rs[li])) : 0u;
      bk[i] = ushort(key);
      bi[i] = uint(col_offset) + li;
    }
    return;
  }

  constexpr int P2 = 2 * TOPK;
  threadgroup ushort tkey[P2];
  threadgroup uint tidx[P2];

  for (int i = int(tid); i < TOPK; i += THREADS) {
    tkey[i] = bk[i];
    tidx[i] = bi[i];
    const uint li = si[i];
    const uint key =
        li < uint(n_live) ? max(1u, kq_dsa_ordered_key_16(rs[li])) : 0u;
    tkey[TOPK + i] = ushort(key);
    tidx[TOPK + i] = uint(col_offset) + li;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 2; k <= P2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int pair = int(tid); pair < (P2 >> 1); pair += THREADS) {
        const int low = pair & (j - 1);
        const int idx = ((pair - low) << 1) | low;
        const int ixj = idx | j;
        const bool wf = (idx & k) == 0;
        const ushort ka = tkey[idx];
        const uint ia = tidx[idx];
        const ushort kb = tkey[ixj];
        const uint ib = tidx[ixj];
        const bool swap = wf ? (kb > ka || (kb == ka && ib < ia))
                             : (ka > kb || (ka == kb && ia < ib));
        if (swap) {
          tkey[idx] = kb;
          tidx[idx] = ib;
          tkey[ixj] = ka;
          tidx[ixj] = ia;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int i = int(tid); i < TOPK; i += THREADS) {
    bk[i] = tkey[i];
    bi[i] = tidx[i];
  }
}

// Decode-width score: sum_h relu(q[h, j] . k[r]) * w[j, h] for QL <= 4
// query rows against every pooled row, never materializing the [H, P]
// per-head scores. Each threadgroup stages the query block for one row j
// in threadgroup memory and streams its key range in NB x 8 row blocks:
// S[heads, keys] = Q K^T over 8x8 tiles, relu, then the weighted head sum
// is one more tile product with the head weights in row 0 of an otherwise
// zero tile, so row 0 of the accumulator holds the scores. The keys are
// the only DRAM traffic; H below 8 is padded with zero rows. Pooled
// visibility follows PoolingCache.make_mask: row r is visible to query j
// iff r < (q_offset + j + 1) / ratio, and every row is visible when
// QL == 1; invisible rows score the dtype's finite min so the radix top-k
// orders them last. WT is the head-weight storage type: fp32 keeps
// sign-free head gates exact for the runtimes that pin them (glm5).
// CAND: column c of query j scores key row C[b, j, c] instead of row c
// (the candidate list of a two-level top-k), the output is [B, 1, QL, NC]
// and a negative or out-of-range entry scores the finite min.
// PAIR (4 heads, 2 to 4 query rows, not CAND): a query tile has 8 rows and
// 4 heads
// fill half of it, so two queries share one tile, heads of the second in
// rows 4 to 7, and their head weights sit in rows 0 and 1 of the weight
// tile. Every query tile is staged at once and a key block is read once
// for all of them. A row's scores are the scores it gets alone, bit for
// bit: the other query's products meet zero weights.
// KT (PT rows) continues K: key row r < P reads K, row r >= P reads row
// r - P of KT, so a pool held as a base and a tail is scored in one call.
// PT is 0 without a tail, and KT is then never read.
template <
    typename T,
    int QL,
    int H = 64,
    int D = 128,
    int SGS = 8,
    int NB = 1,
    typename WT = T,
    bool CAND = false,
    bool PAIR = false>
[[kernel, max_total_threads_per_threadgroup(SGS * 32)]] void
kq_dsa_indexer_score_decode(
    const device T* Q [[buffer(0)]], // [B, H, QL, D]
    const device T* K [[buffer(1)]], // [B, P, D]
    const device WT* W [[buffer(2)]], // [B, QL, H]
    device T* out [[buffer(3)]], // [B, 1, QL, P] or [B, 1, QL, NC]
    const constant int& P [[buffer(4)]],
    const constant int& q_offset [[buffer(5)]],
    const constant int& ratio [[buffer(6)]],
    const constant int& keys_per_tg [[buffer(7)]],
    const device int* C [[buffer(8)]], // [B, QL, NC] key rows (CAND)
    const constant int& NC [[buffer(9)]],
    const device T* KT [[buffer(10)]], // [B, PT, D]
    const constant int& PT [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    ushort simd_gid [[simdgroup_index_in_threadgroup]],
    ushort simd_lid [[thread_index_in_simdgroup]]) {
  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;
  constexpr int NHT = (H + 7) / 8;
  constexpr int HP = NHT * 8;
  constexpr int NDT = D / 8;
  constexpr int CH = D / 8; // 8-wide chunks per row
  constexpr int LD = D + 8; // padded row (bank spread, 16-byte aligned)
  constexpr int KB = NB * 8;
  constexpr int NTH = SGS * 32;
  // Query tiles staged at once, and passes over the keys.
  constexpr int NQT = PAIR ? (QL + 1) / 2 : 1;
  constexpr int NPASS = PAIR ? 1 : QL;

  threadgroup T Qs[NQT * HP * LD];
  threadgroup float Wsm[NQT * NHT * 64];
  // Staged key rows: one tile per simdgroup under CAND (every block is
  // staged), two otherwise: the last block of the pool and the block across
  // the base and tail boundary, which different simdgroups may stage at
  // once.
  constexpr int NKT = CAND ? SGS : 2;
  threadgroup T Ktail[NKT * KB * LD];
  threadgroup float Os[SGS * 64];

  const int PA = P + PT; // key rows over both segments
  const int ncol = CAND ? NC : PA;
  const int b = int(tid.z);
  const int tg0 = int(tid.x) * keys_per_tg;
  if (tg0 >= ncol) {
    return;
  }
  const int tg1 = metal::min(ncol, tg0 + keys_per_tg);
  const int nblk = (tg1 - tg0 + KB - 1) / KB;
  const int tidx = int(simd_gid) * 32 + int(simd_lid);

  if (HP > H && !PAIR) {
    for (int i = tidx; i < (HP - H) * LD; i += NTH) {
      Qs[H * LD + i] = T(0);
    }
  }

  const device T* qb = Q + size_t(b) * H * QL * D;
  const device WT* wb = W + size_t(b) * QL * H;
  const device T* kb = K + size_t(b) * size_t(P) * D;
  const device T* ktb = KT + size_t(b) * size_t(PT) * D;
  device T* ob = out + size_t(b) * QL * size_t(ncol);

  for (int pass = 0; pass < NPASS; ++pass) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (PAIR) {
      for (int c = tidx; c < NQT * 8 * CH; c += NTH) {
        const int row = c / CH; // tile row: head row % 4 of query row / 4
        const int d = (c % CH) * 8;
        const int j = row / 4;
        *reinterpret_cast<threadgroup vec<T, 8>*>(Qs + row * LD + d) = j < QL
            ? *reinterpret_cast<const device vec<T, 8>*>(
                  qb + (size_t(row % 4) * QL + j) * D + d)
            : vec<T, 8>(0);
      }
      for (int i = tidx; i < NQT * 64; i += NTH) {
        const int r = (i % 64) / 8;
        const int c = i % 8;
        const int j = (i / 64) * 2 + r;
        Wsm[i] = (r < 2 && c / 4 == r && j < QL)
            ? float(wb[size_t(j) * H + c % 4])
            : 0.0f;
      }
    } else {
      for (int c = tidx; c < H * CH; c += NTH) {
        const int h = c / CH;
        const int d = (c % CH) * 8;
        *reinterpret_cast<threadgroup vec<T, 8>*>(Qs + h * LD + d) =
            *reinterpret_cast<const device vec<T, 8>*>(
                qb + (size_t(h) * QL + pass) * D + d);
      }
      for (int i = tidx; i < NHT * 64; i += NTH) {
        const int r = (i % 64) / 8;
        const int h = (i / 64) * 8 + (i % 8);
        Wsm[i] = (r == 0 && h < H) ? float(wb[size_t(pass) * H + h]) : 0.0f;
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    MatF Wf[NQT * NHT];
    STEEL_PRAGMA_UNROLL
    for (int ht = 0; ht < NQT * NHT; ++ht) {
      simdgroup_load(Wf[ht], Wsm + ht * 64, 8);
    }
    // Candidate rows of the query (CAND only; never read otherwise).
    const device int* cj = C + (size_t(b) * QL + pass) * size_t(CAND ? NC : 0);

    for (int blk = int(simd_gid); blk < nblk; blk += SGS) {
      const int key0 = tg0 + blk * KB;
      MatT Kt[NB][NDT];
      // A block wholly inside one segment loads straight from it.
      const bool in_base = key0 + KB <= P;
      const bool in_tail = key0 >= P && key0 + KB <= PA;
      if (!CAND && (in_base || in_tail)) {
        const device T* seg =
            in_base ? kb + size_t(key0) * D : ktb + size_t(key0 - P) * D;
        STEEL_PRAGMA_UNROLL
        for (int nb = 0; nb < NB; ++nb) {
          const device T* kr = seg + size_t(nb * 8) * D;
          STEEL_PRAGMA_UNROLL
          for (int dt = 0; dt < NDT; ++dt) {
            simdgroup_load(Kt[nb][dt], kr + dt * 8, D, ulong2(0, 0), true);
          }
        }
      } else {
        // Candidate rows, the block across the segment boundary, or the
        // last block of the pool: stage the rows with zeros where the row
        // is out of range so the tile loads stay in bounds.
        threadgroup T* kt =
            Ktail + (CAND ? int(simd_gid) : (key0 + KB > PA ? 0 : 1)) * KB * LD;
        for (int ch = int(simd_lid); ch < KB * CH; ch += 32) {
          const int r = ch / CH;
          const int d = (ch % CH) * 8;
          const int col = key0 + r;
          int kr = col;
          if (CAND) {
            kr = col < NC ? cj[col] : -1;
          }
          const bool ok = kr >= 0 && kr < PA;
          const device T* src =
              kr < P ? kb + size_t(kr) * D : ktb + size_t(kr - P) * D;
          *reinterpret_cast<threadgroup vec<T, 8>*>(kt + r * LD + d) = ok
              ? *reinterpret_cast<const device vec<T, 8>*>(src + d)
              : vec<T, 8>(0);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL
        for (int nb = 0; nb < NB; ++nb) {
          STEEL_PRAGMA_UNROLL
          for (int dt = 0; dt < NDT; ++dt) {
            simdgroup_load(
                Kt[nb][dt], kt + nb * 8 * LD + dt * 8, LD, ulong2(0, 0), true);
          }
        }
      }

      STEEL_PRAGMA_UNROLL
      for (int qt = 0; qt < NQT; ++qt) {
        MatF acc[NB];
        STEEL_PRAGMA_UNROLL
        for (int nb = 0; nb < NB; ++nb) {
          acc[nb] = MatF(0.0f);
        }
        STEEL_PRAGMA_UNROLL
        for (int ht = 0; ht < NHT; ++ht) {
          MatF St[NB];
          STEEL_PRAGMA_UNROLL
          for (int nb = 0; nb < NB; ++nb) {
            St[nb] = MatF(0.0f);
          }
          STEEL_PRAGMA_UNROLL
          for (int dt = 0; dt < NDT; ++dt) {
            MatT Qt;
            simdgroup_load(Qt, Qs + (qt * HP + ht * 8) * LD + dt * 8, LD);
            STEEL_PRAGMA_UNROLL
            for (int nb = 0; nb < NB; ++nb) {
              simdgroup_multiply_accumulate(St[nb], Qt, Kt[nb][dt], St[nb]);
            }
          }
          STEEL_PRAGMA_UNROLL
          for (int nb = 0; nb < NB; ++nb) {
            St[nb].thread_elements()[0] =
                metal::max(St[nb].thread_elements()[0], 0.0f);
            St[nb].thread_elements()[1] =
                metal::max(St[nb].thread_elements()[1], 0.0f);
            simdgroup_multiply_accumulate(
                acc[nb], Wf[qt * NHT + ht], St[nb], acc[nb]);
          }
        }

        // Row 0 of the tile holds the scores of one query; under PAIR row
        // 1 holds the next query's.
        threadgroup float* os = Os + int(simd_gid) * 64;
        STEEL_PRAGMA_UNROLL
        for (int nb = 0; nb < NB; ++nb) {
          simdgroup_store(acc[nb], os, 8);
          simdgroup_barrier(metal::mem_flags::mem_threadgroup);
          const int j = PAIR ? qt * 2 + int(simd_lid) / 8 : pass;
          if (simd_lid < (PAIR ? 16 : 8) && j < QL) {
            const int col = key0 + nb * 8 + int(simd_lid) % 8;
            if (col < ncol) {
              int kr = col;
              bool ok = true;
              if (CAND) {
                kr = cj[col];
                ok = kr >= 0 && kr < PA;
              }
              const int vlim =
                  QL == 1 ? PA : metal::min(PA, (q_offset + j + 1) / ratio);
              ob[size_t(j) * ncol + col] = ok && kr < vlim
                  ? static_cast<T>(os[simd_lid])
                  : Limits<T>::finite_min;
            }
          }
          simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
      }
    }
  }
}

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

METAL_FUNC const device uint8_t* kq_dsa_pool_select_slab(
    int32_t ext,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15) {
  if (kq_dsa_pool_ext_class == 1) {
    return s0;
  }
  if (kq_dsa_pool_ext_class == 4) {
    switch (ext) {
      case 0:
        return s0;
      case 1:
        return s1;
      case 2:
        return s2;
      default:
        return s3;
    }
  }
  switch (ext) {
    case 0:
      return s0;
    case 1:
      return s1;
    case 2:
      return s2;
    case 3:
      return s3;
    case 4:
      return s4;
    case 5:
      return s5;
    case 6:
      return s6;
    case 7:
      return s7;
    case 8:
      return s8;
    case 9:
      return s9;
    case 10:
      return s10;
    case 11:
      return s11;
    case 12:
      return s12;
    case 13:
      return s13;
    case 14:
      return s14;
    default:
      return s15;
  }
}

// Raw-bit NaN-preserving ReLU immune to Metal fast-math fmax NaN suppression.
METAL_FUNC float kq_dsa_relu_nan_preserving(float x) {
  return ((as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u) ? x
                                                          : metal::max(x, 0.0f);
}

// Paged-pool decode scorer with runtime query length (1 <= meta.ql <= 8) and
// 23 buffer slots. Function constants specialize extent class (303: 1/4/16),
// candidate list indexing (304), and float32 head weights (305). Table loads
// are bounds-checked against live_pages = ceil(row_end_rows /
// stream_page_rows). Runtime out-of-range lengths, invalid table rows, negative
// q_offset, or unmapped active pages write NaN. Masked or out-of-range
// candidate columns write Limits<T>::finite_min.
template <typename T, int H, int D = 128, int SGS = 8>
[[kernel, max_total_threads_per_threadgroup(SGS * 32)]] void
kq_dsa_indexer_score_decode_pool(
    const device T* Q [[buffer(0)]],
    const device uint8_t* W [[buffer(1)]],
    device T* out [[buffer(2)]],
    const device int* C [[buffer(3)]],
    const device int32_t* table [[buffer(4)]],
    const device int32_t* params [[buffer(5)]],
    const constant KqDsaPoolDecodeMeta& meta [[buffer(6)]],
    const device uint8_t* s0 [[buffer(7)]],
    const device uint8_t* s1 [[buffer(8)]],
    const device uint8_t* s2 [[buffer(9)]],
    const device uint8_t* s3 [[buffer(10)]],
    const device uint8_t* s4 [[buffer(11)]],
    const device uint8_t* s5 [[buffer(12)]],
    const device uint8_t* s6 [[buffer(13)]],
    const device uint8_t* s7 [[buffer(14)]],
    const device uint8_t* s8 [[buffer(15)]],
    const device uint8_t* s9 [[buffer(16)]],
    const device uint8_t* s10 [[buffer(17)]],
    const device uint8_t* s11 [[buffer(18)]],
    const device uint8_t* s12 [[buffer(19)]],
    const device uint8_t* s13 [[buffer(20)]],
    const device uint8_t* s14 [[buffer(21)]],
    const device uint8_t* s15 [[buffer(22)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tgp_size [[threads_per_threadgroup]],
    ushort simd_gid [[simdgroup_index_in_threadgroup]],
    ushort simd_lid [[thread_index_in_simdgroup]]) {
  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;
  constexpr int NHT = (H + 7) / 8;
  constexpr int HP = NHT * 8;
  constexpr int NDT = D / 8;
  constexpr int CH = D / 8;
  constexpr int LD = D + 8;
  constexpr int KB = 8;

  threadgroup T Qs[HP * LD];
  threadgroup float Wsm[NHT * 64];
  threadgroup T Ktail[SGS * KB * LD];
  threadgroup float Os[SGS * 64];
  threadgroup int64_t Krow_off[SGS * KB];
  threadgroup int8_t Krow_ext[SGS * KB];
  threadgroup uint8_t Krow_state[SGS * KB];

  const int ncol = meta.ncol;
  const int tg0 = int(tid.x) * meta.keys_per_tg;
  if (tg0 >= ncol) {
    return;
  }
  const int b = int(tid.z);
  const int tg1 =
      int(metal::min(int64_t(ncol), int64_t(tg0) + int64_t(meta.keys_per_tg)));
  const int active_sgs = int(tgp_size.y);
  const int nth = active_sgs * 32;
  const int tidx = int(simd_gid) * 32 + int(simd_lid);
  const int ql = meta.ql;
  device T* ob = out + size_t(b) * size_t(ql) * size_t(ncol);

  const int32_t trow = params[meta.row_slot + b];
  const int32_t raw_end_tok = params[meta.len_slot + b];
  const int32_t q_off =
      meta.q_offset_slot >= 0 ? params[meta.q_offset_slot + b] : meta.q_offset;
  const int64_t cap_tok =
      int64_t(meta.table_cols) * int64_t(meta.pool_page_rows);
  const int64_t max_tok = metal::min(int64_t(meta.max_kv_len), cap_tok);
  const bool row_oob = (trow < 0) || (trow >= meta.table_rows) ||
      (raw_end_tok < 0) || (int64_t(raw_end_tok) > max_tok) || (q_off < 0);
  if (row_oob) {
    const T nan_v = static_cast<T>(NAN);
    for (int pass = 0; pass < ql; ++pass) {
      for (int col = tg0 + tidx; col < tg1; col += nth) {
        ob[size_t(pass) * size_t(ncol) + size_t(col)] = nan_v;
      }
    }
    return;
  }

  const int row_end_rows = raw_end_tok / meta.tokens_per_row;
  const int live_pages =
      row_end_rows > 0 ? ((row_end_rows - 1) / meta.stream_page_rows + 1) : 0;
  const int nblk = tg1 > tg0 ? ((tg1 - tg0 - 1) / KB + 1) : 0;

  if (HP > H) {
    for (int i = tidx; i < (HP - H) * LD; i += nth) {
      Qs[H * LD + i] = T(0);
    }
  }

  const short st_row = BaseMMAFrag<float, 8, 8>::get_coord(simd_lid).y;

  const device T* qb = Q + size_t(b) * size_t(H) * size_t(ql) * D;
  const device T* w_t =
      reinterpret_cast<const device T*>(W) + size_t(b) * size_t(ql) * H;
  const device float* w_f =
      reinterpret_cast<const device float*>(W) + size_t(b) * size_t(ql) * H;

  threadgroup T* kt = Ktail + int(simd_gid) * KB * LD;
  threadgroup float* os = Os + int(simd_gid) * 64;
  threadgroup int64_t* koff = Krow_off + int(simd_gid) * KB;
  threadgroup int8_t* kext = Krow_ext + int(simd_gid) * KB;
  threadgroup uint8_t* kstate = Krow_state + int(simd_gid) * KB;

  for (int pass = 0; pass < ql; ++pass) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int c = tidx; c < H * CH; c += nth) {
      const int h = c / CH;
      const int d = (c % CH) * 8;
      *reinterpret_cast<threadgroup vec<T, 8>*>(Qs + h * LD + d) =
          *reinterpret_cast<const device vec<T, 8>*>(
              qb + (size_t(h) * size_t(ql) + size_t(pass)) * D + d);
    }
    for (int i = tidx; i < NHT * 64; i += nth) {
      const int r = (i % 64) / 8;
      const int h = (i / 64) * 8 + (i % 8);
      float wv = 0.0f;
      if (r == 0 && h < H) {
        const size_t wi = size_t(pass) * H + size_t(h);
        wv = kq_dsa_pool_wf32 ? w_f[wi] : float(w_t[wi]);
      }
      Wsm[i] = wv;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    MatF Wf[NHT];
    STEEL_PRAGMA_UNROLL
    for (int ht = 0; ht < NHT; ++ht) {
      simdgroup_load(Wf[ht], Wsm + ht * 64, 8);
    }

    const int64_t vlim64 = ql == 1
        ? int64_t(row_end_rows)
        : metal::min(
              int64_t(row_end_rows),
              (int64_t(q_off) + int64_t(pass) + 1) / int64_t(meta.ratio));
    const int vlim = int(vlim64);
    const device int* cj = C +
        (size_t(b) * size_t(ql) + size_t(pass)) *
            size_t(kq_dsa_pool_cand ? ncol : 0);

    for (int blk = int(simd_gid); blk < nblk; blk += active_sgs) {
      const int key0 = tg0 + blk * KB;
      MatT Kt[NDT];
      bool used_fast = false;

      if (!kq_dsa_pool_cand && (int64_t(key0) + KB <= int64_t(vlim))) {
        const int p0 = key0 / meta.stream_page_rows;
        const int r0 = key0 - p0 * meta.stream_page_rows;
        if (p0 >= 0 && p0 < live_pages && r0 + KB <= meta.stream_page_rows) {
          const int32_t pid = table[int64_t(trow) * meta.table_cols + p0];
          const int32_t ext = pid >> 20;
          const int32_t slot = pid & 0xFFFFF;
          if (pid >= 0 && ext >= 0 && ext < meta.n_extents && slot >= 0 &&
              int64_t(slot) < meta.extent_pages[ext]) {
            const device uint8_t* slab = kq_dsa_pool_select_slab(
                ext,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15);
            const int64_t phys_row0 =
                int64_t(slot) * int64_t(meta.stream_page_rows) + int64_t(r0);
            const int64_t byte_off = meta.region_offsets[ext] +
                phys_row0 * int64_t(D) * int64_t(sizeof(T));
            const device T* kr_ptr =
                reinterpret_cast<const device T*>(slab + byte_off);
            STEEL_PRAGMA_UNROLL
            for (int dt = 0; dt < NDT; ++dt) {
              simdgroup_load(Kt[dt], kr_ptr + dt * 8, D, ulong2(0, 0), true);
            }
            used_fast = true;
          }
        }
      }

      if (!used_fast) {
        if (simd_lid < KB) {
          const int r = int(simd_lid);
          const int col = key0 + r;
          int kr = col;
          if (kq_dsa_pool_cand) {
            kr = col < ncol ? cj[col] : -1;
          }
          uint8_t st = 0;
          int8_t e_idx = 0;
          int64_t b_off = 0;
          if (col < ncol && kr >= 0 && kr < vlim) {
            const int p = kr / meta.stream_page_rows;
            const int r_in_page = kr - p * meta.stream_page_rows;
            if (p >= 0 && p < live_pages) {
              const int32_t pid = table[int64_t(trow) * meta.table_cols + p];
              const int32_t ext = pid >> 20;
              const int32_t slot = pid & 0xFFFFF;
              if (pid >= 0 && ext >= 0 && ext < meta.n_extents && slot >= 0 &&
                  int64_t(slot) < meta.extent_pages[ext]) {
                const int64_t phys_row =
                    int64_t(slot) * int64_t(meta.stream_page_rows) +
                    int64_t(r_in_page);
                b_off = meta.region_offsets[ext] +
                    phys_row * int64_t(D) * int64_t(sizeof(T));
                e_idx = static_cast<int8_t>(ext);
                st = 1;
              } else {
                st = 2;
              }
            } else {
              st = 2;
            }
          }
          koff[r] = b_off;
          kext[r] = e_idx;
          kstate[r] = st;
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int ch = int(simd_lid); ch < KB * CH; ch += 32) {
          const int r = ch / CH;
          const int d = (ch % CH) * 8;
          if (kstate[r] == 1) {
            const device uint8_t* slab = kq_dsa_pool_select_slab(
                int32_t(kext[r]),
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15);
            const device T* src =
                reinterpret_cast<const device T*>(slab + koff[r]);
            *reinterpret_cast<threadgroup vec<T, 8>*>(kt + r * LD + d) =
                *reinterpret_cast<const device vec<T, 8>*>(src + d);
          } else {
            *reinterpret_cast<threadgroup vec<T, 8>*>(kt + r * LD + d) =
                vec<T, 8>(0);
          }
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        STEEL_PRAGMA_UNROLL
        for (int dt = 0; dt < NDT; ++dt) {
          simdgroup_load(Kt[dt], kt + dt * 8, LD, ulong2(0, 0), true);
        }
      }

      MatF acc = MatF(0.0f);
      STEEL_PRAGMA_UNROLL
      for (int ht = 0; ht < NHT; ++ht) {
        MatF St = MatF(0.0f);
        STEEL_PRAGMA_UNROLL
        for (int dt = 0; dt < NDT; ++dt) {
          MatT Qt;
          simdgroup_load(Qt, Qs + (ht * 8) * LD + dt * 8, LD);
          simdgroup_multiply_accumulate(St, Qt, Kt[dt], St);
        }
        if (HP > H && ht * 8 + int(st_row) >= H) {
          St.thread_elements()[0] = 0.0f;
          St.thread_elements()[1] = 0.0f;
        } else {
          St.thread_elements()[0] =
              kq_dsa_relu_nan_preserving(St.thread_elements()[0]);
          St.thread_elements()[1] =
              kq_dsa_relu_nan_preserving(St.thread_elements()[1]);
        }
        simdgroup_multiply_accumulate(acc, Wf[ht], St, acc);
      }

      simdgroup_store(acc, os, 8);
      simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (simd_lid < KB) {
        const int r = int(simd_lid);
        const int col = key0 + r;
        if (col < ncol) {
          T val;
          if (used_fast) {
            val = static_cast<T>(os[r]);
          } else {
            const uint8_t st = kstate[r];
            val = (st == 1) ? static_cast<T>(os[r])
                : (st == 2) ? static_cast<T>(NAN)
                            : Limits<T>::finite_min;
          }
          ob[size_t(pass) * size_t(ncol) + size_t(col)] = val;
        }
      }
      simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
}

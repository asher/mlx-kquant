// Host/device-shared parameter block for kq_sdpa_sparse_decode.h. Included
// by the Metal TU (after utils.h, which supplies int64_t) and via a relative
// path by src/kquant_sdpa_sparse_decode.cpp: keep the host half include-free.
#pragma once

struct KQPoolSparseMeta {
  uint64_t pool_region_offsets[16];
  uint64_t scales_region_offsets[16];
  uint64_t extent_rows[16];
  uint64_t extent_pages[16];
  int32_t pool_page_rows;
  int32_t stream_page_rows;
  int32_t tokens_per_row;
  int32_t table_rows;
  int32_t table_cols;
  int32_t row_slot;
  int32_t len_slot;
  int32_t n_extents;
};

struct KQSdpaSparseDecodeParams {
  int B; ///< Batch
  int H; ///< Query heads
  int Hp; ///< H rounded up to the 8-head tile (partials layout)
  int L; ///< Query positions
  int W; ///< Window rows (all listed first)
  int P; ///< Pool rows (or max_pool_rows upper bound in pool mode)
  int N; ///< Listed pool rows per query
  int n_splits; ///< Key splits (grid x)
  int keys_per_split; ///< ceil((W + N) / n_splits)
  int has_sinks;
  int has_win_mask;
  int has_sel_mask;
  int direct; ///< One split: the split kernel normalizes and writes O
  int Do; ///< Output width: D less the score-only tail of each row
  int band; ///< 0, or the prefill form: query l reads window rows
  ///< [pos - band + 1, pos], pos = koff + l (NAX split kernel only)
  int koff; ///< Window row of query 0 under a band
  int has_left_pad; ///< Per-batch left-padding counts (buffer 3 union, band >
                    ///< 0)
  int has_q_rope; ///< Apply tail-RoPE to q on load (buffers 11, 12)
  // Apply inverse tail-RoPE to o on store (buffers 11/6, 12/7).
  int has_o_inv_rope;
  int rope_nope_d; ///< First rotated channel (D - 2 * n_pairs, multiple of 8)
  int o_groups; ///< 0 for [B, H, L, Do], else grouped store
  // When o_groups > 0: [G, B*L, (H/G)*Do], else [B, G, L, (H/G)*Do].
  int o_group_first;
  float scale_log2; ///< softmax scale times log2(e)
  int _pad; ///< Keep q_strides 8-byte aligned with no implicit struct padding

  int64_t q_strides[3]; ///< B, H, L (D contiguous)
  int64_t win_strides[2]; ///< B, row
  int64_t pool_strides[2]; ///< B, row
  int64_t idx_strides[2]; ///< B, L (N contiguous)
  int64_t win_mask_strides[2]; ///< B (0 = broadcast), L (W contiguous)
  int64_t sel_mask_strides[2]; ///< B (0 = broadcast), L (N contiguous)
  int64_t o_strides[3]; ///< B, H, L

  KQPoolSparseMeta pm; ///< Folded pool metadata for pool_mode
};

// kq_sdpa_sparse_prefill: query l reads the window rows [pos - band + 1,
// pos] with pos = koff + l, then its listed pool rows. No key split.
struct KQSdpaSparsePrefillParams {
  int B; ///< Batch
  int H; ///< Query heads
  int L; ///< Query positions
  int S; ///< Window rows; the last L hold the queries' own positions
  int P; ///< Pool rows (or max_pool_rows upper bound in pool mode)
  int N; ///< Listed pool rows per query
  int band; ///< Window rows a query reads, its own included
  int koff; ///< S - L: window row of query 0
  int has_sinks;
  int has_sel_mask;
  int has_left_pad; ///< Per-batch left-padding counts (buffer 7)
  int Do; ///< Output width: D less the score-only tail of each row
  float scale_log2; ///< softmax scale times log2(e)
  int _pad; ///< Keep q_strides 8-byte aligned with no implicit struct padding

  int64_t q_strides[3]; ///< B, H, L (D contiguous)
  int64_t win_strides[2]; ///< B (0 = broadcast), row
  int64_t pool_strides[2]; ///< B, row
  int64_t idx_strides[2]; ///< B (0 = broadcast), L (N contiguous)
  int64_t sel_mask_strides[2]; ///< B (0 = broadcast), L (N contiguous)
  int64_t o_strides[3]; ///< B, H, L

  KQPoolSparseMeta pm; ///< Folded pool metadata for pool_mode
};

#ifdef __METAL_VERSION__
#include "mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"

// Function constant 470: specialize sdpa_sparse_decode NAX, ALU split, and
// merge pipelines so default callers (no RoPE, no grouped store) compile with
// zero extra register pressure or branches, defaulting to false if unset.
constant bool kq_sdpa_rope_grp_fc [[function_constant(470)]];
constant bool kq_sdpa_has_rg = is_function_constant_defined(kq_sdpa_rope_grp_fc)
    ? kq_sdpa_rope_grp_fc
    : false;

static inline void
kq_sdpa_fast_sincos(float theta, thread float& sn, thread float& cs) {
  constexpr float kInvTwoPi = 0.15915494309189534f;
  constexpr float kTwoPiHi = 6.2831854820251465f;
  constexpr float kTwoPiLo = -1.7484555314695172e-7f;
  const float k = metal::rint(theta * kInvTwoPi);
  const float r = metal::fma(-k, kTwoPiLo, metal::fma(-k, kTwoPiHi, theta));
  sn = metal::fast::sin(r);
  cs = metal::fast::cos(r);
}

inline bool kq_pool_sparse_resolve_page(
    const device int32_t* table,
    const constant KQPoolSparseMeta& pm,
    int32_t trow,
    int64_t logical_row,
    int32_t max_pages,
    thread int32_t& out_ext,
    thread int32_t& out_slot,
    thread int32_t& out_r_in_page) {
  if (trow < 0 || trow >= pm.table_rows || logical_row < 0 ||
      pm.stream_page_rows <= 0) {
    return false;
  }
  const int64_t p = logical_row / pm.stream_page_rows;
  if (p < 0 || p >= int64_t(max_pages) || p >= int64_t(pm.table_cols)) {
    return false;
  }
  const int32_t pid = table[int64_t(trow) * pm.table_cols + p];
  if (pid < 0) {
    return false;
  }
  const int32_t ext = pid >> 20;
  const int32_t slot = pid & 0xFFFFF;
  if (ext < 0 || ext >= pm.n_extents || slot < 0 ||
      uint64_t(slot) >= pm.extent_pages[ext]) {
    return false;
  }
  out_ext = ext;
  out_slot = slot;
  out_r_in_page = int32_t(logical_row - p * pm.stream_page_rows);
  return true;
}

template <typename T, int D, bool PK>
inline bool kq_pool_sparse_row_ptrs(
    const device int32_t* table,
    const constant KQPoolSparseMeta& pm,
    int32_t trow,
    int64_t logical_row,
    int32_t max_pages,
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
    const device uint8_t* s15,
    thread const device T*& row_ptr,
    thread const device uchar*& code_ptr,
    thread const device uchar*& scale_ptr) {
  int32_t ext = 0;
  int32_t slot = 0;
  int32_t r_in_page = 0;
  if (!kq_pool_sparse_resolve_page(
          table, pm, trow, logical_row, max_pages, ext, slot, r_in_page)) {
    row_ptr = nullptr;
    code_ptr = nullptr;
    scale_ptr = nullptr;
    return false;
  }
  const int32_t ei = (pool_ext_class == 1) ? 0
      : (pool_ext_class == 4)              ? (ext & 3)
                                           : (ext & 15);
  const uint64_t phys_row =
      uint64_t(slot) * uint64_t(pm.stream_page_rows) + uint64_t(r_in_page);
  const device uint8_t* slab = kq_pool_select_slab(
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
  if (PK) {
    code_ptr = (slab + pm.pool_region_offsets[ei]) + phys_row * uint64_t(D / 2);
    scale_ptr =
        (slab + pm.scales_region_offsets[ei]) + phys_row * uint64_t(D / 16);
    row_ptr = reinterpret_cast<const device T*>(code_ptr);
  } else {
    row_ptr =
        reinterpret_cast<const device T*>(slab + pm.pool_region_offsets[ei]) +
        phys_row * uint64_t(D);
    code_ptr = nullptr;
    scale_ptr = nullptr;
  }
  return true;
}
#endif

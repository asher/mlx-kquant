// Host/device-shared parameter block for kq_sdpa_sparse_decode.h. Included
// by the Metal TU (after utils.h, which supplies int64_t) and via a relative
// path by src/kquant_sdpa_sparse_decode.cpp: keep it include-free.
#pragma once

struct KQSdpaSparseDecodeParams {
  int B; ///< Batch
  int H; ///< Query heads
  int Hp; ///< H rounded up to the 8-head tile (partials layout)
  int L; ///< Query positions
  int W; ///< Window rows (all listed first)
  int P; ///< Pool rows (the index list selects among them)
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
  int has_left_pad; ///< Per-batch left-padding counts (buffer 13, band > 0)
  int has_q_rope; ///< Apply tail-RoPE to q on load (buffers 14, 15)
  // Apply inverse tail-RoPE to o on store (buffers 14/6, 15/7).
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
};

#ifdef __METAL_VERSION__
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
#endif

// kq_sdpa_sparse_prefill: query l reads the window rows [pos - band + 1,
// pos] with pos = koff + l, then its listed pool rows. No key split.
struct KQSdpaSparsePrefillParams {
  int B; ///< Batch
  int H; ///< Query heads
  int L; ///< Query positions
  int S; ///< Window rows; the last L hold the queries' own positions
  int P; ///< Pool rows (the index list selects among them)
  int N; ///< Listed pool rows per query
  int band; ///< Window rows a query reads, its own included
  int koff; ///< S - L: window row of query 0
  int has_sinks;
  int has_sel_mask;
  int has_left_pad; ///< Per-batch left-padding counts (buffer 9)
  int Do; ///< Output width: D less the score-only tail of each row
  float scale_log2; ///< softmax scale times log2(e)

  int64_t q_strides[3]; ///< B, H, L (D contiguous)
  int64_t win_strides[2]; ///< B (0 = broadcast), row
  int64_t pool_strides[2]; ///< B (0 = broadcast), row
  int64_t idx_strides[2]; ///< B (0 = broadcast), L (N contiguous)
  int64_t sel_mask_strides[2]; ///< B (0 = broadcast), L (N contiguous)
  int64_t o_strides[3]; ///< B, H, L
};

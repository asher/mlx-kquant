// clang-format off
// Tensor-op index-gathered attention instantiations; see kq_sdpa_nax.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_sdpa_nax.h"

#define instantiate_kq_sdpa_fa_indexed_nax(type)                       \
  instantiate_kernel(                                                  \
      "kq_sdpa_fa_indexed_nax_2pass_1_" #type,                         \
      kq_sdpa_fa_indexed_nax_2pass_1,                                  \
      type)

instantiate_kq_sdpa_fa_indexed_nax(bfloat16_t)
instantiate_kq_sdpa_fa_indexed_nax(float16_t)

#define instantiate_kq_sdpa_gqa_nax(type)                              \
  instantiate_kernel(                                                  \
      "kq_sdpa_gqa_nax_2pass_1_" #type,                                \
      kq_sdpa_gqa_nax_2pass_1,                                         \
      type)

instantiate_kq_sdpa_gqa_nax(bfloat16_t)
instantiate_kq_sdpa_gqa_nax(float16_t)

#define instantiate_kq_sdpa_fa_verify_nax(type, D, WM, WN)             \
  instantiate_kernel(                                                  \
      "kq_sdpa_fa_verify_2pass_1_nax_" #type "_" #D "_wm" #WM "_wn" #WN, \
      kq_sdpa_fa_verify_2pass_1_nax,                                   \
      type, D, WM, WN)

#define instantiate_kq_sdpa_fa_verify_nax_rows(type, D, WN)            \
  instantiate_kq_sdpa_fa_verify_nax(type, D, 1, WN)                    \
  instantiate_kq_sdpa_fa_verify_nax(type, D, 2, WN)                    \
  instantiate_kq_sdpa_fa_verify_nax(type, D, 3, WN)                    \
  instantiate_kq_sdpa_fa_verify_nax(type, D, 4, WN)

instantiate_kq_sdpa_fa_verify_nax_rows(bfloat16_t, 256, 2)
instantiate_kq_sdpa_fa_verify_nax_rows(float16_t, 256, 2)
instantiate_kq_sdpa_fa_verify_nax_rows(bfloat16_t, 256, 4)
instantiate_kq_sdpa_fa_verify_nax_rows(float16_t, 256, 4)
instantiate_kq_sdpa_fa_verify_nax_rows(bfloat16_t, 128, 1)
instantiate_kq_sdpa_fa_verify_nax_rows(float16_t, 128, 1)
instantiate_kq_sdpa_fa_verify_nax_rows(bfloat16_t, 128, 2)
instantiate_kq_sdpa_fa_verify_nax_rows(float16_t, 128, 2)

// Shared-tile pass 1 of sdpa_paged_rows; the page sizes are those of
// kq_sdpa_paged_rows_u (kq_sdpa.metal).
#define instantiate_kq_sdpa_paged_rows_u_nax(type, D, PR)              \
  instantiate_kernel(                                                  \
      "kq_sdpa_paged_rows_u_nax_" #type "_" #D "_p" #PR,               \
      kq_sdpa_paged_rows_u_nax,                                        \
      type, D, PR, 2)

#define instantiate_kq_sdpa_paged_rows_u_nax_t(type)                   \
  instantiate_kq_sdpa_paged_rows_u_nax(type, 64, 32)                   \
  instantiate_kq_sdpa_paged_rows_u_nax(type, 128, 32)                  \
  instantiate_kq_sdpa_paged_rows_u_nax(type, 256, 16)                  \
  instantiate_kq_sdpa_paged_rows_u_nax(type, 256, 4)

instantiate_kq_sdpa_paged_rows_u_nax_t(bfloat16_t)
instantiate_kq_sdpa_paged_rows_u_nax_t(float16_t)

// Single-pass prefill form of sdpa_paged_rows (WN=2, 2 simdgroups/TG, direct out).
instantiate_kernel("kq_sdpa_paged_rows_1pass_nax_bfloat16_t_256_p4", kq_sdpa_paged_rows_1pass_nax, bfloat16_t, 256, 4)
instantiate_kernel("kq_sdpa_paged_rows_1pass_nax_float16_t_256_p4", kq_sdpa_paged_rows_1pass_nax, float16_t, 256, 4)

// Head-dim-split (WN=2, 8 KB double-buffered TG mem) block-mask-skipping NAX
// FlashAttention for moderate-context prefill.
instantiate_kernel("kq_sdpa_qsa_bmask_nax_bfloat16_t_256", kq_sdpa_qsa_bmask_nax, bfloat16_t, 256)
instantiate_kernel("kq_sdpa_qsa_bmask_nax_float16_t_256", kq_sdpa_qsa_bmask_nax, float16_t, 256)

// sdpa_decode_gqa pass 1 at head_dim 128 under KQ_GQA_NAX_SPLIT_P=1: the
// fa_verify kernel, one row group, two d groups, P @ V on split P. The
// default runs the fa_verify instantiation itself.
#define instantiate_kq_sdpa_gqa_nax_128(type)                          \
  instantiate_kernel(                                                  \
      "kq_sdpa_gqa_nax_2pass_1_" #type "_128",                         \
      kq_sdpa_fa_verify_2pass_1_nax,                                   \
      type, 128, 1, 2, true)

instantiate_kq_sdpa_gqa_nax_128(bfloat16_t)
instantiate_kq_sdpa_gqa_nax_128(float16_t)

// Sliding-window prefill attention; see kq_sdpa_window_nax.h.
#include "mlx/backend/metal/kernels/kq_sdpa_window_nax.h"

#define instantiate_kq_sdpa_window_nax(type, D)                        \
  instantiate_kernel(                                                  \
      "kq_sdpa_window_nax_" #type "_" #D,                              \
      kq_sdpa_window_nax,                                              \
      type, D)

instantiate_kq_sdpa_window_nax(bfloat16_t, 64)
instantiate_kq_sdpa_window_nax(float16_t, 64)
instantiate_kq_sdpa_window_nax(bfloat16_t, 128)
instantiate_kq_sdpa_window_nax(float16_t, 128)
instantiate_kq_sdpa_window_nax(bfloat16_t, 256)
instantiate_kq_sdpa_window_nax(float16_t, 256)

#define instantiate_kq_sdpa_window_cb_nax(type)                        \
  instantiate_kernel(                                                  \
      "kq_sdpa_window_cb_nax_" #type,                                  \
      kq_sdpa_window_cb_nax,                                           \
      type)

instantiate_kq_sdpa_window_cb_nax(bfloat16_t)
instantiate_kq_sdpa_window_cb_nax(float16_t)

// Sparse decode attention at a 512 latent, with and without the 64-wide
// score-only tail; see kq_sdpa_sparse_decode_nax.h.
#include "mlx/backend/metal/kernels/kq_sdpa_sparse_decode_nax.h"

#define instantiate_kq_sdpa_sparse_decode_nax(type, iname, itype, tail) \
  instantiate_kernel(                                                   \
      "kq_sdpa_sparse_decode_nax_" #type "_" #iname "_t" #tail,         \
      kq_sdpa_sparse_decode_nax,                                        \
      type, itype, tail, false)

#define instantiate_kq_sdpa_sparse_decode_nax_pk(type, iname, itype)    \
  instantiate_kernel(                                                   \
      "kq_sdpa_sparse_decode_nax_" #type "_" #iname "_t0_pk",           \
      kq_sdpa_sparse_decode_nax,                                        \
      type, itype, 0, true)

#define instantiate_kq_sdpa_sparse_decode_nax_tail(tail)                    \
  instantiate_kq_sdpa_sparse_decode_nax(bfloat16_t, i32, int32_t, tail)     \
  instantiate_kq_sdpa_sparse_decode_nax(bfloat16_t, u32, uint32_t, tail)    \
  instantiate_kq_sdpa_sparse_decode_nax(float16_t, i32, int32_t, tail)      \
  instantiate_kq_sdpa_sparse_decode_nax(float16_t, u32, uint32_t, tail)

instantiate_kq_sdpa_sparse_decode_nax_tail(0)
instantiate_kq_sdpa_sparse_decode_nax_tail(64)
instantiate_kq_sdpa_sparse_decode_nax_pk(bfloat16_t, i32, int32_t)
instantiate_kq_sdpa_sparse_decode_nax_pk(bfloat16_t, u32, uint32_t)
instantiate_kq_sdpa_sparse_decode_nax_pk(float16_t, i32, int32_t)
instantiate_kq_sdpa_sparse_decode_nax_pk(float16_t, u32, uint32_t)

// clang-format off
// Kernel instantiations; derived-code attribution lives in the included
// kq_*.h headers and mlx_kquant/licenses/.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/kq_quantized.h"

// The ops cast float32 activations to bfloat16 before dispatch, so the
// kernels that take activations exist for bfloat16 and float16 only, and
// float keeps its dequantize kernels.

#define instantiate_kquant_batched(func, type, gs, bits, batched, codec)  \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_" #func "_" #type "_gs_" #gs "_b_" #bits         \
          "_batch_" #batched,                                             \
      kq_ ## codec ## _ ## func,                                          \
      type,                                                               \
      gs,                                                                 \
      bits,                                                               \
      batched)

#define instantiate_kquant_qmm_t(type, gs, bits, aligned_N, batched, codec) \
  instantiate_kernel(                                                       \
      "kquant_" #codec "_qmm_t_" #type "_gs_" #gs "_b_" #bits               \
          "_alN_" #aligned_N "_batch_" #batched,                            \
      kq_ ## codec ## _qmm_t,                                               \
      type,                                                                 \
      gs,                                                                   \
      bits,                                                                 \
      aligned_N,                                                            \
      batched)

// Split-K kernels come in pairs: the plain name stores T partials, and
// the _pf32 twin stores float partials for kquant_qmm_splitk_accum_*_pf32
// (float16 by default, bfloat16 under KQ_SPLITK_F32=1).

#define instantiate_kquant_qmm_t_splitk(type, gs, bits, aligned_N, codec) \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_qmm_t_splitk_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N,                                             \
      kq_ ## codec ## _qmm_t_splitk,                                      \
      type,                                                               \
      gs,                                                                 \
      bits,                                                               \
      aligned_N)                                                          \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_qmm_t_splitk_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N "_pf32",                                     \
      kq_ ## codec ## _qmm_t_splitk,                                      \
      type,                                                               \
      gs,                                                                 \
      bits,                                                               \
      aligned_N,                                                          \
      0,                                                                  \
      float)

// BM=16 and BM=8 split-K tiles for M <= 16 and M <= 8 (codecs with the
// small_bm template arm).
#define instantiate_kquant_qmm_t_splitk_bm16(type, gs, bits, aligned_N, codec) \
  instantiate_kernel(                                                          \
      "kquant_" #codec "_qmm_t_splitk_bm16_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N,                                                  \
      kq_ ## codec ## _qmm_t_splitk,                                           \
      type,                                                                    \
      gs,                                                                      \
      bits,                                                                    \
      aligned_N,                                                               \
      16)                                                                      \
  instantiate_kernel(                                                          \
      "kquant_" #codec "_qmm_t_splitk_bm16_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N "_pf32",                                          \
      kq_ ## codec ## _qmm_t_splitk,                                           \
      type,                                                                    \
      gs,                                                                      \
      bits,                                                                    \
      aligned_N,                                                               \
      16,                                                                      \
      float)
#define instantiate_kquant_qmm_t_splitk_bm8(type, gs, bits, aligned_N, codec) \
  instantiate_kernel(                                                         \
      "kquant_" #codec "_qmm_t_splitk_bm8_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N,                                                 \
      kq_ ## codec ## _qmm_t_splitk,                                          \
      type,                                                                   \
      gs,                                                                     \
      bits,                                                                   \
      aligned_N,                                                              \
      8)                                                                      \
  instantiate_kernel(                                                         \
      "kquant_" #codec "_qmm_t_splitk_bm8_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N "_pf32",                                         \
      kq_ ## codec ## _qmm_t_splitk,                                          \
      type,                                                                   \
      gs,                                                                     \
      bits,                                                                   \
      aligned_N,                                                              \
      8,                                                                      \
      float)

#define instantiate_kquant_qmm_n(type, gs, bits, batched, codec)        \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_qmm_n_" #type "_gs_" #gs "_b_" #bits           \
          "_batch_" #batched,                                           \
      kq_ ## codec ## _qmm_n,                                           \
      type,                                                             \
      gs,                                                               \
      bits,                                                             \
      batched)

#define instantiate_kquant_gather_qmv(func, type, gs, bits, codec)        \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_" #func "_" #type "_gs_" #gs "_b_" #bits,        \
      kq_ ## codec ## _ ## func,                                          \
      type,                                                               \
      gs,                                                                 \
      bits)

#define instantiate_kquant_gather_qmm_t(type, gs, bits, aligned_N, codec) \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_gather_qmm_t_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N,                                             \
      kq_ ## codec ## _gather_qmm_t,                                      \
      type,                                                               \
      gs,                                                                 \
      bits,                                                               \
      aligned_N)

#define instantiate_kquant_gather_qmm_seg_t(type, gs, bits, aligned_N, codec) \
  instantiate_kernel(                                                         \
      "kquant_" #codec "_gather_qmm_seg_t_" #type "_gs_" #gs "_b_" #bits      \
          "_alN_" #aligned_N,                                                 \
      kq_ ## codec ## _gather_qmm_seg_t,                                      \
      type,                                                                   \
      gs,                                                                     \
      bits,                                                                   \
      aligned_N)

#define instantiate_kquant_gather_qmm_n(type, gs, bits, codec)            \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_gather_qmm_n_" #type "_gs_" #gs "_b_" #bits,     \
      kq_ ## codec ## _gather_qmm_n,                                      \
      type,                                                               \
      gs,                                                                 \
      bits)

#define instantiate_kquant_dequantize(type, gs, bits, codec)              \
  instantiate_kernel(                                                     \
      "kquant_" #codec "_dequantize_" #type "_gs_" #gs "_b_" #bits,       \
      kq_ ## codec ## _dequantize,                                        \
      type,                                                               \
      gs,                                                                 \
      bits)

#define instantiate_kquant_q8_0_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 32, 8, 0, q8_0)          \
  instantiate_kquant_batched(verify_qmv_fine, type, 32, 8, 0, q8_0)     \
  instantiate_kquant_batched(qmv_fast, type, 32, 8, 0, q8_0)            \
  instantiate_kquant_batched(qmv_fast, type, 32, 8, 1, q8_0)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 8, 0, q8_0)       \
  instantiate_kquant_batched(qmv_splitk, type, 32, 8, 0, q8_0)          \
  instantiate_kquant_batched(qmv_splitk_rows, type, 32, 8, 0, q8_0)     \
  instantiate_kquant_batched(qmv_fine, type, 32, 8, 0, q8_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 8, 0, q8_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 8, 1, q8_0)            \
  instantiate_kquant_batched(qmv_fast_bias, type, 32, 8, 0, q8_0)       \
  instantiate_kquant_batched(qmv_bias,      type, 32, 8, 0, q8_0)       \
  instantiate_kquant_batched(qmv_fast_bias_fine, type, 32, 8, 0, q8_0)  \
  instantiate_kquant_batched(qmv_bias_fine, type, 32, 8, 0, q8_0)       \
  instantiate_kquant_qmm_t(type, 32, 8, true, 0, q8_0)                  \
  instantiate_kquant_qmm_t(type, 32, 8, true, 1, q8_0)                  \
  instantiate_kquant_qmm_t(type, 32, 8, false, 0, q8_0)                 \
  instantiate_kquant_qmm_t(type, 32, 8, false, 1, q8_0)                 \
  instantiate_kquant_qmm_t_splitk(type, 32, 8, true, q8_0)              \
  instantiate_kquant_qmm_t_splitk(type, 32, 8, false, q8_0)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 8, true, q8_0)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 8, true, q8_0)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 8, false, q8_0)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 8, false, q8_0)         \
  instantiate_kquant_qmm_n(type, 32, 8, 0, q8_0)                        \
  instantiate_kquant_qmm_n(type, 32, 8, 1, q8_0)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 8, q8_0)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 8, q8_0)     \
  instantiate_kquant_gather_qmv(gather_qmv_splitk, type, 32, 8, q8_0)  \
  instantiate_kquant_gather_qmv(gather_qmv_rows, type, 32, 8, q8_0)    \
  instantiate_kquant_gather_qmm_t(type, 32, 8, true, q8_0)              \
  instantiate_kquant_gather_qmm_t(type, 32, 8, false, q8_0)             \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 8, true, q8_0) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 8, false, q8_0) \
  instantiate_kquant_gather_qmm_n(type, 32, 8, q8_0)                    \
  instantiate_kquant_dequantize(type, 32, 8, q8_0)

instantiate_kquant_dequantize(float, 32, 8, q8_0)
instantiate_kquant_q8_0_for_type(bfloat16_t)
instantiate_kquant_q8_0_for_type(float16_t)

#define instantiate_kquant_q5_1_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 32, 5, 0, q5_1)          \
  instantiate_kquant_batched(qmv_fast, type, 32, 5, 0, q5_1)            \
  instantiate_kquant_batched(qmv_fast, type, 32, 5, 1, q5_1)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 5, 0, q5_1)       \
  instantiate_kquant_batched(qmv_fine, type, 32, 5, 0, q5_1)            \
  instantiate_kquant_batched(qmv,      type, 32, 5, 0, q5_1)            \
  instantiate_kquant_batched(qmv,      type, 32, 5, 1, q5_1)            \
  instantiate_kquant_qmm_t(type, 32, 5, true, 0, q5_1)                  \
  instantiate_kquant_qmm_t(type, 32, 5, true, 1, q5_1)                  \
  instantiate_kquant_qmm_t(type, 32, 5, false, 0, q5_1)                 \
  instantiate_kquant_qmm_t(type, 32, 5, false, 1, q5_1)                 \
  instantiate_kquant_qmm_t_splitk(type, 32, 5, true, q5_1)              \
  instantiate_kquant_qmm_t_splitk(type, 32, 5, false, q5_1)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 5, true, q5_1)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 5, true, q5_1)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 5, false, q5_1)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 5, false, q5_1)         \
  instantiate_kquant_qmm_n(type, 32, 5, 0, q5_1)                        \
  instantiate_kquant_qmm_n(type, 32, 5, 1, q5_1)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 5, q5_1)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 5, q5_1)     \
  instantiate_kquant_gather_qmm_t(type, 32, 5, true, q5_1)              \
  instantiate_kquant_gather_qmm_t(type, 32, 5, false, q5_1)             \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 5, true, q5_1) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 5, false, q5_1) \
  instantiate_kquant_gather_qmm_n(type, 32, 5, q5_1)                    \
  instantiate_kquant_dequantize(type, 32, 5, q5_1)

instantiate_kquant_dequantize(float, 32, 5, q5_1)
instantiate_kquant_q5_1_for_type(bfloat16_t)
instantiate_kquant_q5_1_for_type(float16_t)

#define instantiate_kquant_q4_0_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 32, 4, 0, q4_0)          \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 0, q4_0)            \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 1, q4_0)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 4, 0, q4_0)       \
  instantiate_kquant_batched(qmv_fine, type, 32, 4, 0, q4_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 4, 0, q4_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 4, 1, q4_0)            \
  instantiate_kquant_qmm_t(type, 32, 4, true, 0, q4_0)                  \
  instantiate_kquant_qmm_t(type, 32, 4, true, 1, q4_0)                  \
  instantiate_kquant_qmm_t(type, 32, 4, false, 0, q4_0)                 \
  instantiate_kquant_qmm_t(type, 32, 4, false, 1, q4_0)                 \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, true, q4_0)              \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, false, q4_0)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, true, q4_0)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, true, q4_0)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, false, q4_0)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, false, q4_0)         \
  instantiate_kquant_qmm_n(type, 32, 4, 0, q4_0)                        \
  instantiate_kquant_qmm_n(type, 32, 4, 1, q4_0)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 4, q4_0)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 4, q4_0)     \
  instantiate_kquant_gather_qmm_t(type, 32, 4, true, q4_0)              \
  instantiate_kquant_gather_qmm_t(type, 32, 4, false, q4_0)             \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, true, q4_0) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, false, q4_0) \
  instantiate_kquant_gather_qmm_n(type, 32, 4, q4_0)                    \
  instantiate_kquant_dequantize(type, 32, 4, q4_0)

instantiate_kquant_dequantize(float, 32, 4, q4_0)
instantiate_kquant_q4_0_for_type(bfloat16_t)
instantiate_kquant_q4_0_for_type(float16_t)

#define instantiate_kquant_q4_1_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 32, 4, 0, q4_1)          \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 0, q4_1)            \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 1, q4_1)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 4, 0, q4_1)       \
  instantiate_kquant_batched(qmv_fine, type, 32, 4, 0, q4_1)            \
  instantiate_kquant_batched(qmv,      type, 32, 4, 0, q4_1)            \
  instantiate_kquant_batched(qmv,      type, 32, 4, 1, q4_1)            \
  instantiate_kquant_qmm_t(type, 32, 4, true, 0, q4_1)                  \
  instantiate_kquant_qmm_t(type, 32, 4, true, 1, q4_1)                  \
  instantiate_kquant_qmm_t(type, 32, 4, false, 0, q4_1)                 \
  instantiate_kquant_qmm_t(type, 32, 4, false, 1, q4_1)                 \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, true, q4_1)              \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, false, q4_1)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, true, q4_1)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, true, q4_1)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, false, q4_1)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, false, q4_1)         \
  instantiate_kquant_qmm_n(type, 32, 4, 0, q4_1)                        \
  instantiate_kquant_qmm_n(type, 32, 4, 1, q4_1)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 4, q4_1)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 4, q4_1)     \
  instantiate_kquant_gather_qmm_t(type, 32, 4, true, q4_1)              \
  instantiate_kquant_gather_qmm_t(type, 32, 4, false, q4_1)             \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, true, q4_1) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, false, q4_1) \
  instantiate_kquant_gather_qmm_n(type, 32, 4, q4_1)                    \
  instantiate_kquant_dequantize(type, 32, 4, q4_1)

instantiate_kquant_dequantize(float, 32, 4, q4_1)
instantiate_kquant_q4_1_for_type(bfloat16_t)
instantiate_kquant_q4_1_for_type(float16_t)

#define instantiate_kquant_q5_0_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 32, 5, 0, q5_0)          \
  instantiate_kquant_batched(qmv_fast, type, 32, 5, 0, q5_0)            \
  instantiate_kquant_batched(qmv_fast, type, 32, 5, 1, q5_0)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 5, 0, q5_0)       \
  instantiate_kquant_batched(qmv_fine, type, 32, 5, 0, q5_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 5, 0, q5_0)            \
  instantiate_kquant_batched(qmv,      type, 32, 5, 1, q5_0)            \
  instantiate_kquant_qmm_t(type, 32, 5, true, 0, q5_0)                  \
  instantiate_kquant_qmm_t(type, 32, 5, true, 1, q5_0)                  \
  instantiate_kquant_qmm_t(type, 32, 5, false, 0, q5_0)                 \
  instantiate_kquant_qmm_t(type, 32, 5, false, 1, q5_0)                 \
  instantiate_kquant_qmm_t_splitk(type, 32, 5, true, q5_0)              \
  instantiate_kquant_qmm_t_splitk(type, 32, 5, false, q5_0)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 5, true, q5_0)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 5, true, q5_0)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 5, false, q5_0)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 5, false, q5_0)         \
  instantiate_kquant_qmm_n(type, 32, 5, 0, q5_0)                        \
  instantiate_kquant_qmm_n(type, 32, 5, 1, q5_0)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 5, q5_0)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 5, q5_0)     \
  instantiate_kquant_gather_qmm_t(type, 32, 5, true, q5_0)              \
  instantiate_kquant_gather_qmm_t(type, 32, 5, false, q5_0)             \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 5, true, q5_0) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 5, false, q5_0) \
  instantiate_kquant_gather_qmm_n(type, 32, 5, q5_0)                    \
  instantiate_kquant_dequantize(type, 32, 5, q5_0)

instantiate_kquant_dequantize(float, 32, 5, q5_0)
instantiate_kquant_q5_0_for_type(bfloat16_t)
instantiate_kquant_q5_0_for_type(float16_t)

#define instantiate_kquant_q4_k_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 256, 4, 0, q4_k)          \
  instantiate_kquant_batched(qmv_fast, type, 256, 4, 0, q4_k)            \
  instantiate_kquant_batched(qmv_fast, type, 256, 4, 1, q4_k)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 4, 0, q4_k)       \
  instantiate_kquant_batched(qmv_fine, type, 256, 4, 0, q4_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 4, 0, q4_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 4, 1, q4_k)            \
  instantiate_kquant_qmm_t(type, 256, 4, true, 0, q4_k)                  \
  instantiate_kquant_qmm_t(type, 256, 4, true, 1, q4_k)                  \
  instantiate_kquant_qmm_t(type, 256, 4, false, 0, q4_k)                 \
  instantiate_kquant_qmm_t(type, 256, 4, false, 1, q4_k)                 \
  instantiate_kquant_qmm_t_splitk(type, 256, 4, true, q4_k)              \
  instantiate_kquant_qmm_t_splitk(type, 256, 4, false, q4_k)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 4, true, q4_k)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 4, true, q4_k)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 4, false, q4_k)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 4, false, q4_k)         \
  instantiate_kquant_qmm_n(type, 256, 4, 0, q4_k)                        \
  instantiate_kquant_qmm_n(type, 256, 4, 1, q4_k)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 4, q4_k)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 4, q4_k)     \
  instantiate_kquant_gather_qmm_t(type, 256, 4, true, q4_k)              \
  instantiate_kquant_gather_qmm_t(type, 256, 4, false, q4_k)             \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 4, true, q4_k) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 4, false, q4_k) \
  instantiate_kquant_gather_qmm_n(type, 256, 4, q4_k)                    \
  instantiate_kquant_dequantize(type, 256, 4, q4_k)

instantiate_kquant_dequantize(float, 256, 4, q4_k)
instantiate_kquant_q4_k_for_type(bfloat16_t)
instantiate_kquant_q4_k_for_type(float16_t)

#define instantiate_kquant_q5_k_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 256, 5, 0, q5_k)          \
  instantiate_kquant_batched(qmv_fast, type, 256, 5, 0, q5_k)            \
  instantiate_kquant_batched(qmv_fast, type, 256, 5, 1, q5_k)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 5, 0, q5_k)       \
  instantiate_kquant_batched(qmv_fine, type, 256, 5, 0, q5_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 5, 0, q5_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 5, 1, q5_k)            \
  instantiate_kquant_qmm_t(type, 256, 5, true, 0, q5_k)                  \
  instantiate_kquant_qmm_t(type, 256, 5, true, 1, q5_k)                  \
  instantiate_kquant_qmm_t(type, 256, 5, false, 0, q5_k)                 \
  instantiate_kquant_qmm_t(type, 256, 5, false, 1, q5_k)                 \
  instantiate_kquant_qmm_t_splitk(type, 256, 5, true, q5_k)              \
  instantiate_kquant_qmm_t_splitk(type, 256, 5, false, q5_k)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 5, true, q5_k)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 5, true, q5_k)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 5, false, q5_k)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 5, false, q5_k)         \
  instantiate_kquant_qmm_n(type, 256, 5, 0, q5_k)                        \
  instantiate_kquant_qmm_n(type, 256, 5, 1, q5_k)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 5, q5_k)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 5, q5_k)     \
  instantiate_kquant_gather_qmm_t(type, 256, 5, true, q5_k)              \
  instantiate_kquant_gather_qmm_t(type, 256, 5, false, q5_k)             \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 5, true, q5_k) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 5, false, q5_k) \
  instantiate_kquant_gather_qmm_n(type, 256, 5, q5_k)                    \
  instantiate_kquant_dequantize(type, 256, 5, q5_k)

instantiate_kquant_dequantize(float, 256, 5, q5_k)
instantiate_kquant_q5_k_for_type(bfloat16_t)
instantiate_kquant_q5_k_for_type(float16_t)

#define instantiate_kquant_q6_k_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 256, 6, 0, q6_k)          \
  instantiate_kquant_batched(verify_qmv_fine, type, 256, 6, 0, q6_k)     \
  instantiate_kquant_batched(qmv_fast, type, 256, 6, 0, q6_k)            \
  instantiate_kquant_batched(qmv_fast, type, 256, 6, 1, q6_k)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 6, 0, q6_k)       \
  instantiate_kquant_batched(qmv_splitk, type, 256, 6, 0, q6_k)          \
  instantiate_kquant_batched(qmv_fine, type, 256, 6, 0, q6_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 6, 0, q6_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 6, 1, q6_k)            \
  instantiate_kquant_qmm_t(type, 256, 6, true, 0, q6_k)                  \
  instantiate_kquant_qmm_t(type, 256, 6, true, 1, q6_k)                  \
  instantiate_kquant_qmm_t(type, 256, 6, false, 0, q6_k)                 \
  instantiate_kquant_qmm_t(type, 256, 6, false, 1, q6_k)                 \
  instantiate_kquant_qmm_t_splitk(type, 256, 6, true, q6_k)              \
  instantiate_kquant_qmm_t_splitk(type, 256, 6, false, q6_k)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 6, true, q6_k)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 6, true, q6_k)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 6, false, q6_k)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 6, false, q6_k)         \
  instantiate_kquant_qmm_n(type, 256, 6, 0, q6_k)                        \
  instantiate_kquant_qmm_n(type, 256, 6, 1, q6_k)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 6, q6_k)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 6, q6_k)     \
  instantiate_kquant_gather_qmv(gather_qmv_splitk, type, 256, 6, q6_k)  \
  instantiate_kquant_gather_qmm_t(type, 256, 6, true, q6_k)              \
  instantiate_kquant_gather_qmm_t(type, 256, 6, false, q6_k)             \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 6, true, q6_k) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 6, false, q6_k) \
  instantiate_kquant_gather_qmm_n(type, 256, 6, q6_k)                    \
  instantiate_kquant_dequantize(type, 256, 6, q6_k)

instantiate_kquant_dequantize(float, 256, 6, q6_k)
instantiate_kquant_q6_k_for_type(bfloat16_t)
instantiate_kquant_q6_k_for_type(float16_t)

// Flat-with-M verify mat-vec (port of ggml mul_mv_ext_q4x4). nsg=2, nxpsg=8;
// r1ptg = M templated for M in [2,12]. Codec-generic (kq_mv_ext_impl); one
// deq_chunk16 per codec. q8_0 is a 32-weight block, the K-quants are 256.
#define instantiate_mv_ext(codec, type, gs, bits, m)                    \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_mv_ext_" #type "_gs_" #gs "_b_" #bits "_m" #m, \
      kq_ ## codec ## _mv_ext, type, m, 2, 8)
#define instantiate_mv_ext_for_type(codec, gs, bits, type)             \
  instantiate_mv_ext(codec, type, gs, bits, 2)                          \
  instantiate_mv_ext(codec, type, gs, bits, 3)                          \
  instantiate_mv_ext(codec, type, gs, bits, 4)                          \
  instantiate_mv_ext(codec, type, gs, bits, 5)                          \
  instantiate_mv_ext(codec, type, gs, bits, 6)                          \
  instantiate_mv_ext(codec, type, gs, bits, 7)                          \
  instantiate_mv_ext(codec, type, gs, bits, 8)                          \
  instantiate_mv_ext(codec, type, gs, bits, 9)                          \
  instantiate_mv_ext(codec, type, gs, bits, 10)                         \
  instantiate_mv_ext(codec, type, gs, bits, 11)                         \
  instantiate_mv_ext(codec, type, gs, bits, 12)
#define instantiate_mv_ext_all(codec, gs, bits)                        \
  instantiate_mv_ext_for_type(codec, gs, bits, bfloat16_t)              \
  instantiate_mv_ext_for_type(codec, gs, bits, float16_t)
instantiate_mv_ext_all(q8_0, 32, 8)
instantiate_mv_ext_all(q2_k, 256, 2)
instantiate_mv_ext_all(q3_k, 256, 3)
instantiate_mv_ext_all(q4_k, 256, 4)
instantiate_mv_ext_all(q5_k, 256, 5)
instantiate_mv_ext_all(q6_k, 256, 6)
instantiate_mv_ext_all(q4_0, 32, 4)
instantiate_mv_ext_all(q4_1, 32, 4)
instantiate_mv_ext_all(q5_0, 32, 5)
instantiate_mv_ext_all(q5_1, 32, 5)
instantiate_mv_ext_all(iq4_nl, 32, 4)
instantiate_mv_ext_all(mxfp4, 32, 4)
instantiate_mv_ext_all(nvfp4, 64, 4)
instantiate_mv_ext_all(iq4_xs, 256, 4)
instantiate_mv_ext_all(iq3_s, 256, 3)
instantiate_mv_ext_all(iq3_xxs, 256, 3)
instantiate_mv_ext_all(iq2_xxs, 256, 2)
instantiate_mv_ext_all(iq2_xs, 256, 2)
instantiate_mv_ext_all(iq2_s, 256, 2)
instantiate_mv_ext_all(iq1_s, 256, 1)
instantiate_mv_ext_all(iq1_m, 256, 1)
instantiate_mv_ext_all(stq1_0, 256, 1)
instantiate_mv_ext_all(pq2_0, 128, 2)
instantiate_mv_ext_all(q2_0, 64, 2)
instantiate_mv_ext_all(ptq1_0, 128, 1)

// Wide-M rows-per-thread experiment (KQ_MV_EXT_NR=2): each thread owns nr0=2
// output rows and shares one activation load across them, halving activation
// cache traffic. q6_k only, M 5-12 where the nr0=1 decay bites. Suffix _nr2.
#define instantiate_mv_ext_nr2(codec, type, gs, bits, m)                \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_mv_ext_" #type "_gs_" #gs "_b_" #bits "_m" #m  \
      "_nr2",                                                           \
      kq_ ## codec ## _mv_ext_nr, type, m, 2, 8, 2)
#define instantiate_mv_ext_nr2_for_type(codec, gs, bits, type)          \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 5)                      \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 6)                      \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 7)                      \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 8)                      \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 9)                      \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 10)                     \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 11)                     \
  instantiate_mv_ext_nr2(codec, type, gs, bits, 12)
#define instantiate_mv_ext_nr2_all(codec, gs, bits)                     \
  instantiate_mv_ext_nr2_for_type(codec, gs, bits, bfloat16_t)          \
  instantiate_mv_ext_nr2_for_type(codec, gs, bits, float16_t)
instantiate_mv_ext_nr2_all(q6_k, 256, 6)

// Shuffle-broadcast experiment (KQ_MV_EXT_SB=1): the four ty-lanes sharing
// a tx column exchange float4 quarters of the activation window over
// simd_shuffle instead of each loading all 16 elements -- activation cache
// traffic / 4, no barriers, no extra accumulators. q6_k only, M 4-12 where
// the nr0=1 activation decay bites. Suffix _sb.
#define instantiate_mv_ext_sb(codec, type, gs, bits, m)                 \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_mv_ext_" #type "_gs_" #gs "_b_" #bits "_m" #m  \
      "_sb",                                                            \
      kq_ ## codec ## _mv_ext_sb, type, m, 2, 8)
#define instantiate_mv_ext_sb_for_type(codec, gs, bits, type)           \
  instantiate_mv_ext_sb(codec, type, gs, bits, 4)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 5)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 6)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 7)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 8)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 9)                       \
  instantiate_mv_ext_sb(codec, type, gs, bits, 10)                      \
  instantiate_mv_ext_sb(codec, type, gs, bits, 11)                      \
  instantiate_mv_ext_sb(codec, type, gs, bits, 12)
#define instantiate_mv_ext_sb_all(codec, gs, bits)                      \
  instantiate_mv_ext_sb_for_type(codec, gs, bits, bfloat16_t)           \
  instantiate_mv_ext_sb_for_type(codec, gs, bits, float16_t)
instantiate_mv_ext_sb_all(q6_k, 256, 6)

// Wide-nxpsg experiment (KQ_MV_EXT_NX=16|32): more K lanes per simdgroup
// means fewer output rows per simdgroup, so each activation element has
// nypsg*nsg = 4 (x16) or 2 (x32) redundant readers instead of 8 -- the
// L1-capacity pressure behind the M4->8 decay -- and the grid gains
// threadgroups. Same impl, different template params. q6_k M 4-12.
#define instantiate_mv_ext_nx(codec, type, gs, bits, m, nx)             \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_mv_ext_" #type "_gs_" #gs "_b_" #bits "_m" #m  \
      "_x" #nx,                                                         \
      kq_ ## codec ## _mv_ext, type, m, 2, nx)
#define instantiate_mv_ext_nx_for_type(codec, gs, bits, type, nx)       \
  instantiate_mv_ext_nx(codec, type, gs, bits, 4, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 5, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 6, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 7, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 8, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 9, nx)                   \
  instantiate_mv_ext_nx(codec, type, gs, bits, 10, nx)                  \
  instantiate_mv_ext_nx(codec, type, gs, bits, 11, nx)                  \
  instantiate_mv_ext_nx(codec, type, gs, bits, 12, nx)
#define instantiate_mv_ext_nx_all(codec, gs, bits, nx)                  \
  instantiate_mv_ext_nx_for_type(codec, gs, bits, bfloat16_t, nx)       \
  instantiate_mv_ext_nx_for_type(codec, gs, bits, float16_t, nx)
instantiate_mv_ext_nx_all(q6_k, 256, 6, 16)
instantiate_mv_ext_nx_all(q6_k, 256, 6, 32)

// T-precision-dot experiment (KQ_MV_EXT_HD=1): the FMA-issue-bound band's
// ALU lever. Dequanted chunk converts float->T once (amortized over M rows),
// activations load at native T width with no per-row convert, and the
// 16-term chunk dot runs at half/bfloat issue rate before an f32 fold.
// q6_k only, M 4-12; no float x variant (no rate advantage). Suffix _hd.
#define instantiate_mv_ext_hd(codec, type, gs, bits, m)                 \
  instantiate_kernel(                                                   \
      "kquant_" #codec "_mv_ext_" #type "_gs_" #gs "_b_" #bits "_m" #m  \
      "_hd",                                                            \
      kq_ ## codec ## _mv_ext_hd, type, m, 2, 8)
#define instantiate_mv_ext_hd_for_type(codec, gs, bits, type)           \
  instantiate_mv_ext_hd(codec, type, gs, bits, 4)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 5)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 6)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 7)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 8)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 9)                       \
  instantiate_mv_ext_hd(codec, type, gs, bits, 10)                      \
  instantiate_mv_ext_hd(codec, type, gs, bits, 11)                      \
  instantiate_mv_ext_hd(codec, type, gs, bits, 12)
#define instantiate_mv_ext_hd_all(codec, gs, bits)                      \
  instantiate_mv_ext_hd_for_type(codec, gs, bits, bfloat16_t)           \
  instantiate_mv_ext_hd_for_type(codec, gs, bits, float16_t)
instantiate_mv_ext_hd_all(q6_k, 256, 6)


#define instantiate_kquant_q3_k_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 256, 3, 0, q3_k)          \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 0, q3_k)            \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 1, q3_k)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 3, 0, q3_k)       \
  instantiate_kquant_batched(qmv_fine, type, 256, 3, 0, q3_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 3, 0, q3_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 3, 1, q3_k)            \
  instantiate_kquant_qmm_t(type, 256, 3, true, 0, q3_k)                  \
  instantiate_kquant_qmm_t(type, 256, 3, true, 1, q3_k)                  \
  instantiate_kquant_qmm_t(type, 256, 3, false, 0, q3_k)                 \
  instantiate_kquant_qmm_t(type, 256, 3, false, 1, q3_k)                 \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, true, q3_k)              \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, false, q3_k)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, true, q3_k)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, true, q3_k)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, false, q3_k)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, false, q3_k)         \
  instantiate_kquant_qmm_n(type, 256, 3, 0, q3_k)                        \
  instantiate_kquant_qmm_n(type, 256, 3, 1, q3_k)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 3, q3_k)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 3, q3_k)     \
  instantiate_kquant_gather_qmm_t(type, 256, 3, true, q3_k)              \
  instantiate_kquant_gather_qmm_t(type, 256, 3, false, q3_k)             \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, true, q3_k) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, false, q3_k) \
  instantiate_kquant_gather_qmm_n(type, 256, 3, q3_k)                    \
  instantiate_kquant_dequantize(type, 256, 3, q3_k)

instantiate_kquant_dequantize(float, 256, 3, q3_k)
instantiate_kquant_q3_k_for_type(bfloat16_t)
instantiate_kquant_q3_k_for_type(float16_t)

#define instantiate_kquant_q2_k_for_type(type)                          \
  instantiate_kquant_batched(verify_qmv, type, 256, 2, 0, q2_k)          \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 0, q2_k)            \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 1, q2_k)            \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 2, 0, q2_k)       \
  instantiate_kquant_batched(qmv_fine, type, 256, 2, 0, q2_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 2, 0, q2_k)            \
  instantiate_kquant_batched(qmv,      type, 256, 2, 1, q2_k)            \
  instantiate_kquant_qmm_t(type, 256, 2, true, 0, q2_k)                  \
  instantiate_kquant_qmm_t(type, 256, 2, true, 1, q2_k)                  \
  instantiate_kquant_qmm_t(type, 256, 2, false, 0, q2_k)                 \
  instantiate_kquant_qmm_t(type, 256, 2, false, 1, q2_k)                 \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, true, q2_k)              \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, false, q2_k)             \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, true, q2_k)         \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, true, q2_k)          \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, false, q2_k)        \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, false, q2_k)         \
  instantiate_kquant_qmm_n(type, 256, 2, 0, q2_k)                        \
  instantiate_kquant_qmm_n(type, 256, 2, 1, q2_k)                        \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 2, q2_k)     \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 2, q2_k)     \
  instantiate_kquant_gather_qmm_t(type, 256, 2, true, q2_k)              \
  instantiate_kquant_gather_qmm_t(type, 256, 2, false, q2_k)             \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, true, q2_k) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, false, q2_k) \
  instantiate_kquant_gather_qmm_n(type, 256, 2, q2_k)                    \
  instantiate_kquant_dequantize(type, 256, 2, q2_k)

instantiate_kquant_dequantize(float, 256, 2, q2_k)
instantiate_kquant_q2_k_for_type(bfloat16_t)
instantiate_kquant_q2_k_for_type(float16_t)

// IQ codecs are decode-only (load community GGUFs); they ship ALU-only (no NAX)
// and without verify_qmv (the small-batch path falls back to qmv, bit-exact).
#define instantiate_kquant_iq4_nl_for_type(type)                     \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 0, iq4_nl)       \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 1, iq4_nl)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 4, 0, iq4_nl)  \
  instantiate_kquant_batched(qmv_fine, type, 32, 4, 0, iq4_nl)       \
  instantiate_kquant_batched(qmv,      type, 32, 4, 0, iq4_nl)       \
  instantiate_kquant_batched(qmv,      type, 32, 4, 1, iq4_nl)       \
  instantiate_kquant_qmm_t(type, 32, 4, true, 0, iq4_nl)             \
  instantiate_kquant_qmm_t(type, 32, 4, true, 1, iq4_nl)             \
  instantiate_kquant_qmm_t(type, 32, 4, false, 0, iq4_nl)            \
  instantiate_kquant_qmm_t(type, 32, 4, false, 1, iq4_nl)            \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, true, iq4_nl)         \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, false, iq4_nl)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, true, iq4_nl)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, true, iq4_nl)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, false, iq4_nl)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, false, iq4_nl)    \
  instantiate_kquant_qmm_n(type, 32, 4, 0, iq4_nl)                   \
  instantiate_kquant_qmm_n(type, 32, 4, 1, iq4_nl)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 4, iq4_nl) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 4, iq4_nl) \
  instantiate_kquant_gather_qmm_t(type, 32, 4, true, iq4_nl)         \
  instantiate_kquant_gather_qmm_t(type, 32, 4, false, iq4_nl)        \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, true, iq4_nl) \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, false, iq4_nl) \
  instantiate_kquant_gather_qmm_n(type, 32, 4, iq4_nl)               \
  instantiate_kquant_dequantize(type, 32, 4, iq4_nl)

instantiate_kquant_dequantize(float, 32, 4, iq4_nl)
instantiate_kquant_iq4_nl_for_type(bfloat16_t)
instantiate_kquant_iq4_nl_for_type(float16_t)

#define instantiate_kquant_mxfp4_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 0, mxfp4)        \
  instantiate_kquant_batched(qmv_fast, type, 32, 4, 1, mxfp4)        \
  instantiate_kquant_batched(qmv_fast_fine, type, 32, 4, 0, mxfp4)   \
  instantiate_kquant_batched(qmv_fine, type, 32, 4, 0, mxfp4)        \
  instantiate_kquant_batched(qmv,      type, 32, 4, 0, mxfp4)        \
  instantiate_kquant_batched(qmv,      type, 32, 4, 1, mxfp4)        \
  instantiate_kquant_qmm_t(type, 32, 4, true, 0, mxfp4)              \
  instantiate_kquant_qmm_t(type, 32, 4, true, 1, mxfp4)              \
  instantiate_kquant_qmm_t(type, 32, 4, false, 0, mxfp4)             \
  instantiate_kquant_qmm_t(type, 32, 4, false, 1, mxfp4)             \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, true, mxfp4)          \
  instantiate_kquant_qmm_t_splitk(type, 32, 4, false, mxfp4)         \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, true, mxfp4)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 32, 4, false, mxfp4)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, true, mxfp4)      \
  instantiate_kquant_qmm_t_splitk_bm8(type, 32, 4, false, mxfp4)     \
  instantiate_kquant_qmm_n(type, 32, 4, 0, mxfp4)                    \
  instantiate_kquant_qmm_n(type, 32, 4, 1, mxfp4)                    \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 32, 4, mxfp4) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 32, 4, mxfp4) \
  instantiate_kquant_gather_qmm_t(type, 32, 4, true, mxfp4)          \
  instantiate_kquant_gather_qmm_t(type, 32, 4, false, mxfp4)         \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, true, mxfp4)      \
  instantiate_kquant_gather_qmm_seg_t(type, 32, 4, false, mxfp4)     \
  instantiate_kquant_gather_qmm_n(type, 32, 4, mxfp4)                \
  instantiate_kquant_dequantize(type, 32, 4, mxfp4)

instantiate_kquant_dequantize(float, 32, 4, mxfp4)
instantiate_kquant_mxfp4_for_type(bfloat16_t)
instantiate_kquant_mxfp4_for_type(float16_t)

// mxfp8 is gather-only: dequantize kernels, no matmul family.
instantiate_kquant_dequantize(float, 32, 8, mxfp8)
instantiate_kquant_dequantize(bfloat16_t, 32, 8, mxfp8)
instantiate_kquant_dequantize(float16_t, 32, 8, mxfp8)

#define instantiate_kquant_nvfp4_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 64, 4, 0, nvfp4)        \
  instantiate_kquant_batched(qmv_fast, type, 64, 4, 1, nvfp4)        \
  instantiate_kquant_batched(qmv_fast_fine, type, 64, 4, 0, nvfp4)   \
  instantiate_kquant_batched(qmv_fine, type, 64, 4, 0, nvfp4)        \
  instantiate_kquant_batched(qmv,      type, 64, 4, 0, nvfp4)        \
  instantiate_kquant_batched(qmv,      type, 64, 4, 1, nvfp4)        \
  instantiate_kquant_qmm_t(type, 64, 4, true, 0, nvfp4)              \
  instantiate_kquant_qmm_t(type, 64, 4, true, 1, nvfp4)              \
  instantiate_kquant_qmm_t(type, 64, 4, false, 0, nvfp4)             \
  instantiate_kquant_qmm_t(type, 64, 4, false, 1, nvfp4)             \
  instantiate_kquant_qmm_t_splitk(type, 64, 4, true, nvfp4)          \
  instantiate_kquant_qmm_t_splitk(type, 64, 4, false, nvfp4)         \
  instantiate_kquant_qmm_t_splitk_bm16(type, 64, 4, true, nvfp4)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 64, 4, false, nvfp4)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 64, 4, true, nvfp4)      \
  instantiate_kquant_qmm_t_splitk_bm8(type, 64, 4, false, nvfp4)     \
  instantiate_kquant_qmm_n(type, 64, 4, 0, nvfp4)                    \
  instantiate_kquant_qmm_n(type, 64, 4, 1, nvfp4)                    \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 64, 4, nvfp4) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 64, 4, nvfp4) \
  instantiate_kquant_gather_qmm_t(type, 64, 4, true, nvfp4)          \
  instantiate_kquant_gather_qmm_t(type, 64, 4, false, nvfp4)         \
  instantiate_kquant_gather_qmm_seg_t(type, 64, 4, true, nvfp4)      \
  instantiate_kquant_gather_qmm_seg_t(type, 64, 4, false, nvfp4)     \
  instantiate_kquant_gather_qmm_n(type, 64, 4, nvfp4)                \
  instantiate_kquant_dequantize(type, 64, 4, nvfp4)

instantiate_kquant_dequantize(float, 64, 4, nvfp4)
instantiate_kquant_nvfp4_for_type(bfloat16_t)
instantiate_kquant_nvfp4_for_type(float16_t)

#define instantiate_kquant_iq4_xs_for_type(type)                     \
  instantiate_kquant_batched(qmv_fast, type, 256, 4, 0, iq4_xs)      \
  instantiate_kquant_batched(qmv_fast, type, 256, 4, 1, iq4_xs)      \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 4, 0, iq4_xs) \
  instantiate_kquant_batched(qmv_fine, type, 256, 4, 0, iq4_xs)      \
  instantiate_kquant_batched(qmv,      type, 256, 4, 0, iq4_xs)      \
  instantiate_kquant_batched(qmv,      type, 256, 4, 1, iq4_xs)      \
  instantiate_kquant_qmm_t(type, 256, 4, true, 0, iq4_xs)            \
  instantiate_kquant_qmm_t(type, 256, 4, true, 1, iq4_xs)           \
  instantiate_kquant_qmm_t(type, 256, 4, false, 0, iq4_xs)          \
  instantiate_kquant_qmm_t(type, 256, 4, false, 1, iq4_xs)          \
  instantiate_kquant_qmm_t_splitk(type, 256, 4, true, iq4_xs)        \
  instantiate_kquant_qmm_t_splitk(type, 256, 4, false, iq4_xs)       \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 4, true, iq4_xs)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 4, true, iq4_xs)    \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 4, false, iq4_xs)  \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 4, false, iq4_xs)   \
  instantiate_kquant_qmm_n(type, 256, 4, 0, iq4_xs)                  \
  instantiate_kquant_qmm_n(type, 256, 4, 1, iq4_xs)                  \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 4, iq4_xs) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 4, iq4_xs) \
  instantiate_kquant_gather_qmm_t(type, 256, 4, true, iq4_xs)        \
  instantiate_kquant_gather_qmm_t(type, 256, 4, false, iq4_xs)       \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 4, true, iq4_xs) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 4, false, iq4_xs) \
  instantiate_kquant_gather_qmm_n(type, 256, 4, iq4_xs)              \
  instantiate_kquant_dequantize(type, 256, 4, iq4_xs)

instantiate_kquant_dequantize(float, 256, 4, iq4_xs)
instantiate_kquant_iq4_xs_for_type(bfloat16_t)
instantiate_kquant_iq4_xs_for_type(float16_t)

#define instantiate_kquant_iq3_xxs_for_type(type)                    \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 0, iq3_xxs)     \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 1, iq3_xxs)     \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 3, 0, iq3_xxs) \
  instantiate_kquant_batched(qmv_fine, type, 256, 3, 0, iq3_xxs)     \
  instantiate_kquant_batched(qmv,      type, 256, 3, 0, iq3_xxs)     \
  instantiate_kquant_batched(qmv,      type, 256, 3, 1, iq3_xxs)     \
  instantiate_kquant_qmm_t(type, 256, 3, true, 0, iq3_xxs)           \
  instantiate_kquant_qmm_t(type, 256, 3, true, 1, iq3_xxs)           \
  instantiate_kquant_qmm_t(type, 256, 3, false, 0, iq3_xxs)          \
  instantiate_kquant_qmm_t(type, 256, 3, false, 1, iq3_xxs)          \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, true, iq3_xxs)       \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, false, iq3_xxs)      \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, true, iq3_xxs)  \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, true, iq3_xxs)   \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, false, iq3_xxs) \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, false, iq3_xxs)  \
  instantiate_kquant_qmm_n(type, 256, 3, 0, iq3_xxs)                 \
  instantiate_kquant_qmm_n(type, 256, 3, 1, iq3_xxs)                 \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 3, iq3_xxs) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 3, iq3_xxs) \
  instantiate_kquant_gather_qmm_t(type, 256, 3, true, iq3_xxs)       \
  instantiate_kquant_gather_qmm_t(type, 256, 3, false, iq3_xxs)      \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, true, iq3_xxs) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, false, iq3_xxs) \
  instantiate_kquant_gather_qmm_n(type, 256, 3, iq3_xxs)             \
  instantiate_kquant_dequantize(type, 256, 3, iq3_xxs)

instantiate_kquant_dequantize(float, 256, 3, iq3_xxs)
instantiate_kquant_iq3_xxs_for_type(bfloat16_t)
instantiate_kquant_iq3_xxs_for_type(float16_t)

#define instantiate_kquant_iq3_s_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 0, iq3_s)       \
  instantiate_kquant_batched(qmv_fast, type, 256, 3, 1, iq3_s)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 3, 0, iq3_s)  \
  instantiate_kquant_batched(qmv_fine, type, 256, 3, 0, iq3_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 3, 0, iq3_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 3, 1, iq3_s)       \
  instantiate_kquant_qmm_t(type, 256, 3, true, 0, iq3_s)             \
  instantiate_kquant_qmm_t(type, 256, 3, true, 1, iq3_s)             \
  instantiate_kquant_qmm_t(type, 256, 3, false, 0, iq3_s)            \
  instantiate_kquant_qmm_t(type, 256, 3, false, 1, iq3_s)            \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, true, iq3_s)         \
  instantiate_kquant_qmm_t_splitk(type, 256, 3, false, iq3_s)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, true, iq3_s)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, true, iq3_s)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 3, false, iq3_s)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 3, false, iq3_s)    \
  instantiate_kquant_qmm_n(type, 256, 3, 0, iq3_s)                   \
  instantiate_kquant_qmm_n(type, 256, 3, 1, iq3_s)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 3, iq3_s) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 3, iq3_s) \
  instantiate_kquant_gather_qmm_t(type, 256, 3, true, iq3_s)         \
  instantiate_kquant_gather_qmm_t(type, 256, 3, false, iq3_s)        \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, true, iq3_s) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 3, false, iq3_s) \
  instantiate_kquant_gather_qmm_n(type, 256, 3, iq3_s)              \
  instantiate_kquant_dequantize(type, 256, 3, iq3_s)

instantiate_kquant_dequantize(float, 256, 3, iq3_s)
instantiate_kquant_iq3_s_for_type(bfloat16_t)
instantiate_kquant_iq3_s_for_type(float16_t)

#define instantiate_kquant_iq2_xxs_for_type(type)                    \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 0, iq2_xxs)     \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 1, iq2_xxs)     \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 2, 0, iq2_xxs) \
  instantiate_kquant_batched(qmv_fine, type, 256, 2, 0, iq2_xxs)     \
  instantiate_kquant_batched(qmv,      type, 256, 2, 0, iq2_xxs)     \
  instantiate_kquant_batched(qmv,      type, 256, 2, 1, iq2_xxs)     \
  instantiate_kquant_qmm_t(type, 256, 2, true, 0, iq2_xxs)           \
  instantiate_kquant_qmm_t(type, 256, 2, true, 1, iq2_xxs)           \
  instantiate_kquant_qmm_t(type, 256, 2, false, 0, iq2_xxs)          \
  instantiate_kquant_qmm_t(type, 256, 2, false, 1, iq2_xxs)          \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, true, iq2_xxs)       \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, false, iq2_xxs)      \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, true, iq2_xxs)  \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, true, iq2_xxs)   \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, false, iq2_xxs) \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, false, iq2_xxs)  \
  instantiate_kquant_qmm_n(type, 256, 2, 0, iq2_xxs)                 \
  instantiate_kquant_qmm_n(type, 256, 2, 1, iq2_xxs)                 \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 2, iq2_xxs) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 2, iq2_xxs) \
  instantiate_kquant_gather_qmm_t(type, 256, 2, true, iq2_xxs)       \
  instantiate_kquant_gather_qmm_t(type, 256, 2, false, iq2_xxs)      \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, true, iq2_xxs) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, false, iq2_xxs) \
  instantiate_kquant_gather_qmm_n(type, 256, 2, iq2_xxs)             \
  instantiate_kquant_dequantize(type, 256, 2, iq2_xxs)

instantiate_kquant_dequantize(float, 256, 2, iq2_xxs)
instantiate_kquant_iq2_xxs_for_type(bfloat16_t)
instantiate_kquant_iq2_xxs_for_type(float16_t)

#define instantiate_kquant_iq2_xs_for_type(type)                     \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 0, iq2_xs)      \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 1, iq2_xs)      \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 2, 0, iq2_xs) \
  instantiate_kquant_batched(qmv_fine, type, 256, 2, 0, iq2_xs)      \
  instantiate_kquant_batched(qmv,      type, 256, 2, 0, iq2_xs)      \
  instantiate_kquant_batched(qmv,      type, 256, 2, 1, iq2_xs)      \
  instantiate_kquant_qmm_t(type, 256, 2, true, 0, iq2_xs)            \
  instantiate_kquant_qmm_t(type, 256, 2, true, 1, iq2_xs)            \
  instantiate_kquant_qmm_t(type, 256, 2, false, 0, iq2_xs)           \
  instantiate_kquant_qmm_t(type, 256, 2, false, 1, iq2_xs)           \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, true, iq2_xs)        \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, false, iq2_xs)       \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, true, iq2_xs)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, true, iq2_xs)    \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, false, iq2_xs)  \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, false, iq2_xs)   \
  instantiate_kquant_qmm_n(type, 256, 2, 0, iq2_xs)                  \
  instantiate_kquant_qmm_n(type, 256, 2, 1, iq2_xs)                  \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 2, iq2_xs) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 2, iq2_xs) \
  instantiate_kquant_gather_qmm_t(type, 256, 2, true, iq2_xs)        \
  instantiate_kquant_gather_qmm_t(type, 256, 2, false, iq2_xs)       \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, true, iq2_xs) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, false, iq2_xs) \
  instantiate_kquant_gather_qmm_n(type, 256, 2, iq2_xs)              \
  instantiate_kquant_dequantize(type, 256, 2, iq2_xs)

instantiate_kquant_dequantize(float, 256, 2, iq2_xs)
instantiate_kquant_iq2_xs_for_type(bfloat16_t)
instantiate_kquant_iq2_xs_for_type(float16_t)

#define instantiate_kquant_iq2_s_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 0, iq2_s)       \
  instantiate_kquant_batched(qmv_fast, type, 256, 2, 1, iq2_s)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 2, 0, iq2_s)  \
  instantiate_kquant_batched(qmv_fine, type, 256, 2, 0, iq2_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 2, 0, iq2_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 2, 1, iq2_s)       \
  instantiate_kquant_qmm_t(type, 256, 2, true, 0, iq2_s)             \
  instantiate_kquant_qmm_t(type, 256, 2, true, 1, iq2_s)             \
  instantiate_kquant_qmm_t(type, 256, 2, false, 0, iq2_s)            \
  instantiate_kquant_qmm_t(type, 256, 2, false, 1, iq2_s)            \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, true, iq2_s)         \
  instantiate_kquant_qmm_t_splitk(type, 256, 2, false, iq2_s)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, true, iq2_s)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, true, iq2_s)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 2, false, iq2_s)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 2, false, iq2_s)    \
  instantiate_kquant_qmm_n(type, 256, 2, 0, iq2_s)                   \
  instantiate_kquant_qmm_n(type, 256, 2, 1, iq2_s)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 2, iq2_s) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 2, iq2_s) \
  instantiate_kquant_gather_qmm_t(type, 256, 2, true, iq2_s)         \
  instantiate_kquant_gather_qmm_t(type, 256, 2, false, iq2_s)        \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, true, iq2_s) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 2, false, iq2_s) \
  instantiate_kquant_gather_qmm_n(type, 256, 2, iq2_s)               \
  instantiate_kquant_dequantize(type, 256, 2, iq2_s)

instantiate_kquant_dequantize(float, 256, 2, iq2_s)
instantiate_kquant_iq2_s_for_type(bfloat16_t)
instantiate_kquant_iq2_s_for_type(float16_t)

#define instantiate_kquant_iq1_s_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 0, iq1_s)       \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 1, iq1_s)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 1, 0, iq1_s)  \
  instantiate_kquant_batched(qmv_fine, type, 256, 1, 0, iq1_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 0, iq1_s)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 1, iq1_s)       \
  instantiate_kquant_qmm_t(type, 256, 1, true, 0, iq1_s)             \
  instantiate_kquant_qmm_t(type, 256, 1, true, 1, iq1_s)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 0, iq1_s)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 1, iq1_s)            \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, true, iq1_s)         \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, false, iq1_s)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, true, iq1_s)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, true, iq1_s)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, false, iq1_s)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, false, iq1_s)    \
  instantiate_kquant_qmm_n(type, 256, 1, 0, iq1_s)                   \
  instantiate_kquant_qmm_n(type, 256, 1, 1, iq1_s)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 1, iq1_s) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 1, iq1_s) \
  instantiate_kquant_gather_qmm_t(type, 256, 1, true, iq1_s)         \
  instantiate_kquant_gather_qmm_t(type, 256, 1, false, iq1_s)        \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, true, iq1_s) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, false, iq1_s) \
  instantiate_kquant_gather_qmm_n(type, 256, 1, iq1_s)               \
  instantiate_kquant_dequantize(type, 256, 1, iq1_s)
instantiate_kquant_dequantize(float, 256, 1, iq1_s)
instantiate_kquant_iq1_s_for_type(bfloat16_t)
instantiate_kquant_iq1_s_for_type(float16_t)

#define instantiate_kquant_iq1_m_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 0, iq1_m)       \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 1, iq1_m)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 1, 0, iq1_m)  \
  instantiate_kquant_batched(qmv_fine, type, 256, 1, 0, iq1_m)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 0, iq1_m)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 1, iq1_m)       \
  instantiate_kquant_qmm_t(type, 256, 1, true, 0, iq1_m)             \
  instantiate_kquant_qmm_t(type, 256, 1, true, 1, iq1_m)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 0, iq1_m)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 1, iq1_m)            \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, true, iq1_m)         \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, false, iq1_m)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, true, iq1_m)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, true, iq1_m)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, false, iq1_m)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, false, iq1_m)    \
  instantiate_kquant_qmm_n(type, 256, 1, 0, iq1_m)                   \
  instantiate_kquant_qmm_n(type, 256, 1, 1, iq1_m)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 1, iq1_m) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 1, iq1_m) \
  instantiate_kquant_gather_qmm_t(type, 256, 1, true, iq1_m)         \
  instantiate_kquant_gather_qmm_t(type, 256, 1, false, iq1_m)        \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, true, iq1_m) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, false, iq1_m) \
  instantiate_kquant_gather_qmm_n(type, 256, 1, iq1_m)               \
  instantiate_kquant_dequantize(type, 256, 1, iq1_m)
instantiate_kquant_dequantize(float, 256, 1, iq1_m)
instantiate_kquant_iq1_m_for_type(bfloat16_t)
instantiate_kquant_iq1_m_for_type(float16_t)

#define instantiate_kquant_stq1_0_for_type(type)                      \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 0, stq1_0)       \
  instantiate_kquant_batched(qmv_fast, type, 256, 1, 1, stq1_0)       \
  instantiate_kquant_batched(qmv_fast_fine, type, 256, 1, 0, stq1_0)  \
  instantiate_kquant_batched(qmv_fine, type, 256, 1, 0, stq1_0)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 0, stq1_0)       \
  instantiate_kquant_batched(qmv,      type, 256, 1, 1, stq1_0)       \
  instantiate_kquant_qmm_t(type, 256, 1, true, 0, stq1_0)             \
  instantiate_kquant_qmm_t(type, 256, 1, true, 1, stq1_0)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 0, stq1_0)            \
  instantiate_kquant_qmm_t(type, 256, 1, false, 1, stq1_0)            \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, true, stq1_0)         \
  instantiate_kquant_qmm_t_splitk(type, 256, 1, false, stq1_0)        \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, true, stq1_0)    \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, true, stq1_0)     \
  instantiate_kquant_qmm_t_splitk_bm16(type, 256, 1, false, stq1_0)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, 256, 1, false, stq1_0)    \
  instantiate_kquant_qmm_n(type, 256, 1, 0, stq1_0)                   \
  instantiate_kquant_qmm_n(type, 256, 1, 1, stq1_0)                   \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, 256, 1, stq1_0) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, 256, 1, stq1_0) \
  instantiate_kquant_gather_qmm_t(type, 256, 1, true, stq1_0)         \
  instantiate_kquant_gather_qmm_t(type, 256, 1, false, stq1_0)        \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, true, stq1_0) \
  instantiate_kquant_gather_qmm_seg_t(type, 256, 1, false, stq1_0) \
  instantiate_kquant_gather_qmm_n(type, 256, 1, stq1_0)               \
  instantiate_kquant_dequantize(type, 256, 1, stq1_0)
instantiate_kquant_dequantize(float, 256, 1, stq1_0)
instantiate_kquant_stq1_0_for_type(bfloat16_t)
instantiate_kquant_stq1_0_for_type(float16_t)

// Prism codecs (128-weight blocks): the stq1_0 set, parameterized.
#define instantiate_kquant_prism_for_type(codec, gs, bits, type)      \
  instantiate_kquant_batched(qmv_fast, type, gs, bits, 0, codec)      \
  instantiate_kquant_batched(qmv_fast, type, gs, bits, 1, codec)      \
  instantiate_kquant_batched(qmv_fast_fine, type, gs, bits, 0, codec) \
  instantiate_kquant_batched(verify_qmv, type, gs, bits, 0, codec)   \
  instantiate_kquant_batched(qmv_fine, type, gs, bits, 0, codec)      \
  instantiate_kquant_batched(qmv,      type, gs, bits, 0, codec)      \
  instantiate_kquant_batched(qmv,      type, gs, bits, 1, codec)      \
  instantiate_kquant_qmm_t(type, gs, bits, true, 0, codec)            \
  instantiate_kquant_qmm_t(type, gs, bits, true, 1, codec)            \
  instantiate_kquant_qmm_t(type, gs, bits, false, 0, codec)           \
  instantiate_kquant_qmm_t(type, gs, bits, false, 1, codec)           \
  instantiate_kquant_qmm_t_splitk(type, gs, bits, true, codec)        \
  instantiate_kquant_qmm_t_splitk(type, gs, bits, false, codec)       \
  instantiate_kquant_qmm_t_splitk_bm16(type, gs, bits, true, codec)   \
  instantiate_kquant_qmm_t_splitk_bm8(type, gs, bits, true, codec)    \
  instantiate_kquant_qmm_t_splitk_bm16(type, gs, bits, false, codec)  \
  instantiate_kquant_qmm_t_splitk_bm8(type, gs, bits, false, codec)   \
  instantiate_kquant_qmm_n(type, gs, bits, 0, codec)                  \
  instantiate_kquant_qmm_n(type, gs, bits, 1, codec)                  \
  instantiate_kquant_gather_qmv(gather_qmv_fast, type, gs, bits, codec) \
  instantiate_kquant_gather_qmv(gather_qmv,      type, gs, bits, codec) \
  instantiate_kquant_gather_qmm_t(type, gs, bits, true, codec)        \
  instantiate_kquant_gather_qmm_t(type, gs, bits, false, codec)       \
  instantiate_kquant_gather_qmm_seg_t(type, gs, bits, true, codec)    \
  instantiate_kquant_gather_qmm_seg_t(type, gs, bits, false, codec)   \
  instantiate_kquant_gather_qmm_n(type, gs, bits, codec)              \
  instantiate_kquant_dequantize(type, gs, bits, codec)
instantiate_kquant_dequantize(float, 128, 2, pq2_0)
instantiate_kquant_dequantize(float, 64, 2, q2_0)
instantiate_kquant_prism_for_type(pq2_0, 128, 2, bfloat16_t)
instantiate_kquant_prism_for_type(q2_0, 64, 2, bfloat16_t)
instantiate_kquant_prism_for_type(pq2_0, 128, 2, float16_t)
instantiate_kquant_prism_for_type(q2_0, 64, 2, float16_t)
instantiate_kquant_dequantize(float, 128, 1, ptq1_0)
instantiate_kquant_prism_for_type(ptq1_0, 128, 1, bfloat16_t)
instantiate_kquant_prism_for_type(ptq1_0, 128, 1, float16_t)

// Register-resident MMA verify kernels (kq_verify_mma.h), M <= 8. The
// activations stay in bf16 or f16 and each block sums in float. The _h
// twins stage half activations and sum in half (KQ_VERIFY_MMA_HALF);
// ptq1_0, q4_1 and nvfp4 have none.
#define instantiate_kquant_verify_mma(type, gs, bits, codec)          \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_mma_" #type "_gs_" #gs "_b_" #bits,   \
      kq_ ## codec ## _verify_mma,                                    \
      type,                                                           \
      gs,                                                             \
      bits)                                                           \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_mma_" #type "_gs_" #gs "_b_" #bits    \
          "_pf32",                                                    \
      kq_ ## codec ## _verify_mma,                                    \
      type,                                                           \
      gs,                                                             \
      bits,                                                           \
      float)
#define instantiate_kquant_verify_mma_h(type, gs, bits, codec)        \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_mma_" #type "_gs_" #gs "_b_" #bits    \
          "_h",                                                       \
      kq_ ## codec ## _verify_mma,                                    \
      type,                                                           \
      gs,                                                             \
      bits,                                                           \
      type,                                                           \
      true)                                                           \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_mma_" #type "_gs_" #gs "_b_" #bits    \
          "_h_pf32",                                                  \
      kq_ ## codec ## _verify_mma,                                    \
      type,                                                           \
      gs,                                                             \
      bits,                                                           \
      float,                                                          \
      true)
instantiate_kquant_verify_mma(bfloat16_t, 128, 2, pq2_0)
instantiate_kquant_verify_mma(bfloat16_t, 64, 2, q2_0)
instantiate_kquant_verify_mma(float16_t, 128, 2, pq2_0)
instantiate_kquant_verify_mma(float16_t, 64, 2, q2_0)
instantiate_kquant_verify_mma(bfloat16_t, 128, 1, ptq1_0)
instantiate_kquant_verify_mma(float16_t, 128, 1, ptq1_0)
instantiate_kquant_verify_mma(bfloat16_t, 32, 4, q4_0)
instantiate_kquant_verify_mma(float16_t, 32, 4, q4_0)
instantiate_kquant_verify_mma(bfloat16_t, 32, 4, q4_1)
instantiate_kquant_verify_mma(float16_t, 32, 4, q4_1)
instantiate_kquant_verify_mma(bfloat16_t, 32, 8, q8_0)
instantiate_kquant_verify_mma(float16_t, 32, 8, q8_0)
instantiate_kquant_verify_mma(bfloat16_t, 64, 4, nvfp4)
instantiate_kquant_verify_mma(float16_t, 64, 4, nvfp4)
instantiate_kquant_verify_mma_h(bfloat16_t, 128, 2, pq2_0)
instantiate_kquant_verify_mma_h(float16_t, 128, 2, pq2_0)
instantiate_kquant_verify_mma_h(bfloat16_t, 64, 2, q2_0)
instantiate_kquant_verify_mma_h(float16_t, 64, 2, q2_0)
instantiate_kquant_verify_mma_h(bfloat16_t, 32, 4, q4_0)
instantiate_kquant_verify_mma_h(float16_t, 32, 4, q4_0)
instantiate_kquant_verify_mma_h(bfloat16_t, 32, 8, q8_0)
instantiate_kquant_verify_mma_h(float16_t, 32, 8, q8_0)
// clang-format on

// clang-format off
#define instantiate_kquant_gather_qmm_rhs(type, gs, bits, aligned_N, bm, codec) \
  instantiate_kernel(                                                           \
      "kquant_" #codec "_gather_qmm_rhs_nt_" #type "_gs_" #gs "_b_" #bits       \
          "_bm_" #bm "_bn_64_bk_32_wm_2_wn_2_alN_" #aligned_N,                  \
      kq_ ## codec ## _gather_qmm_rhs,                                          \
      type,                                                                     \
      gs,                                                                       \
      bits,                                                                     \
      aligned_N,                                                                \
      bm)

#define instantiate_kquant_gather_qmm_rhs_for_type(type, gs, bits, codec) \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, true, 64, codec)      \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, false, 64, codec)     \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, true, 32, codec)      \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, false, 32, codec)     \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, true, 16, codec)      \
  instantiate_kquant_gather_qmm_rhs(type, gs, bits, false, 16, codec)

#define instantiate_kquant_gather_qmm_rhs_codec(gs, bits, codec)             \
  instantiate_kquant_gather_qmm_rhs_for_type(float16_t, gs, bits, codec)     \
  instantiate_kquant_gather_qmm_rhs_for_type(bfloat16_t, gs, bits, codec)

instantiate_kquant_gather_qmm_rhs_codec(32, 8, q8_0)
instantiate_kquant_gather_qmm_rhs_codec(32, 4, q4_0)
instantiate_kquant_gather_qmm_rhs_codec(32, 4, q4_1)
instantiate_kquant_gather_qmm_rhs_codec(32, 5, q5_0)
instantiate_kquant_gather_qmm_rhs_codec(32, 5, q5_1)
instantiate_kquant_gather_qmm_rhs_codec(256, 4, q4_k)
instantiate_kquant_gather_qmm_rhs_codec(256, 5, q5_k)
instantiate_kquant_gather_qmm_rhs_codec(256, 6, q6_k)
instantiate_kquant_gather_qmm_rhs_codec(256, 3, q3_k)
instantiate_kquant_gather_qmm_rhs_codec(256, 2, q2_k)
instantiate_kquant_gather_qmm_rhs_codec(32, 4, iq4_nl)
instantiate_kquant_gather_qmm_rhs_codec(32, 4, mxfp4)
instantiate_kquant_gather_qmm_rhs_codec(64, 4, nvfp4)
instantiate_kquant_gather_qmm_rhs_codec(256, 4, iq4_xs)
instantiate_kquant_gather_qmm_rhs_codec(256, 3, iq3_xxs)
instantiate_kquant_gather_qmm_rhs_codec(256, 3, iq3_s)
instantiate_kquant_gather_qmm_rhs_codec(256, 2, iq2_xxs)
instantiate_kquant_gather_qmm_rhs_codec(256, 2, iq2_xs)
instantiate_kquant_gather_qmm_rhs_codec(256, 2, iq2_s)
instantiate_kquant_gather_qmm_rhs_codec(256, 1, iq1_s)
instantiate_kquant_gather_qmm_rhs_codec(256, 1, iq1_m)
instantiate_kquant_gather_qmm_rhs_codec(256, 1, stq1_0)
instantiate_kquant_gather_qmm_rhs_codec(128, 2, pq2_0)
instantiate_kquant_gather_qmm_rhs_codec(64, 2, q2_0)
instantiate_kquant_gather_qmm_rhs_codec(128, 1, ptq1_0)

// Tile-map builder for gather_qmm_seg. One thread per expert-sorted row; the
// thread whose row starts a tile_rows-row tile (64 or 128) appends (expert,
// row_start, num_rows) with num_rows = min(tile_rows, rows left in the
// segment): only the last tile of a
// segment can be partial, and the GEMM kernels skip the dead row fragments
// (16-row sub-bands on the NAX kernel). counts[0] receives the appended
// tile count and must be zeroed first (kq_seg_zero_counts). Tile order is
// unspecified.
[[kernel]] void kq_seg_zero_counts(
    device uint32_t* counts [[buffer(0)]],
    uint i [[thread_position_in_grid]]) {
  counts[i] = 0;
}

[[kernel]] void kq_expert_tile_map(
    const device uint32_t* indices [[buffer(0)]],
    device uint32_t* map [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    const constant int& n_rows [[buffer(3)]],
    const constant uint& tile_rows [[buffer(4)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= static_cast<uint>(n_rows)) {
    return;
  }
  const uint e = indices[r];
  // first row of this expert's segment (indices are sorted ascending)
  uint lo = 0, hi = r;
  while (lo < hi) {
    uint mid = (lo + hi) / 2;
    if (indices[mid] < e) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const uint rank = r - lo;
  if ((rank & (tile_rows - 1u)) != 0u) {
    return;
  }
  // first row past the segment (only tile-start threads pay this search)
  uint lo2 = r + 1, hi2 = static_cast<uint>(n_rows);
  while (lo2 < hi2) {
    uint mid = (lo2 + hi2) / 2;
    if (indices[mid] <= e) {
      lo2 = mid + 1;
    } else {
      hi2 = mid;
    }
  }
  const uint seg_len = lo2 - lo;
  uint slot = atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);
  map[3u * slot] = e;
  map[3u * slot + 1u] = r;
  map[3u * slot + 2u] = min(tile_rows, seg_len - rank);
}

// Split-K partial fold for qmm_t_splitk: y[i] = (T)(f32 sum over the
// splits axis of partials[z * stride + i]). The fold accumulates in f32
// and rounds once. Float partials (P = float, the _pf32 kernels) keep the
// result at that one output rounding; T partials add one T rounding per
// slice. One thread per output element; cost is noise next to the GEMM
// pass. With an output scale (kq_out_scale.h) the sum is scaled before the
// rounding; n_cols is N, for mode 2.
template <typename T, typename P = T>
[[kernel]] void kq_qmm_splitk_accum(
    const device P* partials [[buffer(0)]],
    device T* y [[buffer(1)]],
    const constant int& n_elems [[buffer(2)]],
    const constant int& splits [[buffer(3)]],
    const constant int& stride [[buffer(4)]],
    const constant int& n_cols
    [[buffer(5), function_constant(kq_has_out_scale)]],
    KQ_OUT_SCALE_ARG,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= static_cast<uint>(n_elems)) {
    return;
  }
  float acc = 0.0f;
  for (int z = 0; z < splits; ++z) {
    acc += static_cast<float>(
        partials[static_cast<int64_t>(z) * stride + gid]);
  }
  if (kq_has_out_scale) {
    acc *= kq_out_scale_col(out_scale, gid % static_cast<uint>(n_cols));
  }
  y[gid] = static_cast<T>(acc);
}

#define instantiate_kq_qmm_splitk_accum(type)   \
  instantiate_kernel(                           \
      "kquant_qmm_splitk_accum_" #type,         \
      kq_qmm_splitk_accum,                      \
      type)

#define instantiate_kq_qmm_splitk_accum_pf32(type) \
  instantiate_kernel(                              \
      "kquant_qmm_splitk_accum_" #type "_pf32",    \
      kq_qmm_splitk_accum,                         \
      type,                                        \
      float)

instantiate_kq_qmm_splitk_accum(bfloat16_t)
instantiate_kq_qmm_splitk_accum(float16_t)
instantiate_kq_qmm_splitk_accum_pf32(bfloat16_t)
instantiate_kq_qmm_splitk_accum_pf32(float16_t)
    // clang-format on

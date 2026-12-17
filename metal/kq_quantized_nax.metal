// clang-format off
// Kernel instantiations; derived-code attribution lives in the included
// kq_*.h headers and mlx_kquant/licenses/.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/kq_quantized_nax.h"
#include "mlx/backend/metal/kernels/kq_verify_nax.h"

#define instantiate_kquant_nax_qmm_t(                                                      \
    type, gs, bits, aligned_N, batched, bm, bn, wm, wn, codec)                             \
  instantiate_kernel(                                                                      \
      "kquant_" #codec "_qmm_t_nax_" #type "_gs_" #gs "_b_" #bits                          \
          "_bm" #bm "_bn" #bn "_bk64_wm" #wm "_wn" #wn                                     \
          "_alN_" #aligned_N "_batch_" #batched,                                           \
      kq_ ## codec ## _qmm_t_nax,                                                          \
      type,                                                                                \
      gs,                                                                                  \
      bits,                                                                                \
      aligned_N,                                                                           \
      batched,                                                                             \
      bm,                                                                                  \
      bn,                                                                                  \
      wm,                                                                                  \
      wn)

#define instantiate_kquant_nax_qmm_n(type, gs, bits, batched, codec)                       \
  instantiate_kernel(                                                                      \
      "kquant_" #codec "_qmm_n_nax_" #type "_gs_" #gs "_b_" #bits                          \
          "_bm64_bn64_bk64_wm2_wn2_batch_" #batched,                                       \
      kq_ ## codec ## _qmm_n_nax,                                                          \
      type,                                                                                \
      gs,                                                                                  \
      bits,                                                                                \
      batched)

#define instantiate_kquant_nax_gather_qmm_t(                                               \
    type, gs, bits, aligned_N, bm, bn, wm, wn, codec)                                      \
  instantiate_kernel(                                                                      \
      "kquant_" #codec "_gather_qmm_t_nax_" #type "_gs_" #gs "_b_" #bits                   \
          "_bm" #bm "_bn" #bn "_bk64_wm" #wm "_wn" #wn "_alN_" #aligned_N,                 \
      kq_ ## codec ## _gather_qmm_t_nax,                                                   \
      type,                                                                                \
      gs,                                                                                  \
      bits,                                                                                \
      aligned_N,                                                                           \
      bm,                                                                                  \
      bn,                                                                                  \
      wm,                                                                                  \
      wn)

#define instantiate_kquant_nax_gather_qmm_n(type, gs, bits, codec)                         \
  instantiate_kernel(                                                                      \
      "kquant_" #codec "_gather_qmm_n_nax_" #type "_gs_" #gs "_b_" #bits                   \
          "_bm64_bn64_bk64_wm2_wn2",                                                       \
      kq_ ## codec ## _gather_qmm_n_nax,                                                   \
      type,                                                                                \
      gs,                                                                                  \
      bits)

#define instantiate_kquant_nax_gather_qmm_rhs(                                             \
    type, gs, bits, transpose, suffix, bm, bn, wm, wn, codec)                              \
  instantiate_kernel(                                                                      \
      "kquant_" #codec "_gather_qmm_rhs_nax_" #suffix "_" #type                            \
          "_gs_" #gs "_b_" #bits "_bm_" #bm "_bn_" #bn "_bk_64_wm_" #wm "_wn_" #wn,        \
      kq_ ## codec ## _gather_qmm_rhs_nax,                                                 \
      type,                                                                                \
      gs,                                                                                  \
      bits,                                                                                \
      bm,                                                                                  \
      bn,                                                                                  \
      64,                                                                                  \
      wm,                                                                                  \
      wn,                                                                                  \
      transpose)

#define instantiate_kquant_nax_codec_for_type(codec, type, gs, bits)                        \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  1,  64,  64, 2, 2, codec)            \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  0,  64,  64, 2, 2, codec)            \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 1,  64,  64, 2, 2, codec)            \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 0,  64,  64, 2, 2, codec)            \
  instantiate_kquant_nax_qmm_n(type, gs, bits, 1, codec)                                   \
  instantiate_kquant_nax_qmm_n(type, gs, bits, 0, codec)                                   \
  instantiate_kquant_nax_gather_qmm_t(type, gs, bits, true,   64,  64, 2, 2, codec)        \
  instantiate_kquant_nax_gather_qmm_t(type, gs, bits, false,  64,  64, 2, 2, codec)        \
  instantiate_kquant_nax_gather_qmm_n(type, gs, bits, codec)                               \
  instantiate_kquant_nax_gather_qmm_rhs(type, gs, bits, true,  nt, 64, 64, 2, 2, codec)    \
  instantiate_kquant_nax_gather_qmm_rhs(type, gs, bits, false, nn, 64, 64, 2, 2, codec)

#define instantiate_kquant_nax_codec(codec, gs, bits)                                      \
  instantiate_kquant_nax_codec_for_type(codec, float16_t,   gs, bits)                      \
  instantiate_kquant_nax_codec_for_type(codec, bfloat16_t,  gs, bits)

// Small-BM qmm_t tile for the batch-decode M range: BM=64 wastes up to 75%
// of MMA issues on row padding at M<=32 (MMA measured ~48% of kernel time).
// BM=32 (wm2 wn2 -> TM=1, TN=2) is the smallest tile the fragment pairing
// in tile_matmad_nax and the loaders' n_reads==32 contract allow: BM=16
// forces TM=TN=1, where NEITHER matmad branch exists and the kernel is
// silently empty. q6_k first.
// BM=32 wm2/wn2 (TM=1, TN=2, paired-N matmad). NOTE two rejected shapes:
// BM=16 forces TM=TN=1 where NEITHER tile_matmad_nax pairing branch exists
// (silently empty kernel); BM=32 wm1/wn4 (TM=2, TN=1) takes the paired-M
// branch, which produces wrong numerics with (ta=false, tb=true) -- only
// visible at M>16 where the second row fragment is non-zero. The
// mixed-alignment penalty this shape would have fixed is handled by the
// TG-uniform alignment branch in kq_qmm_t_nax_tgp_impl instead.
#define instantiate_kquant_nax_qmm_t_smallbm(codec, type, gs, bits)          \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  1, 32, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  0, 32, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 1, 32, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 0, 32, 64, 2, 2, codec)
// No float x variant, same reachability argument as the db64 macro.
#define instantiate_kquant_nax_smallbm(codec, gs, bits)                      \
  instantiate_kquant_nax_qmm_t_smallbm(codec, float16_t,  gs, bits)          \
  instantiate_kquant_nax_qmm_t_smallbm(codec, bfloat16_t, gs, bits)

// Split-K qmm_t on the NAX BM=32 and BM=64 tiles (KQ_QMM_SPLITK_NAX):
// grid.z K-slices into T partials + shared accum fold. The plain small-M
// grid is TG-count starved (ceil(N/64) x 1 threadgroups at decode shapes);
// splitting K multiplies occupancy without touching the fragment shape.
// Full K/IQ codec coverage, matching the bm32 tile's instantiation set; no
// batched or float x variants (route gates match qmm_nax and non_batched).
// BM=64 serves the mid-M route above M 48 and BM=32 every M below it.
#define instantiate_kquant_nax_qmm_t_splitk(type, gs, bits, aligned_N, bm, codec) \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_qmm_t_nax_splitk_" #type "_gs_" #gs "_b_" #bits     \
          "_bm" #bm "_bn64_bk64_wm2_wn2_alN_" #aligned_N,                    \
      kq_ ## codec ## _qmm_t_nax_splitk,                                     \
      type, gs, bits, aligned_N, bm, 64, 2, 2)                               \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_qmm_t_nax_splitk_" #type "_gs_" #gs "_b_" #bits     \
          "_bm" #bm "_bn64_bk64_wm2_wn2_alN_" #aligned_N "_pf32",            \
      kq_ ## codec ## _qmm_t_nax_splitk,                                     \
      type, gs, bits, aligned_N, bm, 64, 2, 2, float)
#define instantiate_kquant_nax_splitk_bm(codec, gs, bits, bm)                \
  instantiate_kquant_nax_qmm_t_splitk(float16_t,  gs, bits, true,  bm, codec) \
  instantiate_kquant_nax_qmm_t_splitk(float16_t,  gs, bits, false, bm, codec) \
  instantiate_kquant_nax_qmm_t_splitk(bfloat16_t, gs, bits, true,  bm, codec) \
  instantiate_kquant_nax_qmm_t_splitk(bfloat16_t, gs, bits, false, bm, codec)
#define instantiate_kquant_nax_splitk(codec, gs, bits)                       \
  instantiate_kquant_nax_splitk_bm(codec, gs, bits, 32)                      \
  instantiate_kquant_nax_splitk_bm(codec, gs, bits, 64)
instantiate_kquant_nax_splitk(q6_k, 256, 6)
instantiate_kquant_nax_splitk(q8_0, 32, 8)
instantiate_kquant_nax_splitk(q4_k, 256, 4)
instantiate_kquant_nax_splitk(q5_k, 256, 5)
instantiate_kquant_nax_splitk(q3_k, 256, 3)
instantiate_kquant_nax_splitk(q2_k, 256, 2)
instantiate_kquant_nax_splitk(q4_0, 32, 4)
instantiate_kquant_nax_splitk(q4_1, 32, 4)
instantiate_kquant_nax_splitk(q5_0, 32, 5)
instantiate_kquant_nax_splitk(q5_1, 32, 5)
instantiate_kquant_nax_splitk(iq4_nl, 32, 4)
instantiate_kquant_nax_splitk(mxfp4, 32, 4)
instantiate_kquant_nax_splitk(iq4_xs, 256, 4)
instantiate_kquant_nax_splitk(iq3_xxs, 256, 3)
instantiate_kquant_nax_splitk(iq3_s, 256, 3)
instantiate_kquant_nax_splitk(iq2_xxs, 256, 2)
instantiate_kquant_nax_splitk(iq2_xs, 256, 2)
instantiate_kquant_nax_splitk(iq2_s, 256, 2)
instantiate_kquant_nax_splitk(iq1_s, 256, 1)
instantiate_kquant_nax_splitk(iq1_m, 256, 1)
instantiate_kquant_nax_splitk(stq1_0, 256, 1)
instantiate_kquant_nax_splitk(pq2_0, 128, 2)
instantiate_kquant_nax_splitk(q2_0, 64, 2)
instantiate_kquant_nax_splitk(nvfp4, 64, 4)
instantiate_kquant_nax_splitk(ptq1_0, 128, 1)

// Double-buffered BM=64 qmm_t, name-suffixed _db: dispatched by the host
// solely for the M33-64 decode band (kq_smallbm_policy db64 + KQ_NAX_DB64).
// As a blanket BM=64 default the doubled Ws cut occupancy (M96+ -3-15%,
// prefill -3-7%); band-gating keeps the +7-17% M33-64 decode win without
// the tax. Same tile shape as the stock bm64 kernel; only kWsBufs differs.
#define instantiate_kquant_nax_qmm_t_db(                                     \
    type, gs, bits, aligned_N, batched, codec)                               \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_qmm_t_nax_" #type "_gs_" #gs "_b_" #bits            \
          "_bm64_bn64_bk64_wm2_wn2"                                          \
          "_alN_" #aligned_N "_batch_" #batched "_db",                       \
      kq_ ## codec ## _qmm_t_nax,                                            \
      type, gs, bits, aligned_N, batched, 64, 64, 2, 2, true)
// No float x variant: kquant_ops promotes float32 activations to bf16
// before the primitive and the qmm_nax route is gated on
// x.dtype() != float32, so a float lookup can never happen. Codecs are
// the five whose policy can enable the band (db64_min_n > 0); probing a
// crossover on another codec now needs its instantiation restored and a
// rebuild, not just KQ_NAX_DB64=1 (the host availability-gates on the
// policy so the force lever cannot look up a missing kernel).
#define instantiate_kquant_nax_qmm_t_db64_for_type(codec, type, gs, bits)    \
  instantiate_kquant_nax_qmm_t_db(type, gs, bits, true,  1, codec)           \
  instantiate_kquant_nax_qmm_t_db(type, gs, bits, true,  0, codec)           \
  instantiate_kquant_nax_qmm_t_db(type, gs, bits, false, 1, codec)           \
  instantiate_kquant_nax_qmm_t_db(type, gs, bits, false, 0, codec)
#define instantiate_kquant_nax_db64(codec, gs, bits)                         \
  instantiate_kquant_nax_qmm_t_db64_for_type(codec, float16_t,  gs, bits)    \
  instantiate_kquant_nax_qmm_t_db64_for_type(codec, bfloat16_t, gs, bits)
instantiate_kquant_nax_db64(q6_k, 256, 6)
instantiate_kquant_nax_db64(q8_0, 32, 8)
instantiate_kquant_nax_db64(q5_1, 32, 5)
instantiate_kquant_nax_db64(q4_1, 32, 4)
instantiate_kquant_nax_db64(q5_0, 32, 5)
// BM=128 qmm_t tile (wm2 wn2 -> TM=4, TN=2, paired-N matmad; generic in
// TM so no pairing-branch trap). The M>64 regime is bound by
// per-threadgroup work (loader dequant + MMA issue, real DRAM ~half
// peak); BM=128 halves the row-tile count and with it total loader
// dequant per unique weight. A loads straight from device, so the cost
// is Dtile registers: 8 accumulator fragments vs 4. Dispatched when
// ceil(M/64) is even and M is at or above the per-codec floor (padding
// parity with BM=64; q6_k ABBA at three shapes: +9-25% M224-512, prefill
// M512-2048 +8-10% hot, +31-40% cold), and at every M from
// KQ_NAX_BM128_ODD_M, where the row-live guard in kq_qmm_t_nax_tgp_impl
// runs a last row tile of 64 rows or fewer with the loads and MMA of a
// BM=64 tile.
// KQ_NAX_BM128=0 kills.
#define instantiate_kquant_nax_qmm_t_bm128(codec, type, gs, bits)             \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  1, 128, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, true,  0, 128, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 1, 128, 64, 2, 2, codec) \
  instantiate_kquant_nax_qmm_t(type, gs, bits, false, 0, 128, 64, 2, 2, codec)
// No float x variant, same reachability argument as the db64 macro.
#define instantiate_kquant_nax_bm128(codec, gs, bits)                        \
  instantiate_kquant_nax_qmm_t_bm128(codec, float16_t,  gs, bits)            \
  instantiate_kquant_nax_qmm_t_bm128(codec, bfloat16_t, gs, bits)
instantiate_kquant_nax_bm128(q6_k, 256, 6)
instantiate_kquant_nax_bm128(q8_0, 32, 8)
instantiate_kquant_nax_bm128(q4_k, 256, 4)
instantiate_kquant_nax_bm128(q5_k, 256, 5)
instantiate_kquant_nax_bm128(q3_k, 256, 3)
instantiate_kquant_nax_bm128(q2_k, 256, 2)
instantiate_kquant_nax_bm128(q5_1, 32, 5)
instantiate_kquant_nax_bm128(q4_0, 32, 4)
instantiate_kquant_nax_bm128(q4_1, 32, 4)
instantiate_kquant_nax_bm128(q5_0, 32, 5)
instantiate_kquant_nax_bm128(iq4_nl, 32, 4)
instantiate_kquant_nax_bm128(mxfp4, 32, 4)
instantiate_kquant_nax_bm128(iq4_xs, 256, 4)
instantiate_kquant_nax_bm128(iq3_xxs, 256, 3)
instantiate_kquant_nax_bm128(iq3_s, 256, 3)
instantiate_kquant_nax_bm128(iq2_xxs, 256, 2)
instantiate_kquant_nax_bm128(iq2_xs, 256, 2)
instantiate_kquant_nax_bm128(iq2_s, 256, 2)
instantiate_kquant_nax_bm128(iq1_s, 256, 1)
instantiate_kquant_nax_bm128(iq1_m, 256, 1)
instantiate_kquant_nax_bm128(stq1_0, 256, 1)
instantiate_kquant_nax_bm128(pq2_0, 128, 2)
instantiate_kquant_nax_bm128(q2_0, 64, 2)
instantiate_kquant_nax_bm128(nvfp4, 64, 4)
instantiate_kquant_nax_bm128(ptq1_0, 128, 1)
// The BM=64 and BM=128 tiles on a K tile of 128 (half super-block or pair
// loaders), per codec. KQ_NAX_<codec>_BK128=0 keeps the BK=64 kernels.
#define instantiate_kquant_nax_bk128(codec, gs, b, type, al, batched, bm)    \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_qmm_t_nax_" #type "_gs_" #gs "_b_" #b               \
          "_bm" #bm "_bn64_bk128_wm2_wn2"                                    \
          "_alN_" #al "_batch_" #batched,                                    \
      kq_##codec##_qmm_t_nax_bk128,                                          \
      type,                                                                  \
      gs,                                                                    \
      b,                                                                     \
      al,                                                                    \
      batched,                                                               \
      bm,                                                                    \
      64,                                                                    \
      2,                                                                     \
      2)
#define instantiate_kquant_nax_bk128_bm(codec, gs, b, type, bm)              \
  instantiate_kquant_nax_bk128(codec, gs, b, type, true,  1, bm)             \
  instantiate_kquant_nax_bk128(codec, gs, b, type, true,  0, bm)             \
  instantiate_kquant_nax_bk128(codec, gs, b, type, false, 1, bm)             \
  instantiate_kquant_nax_bk128(codec, gs, b, type, false, 0, bm)
#define instantiate_kquant_nax_bk128_codec(codec, gs, b)                     \
  instantiate_kquant_nax_bk128_bm(codec, gs, b, float16_t,  64)              \
  instantiate_kquant_nax_bk128_bm(codec, gs, b, bfloat16_t, 64)              \
  instantiate_kquant_nax_bk128_bm(codec, gs, b, float16_t,  128)             \
  instantiate_kquant_nax_bk128_bm(codec, gs, b, bfloat16_t, 128)
instantiate_kquant_nax_bk128_codec(q6_k, 256, 6)
instantiate_kquant_nax_bk128_codec(q5_k, 256, 5)
instantiate_kquant_nax_bk128_codec(q3_k, 256, 3)
instantiate_kquant_nax_bk128_codec(q4_k, 256, 4)
instantiate_kquant_nax_bk128_codec(q4_0, 32, 4)
instantiate_kquant_nax_bk128_codec(q4_1, 32, 4)
instantiate_kquant_nax_bk128_codec(q5_0, 32, 5)
instantiate_kquant_nax_bk128_codec(iq4_nl, 32, 4)
instantiate_kquant_nax_bk128_codec(mxfp4, 32, 4)
instantiate_kquant_nax_bk128_codec(iq3_xxs, 256, 3)
instantiate_kquant_nax_bk128_codec(iq3_s, 256, 3)
instantiate_kquant_nax_bk128_codec(iq2_xxs, 256, 2)
instantiate_kquant_nax_bk128_codec(iq2_xs, 256, 2)
instantiate_kquant_nax_bk128_codec(iq2_s, 256, 2)

// quantized_matmul_multi at prefill rows, one grid for up to four weights.
#define instantiate_kquant_nax_bk128_multi(codec, type, bm)                 \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_qmm_t_nax_bk128_multi_" #type "_bm" #bm,            \
      kq_##codec##_qmm_t_nax_bk128_multi,                                    \
      type,                                                                  \
      bm)
instantiate_kquant_nax_bk128_multi(q6_k, float16_t, 64)
instantiate_kquant_nax_bk128_multi(q6_k, bfloat16_t, 64)
instantiate_kquant_nax_bk128_multi(q6_k, float16_t, 128)
instantiate_kquant_nax_bk128_multi(q6_k, bfloat16_t, 128)

// Small-BM gather_qmm_rhs tile for the few-rows-per-expert prefill regime
// (MoE top-k at chat chunk sizes: rows/E ~ 4-32). Every expert segment in
// a tile re-runs the full-tile MMA K-loop, so segments/tile ~ BM/(rows/E)+1
// sets the MMA redundancy and BM=32 roughly halves it, for a modest extra
// Ws dequant (expert tiles straddle more row tiles). Same wm2 wn2 -> SM=16,
// TM=1, TN=2 paired-N fragment shape as the proven qmm_t smallbm tile
// (BM=16 is the silently-empty-kernel trap, see above). nt only: the
// sorted-rhs route is transpose-only and the nn TM=1 pairing with tb=false
// is unproven. No float x variant, same reachability argument as the db64
// macro.
#define instantiate_kquant_nax_gather_rhs_bm32(codec, gs, bits)              \
  instantiate_kquant_nax_gather_qmm_rhs(                                     \
      float16_t,  gs, bits, true, nt, 32, 64, 2, 2, codec)                   \
  instantiate_kquant_nax_gather_qmm_rhs(                                     \
      bfloat16_t, gs, bits, true, nt, 32, 64, 2, 2, codec)
instantiate_kquant_nax_gather_rhs_bm32(q6_k, 256, 6)
instantiate_kquant_nax_gather_rhs_bm32(q8_0, 32, 8)
instantiate_kquant_nax_gather_rhs_bm32(q4_k, 256, 4)
instantiate_kquant_nax_gather_rhs_bm32(q5_k, 256, 5)
instantiate_kquant_nax_gather_rhs_bm32(q3_k, 256, 3)
instantiate_kquant_nax_gather_rhs_bm32(q2_k, 256, 2)
instantiate_kquant_nax_gather_rhs_bm32(q5_1, 32, 5)
instantiate_kquant_nax_gather_rhs_bm32(q4_0, 32, 4)
instantiate_kquant_nax_gather_rhs_bm32(q4_1, 32, 4)
instantiate_kquant_nax_gather_rhs_bm32(q5_0, 32, 5)
instantiate_kquant_nax_gather_rhs_bm32(iq4_nl, 32, 4)
instantiate_kquant_nax_gather_rhs_bm32(mxfp4, 32, 4)
instantiate_kquant_nax_gather_rhs_bm32(iq4_xs, 256, 4)
instantiate_kquant_nax_gather_rhs_bm32(iq3_xxs, 256, 3)
instantiate_kquant_nax_gather_rhs_bm32(iq3_s, 256, 3)
instantiate_kquant_nax_gather_rhs_bm32(iq2_xxs, 256, 2)
instantiate_kquant_nax_gather_rhs_bm32(iq2_xs, 256, 2)
instantiate_kquant_nax_gather_rhs_bm32(iq2_s, 256, 2)
instantiate_kquant_nax_gather_rhs_bm32(iq1_s, 256, 1)
instantiate_kquant_nax_gather_rhs_bm32(iq1_m, 256, 1)
instantiate_kquant_nax_gather_rhs_bm32(stq1_0, 256, 1)
instantiate_kquant_nax_gather_rhs_bm32(pq2_0, 128, 2)
instantiate_kquant_nax_gather_rhs_bm32(q2_0, 64, 2)
instantiate_kquant_nax_gather_rhs_bm32(nvfp4, 64, 4)
instantiate_kquant_nax_gather_rhs_bm32(ptq1_0, 128, 1)

instantiate_kquant_nax_smallbm(q6_k, 256, 6)
instantiate_kquant_nax_smallbm(q8_0, 32, 8)
instantiate_kquant_nax_smallbm(q4_k, 256, 4)
instantiate_kquant_nax_smallbm(q5_k, 256, 5)
instantiate_kquant_nax_smallbm(q3_k, 256, 3)
instantiate_kquant_nax_smallbm(q2_k, 256, 2)
instantiate_kquant_nax_smallbm(q5_1, 32, 5)
instantiate_kquant_nax_smallbm(q4_0, 32, 4)
instantiate_kquant_nax_smallbm(q4_1, 32, 4)
instantiate_kquant_nax_smallbm(q5_0, 32, 5)
instantiate_kquant_nax_smallbm(iq4_nl, 32, 4)
instantiate_kquant_nax_smallbm(mxfp4, 32, 4)
instantiate_kquant_nax_smallbm(iq4_xs, 256, 4)
instantiate_kquant_nax_smallbm(iq3_xxs, 256, 3)
instantiate_kquant_nax_smallbm(iq3_s, 256, 3)
instantiate_kquant_nax_smallbm(iq2_xxs, 256, 2)
instantiate_kquant_nax_smallbm(iq2_xs, 256, 2)
instantiate_kquant_nax_smallbm(iq2_s, 256, 2)
instantiate_kquant_nax_smallbm(iq1_s, 256, 1)
instantiate_kquant_nax_smallbm(iq1_m, 256, 1)
instantiate_kquant_nax_smallbm(stq1_0, 256, 1)
instantiate_kquant_nax_smallbm(pq2_0, 128, 2)
instantiate_kquant_nax_smallbm(q2_0, 64, 2)
instantiate_kquant_nax_smallbm(nvfp4, 64, 4)
instantiate_kquant_nax_smallbm(ptq1_0, 128, 1)

instantiate_kquant_nax_codec(q8_0, 32, 8)
instantiate_kquant_nax_codec(q5_1, 32, 5)
instantiate_kquant_nax_codec(q4_0, 32, 4)
instantiate_kquant_nax_codec(q4_1, 32, 4)
instantiate_kquant_nax_codec(q5_0, 32, 5)
instantiate_kquant_nax_codec(q4_k, 256, 4)
instantiate_kquant_nax_codec(q5_k, 256, 5)
instantiate_kquant_nax_codec(q6_k, 256, 6)
instantiate_kquant_nax_codec(q3_k, 256, 3)
instantiate_kquant_nax_codec(q2_k, 256, 2)
instantiate_kquant_nax_codec(iq4_nl, 32, 4)
instantiate_kquant_nax_codec(mxfp4, 32, 4)
instantiate_kquant_nax_codec(iq4_xs, 256, 4)
instantiate_kquant_nax_codec(iq3_xxs, 256, 3)
instantiate_kquant_nax_codec(iq3_s, 256, 3)
instantiate_kquant_nax_codec(iq2_xxs, 256, 2)
instantiate_kquant_nax_codec(iq2_xs, 256, 2)
instantiate_kquant_nax_codec(iq2_s, 256, 2)
instantiate_kquant_nax_codec(iq1_s, 256, 1)
instantiate_kquant_nax_codec(iq1_m, 256, 1)
instantiate_kquant_nax_codec(stq1_0, 256, 1)
instantiate_kquant_nax_codec(pq2_0, 128, 2)
instantiate_kquant_nax_codec(q2_0, 64, 2)
instantiate_kquant_nax_codec(nvfp4, 64, 4)
instantiate_kquant_nax_codec(ptq1_0, 128, 1)

// Expert-major sorted gather GEMM (gather_qmm_seg on NAX): BM=64 and BM=128
// match the 64- and 128-row tiles expert_tile_map builds. No float x
// variant, same reachability argument as the gather rhs macros.
#define instantiate_kquant_nax_gather_seg(type, gs, bits, codec)             \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_gather_qmm_seg_nax_" #type "_gs_" #gs "_b_" #bits  \
          "_bm_64_bn_64_bk_64_wm_2_wn_2",                                    \
      kq_ ## codec ## _gather_qmm_seg_nax,                                   \
      type, gs, bits, 64, 64, 64, 2, 2)                                      \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_gather_qmm_seg_nax_" #type "_gs_" #gs "_b_" #bits  \
          "_bm_128_bn_64_bk_64_wm_4_wn_2",                                   \
      kq_ ## codec ## _gather_qmm_seg_nax,                                   \
      type, gs, bits, 128, 64, 64, 4, 2)
#define instantiate_kquant_nax_gather_seg_codec(codec, gs, bits)             \
  instantiate_kquant_nax_gather_seg(float16_t,  gs, bits, codec)            \
  instantiate_kquant_nax_gather_seg(bfloat16_t, gs, bits, codec)
instantiate_kquant_nax_gather_seg_codec(q6_k, 256, 6)
instantiate_kquant_nax_gather_seg_codec(q8_0, 32, 8)
instantiate_kquant_nax_gather_seg_codec(q4_k, 256, 4)
instantiate_kquant_nax_gather_seg_codec(q5_k, 256, 5)
instantiate_kquant_nax_gather_seg_codec(q3_k, 256, 3)
instantiate_kquant_nax_gather_seg_codec(q2_k, 256, 2)
instantiate_kquant_nax_gather_seg_codec(q5_1, 32, 5)
instantiate_kquant_nax_gather_seg_codec(q4_0, 32, 4)
instantiate_kquant_nax_gather_seg_codec(q4_1, 32, 4)
instantiate_kquant_nax_gather_seg_codec(q5_0, 32, 5)
instantiate_kquant_nax_gather_seg_codec(iq4_nl, 32, 4)
instantiate_kquant_nax_gather_seg_codec(mxfp4, 32, 4)
instantiate_kquant_nax_gather_seg_codec(iq4_xs, 256, 4)
instantiate_kquant_nax_gather_seg_codec(iq3_xxs, 256, 3)
instantiate_kquant_nax_gather_seg_codec(iq3_s, 256, 3)
instantiate_kquant_nax_gather_seg_codec(iq2_xxs, 256, 2)
instantiate_kquant_nax_gather_seg_codec(iq2_xs, 256, 2)
instantiate_kquant_nax_gather_seg_codec(iq2_s, 256, 2)
instantiate_kquant_nax_gather_seg_codec(iq1_s, 256, 1)
instantiate_kquant_nax_gather_seg_codec(iq1_m, 256, 1)
instantiate_kquant_nax_gather_seg_codec(stq1_0, 256, 1)
instantiate_kquant_nax_gather_seg_codec(pq2_0, 128, 2)
instantiate_kquant_nax_gather_seg_codec(q2_0, 64, 2)
instantiate_kquant_nax_gather_seg_codec(nvfp4, 64, 4)

// BK=128 slabs of the gather seg for the codecs with a pair or half loader.
#define instantiate_kquant_nax_gather_seg_bk128(type, gs, bits, codec)       \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_gather_qmm_seg_nax_" #type "_gs_" #gs "_b_" #bits  \
          "_bm_64_bn_64_bk_128_wm_2_wn_2",                                   \
      kq_ ## codec ## _gather_qmm_seg_nax_bk128,                             \
      type, gs, bits, 64, 64, 128, 2, 2)                                     \
  instantiate_kernel(                                                        \
      "kquant_" #codec "_gather_qmm_seg_nax_" #type "_gs_" #gs "_b_" #bits  \
          "_bm_128_bn_64_bk_128_wm_4_wn_2",                                  \
      kq_ ## codec ## _gather_qmm_seg_nax_bk128,                             \
      type, gs, bits, 128, 64, 128, 4, 2)
#define instantiate_kquant_nax_gather_seg_bk128_codec(codec, gs, bits)       \
  instantiate_kquant_nax_gather_seg_bk128(float16_t,  gs, bits, codec)      \
  instantiate_kquant_nax_gather_seg_bk128(bfloat16_t, gs, bits, codec)
instantiate_kquant_nax_gather_seg_bk128_codec(q6_k, 256, 6)
instantiate_kquant_nax_gather_seg_bk128_codec(q5_k, 256, 5)
instantiate_kquant_nax_gather_seg_bk128_codec(q3_k, 256, 3)
instantiate_kquant_nax_gather_seg_bk128_codec(q4_k, 256, 4)
instantiate_kquant_nax_gather_seg_bk128_codec(q4_0, 32, 4)
instantiate_kquant_nax_gather_seg_bk128_codec(q4_1, 32, 4)
instantiate_kquant_nax_gather_seg_bk128_codec(q5_0, 32, 5)
instantiate_kquant_nax_gather_seg_bk128_codec(iq4_nl, 32, 4)
instantiate_kquant_nax_gather_seg_bk128_codec(mxfp4, 32, 4)
instantiate_kquant_nax_gather_seg_bk128_codec(iq3_xxs, 256, 3)
instantiate_kquant_nax_gather_seg_bk128_codec(iq3_s, 256, 3)
instantiate_kquant_nax_gather_seg_bk128_codec(iq2_xxs, 256, 2)
instantiate_kquant_nax_gather_seg_bk128_codec(iq2_xs, 256, 2)
instantiate_kquant_nax_gather_seg_bk128_codec(iq2_s, 256, 2)
instantiate_kquant_nax_gather_seg_codec(ptq1_0, 128, 1)

// Register-fed NAX verify kernels (kq_verify_nax.h), M <= 8, half and
// bfloat activations, for the codecs whose decode hides under the NAX ops.
#define instantiate_kquant_verify_nax(type, gs, bits, codec)          \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_nax_" #type "_gs_" #gs "_b_" #bits,   \
      kq_ ## codec ## _verify_nax,                                    \
      type, gs, bits)                                                 \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_nax_" #type "_gs_" #gs "_b_" #bits    \
          "_pf32",                                                    \
      kq_ ## codec ## _verify_nax,                                    \
      type, gs, bits, float)
instantiate_kquant_verify_nax(bfloat16_t, 128, 2, pq2_0)
instantiate_kquant_verify_nax(bfloat16_t, 64, 2, q2_0)
instantiate_kquant_verify_nax(float16_t, 128, 2, pq2_0)
instantiate_kquant_verify_nax(float16_t, 64, 2, q2_0)
instantiate_kquant_verify_nax(bfloat16_t, 64, 4, nvfp4)
instantiate_kquant_verify_nax(bfloat16_t, 64, 4, nvfp4_sb)
instantiate_kquant_verify_nax(float16_t, 64, 4, nvfp4)
instantiate_kquant_verify_nax(float16_t, 64, 4, nvfp4_sb)
instantiate_kquant_verify_nax(bfloat16_t, 32, 4, q4_0)
instantiate_kquant_verify_nax(float16_t, 32, 4, q4_0)
instantiate_kquant_verify_nax(bfloat16_t, 32, 4, q4_0_sb)
instantiate_kquant_verify_nax(float16_t, 32, 4, q4_0_sb)
instantiate_kquant_verify_nax(bfloat16_t, 32, 4, q4_1)
instantiate_kquant_verify_nax(float16_t, 32, 4, q4_1)
instantiate_kquant_verify_nax(bfloat16_t, 32, 4, q4_1_sb)
instantiate_kquant_verify_nax(float16_t, 32, 4, q4_1_sb)
instantiate_kquant_verify_nax(bfloat16_t, 32, 8, q8_0)
instantiate_kquant_verify_nax(float16_t, 32, 8, q8_0)
instantiate_kquant_verify_nax(bfloat16_t, 256, 4, q4_k)
instantiate_kquant_verify_nax(float16_t, 256, 4, q4_k)
instantiate_kquant_verify_nax(bfloat16_t, 256, 4, iq4_xs)
instantiate_kquant_verify_nax(float16_t, 256, 4, iq4_xs)
instantiate_kquant_verify_nax(bfloat16_t, 32, 4, iq4_nl)
instantiate_kquant_verify_nax(float16_t, 32, 4, iq4_nl)
instantiate_kquant_verify_nax(bfloat16_t, 256, 5, q5_k)
instantiate_kquant_verify_nax(float16_t, 256, 5, q5_k)
instantiate_kquant_verify_nax(bfloat16_t, 256, 6, q6_k)
instantiate_kquant_verify_nax(float16_t, 256, 6, q6_k)
instantiate_kquant_verify_nax(bfloat16_t, 256, 3, q3_k)
instantiate_kquant_verify_nax(float16_t, 256, 3, q3_k)
instantiate_kquant_verify_nax(bfloat16_t, 256, 2, q2_k)
instantiate_kquant_verify_nax(float16_t, 256, 2, q2_k)

// Several weights that share x in one dispatch (kq_verify_nax.h).
#define instantiate_kquant_verify_nax_multi(type, gs, bits, codec)    \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_nax_multi_" #type "_gs_" #gs "_b_"    \
          #bits,                                                      \
      kq_ ## codec ## _verify_nax_multi,                              \
      type, gs, bits)                                                 \
  instantiate_kernel(                                                 \
      "kquant_" #codec "_verify_nax_multi_" #type "_gs_" #gs "_b_"    \
          #bits "_pf32",                                              \
      kq_ ## codec ## _verify_nax_multi,                              \
      type, gs, bits, float)
instantiate_kquant_verify_nax_multi(bfloat16_t, 128, 2, pq2_0)
instantiate_kquant_verify_nax_multi(bfloat16_t, 64, 2, q2_0)
instantiate_kquant_verify_nax_multi(float16_t, 128, 2, pq2_0)
instantiate_kquant_verify_nax_multi(float16_t, 64, 2, q2_0)
instantiate_kquant_verify_nax_multi(bfloat16_t, 64, 4, nvfp4)
instantiate_kquant_verify_nax_multi(bfloat16_t, 64, 4, nvfp4_sb)
instantiate_kquant_verify_nax_multi(float16_t, 64, 4, nvfp4)
instantiate_kquant_verify_nax_multi(float16_t, 64, 4, nvfp4_sb)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 4, q4_0)
instantiate_kquant_verify_nax_multi(float16_t, 32, 4, q4_0)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 4, q4_0_sb)
instantiate_kquant_verify_nax_multi(float16_t, 32, 4, q4_0_sb)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 4, q4_1)
instantiate_kquant_verify_nax_multi(float16_t, 32, 4, q4_1)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 4, q4_1_sb)
instantiate_kquant_verify_nax_multi(float16_t, 32, 4, q4_1_sb)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 8, q8_0)
instantiate_kquant_verify_nax_multi(float16_t, 32, 8, q8_0)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 4, q4_k)
instantiate_kquant_verify_nax_multi(float16_t, 256, 4, q4_k)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 4, iq4_xs)
instantiate_kquant_verify_nax_multi(float16_t, 256, 4, iq4_xs)
instantiate_kquant_verify_nax_multi(bfloat16_t, 32, 4, iq4_nl)
instantiate_kquant_verify_nax_multi(float16_t, 32, 4, iq4_nl)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 5, q5_k)
instantiate_kquant_verify_nax_multi(float16_t, 256, 5, q5_k)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 6, q6_k)
instantiate_kquant_verify_nax_multi(float16_t, 256, 6, q6_k)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 3, q3_k)
instantiate_kquant_verify_nax_multi(float16_t, 256, 3, q3_k)
instantiate_kquant_verify_nax_multi(bfloat16_t, 256, 2, q2_k)
instantiate_kquant_verify_nax_multi(float16_t, 256, 2, q2_k)
    // clang-format on

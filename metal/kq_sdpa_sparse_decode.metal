// clang-format off
// Sparse decode attention instantiations; see kq_sdpa_sparse_decode.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_sdpa_sparse_decode.h"
#include "mlx/backend/metal/kernels/kq_qsa_batch.h"

#define instantiate_kq_sdpa_sparse_decode_split_nopool(tname, dtype, iname, itype, d, hg) \
  instantiate_kernel(                                                                     \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d" #d "_hg" #hg,                 \
      kq_sdpa_sparse_decode_split_nopool, dtype, itype, d, hg, false)                     \
  instantiate_kernel(                                                                     \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d" #d "_hg" #hg "_pk",           \
      kq_sdpa_sparse_decode_split_nopool, dtype, itype, d, hg, true)

#define instantiate_kq_sdpa_sparse_decode_split_512(tname, dtype, iname, itype, hg) \
  instantiate_kernel(                                                               \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d512_hg" #hg,              \
      kq_sdpa_sparse_decode_split_poolcap, dtype, itype, 512, hg, false)            \
  instantiate_kernel(                                                               \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d512_hg" #hg "_pk",        \
      kq_sdpa_sparse_decode_split_poolcap, dtype, itype, 512, hg, true)

#define instantiate_kq_sdpa_sparse_decode_split_576(tname, dtype, iname, itype, hg) \
  instantiate_kernel(                                                               \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d576_hg" #hg,              \
      kq_sdpa_sparse_decode_split_poolcap, dtype, itype, 576, hg, false)            \
  instantiate_kernel(                                                               \
      "kq_sdpa_sparse_decode_split_" #tname "_" #iname "_d576_hg" #hg "_pk",        \
      kq_sdpa_sparse_decode_split_nopool, dtype, itype, 576, hg, true)

#define instantiate_kq_sdpa_sparse_decode_merge(tname, dtype, d) \
  instantiate_kernel(                                            \
      "kq_sdpa_sparse_decode_merge_" #tname "_d" #d,             \
      kq_sdpa_sparse_decode_merge, dtype, d)

#define instantiate_kq_sdpa_sparse_decode_hg_nopool(d, hg)                                  \
  instantiate_kq_sdpa_sparse_decode_split_nopool(float16_t, half, i32, int32_t, d, hg)      \
  instantiate_kq_sdpa_sparse_decode_split_nopool(float16_t, half, u32, uint32_t, d, hg)     \
  instantiate_kq_sdpa_sparse_decode_split_nopool(bfloat16_t, bfloat16_t, i32, int32_t, d, hg) \
  instantiate_kq_sdpa_sparse_decode_split_nopool(bfloat16_t, bfloat16_t, u32, uint32_t, d, hg)

#define instantiate_kq_sdpa_sparse_decode_hg_512(hg)                                   \
  instantiate_kq_sdpa_sparse_decode_split_512(float16_t, half, i32, int32_t, hg)       \
  instantiate_kq_sdpa_sparse_decode_split_512(float16_t, half, u32, uint32_t, hg)      \
  instantiate_kq_sdpa_sparse_decode_split_512(bfloat16_t, bfloat16_t, i32, int32_t, hg) \
  instantiate_kq_sdpa_sparse_decode_split_512(bfloat16_t, bfloat16_t, u32, uint32_t, hg)

#define instantiate_kq_sdpa_sparse_decode_hg_576(hg)                                   \
  instantiate_kq_sdpa_sparse_decode_split_576(float16_t, half, i32, int32_t, hg)       \
  instantiate_kq_sdpa_sparse_decode_split_576(float16_t, half, u32, uint32_t, hg)      \
  instantiate_kq_sdpa_sparse_decode_split_576(bfloat16_t, bfloat16_t, i32, int32_t, hg) \
  instantiate_kq_sdpa_sparse_decode_split_576(bfloat16_t, bfloat16_t, u32, uint32_t, hg)

#define instantiate_kq_sdpa_sparse_decode_d_nopool(d)               \
  instantiate_kq_sdpa_sparse_decode_hg_nopool(d, 8)                 \
  instantiate_kq_sdpa_sparse_decode_hg_nopool(d, 16)                \
  instantiate_kq_sdpa_sparse_decode_hg_nopool(d, 32)                \
  instantiate_kq_sdpa_sparse_decode_hg_nopool(d, 64)                \
  instantiate_kq_sdpa_sparse_decode_merge(float16_t, half, d)       \
  instantiate_kq_sdpa_sparse_decode_merge(bfloat16_t, bfloat16_t, d)

instantiate_kq_sdpa_sparse_decode_d_nopool(128)
instantiate_kq_sdpa_sparse_decode_d_nopool(256)

instantiate_kq_sdpa_sparse_decode_hg_512(8)
instantiate_kq_sdpa_sparse_decode_hg_512(16)
instantiate_kq_sdpa_sparse_decode_hg_512(32)
instantiate_kq_sdpa_sparse_decode_hg_512(64)
instantiate_kq_sdpa_sparse_decode_merge(float16_t, half, 512)
instantiate_kq_sdpa_sparse_decode_merge(bfloat16_t, bfloat16_t, 512)

// A 512 latent with a 64-wide score-only tail (score_tail).
instantiate_kq_sdpa_sparse_decode_hg_576(8)
instantiate_kq_sdpa_sparse_decode_hg_576(16)
instantiate_kq_sdpa_sparse_decode_hg_576(32)
instantiate_kq_sdpa_sparse_decode_hg_576(64)
instantiate_kq_sdpa_sparse_decode_merge(float16_t, half, 576)
instantiate_kq_sdpa_sparse_decode_merge(bfloat16_t, bfloat16_t, 576)

// Prefill form: (head group, D slices, keys per block) configurations. The
// host default must be instantiated at every head dim; the rest are the
// KQ_SDPA_SPARSE_PREFILL_CFG A/B set at head dim 512.
#define instantiate_kq_sdpa_sparse_prefill_nopool(tname, dtype, iname, itype, d, hg, ds, kb) \
  instantiate_kernel(                                                                        \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d" #d "_hg" #hg "_ds" #ds "_kb" #kb,     \
      kq_sdpa_sparse_prefill_nopool, dtype, itype, d, hg, ds, kb, false)                     \
  instantiate_kernel(                                                                        \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d" #d "_hg" #hg "_ds" #ds "_kb" #kb "_pk", \
      kq_sdpa_sparse_prefill_nopool, dtype, itype, d, hg, ds, kb, true)

#define instantiate_kq_sdpa_sparse_prefill_512(tname, dtype, iname, itype, hg, ds, kb)     \
  instantiate_kernel(                                                                      \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d512_hg" #hg "_ds" #ds "_kb" #kb,      \
      kq_sdpa_sparse_prefill_poolcap, dtype, itype, 512, hg, ds, kb, false)                \
  instantiate_kernel(                                                                      \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d512_hg" #hg "_ds" #ds "_kb" #kb "_pk", \
      kq_sdpa_sparse_prefill_poolcap, dtype, itype, 512, hg, ds, kb, true)

#define instantiate_kq_sdpa_sparse_prefill_576(tname, dtype, iname, itype, hg, ds, kb)     \
  instantiate_kernel(                                                                      \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d576_hg" #hg "_ds" #ds "_kb" #kb,      \
      kq_sdpa_sparse_prefill_poolcap, dtype, itype, 576, hg, ds, kb, false)                \
  instantiate_kernel(                                                                      \
      "kq_sdpa_sparse_prefill_" #tname "_" #iname "_d576_hg" #hg "_ds" #ds "_kb" #kb "_pk", \
      kq_sdpa_sparse_prefill_nopool, dtype, itype, 576, hg, ds, kb, true)

#define instantiate_kq_sdpa_sparse_prefill_cfg_nopool(d, hg, ds, kb)                                   \
  instantiate_kq_sdpa_sparse_prefill_nopool(float16_t, half, i32, int32_t, d, hg, ds, kb)              \
  instantiate_kq_sdpa_sparse_prefill_nopool(float16_t, half, u32, uint32_t, d, hg, ds, kb)             \
  instantiate_kq_sdpa_sparse_prefill_nopool(bfloat16_t, bfloat16_t, i32, int32_t, d, hg, ds, kb)       \
  instantiate_kq_sdpa_sparse_prefill_nopool(bfloat16_t, bfloat16_t, u32, uint32_t, d, hg, ds, kb)

#define instantiate_kq_sdpa_sparse_prefill_cfg_512(hg, ds, kb)                                   \
  instantiate_kq_sdpa_sparse_prefill_512(float16_t, half, i32, int32_t, hg, ds, kb)              \
  instantiate_kq_sdpa_sparse_prefill_512(float16_t, half, u32, uint32_t, hg, ds, kb)             \
  instantiate_kq_sdpa_sparse_prefill_512(bfloat16_t, bfloat16_t, i32, int32_t, hg, ds, kb)       \
  instantiate_kq_sdpa_sparse_prefill_512(bfloat16_t, bfloat16_t, u32, uint32_t, hg, ds, kb)

#define instantiate_kq_sdpa_sparse_prefill_cfg_576(hg, ds, kb)                                   \
  instantiate_kq_sdpa_sparse_prefill_576(float16_t, half, i32, int32_t, hg, ds, kb)              \
  instantiate_kq_sdpa_sparse_prefill_576(float16_t, half, u32, uint32_t, hg, ds, kb)             \
  instantiate_kq_sdpa_sparse_prefill_576(bfloat16_t, bfloat16_t, i32, int32_t, hg, ds, kb)       \
  instantiate_kq_sdpa_sparse_prefill_576(bfloat16_t, bfloat16_t, u32, uint32_t, hg, ds, kb)

instantiate_kq_sdpa_sparse_prefill_cfg_nopool(128, 16, 4, 8)
instantiate_kq_sdpa_sparse_prefill_cfg_nopool(256, 16, 4, 8)
instantiate_kq_sdpa_sparse_prefill_cfg_512(16, 4, 8)
instantiate_kq_sdpa_sparse_prefill_cfg_512(32, 4, 8)
instantiate_kq_sdpa_sparse_prefill_cfg_512(16, 2, 8)
// A 512 latent with a 64-wide score-only tail (score_tail).
instantiate_kq_sdpa_sparse_prefill_cfg_576(16, 4, 8)

instantiate_kernel("kq_qsa_batch_dense_float_bfloat16_t", kq_qsa_batch_dense, float, bfloat16_t)
instantiate_kernel("kq_qsa_batch_dense_bfloat16_t_bfloat16_t", kq_qsa_batch_dense, bfloat16_t, bfloat16_t)
instantiate_kernel("kq_qsa_batch_dense_float_float16_t", kq_qsa_batch_dense, float, half)
instantiate_kernel("kq_qsa_batch_dense_float16_t_float16_t", kq_qsa_batch_dense, half, half)

instantiate_kernel("kq_qsa_batch_sparse_float_bfloat16_t", kq_qsa_batch_sparse, float, bfloat16_t)
instantiate_kernel("kq_qsa_batch_sparse_bfloat16_t_bfloat16_t", kq_qsa_batch_sparse, bfloat16_t, bfloat16_t)
instantiate_kernel("kq_qsa_batch_sparse_float_float16_t", kq_qsa_batch_sparse, float, half)
instantiate_kernel("kq_qsa_batch_sparse_float16_t_float16_t", kq_qsa_batch_sparse, half, half)

instantiate_kernel("kq_qsa_batch_sparse_gqa_float_bfloat16_t", kq_qsa_batch_sparse_gqa, float, bfloat16_t)
instantiate_kernel("kq_qsa_batch_sparse_gqa_bfloat16_t_bfloat16_t", kq_qsa_batch_sparse_gqa, bfloat16_t, bfloat16_t)
instantiate_kernel("kq_qsa_batch_sparse_gqa_float_float16_t", kq_qsa_batch_sparse_gqa, float, half)
instantiate_kernel("kq_qsa_batch_sparse_gqa_float16_t_float16_t", kq_qsa_batch_sparse_gqa, half, half)

instantiate_kernel("kq_qsa_batch_sparse_merge_float", kq_qsa_batch_sparse_merge, float)
instantiate_kernel("kq_qsa_batch_sparse_merge_bfloat16_t", kq_qsa_batch_sparse_merge, bfloat16_t)
instantiate_kernel("kq_qsa_batch_sparse_merge_float16_t", kq_qsa_batch_sparse_merge, half)
    // clang-format on

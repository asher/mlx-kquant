// clang-format off
// Chunkwise WY 3-Householder GDP prefill instantiations; see kq_gdp_chunk_nax.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_gdp_chunk_nax.h"

instantiate_kernel("kq_gdp_chunk_qkv_bfloat16_t", kq_gdp_chunk_qkv, bfloat16_t)
instantiate_kernel("kq_gdp_chunk_qkv_float16_t", kq_gdp_chunk_qkv, half)
instantiate_kernel("kq_gdp_chunk_recur_nax_bfloat16_t", kq_gdp_chunk_recur_nax, bfloat16_t)
instantiate_kernel("kq_gdp_chunk_recur_nax_float16_t", kq_gdp_chunk_recur_nax, half)
instantiate_kernel("kq_gdp_out_norm_bfloat16_t", kq_gdp_out_norm, bfloat16_t)
instantiate_kernel("kq_gdp_out_norm_float16_t", kq_gdp_out_norm, half)
    // clang-format on

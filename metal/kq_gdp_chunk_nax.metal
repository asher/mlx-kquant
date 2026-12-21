// clang-format off
// Chunkwise WY 3-Householder GDP prefill instantiations; see kq_gdp_chunk_nax.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_x16.h"
#include "mlx/backend/metal/kernels/kq_gdp_chunk_nax.h"

instantiate_kernel("kq_gdp_chunk_qkv_kq_x16", kq_gdp_chunk_qkv, kq_x16)
instantiate_kernel("kq_gdp_chunk_recur_nax_kq_x16", kq_gdp_chunk_recur_nax, kq_x16)
instantiate_kernel("kq_gdp_out_norm_kq_x16", kq_gdp_out_norm, kq_x16)
    // clang-format on

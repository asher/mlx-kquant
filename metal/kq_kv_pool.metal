// clang-format off
// Paged KV pool kernel instantiations (16 functions total); see kq_kv_pool.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_kv_pool.h"

instantiate_kernel("kq_kv_append_strided_1", kq_kv_append_strided, uint8_t)
instantiate_kernel("kq_kv_append_strided_2", kq_kv_append_strided, uint16_t)
instantiate_kernel("kq_kv_append_strided_4", kq_kv_append_strided, uint32_t)
instantiate_kernel("kq_kv_pool_gather_1", kq_kv_pool_gather, uint8_t)
instantiate_kernel("kq_kv_pool_gather_2", kq_kv_pool_gather, uint16_t)
instantiate_kernel("kq_kv_pool_gather_4", kq_kv_pool_gather, uint32_t)
instantiate_kernel("kq_kv_pool_gather_rows_1", kq_kv_pool_gather_rows, uint8_t)
instantiate_kernel("kq_kv_pool_gather_rows_2", kq_kv_pool_gather_rows, uint16_t)
instantiate_kernel("kq_kv_pool_gather_rows_4", kq_kv_pool_gather_rows, uint32_t)
instantiate_kernel("kq_kv_pool_scatter_1", kq_kv_pool_scatter, uint8_t)
instantiate_kernel("kq_kv_pool_scatter_2", kq_kv_pool_scatter, uint16_t)
instantiate_kernel("kq_kv_pool_scatter_4", kq_kv_pool_scatter, uint32_t)
instantiate_kernel("kq_kv_pool_append_1", kq_kv_pool_append, uint8_t)
instantiate_kernel("kq_kv_pool_append_2", kq_kv_pool_append, uint16_t)
instantiate_kernel("kq_kv_pool_append_4", kq_kv_pool_append, uint32_t)
    // clang-format on

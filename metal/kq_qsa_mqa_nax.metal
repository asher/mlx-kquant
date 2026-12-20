// clang-format off
// Tensor-op (NAX) MQA sparse/dense segmented attention; see kq_qsa_mqa_nax.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_qsa_mqa_nax.h"

instantiate_kernel("kq_qsa_sparse_mqa_nax_bfloat16_t", kq_qsa_sparse_mqa_nax, bfloat16_t)
instantiate_kernel("kq_qsa_sparse_mqa_nax_float16_t", kq_qsa_sparse_mqa_nax, half)
    // clang-format on

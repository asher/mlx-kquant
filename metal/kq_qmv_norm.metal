// clang-format off
// Split-K q8_0 mat-vec with an RMSNorm epilogue; see kq_qmv_norm.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_qmv_norm.h"

// The tile of kq_q8_0_qmv_splitk (kq_q8_0_splitk_rps / nsg).
instantiate_kernel(
    "kq_q8_0_qmv_splitk_norm_kq_x16", kq_q8_0_qmv_splitk_norm, kq_x16, 2, 8)

// Two weights on one x, the first normed: the tile of kq_q8_0_qmv_splitk
// over the rows of kq_q8_0_qmv_splitk_rows (KQ_Q8_0_SPLITK_ROWS_MAX_M).
instantiate_kernel(
    "kq_q8_0_qmv_splitk_norm_pair_kq_x16",
    kq_q8_0_qmv_splitk_norm_pair,
    kq_x16,
    2,
    8,
    8)

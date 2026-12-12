// clang-format off
// Slotted single-token GDN decode instantiation (single kq_x16 body, FC 390);
// see kq_gdn_decode_slotted.h and kq_x16.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_x16.h"
#include "mlx/backend/metal/kernels/kq_gdn_decode_slotted.h"

instantiate_kernel("kq_gdn_decode_slotted_kq_x16", kq_gdn_decode_slotted, kq_x16)
    // clang-format on

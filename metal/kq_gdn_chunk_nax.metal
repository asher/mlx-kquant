// clang-format off
// Tensor-op 3-stage chunked GDN prefill instantiations; see kq_gdn_chunk_nax.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_gdn_chunk_nax.h"

#define instantiate_kq_gdn_chunk_nax(type) \
  instantiate_kernel("kq_gdn_chunk_prep_nax_" #type, kq_gdn_chunk_prep_nax, type, false) \
  instantiate_kernel("kq_gdn_chunk_prep_nax_gates_" #type, kq_gdn_chunk_prep_nax, type, true) \
  instantiate_kernel("kq_gdn_chunk_state_nax_" #type, kq_gdn_chunk_state_nax, type) \
  instantiate_kernel("kq_gdn_chunk_state_dk2_nax_" #type, kq_gdn_chunk_state_dk_nax, type, 2) \
  instantiate_kernel("kq_gdn_chunk_state_dk4_nax_" #type, kq_gdn_chunk_state_dk_nax, type, 4) \
  instantiate_kernel("kq_gdn_chunk_out_nax_" #type, kq_gdn_chunk_out_nax, type)

instantiate_kq_gdn_chunk_nax(bfloat16_t)
instantiate_kq_gdn_chunk_nax(float16_t)

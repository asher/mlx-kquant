// clang-format off
// Planar INT8 kernel instantiations; see kq_planar_int8.h.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/kq_planar_int8.h"

#define instantiate_pi8_x16_f32(name, fn) \
  instantiate_kernel(#name "_kq_x16", fn, kq_x16) \
  instantiate_kernel(#name "_float", fn, float)

instantiate_pi8_x16_f32(kq_pi8_dequant, kq_pi8_dequant)
instantiate_pi8_x16_f32(kq_pi8_qmv_splitk, kq_pi8_qmv_splitk)
instantiate_pi8_x16_f32(kq_pi8_seg_alu, kq_pi8_seg_alu)
instantiate_pi8_x16_f32(kq_pi8_moe_glu, kq_pi8_moe_glu)
instantiate_pi8_x16_f32(kq_pi8_gather_qmv_mix, kq_pi8_gather_qmv_mix)
instantiate_pi8_x16_f32(kq_pi8_gather_qmv_grp, kq_pi8_gather_qmv_grp)
instantiate_pi8_x16_f32(kq_pi8_mix_grp_sum, kq_pi8_mix_grp_sum)

instantiate_kernel("kq_pi8_rows_nax_bfloat16_t", kq_pi8_rows_nax, bfloat16_t)
instantiate_kernel("kq_pi8_rows_nax_float16_t", kq_pi8_rows_nax, float16_t)
instantiate_kernel("kq_pi8_glu_rows_nax_bfloat16_t", kq_pi8_glu_rows_nax, bfloat16_t)
instantiate_kernel("kq_pi8_glu_rows_nax_float16_t", kq_pi8_glu_rows_nax, float16_t)

instantiate_kernel("kq_pi8_gemm_w8a16_nax_bfloat16_t", kq_pi8_gemm_w8a16_nax, bfloat16_t)
instantiate_kernel("kq_pi8_gemm_w8a16_nax_float16_t", kq_pi8_gemm_w8a16_nax, float16_t)

instantiate_kernel("kq_pi8_gemm_w8a8_nax_64x64_kq_x16", kq_pi8_gemm_w8a8_nax, 64, 64, 4, true, kq_x16)
instantiate_kernel("kq_pi8_gemm_w8a8_nax_64x64_float", kq_pi8_gemm_w8a8_nax, 64, 64, 4, true, float)
instantiate_kernel("kq_pi8_gemm_w8a8_nax_64x128_kq_x16", kq_pi8_gemm_w8a8_nax, 64, 128, 8, true, kq_x16)
instantiate_kernel("kq_pi8_gemm_w8a8_nax_64x128_float", kq_pi8_gemm_w8a8_nax, 64, 128, 8, true, float)
instantiate_kernel("kq_pi8_gemm_w8a8_nax_128x128_kq_x16", kq_pi8_gemm_w8a8_nax, 128, 128, 8, false, kq_x16)
instantiate_kernel("kq_pi8_gemm_w8a8_nax_128x128_float", kq_pi8_gemm_w8a8_nax, 128, 128, 8, false, float)

instantiate_kernel("kq_pi8_seg_w8a8_nax_16x64_kq_x16", kq_pi8_seg_w8a8_nax, 16, 64, 4, kq_x16)
instantiate_kernel("kq_pi8_seg_w8a8_nax_16x64_float", kq_pi8_seg_w8a8_nax, 16, 64, 4, float)
instantiate_kernel("kq_pi8_seg_w8a8_nax_32x128_kq_x16", kq_pi8_seg_w8a8_nax, 32, 128, 4, kq_x16)
instantiate_kernel("kq_pi8_seg_w8a8_nax_32x128_float", kq_pi8_seg_w8a8_nax, 32, 128, 4, float)
instantiate_kernel("kq_pi8_seg_w8a8_nax_64x128_kq_x16", kq_pi8_seg_w8a8_nax, 64, 128, 8, kq_x16)
instantiate_kernel("kq_pi8_seg_w8a8_nax_64x128_float", kq_pi8_seg_w8a8_nax, 64, 128, 8, float)

instantiate_kernel("kq_pi8_seg_w8a16_nax_16x64_bfloat16_t", kq_pi8_seg_w8a16_nax, 16, 64, 4, bfloat16_t)
instantiate_kernel("kq_pi8_seg_w8a16_nax_16x64_float16_t", kq_pi8_seg_w8a16_nax, 16, 64, 4, float16_t)
instantiate_kernel("kq_pi8_seg_w8a16_nax_32x128_bfloat16_t", kq_pi8_seg_w8a16_nax, 32, 128, 4, bfloat16_t)
instantiate_kernel("kq_pi8_seg_w8a16_nax_32x128_float16_t", kq_pi8_seg_w8a16_nax, 32, 128, 4, float16_t)
instantiate_kernel("kq_pi8_seg_w8a16_nax_64x128_bfloat16_t", kq_pi8_seg_w8a16_nax, 64, 128, 8, bfloat16_t)
instantiate_kernel("kq_pi8_seg_w8a16_nax_64x128_float16_t", kq_pi8_seg_w8a16_nax, 64, 128, 8, float16_t)

instantiate_pi8_x16_f32(kq_pi8_act_glu_elem, kq_pi8_act_glu_elem)
instantiate_pi8_x16_f32(kq_pi8_gather_t_rows, kq_pi8_gather_t_rows)
instantiate_kernel("kq_pi8_gemm_glu_w8a8_nax_64x64_kq_x16", kq_pi8_gemm_glu_w8a8_nax, 64, 64, 4, kq_x16)
instantiate_kernel("kq_pi8_gemm_glu_w8a8_nax_64x64_float", kq_pi8_gemm_glu_w8a8_nax, 64, 64, 4, float)
instantiate_kernel("kq_pi8_gemm_glu_w8a8_nax_64x128_kq_x16", kq_pi8_gemm_glu_w8a8_nax, 64, 128, 8, kq_x16)
instantiate_kernel("kq_pi8_gemm_glu_w8a8_nax_64x128_float", kq_pi8_gemm_glu_w8a8_nax, 64, 128, 8, float)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_16x64_kq_x16", kq_pi8_seg_glu_w8a8_nax, 16, 64, 4, kq_x16)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_16x64_float", kq_pi8_seg_glu_w8a8_nax, 16, 64, 4, float)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_32x64_kq_x16", kq_pi8_seg_glu_w8a8_nax, 32, 64, 4, kq_x16)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_32x64_float", kq_pi8_seg_glu_w8a8_nax, 32, 64, 4, float)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_64x64_kq_x16", kq_pi8_seg_glu_w8a8_nax, 64, 64, 4, kq_x16)
instantiate_kernel("kq_pi8_seg_glu_w8a8_nax_64x64_float", kq_pi8_seg_glu_w8a8_nax, 64, 64, 4, float)
instantiate_kernel("kq_pi8_seg_glu_w8a16_nax_16x64_bfloat16_t", kq_pi8_seg_glu_w8a16_nax, 16, 64, 4, bfloat16_t)
instantiate_kernel("kq_pi8_seg_glu_w8a16_nax_16x64_float16_t", kq_pi8_seg_glu_w8a16_nax, 16, 64, 4, float16_t)
instantiate_kernel("kq_pi8_seg_glu_w8a16_nax_32x64_bfloat16_t", kq_pi8_seg_glu_w8a16_nax, 32, 64, 4, bfloat16_t)
instantiate_kernel("kq_pi8_seg_glu_w8a16_nax_32x64_float16_t", kq_pi8_seg_glu_w8a16_nax, 32, 64, 4, float16_t)
    // clang-format on

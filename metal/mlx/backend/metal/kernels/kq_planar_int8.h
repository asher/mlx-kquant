// Planar INT8 kernels: row-major int8 weights [..., N, K] with separate
// per-channel ([..., N]) or grouped ([..., N, G]) float32/float16/bfloat16
// scales. Covers dequantize, dense matmul (M=1 split-K, M=2..128 native NAX
// W8A16, M>128 NAX W8A16 and W8A8), dense GLU, decode MoE GLU + score-mixed
// down with optional shared expert, prefill segmented MoE (NAX W8A8/W8A16 +
// ALU), and single-pass moe_pack_tiles.
//
// Function constants 430..445 specialize scale dtype, grouping, shape, TG
// scale staging, shared expert, and GLU activation so one kernel body covers
// all combinations without metallib bloat.

#pragma once

#include <metal_stdlib>
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "mlx/backend/metal/kernels/kq_x16.h"
#include "mlx/backend/metal/kernels/steel/defines.h"

constant int kq_pi8_ws_dtype [[function_constant(430)]];
constant bool kq_pi8_grouped [[function_constant(431)]];
constant int kq_pi8_k [[function_constant(432)]];
constant int kq_pi8_gs [[function_constant(433)]];
constant bool kq_pi8_tg_scales [[function_constant(434)]];
constant bool kq_pi8_has_shexp [[function_constant(435)]];
constant int kq_pi8_sw_dtype [[function_constant(436)]];
constant bool kq_pi8_sw_grouped [[function_constant(437)]];
constant int kq_pi8_act [[function_constant(438)]];
constant bool kq_pi8_has_shexp_pre [[function_constant(439)]];
constant bool kq_pi8_align_n [[function_constant(440)]];
constant int kq_pi8_rows_nsg [[function_constant(441)]];
constant int kq_pi8_rows_bm [[function_constant(442)]];
constant int kq_pi8_nx [[function_constant(443)]];
constant bool kq_pi8_glu_grp [[function_constant(444)]];
constant float kq_pi8_relu_limit [[function_constant(445)]];

namespace kq_pi8 {

namespace to = mpp::tensor_ops;

constexpr constant int SK = 32;
constexpr constant int SWZ = 2;

METAL_FUNC float ld_scale(const device uint8_t* raw, size_t idx, int dtype_id) {
  if (dtype_id == 0) {
    return ((const device float*)raw)[idx];
  }
  if (dtype_id == 1) {
    return float(((const device half*)raw)[idx]);
  }
  return float(((const device bfloat*)raw)[idx]);
}

METAL_FUNC float act_glu(float g, float u) {
  if (kq_pi8_act == 1) {
    const float g3 = 0.044715f * g * g * g;
    const float t = metal::precise::tanh(0.7978845608028654f * (g + g3));
    return (0.5f * g * (1.0f + t)) * u;
  }
  const float sig = 1.0f / (1.0f + metal::exp(-g));
  return (g * sig) * u;
}

METAL_FUNC float apply_pi8_epilogue(float v) {
  if (kq_pi8_act == 2) {
    if (kq_pi8_relu_limit > 0.f) {
      const float x = metal::clamp(v * (1.f / kq_pi8_relu_limit), -20.f, 20.f);
      v = metal::precise::tanh(x) * kq_pi8_relu_limit;
    }
    v = metal::max(v, 0.f);
    return v * v;
  }
  return v;
}

METAL_FUNC float reduce16(float v) {
  v += metal::simd_shuffle_xor(v, 8);
  v += metal::simd_shuffle_xor(v, 4);
  v += metal::simd_shuffle_xor(v, 2);
  v += metal::simd_shuffle_xor(v, 1);
  return v;
}

METAL_FUNC float reduce_nx(float v) {
  if (kq_pi8_nx == 32) {
    return metal::simd_sum(v);
  }
  if (kq_pi8_nx >= 16) {
    v += metal::simd_shuffle_xor(v, 8);
  }
  if (kq_pi8_nx >= 8) {
    v += metal::simd_shuffle_xor(v, 4);
  }
  v += metal::simd_shuffle_xor(v, 2);
  v += metal::simd_shuffle_xor(v, 1);
  return v;
}

METAL_FUNC int2 block_of(uint3 tid) {
  return int2(
      int(tid.x) >> SWZ, (int(tid.y) << SWZ) + (int(tid.x) & ((1 << SWZ) - 1)));
}

template <typename T>
METAL_FUNC float dot8_row(const device T* xr, const device int8_t* wr) {
  const float4 x0 = kq_ld4(xr);
  const float4 x1 = kq_ld4(xr + 4);
  const char4 w0 = *(const device char4*)(wr);
  const char4 w1 = *(const device char4*)(wr + 4);
  return metal::dot(x0, float4(w0)) + metal::dot(x1, float4(w1));
}

template <typename T>
METAL_FUNC float dot16_row(const device T* xr, const device int8_t* wr) {
  return dot8_row(xr, wr) + dot8_row(xr + 8, wr + 8);
}

// Simd-parallel 16-way expert run finder. Must be called with all 32 lanes of
// each simdgroup active before any per-row bounds exit.
METAL_FUNC int pi8_grp_run(
    const device uint32_t* indices,
    int P,
    int p,
    uint lane,
    thread int* m) {
  constexpr int kMax = 16;
  const uint e = indices[p];
  int rank = 0;
  for (int q0 = 0; q0 < p; q0 += 32) {
    const int q = q0 + int(lane);
    rank += int(metal::popcount(
        static_cast<ulong>(metal::simd_ballot(q < p && indices[q] == e))));
  }
  if ((rank & (kMax - 1)) != 0) {
    return 0;
  }
  for (int i = 0; i < kMax; ++i) {
    m[i] = p;
  }
  int n = 1;
  for (int q0 = p + 1; q0 < P && n < kMax; q0 += 32) {
    const int q = q0 + int(lane);
    ulong b = static_cast<ulong>(metal::simd_ballot(q < P && indices[q] == e));
    for (; b != 0 && n < kMax; ++n) {
      m[n] = q0 + int(metal::ctz(b));
      b &= b - 1;
    }
  }
  return n;
}

} // namespace kq_pi8

struct KqPi8MMParams {
  int M;
  int N;
  int K;
  int G;
  int gs;
  int tiles_m;
};

struct KqPi8SegParams {
  int N;
  int K;
  int G;
  int gs;
};

struct KqPi8MoeGluParams {
  int T;
  int N;
  int K;
  int k_slots;
  int G;
  int gs;
  int sw_G;
  int sw_gs;
  int nt;
};

struct KqPi8MixParams {
  int T;
  int N;
  int K;
  int k_slots;
  int h_slots;
  int score_stride;
  int G;
  int gs;
  int sw_G;
  int sw_gs;
  int nt;
};

// ---------------------------------------------------------------------------
// 1. Dequantize: out[r, c] = OutT(float(w8[r, c]) * scale[r, c / gs])
// ---------------------------------------------------------------------------

template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_pi8_dequant(
    const device int8_t* w8 [[buffer(0)]],
    const device uint8_t* w_scales [[buffer(1)]],
    device OutT* out [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& G [[buffer(4)]],
    const constant int& gs [[buffer(5)]],
    const constant int64_t& rows [[buffer(6)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const size_t r = size_t(tid.y);
  if (r >= size_t(rows)) {
    return;
  }
  const int c0 = int(tid.x) * 256 + int(lid) * 4;
  if (c0 >= K) {
    return;
  }
  const size_t base = r * size_t(K) + size_t(c0);
  if (!kq_pi8_grouped) {
    const float sc = kq_pi8::ld_scale(w_scales, r, kq_pi8_ws_dtype);
    if ((K & 3) == 0 && c0 + 3 < K) {
      const char4 w = *(const device char4*)(w8 + base);
      out[base] = OutT(float(w.x) * sc);
      out[base + 1] = OutT(float(w.y) * sc);
      out[base + 2] = OutT(float(w.z) * sc);
      out[base + 3] = OutT(float(w.w) * sc);
    } else {
      for (int i = 0; i < 4 && c0 + i < K; ++i) {
        out[base + size_t(i)] = OutT(float(w8[base + size_t(i)]) * sc);
      }
    }
  } else {
    const size_t sbase = r * size_t(G);
    for (int i = 0; i < 4 && c0 + i < K; ++i) {
      const int c = c0 + i;
      const int g = c / gs;
      const float sc =
          kq_pi8::ld_scale(w_scales, sbase + size_t(g), kq_pi8_ws_dtype);
      out[base + size_t(i)] = OutT(float(w8[base + size_t(i)]) * sc);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Dense M=1 (and non-NAX small-M) split-K mat-vec: 2 rows / TG, up to 8 SGs
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_pi8_qmv_splitk(
    const device T* x [[buffer(0)]],
    const device int8_t* w8 [[buffer(1)]],
    const device uint8_t* w_scales [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& N [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& G [[buffer(6)]],
    const constant int& gs [[buffer(7)]],
    const constant int& nsg [[buffer(8)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int row0 = int(tid.x) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = row1 < N;
  const int m = int(tid.y);
  const device T* xr = x + size_t(m) * size_t(K);
  const device int8_t* w0 = w8 + size_t(row0) * size_t(K);
  const device int8_t* w1 = has1 ? (w0 + size_t(K)) : w0;

  float acc0 = 0.f;
  float acc1 = 0.f;
  const int step = nsg * 256;
  const int k_start = int(sg) * 256 + int(lane) * 8;
  for (int col = k_start; col < K; col += step) {
    const float4 x0 = kq_ld4(xr + col);
    const float4 x1 = kq_ld4(xr + col + 4);
    const char4 a0 = *(const device char4*)(w0 + col);
    const char4 a1 = *(const device char4*)(w0 + col + 4);
    float d0 = metal::dot(x0, float4(a0)) + metal::dot(x1, float4(a1));
    float d1 = 0.f;
    if (has1) {
      const char4 b0 = *(const device char4*)(w1 + col);
      const char4 b1 = *(const device char4*)(w1 + col + 4);
      d1 = metal::dot(x0, float4(b0)) + metal::dot(x1, float4(b1));
    }
    if (kq_pi8_grouped) {
      const int g = col / gs;
      d0 *= kq_pi8::ld_scale(
          w_scales, size_t(row0) * size_t(G) + size_t(g), kq_pi8_ws_dtype);
      if (has1) {
        d1 *= kq_pi8::ld_scale(
            w_scales, size_t(row1) * size_t(G) + size_t(g), kq_pi8_ws_dtype);
      }
    }
    acc0 += d0;
    acc1 += d1;
  }

  acc0 = metal::simd_sum(acc0);
  acc1 = metal::simd_sum(acc1);

  threadgroup float partials[8][2];
  if (lane == 0) {
    partials[sg][0] = acc0;
    partials[sg][1] = acc1;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg == 0) {
    float p0 = int(lane) < nsg ? partials[lane][0] : 0.f;
    float p1 = int(lane) < nsg ? partials[lane][1] : 0.f;
    p0 = metal::simd_sum(p0);
    p1 = metal::simd_sum(p1);
    if (lane == 0) {
      if (!kq_pi8_grouped) {
        p0 *= kq_pi8::ld_scale(w_scales, size_t(row0), kq_pi8_ws_dtype);
      }
      out[size_t(m) * size_t(N) + size_t(row0)] =
          T(kq_pi8::apply_pi8_epilogue(p0));
      if (has1) {
        if (!kq_pi8_grouped) {
          p1 *= kq_pi8::ld_scale(w_scales, size_t(row1), kq_pi8_ws_dtype);
        }
        out[size_t(m) * size_t(N) + size_t(row1)] =
            T(kq_pi8::apply_pi8_epilogue(p1));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Dense small-M NAX W8A16: BMx32x32 single-SG op, 4..16 SGs split K,
//    tiled along M by grid.y (covers M = 2..128 with BN = 32 occupancy).
// ---------------------------------------------------------------------------

namespace kq_pi8 {

template <int BM, bool FULL_M, bool FULL_N, typename T>
METAL_FUNC void rows_nax_body(
    const device T* x,
    const device int8_t* w8,
    const device uint8_t* w_scales,
    device T* out,
    const constant KqPi8MMParams& p,
    int row0,
    int live_m,
    int col0,
    int live_n,
    threadgroup float* tg_acc,
    uint lane,
    uint sg) {
  constexpr int BN = 32;
  constexpr int CAP = BM < 16 ? 16 : BM;
  const int nsg = kq_pi8_rows_nsg;

  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroup>;
  using TA = metal::
      tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline>;
  using TB = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const int N = p.N;
  const int K = p.K;
  const int G = p.G;
  const int gs = p.gs;

  TA tA(
      (device T*)(x + size_t(row0) * size_t(K)),
      metal::dextents<int32_t, 2>(K, live_m));
  TB tB(
      (device int8_t*)(w8 + size_t(col0) * size_t(K)),
      metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto make_a = [&](int k) {
    if constexpr (FULL_M) {
      return tA.template slice<SK, BM>(k, 0);
    } else {
      return tA.slice(k, 0);
    }
  };
  auto make_b = [&](int k) {
    if constexpr (FULL_N) {
      return tB.template slice<SK, BN>(k, 0);
    } else {
      return tB.slice(k, 0);
    }
  };

  auto a0 = make_a(0);
  auto b0 = make_b(0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  const uint16_t cap = metal::min(uint16_t(CAP), cT.get_capacity());

  const int rh = BM / 8;
  const int lid = int(sg) * 32 + int(lane);
  const int stride = nsg * 32;

  if (!kq_pi8_grouped) {
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      cT[i] = 0.f;
    }
    for (int k = int(sg) * SK; k < K; k += nsg * SK) {
      auto a = make_a(k);
      auto b = make_b(k);
      op.run(a, b, cT);
    }
    for (int h = 0; h < rh; ++h) {
      const int r_lo = h * 8;
      const int r_hi = metal::min(live_m, r_lo + 8);
      if (r_lo >= live_m) {
        break;
      }
      if (h > 0) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r >= r_lo && r < r_hi && c < live_n) {
            tg_acc[int(sg) * 256 + (r - r_lo) * 32 + c] = cT[i];
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const int total = (r_hi - r_lo) * live_n;
      for (int e = lid; e < total; e += stride) {
        const int dr = e / live_n;
        const int c = e - dr * live_n;
        const int off = dr * 32 + c;
        float sum = 0.f;
        for (int g = 0; g < nsg; ++g) {
          sum += tg_acc[g * 256 + off];
        }
        sum *= ld_scale(w_scales, size_t(col0 + c), kq_pi8_ws_dtype);
        out[size_t(row0 + r_lo + dr) * size_t(N) + size_t(col0 + c)] =
            T(apply_pi8_epilogue(sum));
      }
    }
  } else {
    float acc[CAP];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < CAP; ++i) {
      acc[i] = 0.f;
    }
    for (int g = int(sg); g < G; g += nsg) {
      const int k0 = g * gs;
      const int k_end = metal::min(k0 + gs, K);
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.f;
      }
      for (int k = k0; k < k_end; k += SK) {
        auto a = make_a(k);
        auto b = make_b(k);
        op.run(a, b, cT);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r < live_m && c < live_n) {
            const float sw = ld_scale(
                w_scales,
                size_t(col0 + c) * size_t(G) + size_t(g),
                kq_pi8_ws_dtype);
            acc[i] += cT[i] * sw;
          }
        }
      }
    }
    for (int h = 0; h < rh; ++h) {
      const int r_lo = h * 8;
      const int r_hi = metal::min(live_m, r_lo + 8);
      if (r_lo >= live_m) {
        break;
      }
      if (h > 0) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r >= r_lo && r < r_hi && c < live_n) {
            tg_acc[int(sg) * 256 + (r - r_lo) * 32 + c] = acc[i];
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const int total = (r_hi - r_lo) * live_n;
      for (int e = lid; e < total; e += stride) {
        const int dr = e / live_n;
        const int c = e - dr * live_n;
        const int off = dr * 32 + c;
        float sum = 0.f;
        for (int g = 0; g < nsg; ++g) {
          sum += tg_acc[g * 256 + off];
        }
        out[size_t(row0 + r_lo + dr) * size_t(N) + size_t(col0 + c)] =
            T(apply_pi8_epilogue(sum));
      }
    }
  }
}

template <int BM, bool FULL_M, bool FULL_N, typename T>
METAL_FUNC void glu_rows_nax_body(
    const device T* x,
    const device int8_t* wg,
    const device uint8_t* sg_arr,
    const device int8_t* wu,
    const device uint8_t* su_arr,
    device T* out,
    const constant KqPi8MMParams& p,
    int row0,
    int live_m,
    int col0,
    int live_n,
    threadgroup float* tg_acc,
    uint lane,
    uint sg) {
  constexpr int BN = 32;
  constexpr int CAP = BM < 16 ? 16 : BM;
  const int nsg = kq_pi8_rows_nsg;

  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroup>;
  using TA = metal::
      tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline>;
  using TB = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const int N = p.N;
  const int K = p.K;
  const int G = p.G;
  const int gs = p.gs;

  TA tA(
      (device T*)(x + size_t(row0) * size_t(K)),
      metal::dextents<int32_t, 2>(K, live_m));
  TB tBG(
      (device int8_t*)(wg + size_t(col0) * size_t(K)),
      metal::dextents<int32_t, 2>(K, live_n));
  TB tBU(
      (device int8_t*)(wu + size_t(col0) * size_t(K)),
      metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto make_a = [&](int k) {
    if constexpr (FULL_M) {
      return tA.template slice<SK, BM>(k, 0);
    } else {
      return tA.slice(k, 0);
    }
  };
  auto make_bg = [&](int k) {
    if constexpr (FULL_N) {
      return tBG.template slice<SK, BN>(k, 0);
    } else {
      return tBG.slice(k, 0);
    }
  };
  auto make_bu = [&](int k) {
    if constexpr (FULL_N) {
      return tBU.template slice<SK, BN>(k, 0);
    } else {
      return tBU.slice(k, 0);
    }
  };

  auto a0 = make_a(0);
  auto b0 = make_bg(0);
  auto cG = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  auto cU = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  const uint16_t cap = metal::min(uint16_t(CAP), cG.get_capacity());

  const int rh = BM / 4;
  const int lid = int(sg) * 32 + int(lane);
  const int stride = nsg * 32;

  if (!kq_pi8_grouped) {
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
      cG[i] = 0.f;
      cU[i] = 0.f;
    }
    for (int k = int(sg) * SK; k < K; k += nsg * SK) {
      auto a = make_a(k);
      auto bg = make_bg(k);
      auto bu = make_bu(k);
      op.run(a, bg, cG);
      op.run(a, bu, cU);
    }
    for (int h = 0; h < rh; ++h) {
      const int r_lo = h * 4;
      const int r_hi = metal::min(live_m, r_lo + 4);
      if (r_lo >= live_m) {
        break;
      }
      if (h > 0) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
          auto idx = cG.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r >= r_lo && r < r_hi && c < live_n) {
            const int off = (r - r_lo) * 32 + c;
            tg_acc[int(sg) * 256 + off] = cG[i];
            tg_acc[int(sg) * 256 + 128 + off] = cU[i];
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const int total = (r_hi - r_lo) * live_n;
      for (int e = lid; e < total; e += stride) {
        const int dr = e / live_n;
        const int c = e - dr * live_n;
        const int off = dr * 32 + c;
        float sum_g = 0.f;
        float sum_u = 0.f;
        for (int g = 0; g < nsg; ++g) {
          sum_g += tg_acc[g * 256 + off];
          sum_u += tg_acc[g * 256 + 128 + off];
        }
        sum_g *= ld_scale(sg_arr, size_t(col0 + c), kq_pi8_ws_dtype);
        sum_u *= ld_scale(su_arr, size_t(col0 + c), kq_pi8_ws_dtype);
        out[size_t(row0 + r_lo + dr) * size_t(N) + size_t(col0 + c)] =
            T(act_glu(sum_g, sum_u));
      }
    }
  } else {
    float accG[CAP];
    float accU[CAP];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < CAP; ++i) {
      accG[i] = 0.f;
      accU[i] = 0.f;
    }
    for (int g = int(sg); g < G; g += nsg) {
      const int k0 = g * gs;
      const int k_end = metal::min(k0 + gs, K);
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        cG[i] = 0.f;
        cU[i] = 0.f;
      }
      for (int k = k0; k < k_end; k += SK) {
        auto a = make_a(k);
        auto bg = make_bg(k);
        auto bu = make_bu(k);
        op.run(a, bg, cG);
        op.run(a, bu, cU);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cG.is_valid_element(i)) {
          auto idx = cG.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r < live_m && c < live_n) {
            const size_t si = size_t(col0 + c) * size_t(G) + size_t(g);
            accG[i] += cG[i] * ld_scale(sg_arr, si, kq_pi8_ws_dtype);
            accU[i] += cU[i] * ld_scale(su_arr, si, kq_pi8_ws_dtype);
          }
        }
      }
    }
    for (int h = 0; h < rh; ++h) {
      const int r_lo = h * 4;
      const int r_hi = metal::min(live_m, r_lo + 4);
      if (r_lo >= live_m) {
        break;
      }
      if (h > 0) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cG.is_valid_element(i)) {
          auto idx = cG.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if (r >= r_lo && r < r_hi && c < live_n) {
            const int off = (r - r_lo) * 32 + c;
            tg_acc[int(sg) * 256 + off] = accG[i];
            tg_acc[int(sg) * 256 + 128 + off] = accU[i];
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const int total = (r_hi - r_lo) * live_n;
      for (int e = lid; e < total; e += stride) {
        const int dr = e / live_n;
        const int c = e - dr * live_n;
        const int off = dr * 32 + c;
        float sum_g = 0.f;
        float sum_u = 0.f;
        for (int g = 0; g < nsg; ++g) {
          sum_g += tg_acc[g * 256 + off];
          sum_u += tg_acc[g * 256 + 128 + off];
        }
        out[size_t(row0 + r_lo + dr) * size_t(N) + size_t(col0 + c)] =
            T(act_glu(sum_g, sum_u));
      }
    }
  }
}

} // namespace kq_pi8

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void kq_pi8_rows_nax(
    const device T* x [[buffer(0)]],
    const device int8_t* w8 [[buffer(1)]],
    const device uint8_t* w_scales [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant KqPi8MMParams& p [[buffer(4)]],
    threadgroup float* tg_acc [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int col0 = int(tid.x) * 32;
  const int bm = kq_pi8_rows_bm;
  const int row0 = int(tid.y) * bm;
  if (col0 >= p.N || row0 >= p.M) {
    return;
  }
  const int live_m = metal::min(bm, p.M - row0);
  const int live_n = metal::min(32, p.N - col0);
  if (bm == 8) {
    if (live_n == 32) {
      if (live_m == 8) {
        kq_pi8::rows_nax_body<8, true, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      } else {
        kq_pi8::rows_nax_body<8, false, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      }
    } else {
      kq_pi8::rows_nax_body<8, false, false, T>(
          x,
          w8,
          w_scales,
          out,
          p,
          row0,
          live_m,
          col0,
          live_n,
          tg_acc,
          lane,
          sg);
    }
  } else if (bm == 16) {
    if (live_n == 32) {
      if (live_m == 16) {
        kq_pi8::rows_nax_body<16, true, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      } else {
        kq_pi8::rows_nax_body<16, false, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      }
    } else {
      kq_pi8::rows_nax_body<16, false, false, T>(
          x,
          w8,
          w_scales,
          out,
          p,
          row0,
          live_m,
          col0,
          live_n,
          tg_acc,
          lane,
          sg);
    }
  } else {
    if (live_n == 32) {
      if (live_m == 32) {
        kq_pi8::rows_nax_body<32, true, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      } else {
        kq_pi8::rows_nax_body<32, false, true, T>(
            x,
            w8,
            w_scales,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      }
    } else {
      kq_pi8::rows_nax_body<32, false, false, T>(
          x,
          w8,
          w_scales,
          out,
          p,
          row0,
          live_m,
          col0,
          live_n,
          tg_acc,
          lane,
          sg);
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void kq_pi8_glu_rows_nax(
    const device T* x [[buffer(0)]],
    const device int8_t* wg [[buffer(1)]],
    const device uint8_t* sg_arr [[buffer(2)]],
    const device int8_t* wu [[buffer(3)]],
    const device uint8_t* su_arr [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant KqPi8MMParams& p [[buffer(6)]],
    threadgroup float* tg_acc [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int col0 = int(tid.x) * 32;
  const int bm = kq_pi8_rows_bm;
  const int row0 = int(tid.y) * bm;
  if (col0 >= p.N || row0 >= p.M) {
    return;
  }
  const int live_m = metal::min(bm, p.M - row0);
  const int live_n = metal::min(32, p.N - col0);
  if (bm == 8) {
    if (live_n == 32) {
      if (live_m == 8) {
        kq_pi8::glu_rows_nax_body<8, true, true, T>(
            x,
            wg,
            sg_arr,
            wu,
            su_arr,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      } else {
        kq_pi8::glu_rows_nax_body<8, false, true, T>(
            x,
            wg,
            sg_arr,
            wu,
            su_arr,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      }
    } else {
      kq_pi8::glu_rows_nax_body<8, false, false, T>(
          x,
          wg,
          sg_arr,
          wu,
          su_arr,
          out,
          p,
          row0,
          live_m,
          col0,
          live_n,
          tg_acc,
          lane,
          sg);
    }
  } else {
    if (live_n == 32) {
      if (live_m == 16) {
        kq_pi8::glu_rows_nax_body<16, true, true, T>(
            x,
            wg,
            sg_arr,
            wu,
            su_arr,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      } else {
        kq_pi8::glu_rows_nax_body<16, false, true, T>(
            x,
            wg,
            sg_arr,
            wu,
            su_arr,
            out,
            p,
            row0,
            live_m,
            col0,
            live_n,
            tg_acc,
            lane,
            sg);
      }
    } else {
      kq_pi8::glu_rows_nax_body<16, false, false, T>(
          x,
          wg,
          sg_arr,
          wu,
          su_arr,
          out,
          p,
          row0,
          live_m,
          col0,
          live_n,
          tg_acc,
          lane,
          sg);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Dense NAX W8A16 GEMM (64x64, NSG=4) & W8A8 GEMM (64x64, 64x128, 128x128)
// ---------------------------------------------------------------------------

namespace kq_pi8 {

template <int BM, int BN, int NSG, typename T>
METAL_FUNC void gemm_w8a16_body(
    const device T* A,
    const device int8_t* B,
    const device uint8_t* sb,
    device T* D,
    int row0,
    int col0,
    int live_m,
    int live_n,
    int N,
    int K,
    int G,
    int gs,
    size_t sb_row_base,
    threadgroup float* tsb,
    uint lid) {
  constexpr int CAP = (BM * BN / (NSG * 32)) < 16 ? 16 : (BM * BN / (NSG * 32));
  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroups<NSG>>;
  using TA = metal::
      tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline>;
  using TB = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const bool full_m = live_m == BM;
  TA tA((device T*)A, metal::dextents<int32_t, 2>(K, live_m));
  TB tB((device int8_t*)B, metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto run_k_range = [&](int k_start, int k_end, thread auto& cT) {
    if (full_m) {
      if (kq_pi8_align_n) {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.template slice<SK, BM>(k, 0);
          auto b = tB.template slice<SK, BN>(k, 0);
          op.run(a, b, cT);
        }
      } else {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.template slice<SK, BM>(k, 0);
          auto b = tB.slice(k, 0);
          op.run(a, b, cT);
        }
      }
    } else {
      if (kq_pi8_align_n) {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.slice(k, 0);
          auto b = tB.template slice<SK, BN>(k, 0);
          op.run(a, b, cT);
        }
      } else {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.slice(k, 0);
          auto b = tB.slice(k, 0);
          op.run(a, b, cT);
        }
      }
    }
  };

  auto a0 = tA.template slice<SK, BM>(0, 0);
  auto b0 = tB.template slice<SK, BN>(0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  const uint16_t cap = metal::min(uint16_t(CAP), cT.get_capacity());

  if (!kq_pi8_grouped) {
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      cT[i] = 0.f;
    }
    run_k_range(0, K, cT);
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cap; ++i) {
      if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        const int c = int(idx[0]);
        const int r = int(idx[1]);
        if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
          const float sw =
              ld_scale(sb, sb_row_base + size_t(c), kq_pi8_ws_dtype);
          D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] = T(cT[i] * sw);
        }
      }
    }
  } else {
    if (kq_pi8_tg_scales) {
      const int total_sb = live_n * G;
      for (int e = int(lid); e < total_sb; e += NSG * 32) {
        tsb[e] =
            ld_scale(sb, sb_row_base * size_t(G) + size_t(e), kq_pi8_ws_dtype);
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    float acc[CAP];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < CAP; ++i) {
      acc[i] = 0.f;
    }
    for (int g = 0; g < G; ++g) {
      const int k0 = g * gs;
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.f;
      }
      run_k_range(k0, k0 + gs, cT);
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (!cT.is_valid_element(i)) {
          continue;
        }
        const int c = int(cT.get_multidimensional_index(i)[0]);
        if (!kq_pi8_align_n && c >= live_n) {
          continue;
        }
        const float sw = kq_pi8_tg_scales
            ? tsb[c * G + g]
            : ld_scale(
                  sb,
                  (sb_row_base + size_t(c)) * size_t(G) + size_t(g),
                  kq_pi8_ws_dtype);
        acc[i] += cT[i] * sw;
      }
    }
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cap; ++i) {
      if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        const int c = int(idx[0]);
        const int r = int(idx[1]);
        if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
          D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] = T(acc[i]);
        }
      }
    }
  }
}

template <int BM, int BN, int NSG, bool ALLOW_GROUPED, typename OutT>
METAL_FUNC void gemm_w8a8_body(
    const device int8_t* A,
    const device int8_t* B,
    const device float* sar,
    const device uint8_t* sb,
    device OutT* D,
    int row0,
    int col0,
    int live_m,
    int live_n,
    int N,
    int K,
    int G,
    int gs,
    size_t sb_row_base,
    threadgroup float* tg_scales,
    uint lid) {
  constexpr int CAP = (BM * BN / (NSG * 32)) < 16 ? 16 : (BM * BN / (NSG * 32));
  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroups<NSG>>;
  using Tensor = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const bool full_m = live_m == BM;
  Tensor tA((device int8_t*)A, metal::dextents<int32_t, 2>(K, live_m));
  Tensor tB((device int8_t*)B, metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto run_k_range = [&](int k_start, int k_end, thread auto& cT) {
    if (full_m) {
      if (kq_pi8_align_n) {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.template slice<SK, BM>(k, 0);
          auto b = tB.template slice<SK, BN>(k, 0);
          op.run(a, b, cT);
        }
      } else {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.template slice<SK, BM>(k, 0);
          auto b = tB.slice(k, 0);
          op.run(a, b, cT);
        }
      }
    } else {
      if (kq_pi8_align_n) {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.slice(k, 0);
          auto b = tB.template slice<SK, BN>(k, 0);
          op.run(a, b, cT);
        }
      } else {
        for (int k = k_start; k < k_end; k += SK) {
          auto a = tA.slice(k, 0);
          auto b = tB.slice(k, 0);
          op.run(a, b, cT);
        }
      }
    }
  };

  auto a0 = tA.template slice<SK, BM>(0, 0);
  auto b0 = tB.template slice<SK, BN>(0, 0);
  auto cT = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      int>();
  const uint16_t cap = metal::min(uint16_t(CAP), cT.get_capacity());

  if constexpr (!ALLOW_GROUPED) {
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      cT[i] = 0;
    }
    run_k_range(0, K, cT);
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cap; ++i) {
      if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        const int c = int(idx[0]);
        const int r = int(idx[1]);
        if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
          const float sw =
              ld_scale(sb, sb_row_base + size_t(c), kq_pi8_ws_dtype);
          D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] =
              OutT(float(cT[i]) * sar[size_t(r)] * sw);
        }
      }
    }
  } else {
    if (!kq_pi8_grouped) {
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0;
      }
      run_k_range(0, K, cT);
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
            const float sw =
                ld_scale(sb, sb_row_base + size_t(c), kq_pi8_ws_dtype);
            D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] =
                OutT(float(cT[i]) * sar[size_t(r)] * sw);
          }
        }
      }
    } else {
      threadgroup float* tsa = tg_scales;
      threadgroup float* tsb = tg_scales + BM * G;
      if (kq_pi8_tg_scales) {
        const int total_sa = live_m * G;
        for (int e = int(lid); e < total_sa; e += NSG * 32) {
          tsa[e] = sar[e];
        }
        const int total_sb = live_n * G;
        for (int e = int(lid); e < total_sb; e += NSG * 32) {
          tsb[e] = ld_scale(
              sb, sb_row_base * size_t(G) + size_t(e), kq_pi8_ws_dtype);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      float acc[CAP];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < CAP; ++i) {
        acc[i] = 0.f;
      }
      for (int g = 0; g < G; ++g) {
        const int k0 = g * gs;
        STEEL_PRAGMA_UNROLL
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
          cT[i] = 0;
        }
        run_k_range(k0, k0 + gs, cT);
        STEEL_PRAGMA_UNROLL
        for (uint16_t i = 0; i < cap; ++i) {
          if (!cT.is_valid_element(i)) {
            continue;
          }
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if ((!full_m && r >= live_m) || (!kq_pi8_align_n && c >= live_n)) {
            continue;
          }
          const float sa_v = kq_pi8_tg_scales
              ? tsa[r * G + g]
              : sar[size_t(r) * size_t(G) + size_t(g)];
          const float sb_v = kq_pi8_tg_scales
              ? tsb[c * G + g]
              : ld_scale(
                    sb,
                    (sb_row_base + size_t(c)) * size_t(G) + size_t(g),
                    kq_pi8_ws_dtype);
          acc[i] += float(cT[i]) * (sa_v * sb_v);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i);
          const int c = int(idx[0]);
          const int r = int(idx[1]);
          if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
            D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] = OutT(acc[i]);
          }
        }
      }
    }
  }
}

} // namespace kq_pi8

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_pi8_gemm_w8a16_nax(
    const device T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device uint8_t* sb [[buffer(2)]],
    device T* D [[buffer(3)]],
    const constant KqPi8MMParams& p [[buffer(4)]],
    threadgroup float* tsb [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int NSG = 4;
  const int2 blk = kq_pi8::block_of(tid);
  if (blk.y >= p.tiles_m) {
    return;
  }
  const int row0 = blk.y * BM;
  const int col0 = blk.x * BN;
  if (col0 >= p.N) {
    return;
  }
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const int gs = kq_pi8_grouped ? kq_pi8_gs : K;
  const int live_m = metal::min(BM, p.M - row0);
  const int live_n = metal::min(BN, p.N - col0);
  const device T* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* Bp = B + size_t(col0) * size_t(K);
  kq_pi8::gemm_w8a16_body<BM, BN, NSG, T>(
      Ap,
      Bp,
      sb,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      p.G,
      gs,
      size_t(col0),
      tsb,
      lid);
}

template <int BM, int BN, int NSG, bool ALLOW_GROUPED, typename OutT>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_gemm_w8a8_nax(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* sa [[buffer(2)]],
    const device uint8_t* sb [[buffer(3)]],
    device OutT* D [[buffer(4)]],
    const constant KqPi8MMParams& p [[buffer(5)]],
    threadgroup float* tg_scales [[threadgroup(0)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const int2 blk = kq_pi8::block_of(tid);
  if (blk.y >= p.tiles_m) {
    return;
  }
  const int row0 = blk.y * BM;
  const int col0 = blk.x * BN;
  if (col0 >= p.N) {
    return;
  }
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  int gs = K;
  if constexpr (ALLOW_GROUPED) {
    if (kq_pi8_grouped) {
      gs = kq_pi8_gs;
    }
  }
  const int live_m = metal::min(BM, p.M - row0);
  const int live_n = metal::min(BN, p.N - col0);
  const device int8_t* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* Bp = B + size_t(col0) * size_t(K);
  const device float* sar = sa + size_t(row0) * size_t(p.G);
  kq_pi8::gemm_w8a8_body<BM, BN, NSG, ALLOW_GROUPED, OutT>(
      Ap,
      Bp,
      sar,
      sb,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      p.G,
      gs,
      size_t(col0),
      tg_scales,
      lid);
}

// ---------------------------------------------------------------------------
// 5. Segmented MoE Prefill: NAX W8A8, NAX W8A16, and non-NAX ALU fallback
// ---------------------------------------------------------------------------

template <int BM, int BN, int NSG, typename OutT>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_seg_w8a8_nax(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* sa [[buffer(2)]],
    const device uint8_t* sb [[buffer(3)]],
    const device uint32_t* map [[buffer(4)]],
    const device uint32_t* counts [[buffer(5)]],
    device OutT* D [[buffer(6)]],
    const constant KqPi8SegParams& p [[buffer(7)]],
    threadgroup float* tg_scales [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const uint tile_idx = tid.y;
  if (tile_idx >= counts[0]) {
    return;
  }
  const int col0 = int(tid.x) * BN;
  if (col0 >= p.N) {
    return;
  }
  const uint e = map[3u * tile_idx];
  const int row0 = int(map[3u * tile_idx + 1u]);
  const int live_m = metal::min(BM, int(map[3u * tile_idx + 2u]));
  if (live_m <= 0) {
    return;
  }
  const int live_n = metal::min(BN, p.N - col0);
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const int gs = kq_pi8_grouped ? kq_pi8_gs : K;
  const size_t sb_row_base = size_t(e) * size_t(p.N) + size_t(col0);
  const device int8_t* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* Bp = B + sb_row_base * size_t(K);
  const device float* sar = sa + size_t(row0) * size_t(p.G);
  kq_pi8::gemm_w8a8_body<BM, BN, NSG, true, OutT>(
      Ap,
      Bp,
      sar,
      sb,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      p.G,
      gs,
      sb_row_base,
      tg_scales,
      lid);
}

template <int BM, int BN, int NSG, typename T>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_seg_w8a16_nax(
    const device T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device uint8_t* sb [[buffer(2)]],
    const device uint32_t* map [[buffer(3)]],
    const device uint32_t* counts [[buffer(4)]],
    device T* D [[buffer(5)]],
    const constant KqPi8SegParams& p [[buffer(6)]],
    threadgroup float* tsb [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const uint tile_idx = tid.y;
  if (tile_idx >= counts[0]) {
    return;
  }
  const int col0 = int(tid.x) * BN;
  if (col0 >= p.N) {
    return;
  }
  const uint e = map[3u * tile_idx];
  const int row0 = int(map[3u * tile_idx + 1u]);
  const int live_m = metal::min(BM, int(map[3u * tile_idx + 2u]));
  if (live_m <= 0) {
    return;
  }
  const int live_n = metal::min(BN, p.N - col0);
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const int gs = kq_pi8_grouped ? kq_pi8_gs : K;
  const size_t sb_row_base = size_t(e) * size_t(p.N) + size_t(col0);
  const device T* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* Bp = B + sb_row_base * size_t(K);
  kq_pi8::gemm_w8a16_body<BM, BN, NSG, T>(
      Ap,
      Bp,
      sb,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      p.G,
      gs,
      sb_row_base,
      tsb,
      lid);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_pi8_seg_alu(
    const device T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device uint8_t* sb [[buffer(2)]],
    const device uint32_t* map [[buffer(3)]],
    const device uint32_t* counts [[buffer(4)]],
    device T* D [[buffer(5)]],
    const constant KqPi8SegParams& p [[buffer(6)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint tile_idx = tid.y;
  if (tile_idx >= counts[0]) {
    return;
  }
  const int n = int(tid.x) * 4 + int(sg) * 2 + int(lane >> 4);
  if (n >= p.N) {
    return;
  }
  const int lk = int(lane & 15u);
  const uint e = map[3u * tile_idx];
  const int row0 = int(map[3u * tile_idx + 1u]);
  const int live_m = int(map[3u * tile_idx + 2u]);
  const int K = p.K;
  const int G = p.G;
  const int gs = p.gs;
  const size_t w_row = size_t(e) * size_t(p.N) + size_t(n);
  const device int8_t* wr = B + w_row * size_t(K);
  const float sc_ch =
      !kq_pi8_grouped ? kq_pi8::ld_scale(sb, w_row, kq_pi8_ws_dtype) : 1.f;

  for (int r = 0; r < live_m; ++r) {
    const device T* xr = A + size_t(row0 + r) * size_t(K);
    float acc = 0.f;
    for (int col = lk * 8; col < K; col += 128) {
      float d = kq_pi8::dot8_row(xr + col, wr + col);
      if (kq_pi8_grouped) {
        const int g = col / gs;
        d *= kq_pi8::ld_scale(
            sb, w_row * size_t(G) + size_t(g), kq_pi8_ws_dtype);
      }
      acc += d;
    }
    acc = kq_pi8::reduce16(acc);
    if (lk == 0) {
      D[size_t(row0 + r) * size_t(p.N) + size_t(n)] = T(acc * sc_ch);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Decode MoE GLU Gather (simd-ballot 16-way dedup, <=8/pass, 16B/lane)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_pi8_moe_glu(
    const device T* x [[buffer(0)]],
    const device int8_t* w_gate [[buffer(1)]],
    const device uint8_t* s_gate [[buffer(2)]],
    const device int8_t* w_up [[buffer(3)]],
    const device uint8_t* s_up [[buffer(4)]],
    const device uint32_t* indices [[buffer(5)]],
    device T* out [[buffer(6)]],
    const constant KqPi8MoeGluParams& p [[buffer(7)]],
    const device int8_t* sw_gate
    [[buffer(8), function_constant(kq_pi8_has_shexp)]],
    const device uint8_t* ss_gate
    [[buffer(9), function_constant(kq_pi8_has_shexp)]],
    const device int8_t* sw_up
    [[buffer(10), function_constant(kq_pi8_has_shexp)]],
    const device uint8_t* ss_up
    [[buffer(11), function_constant(kq_pi8_has_shexp)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int slot = int(tid.y);
  const int t = int(tid.z);
  const int K = p.K;
  const int N = p.N;
  const int k_slots = p.k_slots;
  const int out_slots = k_slots + (kq_pi8_has_shexp ? 1 : 0);
  const bool shared_slot = kq_pi8_has_shexp && slot == k_slots;

  const bool do_grp = kq_pi8_glu_grp && p.T >= 2 && p.T <= 64;

  // Group finder runs before any per-row exit so simd_ballot sees all 32 lanes.
  int cnt = 1;
  int mem[16];
  mem[0] = t * k_slots + slot;
  if (do_grp) {
    if (shared_slot) {
      if ((t & 15) != 0) {
        return;
      }
      cnt = metal::min(16, p.T - t);
    } else {
      const int pair = t * k_slots + slot;
      cnt = kq_pi8::pi8_grp_run(indices, p.T * k_slots, pair, lane, mem);
      if (cnt == 0) {
        return;
      }
    }
  }

  const int nx = kq_pi8_nx;
  const int rows_per_sg = 32 / nx;
  const int rows_per_tg = 2 * rows_per_sg;
  const int lk = int(lane & uint(nx - 1));
  const int k_stride = nx * 16;
  const int total_tiles = (N + rows_per_tg - 1) / rows_per_tg;
  const int tile0 = int(tid.x) * p.nt;
  const int tile_end = metal::min(total_tiles, tile0 + p.nt);

  const uint my_e = shared_slot ? 0u : indices[t * k_slots + slot];
  const device uint8_t* sg_ptr = shared_slot ? ss_gate : s_gate;
  const device uint8_t* su_ptr = shared_slot ? ss_up : s_up;
  const int G = shared_slot ? p.sw_G : p.G;
  const int gs = shared_slot ? p.sw_gs : p.gs;
  const int wdt = shared_slot ? kq_pi8_sw_dtype : kq_pi8_ws_dtype;
  const bool is_grp = shared_slot ? kq_pi8_sw_grouped : kq_pi8_grouped;

  for (int tile = tile0; tile < tile_end; ++tile) {
    const int n =
        tile * rows_per_tg + int(sg) * rows_per_sg + int(lane / uint(nx));
    if (n >= N) {
      continue;
    }
    const size_t s_row =
        shared_slot ? size_t(n) : (size_t(my_e) * size_t(N) + size_t(n));
    const device int8_t* wg =
        (shared_slot ? sw_gate : w_gate) + s_row * size_t(K);
    const device int8_t* wu = (shared_slot ? sw_up : w_up) + s_row * size_t(K);
    const float sg_ch = !is_grp ? kq_pi8::ld_scale(sg_ptr, s_row, wdt) : 1.f;
    const float su_ch = !is_grp ? kq_pi8::ld_scale(su_ptr, s_row, wdt) : 1.f;

    // Fast 1-token path when kq_pi8_glu_grp is false (T=1..4): dead-code
    // eliminates all multi-row grouping state so register count stays minimal.
    if (!kq_pi8_glu_grp) {
      const device T* x0 = x + size_t(t) * size_t(K);
      float ag = 0.f, au = 0.f;
      for (int col = lk * 16; col < K; col += k_stride) {
        const float4 xv0 = kq_ld4(x0 + col);
        const float4 xv1 = kq_ld4(x0 + col + 4);
        const float4 xv2 = kq_ld4(x0 + col + 8);
        const float4 xv3 = kq_ld4(x0 + col + 12);
        float dg = metal::dot(xv0, float4(*(const device char4*)(wg + col))) +
            metal::dot(xv1, float4(*(const device char4*)(wg + col + 4))) +
            metal::dot(xv2, float4(*(const device char4*)(wg + col + 8))) +
            metal::dot(xv3, float4(*(const device char4*)(wg + col + 12)));
        float du = metal::dot(xv0, float4(*(const device char4*)(wu + col))) +
            metal::dot(xv1, float4(*(const device char4*)(wu + col + 4))) +
            metal::dot(xv2, float4(*(const device char4*)(wu + col + 8))) +
            metal::dot(xv3, float4(*(const device char4*)(wu + col + 12)));
        if (is_grp) {
          const size_t si = s_row * size_t(G) + size_t(col / gs);
          dg *= kq_pi8::ld_scale(sg_ptr, si, wdt);
          du *= kq_pi8::ld_scale(su_ptr, si, wdt);
        }
        ag += dg;
        au += du;
      }
      ag = kq_pi8::reduce_nx(ag) * sg_ch;
      au = kq_pi8::reduce_nx(au) * su_ch;
      if (lk == 0) {
        out[(size_t(t) * size_t(out_slots) + size_t(slot)) * size_t(N) +
            size_t(n)] = T(kq_pi8::act_glu(ag, au));
      }
      continue;
    }

    auto store_glu = [&](size_t o, float gv, float uv) {
      gv = kq_pi8::reduce_nx(gv) * sg_ch;
      uv = kq_pi8::reduce_nx(uv) * su_ch;
      if (lk == 0) {
        out[o] = T(kq_pi8::act_glu(gv, uv));
      }
    };

    // Process up to 4 members per pass (or 8 for hot experts) with
    // register-only paths for qc <= 4 so Metal never spills thread-private
    // arrays.
    for (int q0 = 0; q0 < cnt;) {
      const int rem = cnt - q0;
      if (rem <= 4) {
        const int qc = rem;
        int r0, r1, r2, r3;
        size_t o0, o1, o2, o3;
        if (shared_slot) {
          r0 = t + q0;
          r1 = qc > 1 ? r0 + 1 : r0;
          r2 = qc > 2 ? r0 + 2 : r0;
          r3 = qc > 3 ? r0 + 3 : r0;
          o0 = (size_t(r0) * size_t(out_slots) + size_t(k_slots)) * size_t(N) +
              size_t(n);
          o1 = (size_t(r1) * size_t(out_slots) + size_t(k_slots)) * size_t(N) +
              size_t(n);
          o2 = (size_t(r2) * size_t(out_slots) + size_t(k_slots)) * size_t(N) +
              size_t(n);
          o3 = (size_t(r3) * size_t(out_slots) + size_t(k_slots)) * size_t(N) +
              size_t(n);
        } else {
          const int m0 = mem[q0];
          const int m1 = qc > 1 ? mem[q0 + 1] : m0;
          const int m2 = qc > 2 ? mem[q0 + 2] : m0;
          const int m3 = qc > 3 ? mem[q0 + 3] : m0;
          r0 = m0 / k_slots;
          r1 = m1 / k_slots;
          r2 = m2 / k_slots;
          r3 = m3 / k_slots;
          o0 = (size_t(r0) * size_t(out_slots) + size_t(m0 - r0 * k_slots)) *
                  size_t(N) +
              size_t(n);
          o1 = (size_t(r1) * size_t(out_slots) + size_t(m1 - r1 * k_slots)) *
                  size_t(N) +
              size_t(n);
          o2 = (size_t(r2) * size_t(out_slots) + size_t(m2 - r2 * k_slots)) *
                  size_t(N) +
              size_t(n);
          o3 = (size_t(r3) * size_t(out_slots) + size_t(m3 - r3 * k_slots)) *
                  size_t(N) +
              size_t(n);
        }
        const device T* x0 = x + size_t(r0) * size_t(K);
        if (qc == 1) {
          float ag = 0.f, au = 0.f;
          for (int col = lk * 16; col < K; col += k_stride) {
            const float4 xv0 = kq_ld4(x0 + col);
            const float4 xv1 = kq_ld4(x0 + col + 4);
            const float4 xv2 = kq_ld4(x0 + col + 8);
            const float4 xv3 = kq_ld4(x0 + col + 12);
            float dg =
                metal::dot(xv0, float4(*(const device char4*)(wg + col))) +
                metal::dot(xv1, float4(*(const device char4*)(wg + col + 4))) +
                metal::dot(xv2, float4(*(const device char4*)(wg + col + 8))) +
                metal::dot(xv3, float4(*(const device char4*)(wg + col + 12)));
            float du =
                metal::dot(xv0, float4(*(const device char4*)(wu + col))) +
                metal::dot(xv1, float4(*(const device char4*)(wu + col + 4))) +
                metal::dot(xv2, float4(*(const device char4*)(wu + col + 8))) +
                metal::dot(xv3, float4(*(const device char4*)(wu + col + 12)));
            if (is_grp) {
              const size_t si = s_row * size_t(G) + size_t(col / gs);
              dg *= kq_pi8::ld_scale(sg_ptr, si, wdt);
              du *= kq_pi8::ld_scale(su_ptr, si, wdt);
            }
            ag += dg;
            au += du;
          }
          store_glu(o0, ag, au);
          q0 += qc;
          continue;
        }
        const device T* x1 = x + size_t(r1) * size_t(K);
        if (qc == 2) {
          float2 ag = float2(0.f);
          float2 au = float2(0.f);
          for (int col = lk * 16; col < K; col += k_stride) {
            const float4 wg0 = float4(*(const device char4*)(wg + col));
            const float4 wg1 = float4(*(const device char4*)(wg + col + 4));
            const float4 wg2 = float4(*(const device char4*)(wg + col + 8));
            const float4 wg3 = float4(*(const device char4*)(wg + col + 12));
            const float4 wu0 = float4(*(const device char4*)(wu + col));
            const float4 wu1 = float4(*(const device char4*)(wu + col + 4));
            const float4 wu2 = float4(*(const device char4*)(wu + col + 8));
            const float4 wu3 = float4(*(const device char4*)(wu + col + 12));
            float scg = 1.f, scu = 1.f;
            if (is_grp) {
              const size_t si = s_row * size_t(G) + size_t(col / gs);
              scg = kq_pi8::ld_scale(sg_ptr, si, wdt);
              scu = kq_pi8::ld_scale(su_ptr, si, wdt);
            }
            auto step = [&](const device T* xr) -> float2 {
              const float4 xv0 = kq_ld4(xr + col);
              const float4 xv1 = kq_ld4(xr + col + 4);
              const float4 xv2 = kq_ld4(xr + col + 8);
              const float4 xv3 = kq_ld4(xr + col + 12);
              return float2(
                  (metal::dot(xv0, wg0) + metal::dot(xv1, wg1) +
                   metal::dot(xv2, wg2) + metal::dot(xv3, wg3)) *
                      scg,
                  (metal::dot(xv0, wu0) + metal::dot(xv1, wu1) +
                   metal::dot(xv2, wu2) + metal::dot(xv3, wu3)) *
                      scu);
            };
            const float2 s0 = step(x0);
            const float2 s1 = step(x1);
            ag += float2(s0.x, s1.x);
            au += float2(s0.y, s1.y);
          }
          store_glu(o0, ag.x, au.x);
          store_glu(o1, ag.y, au.y);
          q0 += qc;
          continue;
        }
        const device T* x2 = x + size_t(r2) * size_t(K);
        const device T* x3 = x + size_t(r3) * size_t(K);
        float4 ag = float4(0.f);
        float4 au = float4(0.f);
        for (int col = lk * 16; col < K; col += k_stride) {
          const float4 wg0 = float4(*(const device char4*)(wg + col));
          const float4 wg1 = float4(*(const device char4*)(wg + col + 4));
          const float4 wg2 = float4(*(const device char4*)(wg + col + 8));
          const float4 wg3 = float4(*(const device char4*)(wg + col + 12));
          const float4 wu0 = float4(*(const device char4*)(wu + col));
          const float4 wu1 = float4(*(const device char4*)(wu + col + 4));
          const float4 wu2 = float4(*(const device char4*)(wu + col + 8));
          const float4 wu3 = float4(*(const device char4*)(wu + col + 12));
          float scg = 1.f, scu = 1.f;
          if (is_grp) {
            const size_t si = s_row * size_t(G) + size_t(col / gs);
            scg = kq_pi8::ld_scale(sg_ptr, si, wdt);
            scu = kq_pi8::ld_scale(su_ptr, si, wdt);
          }
          auto step = [&](const device T* xr) -> float2 {
            const float4 xv0 = kq_ld4(xr + col);
            const float4 xv1 = kq_ld4(xr + col + 4);
            const float4 xv2 = kq_ld4(xr + col + 8);
            const float4 xv3 = kq_ld4(xr + col + 12);
            return float2(
                (metal::dot(xv0, wg0) + metal::dot(xv1, wg1) +
                 metal::dot(xv2, wg2) + metal::dot(xv3, wg3)) *
                    scg,
                (metal::dot(xv0, wu0) + metal::dot(xv1, wu1) +
                 metal::dot(xv2, wu2) + metal::dot(xv3, wu3)) *
                    scu);
          };
          const float2 s0 = step(x0);
          const float2 s1 = step(x1);
          const float2 s2 = step(x2);
          const float2 s3 = step(x3);
          ag += float4(s0.x, s1.x, s2.x, s3.x);
          au += float4(s0.y, s1.y, s2.y, s3.y);
        }
        store_glu(o0, ag.x, au.x);
        store_glu(o1, ag.y, au.y);
        store_glu(o2, ag.z, au.z);
        if (qc > 3) {
          store_glu(o3, ag.w, au.w);
        }
        q0 += qc;
        continue;
      }

      const int qc = metal::min(8, rem);
      float4 ag0 = float4(0.f), ag1 = float4(0.f);
      float4 au0 = float4(0.f), au1 = float4(0.f);
      const int r0 = shared_slot ? (t + q0 + 0) : (mem[q0 + 0] / k_slots);
      const int r1 = shared_slot ? (t + q0 + 1) : (mem[q0 + 1] / k_slots);
      const int r2 = shared_slot ? (t + q0 + 2) : (mem[q0 + 2] / k_slots);
      const int r3 = shared_slot ? (t + q0 + 3) : (mem[q0 + 3] / k_slots);
      const int r4 = shared_slot ? (t + q0 + 4) : (mem[q0 + 4] / k_slots);
      const int r5 =
          qc > 5 ? (shared_slot ? (t + q0 + 5) : (mem[q0 + 5] / k_slots)) : r0;
      const int r6 =
          qc > 6 ? (shared_slot ? (t + q0 + 6) : (mem[q0 + 6] / k_slots)) : r0;
      const int r7 =
          qc > 7 ? (shared_slot ? (t + q0 + 7) : (mem[q0 + 7] / k_slots)) : r0;
      for (int col = lk * 16; col < K; col += k_stride) {
        const float4 wg0 = float4(*(const device char4*)(wg + col));
        const float4 wg1 = float4(*(const device char4*)(wg + col + 4));
        const float4 wg2 = float4(*(const device char4*)(wg + col + 8));
        const float4 wg3 = float4(*(const device char4*)(wg + col + 12));
        const float4 wu0 = float4(*(const device char4*)(wu + col));
        const float4 wu1 = float4(*(const device char4*)(wu + col + 4));
        const float4 wu2 = float4(*(const device char4*)(wu + col + 8));
        const float4 wu3 = float4(*(const device char4*)(wu + col + 12));
        float scg = 1.f, scu = 1.f;
        if (is_grp) {
          const size_t si = s_row * size_t(G) + size_t(col / gs);
          scg = kq_pi8::ld_scale(sg_ptr, si, wdt);
          scu = kq_pi8::ld_scale(su_ptr, si, wdt);
        }
        auto step = [&](int rr) -> float2 {
          const device T* xr = x + size_t(rr) * size_t(K) + col;
          const float4 xv0 = kq_ld4(xr);
          const float4 xv1 = kq_ld4(xr + 4);
          const float4 xv2 = kq_ld4(xr + 8);
          const float4 xv3 = kq_ld4(xr + 12);
          return float2(
              (metal::dot(xv0, wg0) + metal::dot(xv1, wg1) +
               metal::dot(xv2, wg2) + metal::dot(xv3, wg3)) *
                  scg,
              (metal::dot(xv0, wu0) + metal::dot(xv1, wu1) +
               metal::dot(xv2, wu2) + metal::dot(xv3, wu3)) *
                  scu);
        };
        const float2 s0 = step(r0), s1 = step(r1), s2 = step(r2), s3 = step(r3);
        const float2 s4 = step(r4), s5 = step(r5), s6 = step(r6), s7 = step(r7);
        ag0 += float4(s0.x, s1.x, s2.x, s3.x);
        au0 += float4(s0.y, s1.y, s2.y, s3.y);
        ag1 += float4(s4.x, s5.x, s6.x, s7.x);
        au1 += float4(s4.y, s5.y, s6.y, s7.y);
      }
      auto out_off = [&](int idx) -> size_t {
        if (shared_slot) {
          return (size_t(t + q0 + idx) * size_t(out_slots) + size_t(k_slots)) *
              size_t(N) +
              size_t(n);
        }
        const int m = mem[q0 + idx];
        const int r = m / k_slots;
        return (size_t(r) * size_t(out_slots) + size_t(m - r * k_slots)) *
            size_t(N) +
            size_t(n);
      };
      store_glu(out_off(0), ag0.x, au0.x);
      store_glu(out_off(1), ag0.y, au0.y);
      store_glu(out_off(2), ag0.z, au0.z);
      store_glu(out_off(3), ag0.w, au0.w);
      store_glu(out_off(4), ag1.x, au1.x);
      if (qc > 5)
        store_glu(out_off(5), ag1.y, au1.y);
      if (qc > 6)
        store_glu(out_off(6), ag1.z, au1.z);
      if (qc > 7)
        store_glu(out_off(7), ag1.w, au1.w);
      q0 += qc;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Decode MoE Down Gather + Score Mix (nx=32 fine 2/TG, nx=8 coarse 8/TG)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_pi8_gather_qmv_mix(
    const device T* h [[buffer(0)]],
    const device int8_t* w_down [[buffer(1)]],
    const device uint8_t* s_down [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant KqPi8MixParams& p [[buffer(6)]],
    const device int8_t* sw_down
    [[buffer(7), function_constant(kq_pi8_has_shexp)]],
    const device uint8_t* ss_down
    [[buffer(8), function_constant(kq_pi8_has_shexp)]],
    const device T* shexp_pre
    [[buffer(9), function_constant(kq_pi8_has_shexp_pre)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = int(tid.y);
  const int K = p.K;
  const int N = p.N;
  const int k_slots = p.k_slots;
  const int h_slots = p.h_slots;
  const int G = p.G;
  const int gs = p.gs;

  // Coarse form (kq_pi8_nx == 8): 32 lanes/row, 4 rows/SG (8 rows/TG), sharing
  // h loads across 4 adjacent output rows (mirrors kq_q8_0_gather_qmv_mix).
  if (kq_pi8_nx == 8) {
    const int n0 = int(tid.x) * 8 + int(sg) * 4;
    if (n0 >= N) {
      return;
    }
    const int live = metal::min(4, N - n0);
    const bool fast16 = (K & 511) == 0;
    float4 total = float4(0.f);
    for (int s = 0; s < k_slots; ++s) {
      const uint e = indices[size_t(t) * size_t(k_slots) + size_t(s)];
      const float sc = scores[size_t(t) * size_t(p.score_stride) + size_t(s)];
      const size_t w_base = size_t(e) * size_t(N) + size_t(n0);
      const device int8_t* wd0 = w_down + w_base * size_t(K);
      const device int8_t* wd1 = live > 1 ? wd0 + size_t(K) : wd0;
      const device int8_t* wd2 = live > 2 ? wd1 + size_t(K) : wd0;
      const device int8_t* wd3 = live > 3 ? wd2 + size_t(K) : wd0;
      const device T* hr =
          h + (size_t(t) * size_t(h_slots) + size_t(s)) * size_t(K);
      float4 acc = float4(0.f);
      if (fast16) {
        for (int col = int(lane) * 16; col < K; col += 512) {
          const float4 x0 = kq_ld4(hr + col);
          const float4 x1 = kq_ld4(hr + col + 4);
          const float4 x2 = kq_ld4(hr + col + 8);
          const float4 x3 = kq_ld4(hr + col + 12);
          auto d16 = [&](const device int8_t* wr) {
            return metal::dot(x0, float4(*(const device char4*)(wr + col))) +
                metal::dot(x1, float4(*(const device char4*)(wr + col + 4))) +
                metal::dot(x2, float4(*(const device char4*)(wr + col + 8))) +
                metal::dot(x3, float4(*(const device char4*)(wr + col + 12)));
          };
          float d0 = d16(wd0);
          float d1 = live > 1 ? d16(wd1) : 0.f;
          float d2 = live > 2 ? d16(wd2) : 0.f;
          float d3 = live > 3 ? d16(wd3) : 0.f;
          if (kq_pi8_grouped) {
            const size_t g = size_t(col / gs);
            d0 *= kq_pi8::ld_scale(
                s_down, w_base * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 1)
              d1 *= kq_pi8::ld_scale(
                  s_down, (w_base + 1) * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 2)
              d2 *= kq_pi8::ld_scale(
                  s_down, (w_base + 2) * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 3)
              d3 *= kq_pi8::ld_scale(
                  s_down, (w_base + 3) * size_t(G) + g, kq_pi8_ws_dtype);
          }
          acc += float4(d0, d1, d2, d3);
        }
      } else {
        for (int col = int(lane) * 8; col < K; col += 256) {
          const float4 x0 = kq_ld4(hr + col);
          const float4 x1 = kq_ld4(hr + col + 4);
          auto d8 = [&](const device int8_t* wr) {
            return metal::dot(x0, float4(*(const device char4*)(wr + col))) +
                metal::dot(x1, float4(*(const device char4*)(wr + col + 4)));
          };
          float d0 = d8(wd0);
          float d1 = live > 1 ? d8(wd1) : 0.f;
          float d2 = live > 2 ? d8(wd2) : 0.f;
          float d3 = live > 3 ? d8(wd3) : 0.f;
          if (kq_pi8_grouped) {
            const size_t g = size_t(col / gs);
            d0 *= kq_pi8::ld_scale(
                s_down, w_base * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 1)
              d1 *= kq_pi8::ld_scale(
                  s_down, (w_base + 1) * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 2)
              d2 *= kq_pi8::ld_scale(
                  s_down, (w_base + 2) * size_t(G) + g, kq_pi8_ws_dtype);
            if (live > 3)
              d3 *= kq_pi8::ld_scale(
                  s_down, (w_base + 3) * size_t(G) + g, kq_pi8_ws_dtype);
          }
          acc += float4(d0, d1, d2, d3);
        }
      }
      if (!kq_pi8_grouped) {
        acc.x *= kq_pi8::ld_scale(s_down, w_base, kq_pi8_ws_dtype);
        if (live > 1)
          acc.y *= kq_pi8::ld_scale(s_down, w_base + 1, kq_pi8_ws_dtype);
        if (live > 2)
          acc.z *= kq_pi8::ld_scale(s_down, w_base + 2, kq_pi8_ws_dtype);
        if (live > 3)
          acc.w *= kq_pi8::ld_scale(s_down, w_base + 3, kq_pi8_ws_dtype);
      }
      total += acc * sc;
    }
    if (kq_pi8_has_shexp) {
      const float sc = p.score_stride > k_slots
          ? scores[size_t(t) * size_t(p.score_stride) + size_t(k_slots)]
          : 1.f;
      const size_t w_base = size_t(n0);
      const device int8_t* wd0 = sw_down + w_base * size_t(K);
      const device int8_t* wd1 = live > 1 ? wd0 + size_t(K) : wd0;
      const device int8_t* wd2 = live > 2 ? wd1 + size_t(K) : wd0;
      const device int8_t* wd3 = live > 3 ? wd2 + size_t(K) : wd0;
      const device T* hr =
          h + (size_t(t) * size_t(h_slots) + size_t(k_slots)) * size_t(K);
      float4 acc = float4(0.f);
      if (fast16) {
        for (int col = int(lane) * 16; col < K; col += 512) {
          const float4 x0 = kq_ld4(hr + col);
          const float4 x1 = kq_ld4(hr + col + 4);
          const float4 x2 = kq_ld4(hr + col + 8);
          const float4 x3 = kq_ld4(hr + col + 12);
          auto d16 = [&](const device int8_t* wr) {
            return metal::dot(x0, float4(*(const device char4*)(wr + col))) +
                metal::dot(x1, float4(*(const device char4*)(wr + col + 4))) +
                metal::dot(x2, float4(*(const device char4*)(wr + col + 8))) +
                metal::dot(x3, float4(*(const device char4*)(wr + col + 12)));
          };
          float d0 = d16(wd0);
          float d1 = live > 1 ? d16(wd1) : 0.f;
          float d2 = live > 2 ? d16(wd2) : 0.f;
          float d3 = live > 3 ? d16(wd3) : 0.f;
          if (kq_pi8_sw_grouped) {
            const size_t g = size_t(col / p.sw_gs);
            d0 *= kq_pi8::ld_scale(
                ss_down, w_base * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 1)
              d1 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 1) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 2)
              d2 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 2) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 3)
              d3 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 3) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
          }
          acc += float4(d0, d1, d2, d3);
        }
      } else {
        for (int col = int(lane) * 8; col < K; col += 256) {
          const float4 x0 = kq_ld4(hr + col);
          const float4 x1 = kq_ld4(hr + col + 4);
          auto d8 = [&](const device int8_t* wr) {
            return metal::dot(x0, float4(*(const device char4*)(wr + col))) +
                metal::dot(x1, float4(*(const device char4*)(wr + col + 4)));
          };
          float d0 = d8(wd0);
          float d1 = live > 1 ? d8(wd1) : 0.f;
          float d2 = live > 2 ? d8(wd2) : 0.f;
          float d3 = live > 3 ? d8(wd3) : 0.f;
          if (kq_pi8_sw_grouped) {
            const size_t g = size_t(col / p.sw_gs);
            d0 *= kq_pi8::ld_scale(
                ss_down, w_base * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 1)
              d1 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 1) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 2)
              d2 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 2) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
            if (live > 3)
              d3 *= kq_pi8::ld_scale(
                  ss_down, (w_base + 3) * size_t(p.sw_G) + g, kq_pi8_sw_dtype);
          }
          acc += float4(d0, d1, d2, d3);
        }
      }
      if (!kq_pi8_sw_grouped) {
        acc.x *= kq_pi8::ld_scale(ss_down, w_base, kq_pi8_sw_dtype);
        if (live > 1)
          acc.y *= kq_pi8::ld_scale(ss_down, w_base + 1, kq_pi8_sw_dtype);
        if (live > 2)
          acc.z *= kq_pi8::ld_scale(ss_down, w_base + 2, kq_pi8_sw_dtype);
        if (live > 3)
          acc.w *= kq_pi8::ld_scale(ss_down, w_base + 3, kq_pi8_sw_dtype);
      }
      total += acc * sc;
    }
    const float s0 = metal::simd_sum(total.x);
    const float s1 = live > 1 ? metal::simd_sum(total.y) : 0.f;
    const float s2 = live > 2 ? metal::simd_sum(total.z) : 0.f;
    const float s3 = live > 3 ? metal::simd_sum(total.w) : 0.f;
    if (lane == 0) {
      const size_t ob = size_t(t) * size_t(N) + size_t(n0);
      auto wr = [&](int r, float v) {
        if (kq_pi8_has_shexp_pre) {
          v += float(shexp_pre[ob + size_t(r)]);
        }
        out[ob + size_t(r)] = T(v);
      };
      wr(0, s0);
      if (live > 1)
        wr(1, s1);
      if (live > 2)
        wr(2, s2);
      if (live > 3)
        wr(3, s3);
    }
    return;
  }

  // Fine form (kq_pi8_nx == 32 or 16): 1 or 2 rows/SG.
  const int nx = kq_pi8_nx;
  const int rows_per_sg = 32 / nx;
  const int rows_per_tg = 2 * rows_per_sg;
  const int n =
      int(tid.x) * rows_per_tg + int(sg) * rows_per_sg + int(lane / uint(nx));
  if (n >= N) {
    return;
  }
  const int lk = int(lane & uint(nx - 1));
  const int k_stride = nx * 8;
  const bool fast16 = (nx == 32) && ((K & 511) == 0);

  float total = 0.f;
  for (int s = 0; s < k_slots; ++s) {
    const uint e = indices[size_t(t) * size_t(k_slots) + size_t(s)];
    const float sc = scores[size_t(t) * size_t(p.score_stride) + size_t(s)];
    const size_t w_row = size_t(e) * size_t(N) + size_t(n);
    const device int8_t* wd = w_down + w_row * size_t(K);
    const device T* hr =
        h + (size_t(t) * size_t(h_slots) + size_t(s)) * size_t(K);
    float acc = 0.f;
    if (fast16) {
      for (int col = lk * 16; col < K; col += 512) {
        float d = kq_pi8::dot16_row(hr + col, wd + col);
        if (kq_pi8_grouped) {
          d *= kq_pi8::ld_scale(
              s_down, w_row * size_t(G) + size_t(col / gs), kq_pi8_ws_dtype);
        }
        acc += d;
      }
    } else {
      for (int col = lk * 8; col < K; col += k_stride) {
        float d = kq_pi8::dot8_row(hr + col, wd + col);
        if (kq_pi8_grouped) {
          d *= kq_pi8::ld_scale(
              s_down, w_row * size_t(G) + size_t(col / gs), kq_pi8_ws_dtype);
        }
        acc += d;
      }
    }
    if (!kq_pi8_grouped) {
      acc *= kq_pi8::ld_scale(s_down, w_row, kq_pi8_ws_dtype);
    }
    total += acc * sc;
  }

  if (kq_pi8_has_shexp) {
    const float sc = p.score_stride > k_slots
        ? scores[size_t(t) * size_t(p.score_stride) + size_t(k_slots)]
        : 1.f;
    const device int8_t* wd = sw_down + size_t(n) * size_t(K);
    const device T* hr =
        h + (size_t(t) * size_t(h_slots) + size_t(k_slots)) * size_t(K);
    float acc = 0.f;
    if (fast16) {
      for (int col = lk * 16; col < K; col += 512) {
        float d = kq_pi8::dot16_row(hr + col, wd + col);
        if (kq_pi8_sw_grouped) {
          d *= kq_pi8::ld_scale(
              ss_down,
              size_t(n) * size_t(p.sw_G) + size_t(col / p.sw_gs),
              kq_pi8_sw_dtype);
        }
        acc += d;
      }
    } else {
      for (int col = lk * 8; col < K; col += k_stride) {
        float d = kq_pi8::dot8_row(hr + col, wd + col);
        if (kq_pi8_sw_grouped) {
          d *= kq_pi8::ld_scale(
              ss_down,
              size_t(n) * size_t(p.sw_G) + size_t(col / p.sw_gs),
              kq_pi8_sw_dtype);
        }
        acc += d;
      }
    }
    if (!kq_pi8_sw_grouped) {
      acc *= kq_pi8::ld_scale(ss_down, size_t(n), kq_pi8_sw_dtype);
    }
    total += acc * sc;
  }

  total = kq_pi8::reduce_nx(total);
  if (lk == 0) {
    if (kq_pi8_has_shexp_pre) {
      total += float(shexp_pre[size_t(t) * size_t(N) + size_t(n)]);
    }
    out[size_t(t) * size_t(N) + size_t(n)] = T(total);
  }
}

// ---------------------------------------------------------------------------
// 8. Grouped 16-way MoE Down Gather (simd-ballot, NT tiles/TG, <=8/pass,
// 16B/lane)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_pi8_gather_qmv_grp(
    const device T* h [[buffer(0)]],
    const device int8_t* w_down [[buffer(1)]],
    const device uint8_t* s_down [[buffer(2)]],
    const device uint32_t* indices [[buffer(3)]],
    device float* part [[buffer(4)]],
    const constant KqPi8MixParams& p [[buffer(5)]],
    const device int8_t* sw_down
    [[buffer(6), function_constant(kq_pi8_has_shexp)]],
    const device uint8_t* ss_down
    [[buffer(7), function_constant(kq_pi8_has_shexp)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int slot = int(tid.y);
  const int t = int(tid.z);
  const int K = p.K;
  const int N = p.N;
  const int k_slots = p.k_slots;
  const int h_slots = p.h_slots;
  const int part_slots = k_slots + (kq_pi8_has_shexp ? 1 : 0);
  const bool shared_slot = kq_pi8_has_shexp && slot == k_slots;

  int cnt = 1;
  int mem[16];
  mem[0] = t * k_slots + slot;
  if (shared_slot) {
    if (p.T >= 2 && p.T <= 64) {
      if ((t & 15) != 0) {
        return;
      }
      cnt = metal::min(16, p.T - t);
    }
  } else {
    const int pair = t * k_slots + slot;
    if (p.T >= 2 && p.T <= 64) {
      cnt = kq_pi8::pi8_grp_run(indices, p.T * k_slots, pair, lane, mem);
      if (cnt == 0) {
        return;
      }
    } else {
      mem[0] = pair;
    }
  }

  const int nx = kq_pi8_nx;
  const int rows_per_sg = 32 / nx;
  const int rows_per_tg = 2 * rows_per_sg;
  const int lk = int(lane & uint(nx - 1));
  const int k_stride = nx * 16;
  const int total_tiles = (N + rows_per_tg - 1) / rows_per_tg;
  const int tile0 = int(tid.x) * p.nt;
  const int tile_end = metal::min(total_tiles, tile0 + p.nt);

  const uint my_e = shared_slot ? 0u : indices[t * k_slots + slot];
  const device uint8_t* sd_ptr = shared_slot ? ss_down : s_down;
  const int G = shared_slot ? p.sw_G : p.G;
  const int gs = shared_slot ? p.sw_gs : p.gs;
  const int wdt = shared_slot ? kq_pi8_sw_dtype : kq_pi8_ws_dtype;
  const bool is_grp = shared_slot ? kq_pi8_sw_grouped : kq_pi8_grouped;

  for (int tile = tile0; tile < tile_end; ++tile) {
    const int n =
        tile * rows_per_tg + int(sg) * rows_per_sg + int(lane / uint(nx));
    if (n >= N) {
      continue;
    }
    const size_t w_row =
        shared_slot ? size_t(n) : (size_t(my_e) * size_t(N) + size_t(n));
    const device int8_t* wd =
        (shared_slot ? sw_down : w_down) + w_row * size_t(K);
    const float sc_ch = !is_grp ? kq_pi8::ld_scale(sd_ptr, w_row, wdt) : 1.f;

    auto store_dn = [&](size_t pb, float v) {
      v = kq_pi8::reduce_nx(v) * sc_ch;
      if (lk == 0) {
        part[pb] = v;
      }
    };

    auto pair_hb = [&](int q_idx) -> size_t {
      if (shared_slot) {
        return (size_t(t + q_idx) * size_t(h_slots) + size_t(k_slots)) *
            size_t(K);
      }
      const int m = mem[q_idx];
      const int pt = m / k_slots;
      return (size_t(pt) * size_t(h_slots) + size_t(m - pt * k_slots)) *
          size_t(K);
    };
    auto pair_pb = [&](int q_idx) -> size_t {
      if (shared_slot) {
        return (size_t(t + q_idx) * size_t(part_slots) + size_t(k_slots)) *
            size_t(N) +
            size_t(n);
      }
      const int m = mem[q_idx];
      const int pt = m / k_slots;
      return (size_t(pt) * size_t(part_slots) + size_t(m - pt * k_slots)) *
          size_t(N) +
          size_t(n);
    };

    // Register-only passes (no thread-private array spills): 1, 2, 3..4,
    // or 5..8.
    for (int q0 = 0; q0 < cnt;) {
      const int rem = cnt - q0;
      if (rem == 1) {
        const device T* h0 = h + pair_hb(q0);
        float acc = 0.f;
        for (int col = lk * 16; col < K; col += k_stride) {
          float d = kq_pi8::dot16_row(h0 + col, wd + col);
          if (is_grp) {
            d *= kq_pi8::ld_scale(
                sd_ptr, w_row * size_t(G) + size_t(col / gs), wdt);
          }
          acc += d;
        }
        store_dn(pair_pb(q0), acc);
        q0 += 1;
        continue;
      }

      if (rem == 2) {
        const device T* h0 = h + pair_hb(q0);
        const device T* h1 = h + pair_hb(q0 + 1);
        float2 acc = float2(0.f);
        for (int col = lk * 16; col < K; col += k_stride) {
          const float4 w0 = float4(*(const device char4*)(wd + col));
          const float4 w1 = float4(*(const device char4*)(wd + col + 4));
          const float4 w2 = float4(*(const device char4*)(wd + col + 8));
          const float4 w3 = float4(*(const device char4*)(wd + col + 12));
          const float sc = is_grp
              ? kq_pi8::ld_scale(
                    sd_ptr, w_row * size_t(G) + size_t(col / gs), wdt)
              : 1.f;
          auto dotw = [&](const device T* hr) {
            return (metal::dot(kq_ld4(hr + col), w0) +
                    metal::dot(kq_ld4(hr + col + 4), w1) +
                    metal::dot(kq_ld4(hr + col + 8), w2) +
                    metal::dot(kq_ld4(hr + col + 12), w3)) *
                sc;
          };
          acc += float2(dotw(h0), dotw(h1));
        }
        store_dn(pair_pb(q0), acc.x);
        store_dn(pair_pb(q0 + 1), acc.y);
        q0 += 2;
        continue;
      }

      if (rem <= 4) {
        const device T* h0 = h + pair_hb(q0);
        const device T* h1 = h + pair_hb(q0 + 1);
        const device T* h2 = h + pair_hb(q0 + 2);
        const device T* h3 = h + pair_hb(rem > 3 ? q0 + 3 : q0);
        float4 acc = float4(0.f);
        for (int col = lk * 16; col < K; col += k_stride) {
          const float4 w0 = float4(*(const device char4*)(wd + col));
          const float4 w1 = float4(*(const device char4*)(wd + col + 4));
          const float4 w2 = float4(*(const device char4*)(wd + col + 8));
          const float4 w3 = float4(*(const device char4*)(wd + col + 12));
          const float sc = is_grp
              ? kq_pi8::ld_scale(
                    sd_ptr, w_row * size_t(G) + size_t(col / gs), wdt)
              : 1.f;
          auto dotw = [&](const device T* hr) {
            return (metal::dot(kq_ld4(hr + col), w0) +
                    metal::dot(kq_ld4(hr + col + 4), w1) +
                    metal::dot(kq_ld4(hr + col + 8), w2) +
                    metal::dot(kq_ld4(hr + col + 12), w3)) *
                sc;
          };
          acc += float4(dotw(h0), dotw(h1), dotw(h2), dotw(h3));
        }
        store_dn(pair_pb(q0), acc.x);
        store_dn(pair_pb(q0 + 1), acc.y);
        store_dn(pair_pb(q0 + 2), acc.z);
        if (rem > 3) {
          store_dn(pair_pb(q0 + 3), acc.w);
        }
        q0 += rem;
        continue;
      }

      const int qc = metal::min(8, rem);
      const device T* h0 = h + pair_hb(q0);
      const device T* h1 = h + pair_hb(q0 + 1);
      const device T* h2 = h + pair_hb(q0 + 2);
      const device T* h3 = h + pair_hb(q0 + 3);
      const device T* h4 = h + pair_hb(q0 + 4);
      const device T* h5 = h + pair_hb(qc > 5 ? q0 + 5 : q0);
      const device T* h6 = h + pair_hb(qc > 6 ? q0 + 6 : q0);
      const device T* h7 = h + pair_hb(qc > 7 ? q0 + 7 : q0);
      float4 acc0 = float4(0.f);
      float4 acc1 = float4(0.f);
      for (int col = lk * 16; col < K; col += k_stride) {
        const float4 w0 = float4(*(const device char4*)(wd + col));
        const float4 w1 = float4(*(const device char4*)(wd + col + 4));
        const float4 w2 = float4(*(const device char4*)(wd + col + 8));
        const float4 w3 = float4(*(const device char4*)(wd + col + 12));
        const float sc = is_grp
            ? kq_pi8::ld_scale(
                  sd_ptr, w_row * size_t(G) + size_t(col / gs), wdt)
            : 1.f;
        auto dotw = [&](const device T* hr) {
          return (metal::dot(kq_ld4(hr + col), w0) +
                  metal::dot(kq_ld4(hr + col + 4), w1) +
                  metal::dot(kq_ld4(hr + col + 8), w2) +
                  metal::dot(kq_ld4(hr + col + 12), w3)) *
              sc;
        };
        acc0 += float4(dotw(h0), dotw(h1), dotw(h2), dotw(h3));
        acc1 += float4(dotw(h4), dotw(h5), dotw(h6), dotw(h7));
      }
      store_dn(pair_pb(q0), acc0.x);
      store_dn(pair_pb(q0 + 1), acc0.y);
      store_dn(pair_pb(q0 + 2), acc0.z);
      store_dn(pair_pb(q0 + 3), acc0.w);
      store_dn(pair_pb(q0 + 4), acc1.x);
      if (qc > 5)
        store_dn(pair_pb(q0 + 5), acc1.y);
      if (qc > 6)
        store_dn(pair_pb(q0 + 6), acc1.z);
      if (qc > 7)
        store_dn(pair_pb(q0 + 7), acc1.w);
      q0 += qc;
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_pi8_mix_grp_sum(
    const device float* part [[buffer(0)]],
    const device float* scores [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant KqPi8MixParams& p [[buffer(3)]],
    const device T* shexp_pre
    [[buffer(4), function_constant(kq_pi8_has_shexp_pre)]],
    uint3 tid [[thread_position_in_grid]]) {
  const int n0 = int(tid.x) * 4;
  const int t = int(tid.z);
  if (n0 >= p.N || t >= p.T) {
    return;
  }
  const int k_slots = p.k_slots;
  const int part_slots = k_slots + (kq_pi8_has_shexp ? 1 : 0);
  const size_t t_base = size_t(t) * size_t(part_slots) * size_t(p.N);
  const device float* sr = scores + size_t(t) * size_t(p.score_stride);
  if ((p.N & 3) == 0) {
    const size_t base = t_base + size_t(n0);
    float4 total = float4(0.f);
    for (int s = 0; s < k_slots; ++s) {
      const float4 pv =
          *(const device packed_float4*)(part + base + size_t(s) * size_t(p.N));
      total = metal::fma(pv, sr[s], total);
    }
    if (kq_pi8_has_shexp) {
      const float sc = p.score_stride > k_slots ? sr[k_slots] : 1.f;
      const float4 pv =
          *(const device packed_float4*)(part + base +
                                         size_t(k_slots) * size_t(p.N));
      total = metal::fma(pv, sc, total);
    }
    const size_t ob = size_t(t) * size_t(p.N) + size_t(n0);
    if (kq_pi8_has_shexp_pre) {
      total += float4(
          float(shexp_pre[ob]),
          float(shexp_pre[ob + 1]),
          float(shexp_pre[ob + 2]),
          float(shexp_pre[ob + 3]));
    }
    out[ob] = T(total.x);
    out[ob + 1] = T(total.y);
    out[ob + 2] = T(total.z);
    out[ob + 3] = T(total.w);
    return;
  }
  for (int n = n0; n < metal::min(n0 + 4, p.N); ++n) {
    const size_t base = t_base + size_t(n);
    float total = 0.f;
    for (int s = 0; s < k_slots; ++s) {
      total += part[base + size_t(s) * size_t(p.N)] * sr[s];
    }
    if (kq_pi8_has_shexp) {
      const float sc = p.score_stride > k_slots ? sr[k_slots] : 1.f;
      total += part[base + size_t(k_slots) * size_t(p.N)] * sc;
    }
    if (kq_pi8_has_shexp_pre) {
      total += float(shexp_pre[size_t(t) * size_t(p.N) + size_t(n)]);
    }
    out[size_t(t) * size_t(p.N) + size_t(n)] = T(total);
  }
}

// ---------------------------------------------------------------------------
// 9. Prefill Fused GLU (W8A8 NAX dense & segmented) + 16B Quantized Row Gather
// ---------------------------------------------------------------------------

// Coalesced 16-byte gather of quantized rows (x8 [in_rows, K], xs [in_rows, G])
// by row index list x_rows [out_rows]. Requires K % 16 == 0, x8 16B-aligned.
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_pi8_gather_rows(
    const device int8_t* x8_in [[buffer(0)]],
    const device float* xs_in [[buffer(1)]],
    const device uint32_t* x_rows [[buffer(2)]],
    device int8_t* x8_out [[buffer(3)]],
    device float* xs_out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& G [[buffer(6)]],
    const constant int& in_rows [[buffer(7)]],
    const constant int& out_rows [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  if (int(tg) >= out_rows) {
    return;
  }
  const uint src = metal::min(x_rows[tg], uint(in_rows - 1));
  const int k16 = K >> 4;
  const device int4* s8 =
      ((const device int4*)x8_in) + size_t(src) * size_t(k16);
  device int4* d8 = ((device int4*)x8_out) + size_t(tg) * size_t(k16);
  for (int i = int(lid); i < k16; i += 128) {
    d8[i] = s8[i];
  }
  const size_t sb = size_t(src) * size_t(G);
  const size_t db = size_t(tg) * size_t(G);
  for (int g = int(lid); g < G; g += 128) {
    xs_out[db + size_t(g)] = xs_in[sb + size_t(g)];
  }
}

// Elementwise GLU epilogue fallback: out[i] = T(act_glu(g[i], u[i])).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_pi8_act_glu_elem(
    const device T* g [[buffer(0)]],
    const device T* u [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int64_t& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int64_t base = int64_t(gid) * 4;
  if (base >= total) {
    return;
  }
  const int64_t end = metal::min(base + 4, total);
  for (int64_t i = base; i < end; ++i) {
    out[i] = T(kq_pi8::act_glu(float(g[i]), float(u[i])));
  }
}

namespace kq_pi8 {

// Per-channel (G == 1) fused W8A8 NAX gate + up + GLU activation body.
// Reads each A tile once for both BG and BU and keeps cG, cU in registers
// without materializing gate or up tensors.
template <int BM, int BN, int NSG, typename OutT>
METAL_FUNC void gemm_glu_w8a8_body(
    const device int8_t* A,
    const device int8_t* BG,
    const device int8_t* BU,
    const device float* sar,
    const device uint8_t* sbg,
    const device uint8_t* sbu,
    device OutT* D,
    int row0,
    int col0,
    int live_m,
    int live_n,
    int N,
    int K,
    size_t sb_row_base) {
  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroups<NSG>>;
  using Tensor = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const bool full_m = live_m == BM;
  Tensor tA((device int8_t*)A, metal::dextents<int32_t, 2>(K, live_m));
  Tensor tBG((device int8_t*)BG, metal::dextents<int32_t, 2>(K, live_n));
  Tensor tBU((device int8_t*)BU, metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto a0 = tA.template slice<SK, BM>(0, 0);
  auto b0 = tBG.template slice<SK, BN>(0, 0);
  auto cG = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      int>();
  auto cU = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      int>();

  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    cG[i] = 0;
    cU[i] = 0;
  }

  if (full_m) {
    if (kq_pi8_align_n) {
      for (int k = 0; k < K; k += SK) {
        auto a = tA.template slice<SK, BM>(k, 0);
        auto bg = tBG.template slice<SK, BN>(k, 0);
        auto bu = tBU.template slice<SK, BN>(k, 0);
        op.run(a, bg, cG);
        op.run(a, bu, cU);
      }
    } else {
      for (int k = 0; k < K; k += SK) {
        auto a = tA.template slice<SK, BM>(k, 0);
        auto bg = tBG.slice(k, 0);
        auto bu = tBU.slice(k, 0);
        op.run(a, bg, cG);
        op.run(a, bu, cU);
      }
    }
  } else {
    if (kq_pi8_align_n) {
      for (int k = 0; k < K; k += SK) {
        auto a = tA.slice(k, 0);
        auto bg = tBG.template slice<SK, BN>(k, 0);
        auto bu = tBU.template slice<SK, BN>(k, 0);
        op.run(a, bg, cG);
        op.run(a, bu, cU);
      }
    } else {
      for (int k = 0; k < K; k += SK) {
        auto a = tA.slice(k, 0);
        auto bg = tBG.slice(k, 0);
        auto bu = tBU.slice(k, 0);
        op.run(a, bg, cG);
        op.run(a, bu, cU);
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (cG.is_valid_element(i)) {
      auto idx = cG.get_multidimensional_index(i);
      const int c = int(idx[0]);
      const int r = int(idx[1]);
      if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
        const float sa_v = sar[size_t(r)];
        const float sg_v =
            ld_scale(sbg, sb_row_base + size_t(c), kq_pi8_ws_dtype);
        const float su_v =
            ld_scale(sbu, sb_row_base + size_t(c), kq_pi8_ws_dtype);
        const float gv = float(cG[i]) * sa_v * sg_v;
        const float uv = float(cU[i]) * sa_v * su_v;
        D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] =
            OutT(act_glu(gv, uv));
      }
    }
  }
}

} // namespace kq_pi8

template <int BM, int BN, int NSG, typename OutT>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_gemm_glu_w8a8_nax(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* BG [[buffer(1)]],
    const device int8_t* BU [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device uint8_t* sbg [[buffer(4)]],
    const device uint8_t* sbu [[buffer(5)]],
    device OutT* D [[buffer(6)]],
    const constant KqPi8MMParams& p [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  const int2 blk = kq_pi8::block_of(tid);
  if (blk.y >= p.tiles_m) {
    return;
  }
  const int row0 = blk.y * BM;
  const int col0 = blk.x * BN;
  if (col0 >= p.N) {
    return;
  }
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const int live_m = metal::min(BM, p.M - row0);
  const int live_n = metal::min(BN, p.N - col0);
  const device int8_t* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* BGp = BG + size_t(col0) * size_t(K);
  const device int8_t* BUp = BU + size_t(col0) * size_t(K);
  const device float* sar = sa + size_t(row0);
  kq_pi8::gemm_glu_w8a8_body<BM, BN, NSG, OutT>(
      Ap,
      BGp,
      BUp,
      sar,
      sbg,
      sbu,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      size_t(col0));
}

template <int BM, int BN, int NSG, typename OutT>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_seg_glu_w8a8_nax(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* BG [[buffer(1)]],
    const device int8_t* BU [[buffer(2)]],
    const device float* sa [[buffer(3)]],
    const device uint8_t* sbg [[buffer(4)]],
    const device uint8_t* sbu [[buffer(5)]],
    const device uint32_t* map [[buffer(6)]],
    const device uint32_t* counts [[buffer(7)]],
    device OutT* D [[buffer(8)]],
    const constant KqPi8SegParams& p [[buffer(9)]],
    uint2 tid [[threadgroup_position_in_grid]]) {
  const uint tile_idx = tid.y;
  if (tile_idx >= counts[0]) {
    return;
  }
  const int col0 = int(tid.x) * BN;
  if (col0 >= p.N) {
    return;
  }
  const uint e = map[3u * tile_idx];
  const int row0 = int(map[3u * tile_idx + 1u]);
  const int live_m = metal::min(BM, int(map[3u * tile_idx + 2u]));
  if (live_m <= 0) {
    return;
  }
  const int live_n = metal::min(BN, p.N - col0);
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const size_t sb_row_base = size_t(e) * size_t(p.N) + size_t(col0);
  const device int8_t* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* BGp = BG + sb_row_base * size_t(K);
  const device int8_t* BUp = BU + sb_row_base * size_t(K);
  const device float* sar = sa + size_t(row0);
  kq_pi8::gemm_glu_w8a8_body<BM, BN, NSG, OutT>(
      Ap,
      BGp,
      BUp,
      sar,
      sbg,
      sbu,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      sb_row_base);
}

// ---------------------------------------------------------------------------
// 10. Fused Segmented W8A16 NAX GLU + 16B Row Gather + Single-Pass Tile Pack
// ---------------------------------------------------------------------------

// Coalesced 16-byte gather of float/half rows x [in_rows, K] by x_rows
// [out_rows]. Requires K * sizeof(T) % 16 == 0, x 16B-aligned.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_pi8_gather_t_rows(
    const device T* x_in [[buffer(0)]],
    const device uint32_t* x_rows [[buffer(1)]],
    device T* x_out [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& in_rows [[buffer(4)]],
    const constant int& out_rows [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  if (int(tg) >= out_rows) {
    return;
  }
  const uint src = metal::min(x_rows[tg], uint(in_rows - 1));
  const int v_per_row = int((size_t(K) * sizeof(T)) >> 4);
  const device int4* s =
      ((const device int4*)x_in) + size_t(src) * size_t(v_per_row);
  device int4* d = ((device int4*)x_out) + size_t(tg) * size_t(v_per_row);
  for (int i = int(lid); i < v_per_row; i += 128) {
    d[i] = s[i];
  }
}

namespace kq_pi8 {

// Fused W8A16 NAX gate + up + GLU activation body (per-channel and grouped).
// Reads each half-float A tile once for both BG and BU without materializing
// gate or up tensors or quantizing activations.
template <int BM, int BN, int NSG, typename T>
METAL_FUNC void gemm_glu_w8a16_body(
    const device T* A,
    const device int8_t* BG,
    const device int8_t* BU,
    const device uint8_t* sbg,
    const device uint8_t* sbu,
    device T* D,
    int row0,
    int col0,
    int live_m,
    int live_n,
    int N,
    int K,
    int G,
    int gs,
    size_t sb_row_base) {
  constexpr int CAP = (BM * BN / (NSG * 32)) < 16 ? 16 : (BM * BN / (NSG * 32));
  using Op = to::matmul2d<
      to::matmul2d_descriptor(
          BM,
          BN,
          SK,
          false,
          true,
          false,
          to::matmul2d_descriptor::mode::multiply_accumulate),
      metal::execution_simdgroups<NSG>>;
  using TA = metal::
      tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline>;
  using TB = metal::
      tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

  const bool full_m = live_m == BM;
  TA tA((device T*)A, metal::dextents<int32_t, 2>(K, live_m));
  TB tBG((device int8_t*)BG, metal::dextents<int32_t, 2>(K, live_n));
  TB tBU((device int8_t*)BU, metal::dextents<int32_t, 2>(K, live_n));
  Op op;

  auto run_k_range =
      [&](int k_start, int k_end, thread auto& cG, thread auto& cU) {
        if (full_m) {
          if (kq_pi8_align_n) {
            for (int k = k_start; k < k_end; k += SK) {
              auto a = tA.template slice<SK, BM>(k, 0);
              auto bg = tBG.template slice<SK, BN>(k, 0);
              auto bu = tBU.template slice<SK, BN>(k, 0);
              op.run(a, bg, cG);
              op.run(a, bu, cU);
            }
          } else {
            for (int k = k_start; k < k_end; k += SK) {
              auto a = tA.template slice<SK, BM>(k, 0);
              auto bg = tBG.slice(k, 0);
              auto bu = tBU.slice(k, 0);
              op.run(a, bg, cG);
              op.run(a, bu, cU);
            }
          }
        } else {
          if (kq_pi8_align_n) {
            for (int k = k_start; k < k_end; k += SK) {
              auto a = tA.slice(k, 0);
              auto bg = tBG.template slice<SK, BN>(k, 0);
              auto bu = tBU.template slice<SK, BN>(k, 0);
              op.run(a, bg, cG);
              op.run(a, bu, cU);
            }
          } else {
            for (int k = k_start; k < k_end; k += SK) {
              auto a = tA.slice(k, 0);
              auto bg = tBG.slice(k, 0);
              auto bu = tBU.slice(k, 0);
              op.run(a, bg, cG);
              op.run(a, bu, cU);
            }
          }
        }
      };

  auto a0 = tA.template slice<SK, BM>(0, 0);
  auto b0 = tBG.template slice<SK, BN>(0, 0);
  auto cG = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  auto cU = op.template get_destination_cooperative_tensor<
      decltype(a0),
      decltype(b0),
      float>();
  const uint16_t cap = metal::min(uint16_t(CAP), cG.get_capacity());

  if (!kq_pi8_grouped) {
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
      cG[i] = 0.f;
      cU[i] = 0.f;
    }
    run_k_range(0, K, cG, cU);
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
      if (cG.is_valid_element(i)) {
        auto idx = cG.get_multidimensional_index(i);
        const int c = int(idx[0]);
        const int r = int(idx[1]);
        if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
          const float sg_v =
              ld_scale(sbg, sb_row_base + size_t(c), kq_pi8_ws_dtype);
          const float su_v =
              ld_scale(sbu, sb_row_base + size_t(c), kq_pi8_ws_dtype);
          D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] =
              T(act_glu(cG[i] * sg_v, cU[i] * su_v));
        }
      }
    }
  } else {
    float accG[CAP];
    float accU[CAP];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < CAP; ++i) {
      accG[i] = 0.f;
      accU[i] = 0.f;
    }
    for (int g = 0; g < G; ++g) {
      const int k0 = g * gs;
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        cG[i] = 0.f;
        cU[i] = 0.f;
      }
      run_k_range(k0, k0 + gs, cG, cU);
      STEEL_PRAGMA_UNROLL
      for (uint16_t i = 0; i < cap; ++i) {
        if (!cG.is_valid_element(i)) {
          continue;
        }
        const int c = int(cG.get_multidimensional_index(i)[0]);
        if (!kq_pi8_align_n && c >= live_n) {
          continue;
        }
        const size_t si = (sb_row_base + size_t(c)) * size_t(G) + size_t(g);
        accG[i] += cG[i] * ld_scale(sbg, si, kq_pi8_ws_dtype);
        accU[i] += cU[i] * ld_scale(sbu, si, kq_pi8_ws_dtype);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (uint16_t i = 0; i < cap; ++i) {
      if (cG.is_valid_element(i)) {
        auto idx = cG.get_multidimensional_index(i);
        const int c = int(idx[0]);
        const int r = int(idx[1]);
        if ((full_m || r < live_m) && (kq_pi8_align_n || c < live_n)) {
          D[size_t(row0 + r) * size_t(N) + size_t(col0 + c)] =
              T(act_glu(accG[i], accU[i]));
        }
      }
    }
  }
}

} // namespace kq_pi8

template <int BM, int BN, int NSG, typename T>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void
kq_pi8_seg_glu_w8a16_nax(
    const device T* A [[buffer(0)]],
    const device int8_t* BG [[buffer(1)]],
    const device int8_t* BU [[buffer(2)]],
    const device uint8_t* sbg [[buffer(3)]],
    const device uint8_t* sbu [[buffer(4)]],
    const device uint32_t* map [[buffer(5)]],
    const device uint32_t* counts [[buffer(6)]],
    device T* D [[buffer(7)]],
    const constant KqPi8SegParams& p [[buffer(8)]],
    uint2 tid [[threadgroup_position_in_grid]]) {
  const uint tile_idx = tid.y;
  if (tile_idx >= counts[0]) {
    return;
  }
  const int col0 = int(tid.x) * BN;
  if (col0 >= p.N) {
    return;
  }
  const uint e = map[3u * tile_idx];
  const int row0 = int(map[3u * tile_idx + 1u]);
  const int live_m = metal::min(BM, int(map[3u * tile_idx + 2u]));
  if (live_m <= 0) {
    return;
  }
  const int live_n = metal::min(BN, p.N - col0);
  const int K = kq_pi8_k > 0 ? kq_pi8_k : p.K;
  const int gs = kq_pi8_grouped ? kq_pi8_gs : K;
  const size_t sb_row_base = size_t(e) * size_t(p.N) + size_t(col0);
  const device T* Ap = A + size_t(row0) * size_t(K);
  const device int8_t* BGp = BG + sb_row_base * size_t(K);
  const device int8_t* BUp = BU + sb_row_base * size_t(K);
  kq_pi8::gemm_glu_w8a16_body<BM, BN, NSG, T>(
      Ap,
      BGp,
      BUp,
      sbg,
      sbu,
      D,
      row0,
      col0,
      live_m,
      live_n,
      p.N,
      K,
      p.G,
      gs,
      sb_row_base);
}

// Single-threadgroup counting sort + tile map + x_rows + inv_order pack for
// MoE routing with n_experts <= 512. Replaces argsort(flat_e) + take +
// div(order, k) + expert_tile_map + argsort(order) in one dispatch.
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_moe_pack_tiles(
    const device uint32_t* indices [[buffer(0)]],
    device uint32_t* map [[buffer(1)]],
    device uint32_t* counts [[buffer(2)]],
    device uint32_t* x_rows [[buffer(3)]],
    device uint32_t* inv_order [[buffer(4)]],
    const constant int& P [[buffer(5)]],
    const constant int& k_slots [[buffer(6)]],
    const constant int& E [[buffer(7)]],
    const constant uint32_t& tile_rows [[buffer(8)]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[512];
  threadgroup atomic_uint cursor[512];
  threadgroup uint sg_row_tot[16];
  threadgroup uint sg_tile_tot[16];

  if (lid < uint(E)) {
    atomic_store_explicit(&hist[lid], 0u, metal::memory_order_relaxed);
  }
  if (lid + 256u < uint(E)) {
    atomic_store_explicit(&hist[lid + 256u], 0u, metal::memory_order_relaxed);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  for (uint i = lid; i < uint(P); i += 256u) {
    const uint e = metal::min(indices[i], uint(E - 1));
    atomic_fetch_add_explicit(&hist[e], 1u, metal::memory_order_relaxed);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  // Two chunks of 256 experts (8 simdgroups each -> 16 simdgroups total).
  const uint e0 = lid;
  const uint e1 = lid + 256u;
  const uint c0 = e0 < uint(E)
      ? atomic_load_explicit(&hist[e0], metal::memory_order_relaxed)
      : 0u;
  const uint c1 = e1 < uint(E)
      ? atomic_load_explicit(&hist[e1], metal::memory_order_relaxed)
      : 0u;
  const uint nt0 = c0 > 0u ? (c0 + tile_rows - 1u) / tile_rows : 0u;
  const uint nt1 = c1 > 0u ? (c1 + tile_rows - 1u) / tile_rows : 0u;

  const uint r_sg0 = metal::simd_prefix_exclusive_sum(c0);
  const uint t_sg0 = metal::simd_prefix_exclusive_sum(nt0);
  const uint r_sg1 = metal::simd_prefix_exclusive_sum(c1);
  const uint t_sg1 = metal::simd_prefix_exclusive_sum(nt1);
  if (lane == 31u) {
    sg_row_tot[sg] = r_sg0 + c0;
    sg_tile_tot[sg] = t_sg0 + nt0;
    sg_row_tot[8u + sg] = r_sg1 + c1;
    sg_tile_tot[8u + sg] = t_sg1 + nt1;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint rv = lane < 16u ? sg_row_tot[lane] : 0u;
    const uint tv = lane < 16u ? sg_tile_tot[lane] : 0u;
    const uint rp = metal::simd_prefix_exclusive_sum(rv);
    const uint tp = metal::simd_prefix_exclusive_sum(tv);
    if (lane < 16u) {
      sg_row_tot[lane] = rp;
      sg_tile_tot[lane] = tp;
    }
    if (lane == 15u) {
      counts[0] = tp + tv;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  auto emit_expert = [&](uint e, uint c, uint nt, uint r_base, uint t_base) {
    if (e >= uint(E)) {
      return;
    }
    atomic_store_explicit(&cursor[e], r_base, metal::memory_order_relaxed);
    for (uint ti = 0u; ti < nt; ++ti) {
      const uint r0 = r_base + ti * tile_rows;
      const uint len = metal::min(tile_rows, c - ti * tile_rows);
      const uint out_ti = t_base + ti;
      const size_t base = size_t(out_ti) * 3;
      map[base] = e;
      map[base + 1] = r0;
      map[base + 2] = len;
    }
  };
  emit_expert(e0, c0, nt0, sg_row_tot[sg] + r_sg0, sg_tile_tot[sg] + t_sg0);
  emit_expert(
      e1, c1, nt1, sg_row_tot[8u + sg] + r_sg1, sg_tile_tot[8u + sg] + t_sg1);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  for (uint i = lid; i < uint(P); i += 256u) {
    const uint e = metal::min(indices[i], uint(E - 1));
    const uint dst =
        atomic_fetch_add_explicit(&cursor[e], 1u, metal::memory_order_relaxed);
    x_rows[dst] = uint(i / uint(k_slots));
    inv_order[i] = dst;
  }
}

// Chunkwise WY 3-Householder Gated DeltaProduct (GDP) prefill kernel for
// DK = 128, DV = 64, R = 3 (24-style arbitrary H >= 1, B >= 1, any T >= 1).
// Fuses causal depthwise conv1d + SiLU (KW = 4), L2 normalization, softplus
// decay and sigmoid beta, 3-step Householder WY recurrence (C_TOK = 21 tokens,
// C_STEP = 64 padded steps), SiLU output gating, and per-head RMSNorm.
//
// Chunkwise WY algorithm and Metal 4 matmul2d structure adapted from
// TensorFold (Apache-2.0): see mlx_kquant/licenses/.

#pragma once

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>

#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

struct KqGdpChunkArgs {
  int B;
  int T;
  int H;
  int NC;
  int q_stride; // H * 128
  int k_stride; // 3 * H * 128
  int v_stride; // 3 * H * 64
  int c_all; // q_stride + k_stride + v_stride
  float decay_min; // < 0 clamps log_g to [decay_min, 0]
  float q_scale;
  float l2_eps;
  float norm_eps;
  uint64_t off_q;
  uint64_t off_k;
  uint64_t off_v;
  uint64_t off_w;
  uint64_t off_u;
  uint64_t off_kdt;
  uint64_t off_m;
  uint64_t off_lg;
  uint64_t off_bt;
  uint64_t off_gend;
};

namespace kq_gdp {

constant constexpr uint DK = 128u;
constant constexpr uint DV = 64u;
constant constexpr uint NH = 3u;
constant constexpr uint TAPS = 4u;
constant constexpr uint NS = 3u;
constant constexpr uint C_TOK = 21u;
constant constexpr uint C_STEP = 64u;
constant constexpr uint C_QT = 32u;

METAL_FUNC float gdp_silu(float x) {
  return x / (1.0f + metal::precise::exp(-x));
}

METAL_FUNC float gdp_sigmoid(float x) {
  return 1.0f / (1.0f + metal::precise::exp(-x));
}

METAL_FUNC float
gdp_log_decay(float a_val, float dt_b, float ssm_a, float decay_min) {
  const float x = a_val + dt_b;
  const float sp = (x > 20.0f) ? x : metal::log(1.0f + metal::precise::exp(x));
  float lg = sp * ssm_a;
  if (decay_min < 0.0f) {
    lg = metal::clamp(lg, decay_min, 0.0f);
  }
  return lg;
}

METAL_FUNC short2 nax_home(ushort l) {
  return short2(
      short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
METAL_FUNC float4 load_f4(const device T* p) {
  return float4(*reinterpret_cast<const device metal::vec<T, 4>*>(p));
}

} // namespace kq_gdp

// Stage 1: Conv1d + SiLU + L2-norm + decay/beta across all (H, NC, B).
// Grid: (H, NC, B), TG: (128, 1, 1).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_gdp_chunk_qkv(
    const device T* xq [[buffer(0)]],
    const device T* xk [[buffer(1)]],
    const device T* xv [[buffer(2)]],
    const device T* conv_in [[buffer(3)]],
    const device T* conv_w [[buffer(4)]],
    const device T* alpha [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device float* ssm_a [[buffer(7)]],
    const device T* b_logit [[buffer(8)]],
    device uchar* scr [[buffer(9)]],
    const constant KqGdpChunkArgs& a [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace kq_gdp;
  const uint h = tg.x;
  const uint ch = tg.y;
  const uint b = tg.z;
  const uint H = uint(a.H);
  const uint T_len = uint(a.T);
  const uint NC = uint(a.NC);
  if (h >= H || ch >= NC || b >= uint(a.B)) {
    return;
  }
  const uint r_base = ch * C_TOK;
  const uint bh = b * H + h;
  const uint q_pad = NC * C_QT;
  const uint k_pad = NC * C_STEP;

  device bfloat* Q_c = reinterpret_cast<device bfloat*>(scr + a.off_q) +
      (ulong(bh) * q_pad + ulong(ch) * C_QT) * DK;
  device bfloat* K_c = reinterpret_cast<device bfloat*>(scr + a.off_k) +
      (ulong(bh) * k_pad + ulong(ch) * C_STEP) * DK;
  device bfloat* V_c = reinterpret_cast<device bfloat*>(scr + a.off_v) +
      (ulong(bh) * k_pad + ulong(ch) * C_STEP) * DV;
  device float* LG_c = reinterpret_cast<device float*>(scr + a.off_lg) +
      ulong(bh) * k_pad + ulong(ch) * C_STEP;
  device float* BT_c = reinterpret_cast<device float*>(scr + a.off_bt) +
      ulong(bh) * k_pad + ulong(ch) * C_STEP;

  const ulong Cq = ulong(a.q_stride);
  const ulong Ck = ulong(a.k_stride);
  const ulong Cv = ulong(a.v_stride);
  const ulong Call = ulong(a.c_all);
  const ulong b_tok = ulong(b) * T_len;
  const device T* conv_b = conv_in + ulong(b) * NS * Call;

  const ulong cq_loc = ulong(h) * DK + tid;
  const float4 cw_q = load_f4(conv_w + cq_loc * TAPS);
  ulong ck_loc[3];
  ulong cv_loc[3];
  float4 cw_k[3];
  float4 cw_v[3];
#pragma clang loop unroll(full)
  for (uint u = 0u; u < NH; ++u) {
    ck_loc[u] = (ulong(u) * H + h) * DK + tid;
    cw_k[u] = load_f4(conv_w + (Cq + ck_loc[u]) * TAPS);
    if (tid < DV) {
      cv_loc[u] = (ulong(u) * H + h) * DV + tid;
      cw_v[u] = load_f4(conv_w + (Cq + Ck + cv_loc[u]) * TAPS);
    }
  }

  auto load_q_hist = [&](uint row_m3) -> float {
    return (row_m3 < NS) ? float(conv_b[ulong(row_m3) * Call + cq_loc])
                         : float(xq[(b_tok + row_m3 - NS) * Cq + cq_loc]);
  };
  auto load_k_hist = [&](uint u, uint row_m3) -> float {
    return (row_m3 < NS) ? float(conv_b[ulong(row_m3) * Call + Cq + ck_loc[u]])
                         : float(xk[(b_tok + row_m3 - NS) * Ck + ck_loc[u]]);
  };
  auto load_v_hist = [&](uint u, uint row_m3) -> float {
    return (row_m3 < NS)
        ? float(conv_b[ulong(row_m3) * Call + Cq + Ck + cv_loc[u]])
        : float(xv[(b_tok + row_m3 - NS) * Cv + cv_loc[u]]);
  };

  float q0 = load_q_hist(r_base + 0u);
  float q1 = load_q_hist(r_base + 1u);
  float q2 = load_q_hist(r_base + 2u);
  float k0[3], k1[3], k2[3], v0[3], v1[3], v2[3];
#pragma clang loop unroll(full)
  for (uint u = 0u; u < NH; ++u) {
    k0[u] = load_k_hist(u, r_base + 0u);
    k1[u] = load_k_hist(u, r_base + 1u);
    k2[u] = load_k_hist(u, r_base + 2u);
    if (tid < DV) {
      v0[u] = load_v_hist(u, r_base + 0u);
      v1[u] = load_v_hist(u, r_base + 1u);
      v2[u] = load_v_hist(u, r_base + 2u);
    }
  }

  const float sa = ssm_a[h];
  const float dt_b = dt_bias[h];
  threadgroup float ss_sg[2][4][4];

  for (uint tc = 0u; tc < C_TOK; ++tc) {
    const uint r = r_base + tc;
    const uint p0 = tc * NH;
    if (r >= T_len) {
      Q_c[tc * DK + tid] = bfloat(0.0f);
#pragma clang loop unroll(full)
      for (uint u = 0u; u < NH; ++u) {
        K_c[(p0 + u) * DK + tid] = bfloat(0.0f);
        if (tid < DV) {
          V_c[(p0 + u) * DV + tid] = bfloat(0.0f);
        }
      }
      if (tid == 0u) {
        LG_c[p0 + 0u] = 0.0f;
        LG_c[p0 + 1u] = 0.0f;
        LG_c[p0 + 2u] = 0.0f;
        BT_c[p0 + 0u] = 0.0f;
        BT_c[p0 + 1u] = 0.0f;
        BT_c[p0 + 2u] = 0.0f;
      }
      continue;
    }

    const ulong tok = b_tok + r;
    const float q3 = float(xq[tok * Cq + cq_loc]);
    const float q_act = float(bfloat(gdp_silu(
        fma(cw_q.w, q3, fma(cw_q.z, q2, fma(cw_q.y, q1, cw_q.x * q0))))));
    q0 = q1;
    q1 = q2;
    q2 = q3;

    float k_act[3];
#pragma clang loop unroll(full)
    for (uint u = 0u; u < NH; ++u) {
      const float k3 = float(xk[tok * Ck + ck_loc[u]]);
      k_act[u] = float(bfloat(gdp_silu(fma(
          cw_k[u].w,
          k3,
          fma(cw_k[u].z, k2[u], fma(cw_k[u].y, k1[u], cw_k[u].x * k0[u]))))));
      k0[u] = k1[u];
      k1[u] = k2[u];
      k2[u] = k3;
      if (tid < DV) {
        const float v3 = float(xv[tok * Cv + cv_loc[u]]);
        const float v_act = gdp_silu(fma(
            cw_v[u].w,
            v3,
            fma(cw_v[u].z, v2[u], fma(cw_v[u].y, v1[u], cw_v[u].x * v0[u]))));
        V_c[(p0 + u) * DV + tid] = bfloat(v_act);
        v0[u] = v1[u];
        v1[u] = v2[u];
        v2[u] = v3;
      }
    }

    const float sq = simd_sum(q_act * q_act);
    const float sk0 = simd_sum(k_act[0] * k_act[0]);
    const float sk1 = simd_sum(k_act[1] * k_act[1]);
    const float sk2 = simd_sum(k_act[2] * k_act[2]);
    const uint pp = tc & 1u;
    if (lane == 0u) {
      ss_sg[pp][0][sg] = sq;
      ss_sg[pp][1][sg] = sk0;
      ss_sg[pp][2][sg] = sk1;
      ss_sg[pp][3][sg] = sk2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float eps = a.l2_eps;
    const float iq = rsqrt(
                         ss_sg[pp][0][0] + ss_sg[pp][0][1] + ss_sg[pp][0][2] +
                         ss_sg[pp][0][3] + eps) *
        a.q_scale;
    const float ik0 = rsqrt(
        ss_sg[pp][1][0] + ss_sg[pp][1][1] + ss_sg[pp][1][2] + ss_sg[pp][1][3] +
        eps);
    const float ik1 = rsqrt(
        ss_sg[pp][2][0] + ss_sg[pp][2][1] + ss_sg[pp][2][2] + ss_sg[pp][2][3] +
        eps);
    const float ik2 = rsqrt(
        ss_sg[pp][3][0] + ss_sg[pp][3][1] + ss_sg[pp][3][2] + ss_sg[pp][3][3] +
        eps);

    Q_c[tc * DK + tid] = bfloat(q_act * iq);
    K_c[(p0 + 0u) * DK + tid] = bfloat(k_act[0] * ik0);
    K_c[(p0 + 1u) * DK + tid] = bfloat(k_act[1] * ik1);
    K_c[(p0 + 2u) * DK + tid] = bfloat(k_act[2] * ik2);

    if (tid == 0u) {
      LG_c[p0 + 0u] =
          gdp_log_decay(float(alpha[tok * H + h]), dt_b, sa, a.decay_min);
      LG_c[p0 + 1u] = 0.0f;
      LG_c[p0 + 2u] = 0.0f;
      const ulong b_base = (tok * NH) * H + h;
      BT_c[p0 + 0u] = gdp_sigmoid(float(b_logit[b_base + 0u * H]));
      BT_c[p0 + 1u] = gdp_sigmoid(float(b_logit[b_base + 1u * H]));
      BT_c[p0 + 2u] = gdp_sigmoid(float(b_logit[b_base + 2u * H]));
    }
  }

  for (uint tc = C_TOK; tc < C_QT; ++tc) {
    Q_c[tc * DK + tid] = bfloat(0.0f);
  }
  K_c[63u * DK + tid] = bfloat(0.0f);
  if (tid < DV) {
    V_c[63u * DV + tid] = bfloat(0.0f);
  }
  if (tid == 0u) {
    LG_c[63u] = 0.0f;
    BT_c[63u] = 0.0f;
  }
}

// Stage 2: Full-TG Metal 4 NAX WY prep (KK/QK, FP32 block-16/32 T invert,
// KdT, W_pre, U_pre). Grid: (H, NC, B), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_gdp_chunk_wy(
    device uchar* scr [[buffer(0)]],
    const constant KqGdpChunkArgs& a [[buffer(1)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace kq_gdp;
  constexpr uint C = C_STEP;
  const uint h = tg.x;
  const uint ch = tg.y;
  const uint b = tg.z;
  const uint H = uint(a.H);
  const uint NC = uint(a.NC);
  if (h >= H || ch >= NC || b >= uint(a.B)) {
    return;
  }
  const uint bh = b * H + h;
  const uint q_pad = NC * C_QT;
  const uint k_pad = NC * C;
  const ulong k_base = ulong(bh) * k_pad + ulong(ch) * C;
  const ulong q_base = ulong(bh) * q_pad + ulong(ch) * C_QT;

  device bfloat* Q_c =
      reinterpret_cast<device bfloat*>(scr + a.off_q) + q_base * DK;
  device const bfloat* K_c =
      reinterpret_cast<device const bfloat*>(scr + a.off_k) + k_base * DK;
  device const bfloat* V_c =
      reinterpret_cast<device const bfloat*>(scr + a.off_v) + k_base * DV;
  device bfloat* W_c =
      reinterpret_cast<device bfloat*>(scr + a.off_w) + k_base * DK;
  device bfloat* U_c =
      reinterpret_cast<device bfloat*>(scr + a.off_u) + k_base * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(scr + a.off_kdt) +
      (ulong(bh) * NC + ch) * DK * C;
  device bfloat* M_c = reinterpret_cast<device bfloat*>(scr + a.off_m) +
      (ulong(bh) * NC + ch) * C_QT * C;
  device const float* LG_c =
      reinterpret_cast<device const float*>(scr + a.off_lg) + k_base;
  device const float* BT_c =
      reinterpret_cast<device const float*>(scr + a.off_bt) + k_base;
  device float* Gend_buf = reinterpret_cast<device float*>(scr + a.off_gend);

  threadgroup float Arena[C * C + 32u * 32u];
  threadgroup float* Tm = Arena;
  threadgroup float* Tmp = Arena + C * C;
  threadgroup float Gp[C];
  threadgroup float Bt[C];
  threadgroup float ExpG[C];

  if (tid < C) {
    Gp[tid] = LG_c[tid];
    Bt[tid] = BT_c[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < C; ++i) {
      acc += Gp[i];
      Gp[i] = acc;
    }
    Gend_buf[ulong(bh) * NC + ch] = metal::exp(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) {
    ExpG[tid] = metal::exp(Gp[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
      const_cast<device bfloat*>(K_c), dextents<int32_t, 2>(DK, C));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      Q_c, dextents<int32_t, 2>(DK, C_QT));

  // 1. KK = K @ K^T [64, 64] -> masked strict lower Tm, and QK = Q @ K^T ->
  // M_c.
  {
    constexpr auto d_kk = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_kk, execution_simdgroups<4>> op_kk;
    auto ks = tk.slice(0, 0);
    auto kk = op_kk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ks)>,
        metal::remove_addrspace_t<decltype(ks)>,
        float>();
    op_kk.run(tk, tk, kk);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < kk.get_capacity(); ++i) {
      if (kk.is_valid_element(i)) {
        auto idx = kk.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint j = uint(idx[0]);
        Tm[r * C + j] = (j < r) ? (Bt[r] * metal::exp(Gp[r] - Gp[j]) * kk[i])
                                : ((j == r) ? 1.0f : 0.0f);
      }
    }

    constexpr auto d_qk = matmul2d_descriptor(
        32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    auto qs = tq.slice(0, 0);
    auto qk = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qs)>,
        metal::remove_addrspace_t<decltype(ks)>,
        float>();
    op_qk.run(tq, tk, qk);
    auto qk_bf = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qs)>,
        metal::remove_addrspace_t<decltype(ks)>,
        bfloat>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < qk.get_capacity(); ++i) {
      if (qk.is_valid_element(i)) {
        auto idx = qk.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint j = uint(idx[0]);
        const uint p_lim = 3u * r + 2u;
        qk_bf[i] = (r < C_TOK && j <= p_lim)
            ? bfloat(metal::exp(Gp[p_lim] - Gp[j]) * qk[i])
            : bfloat(0.0f);
      } else {
        qk_bf[i] = bfloat(0.0f);
      }
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tm_out(
        M_c, dextents<int32_t, 2>(C, C_QT));
    qk_bf.store(tm_out);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Exact FP32 block-16/32 unit lower-triangular inversion T = (I + A)^-1.
  {
    const uint b0 = sg * 16u;
    for (uint i = 1u; i < 16u; ++i) {
      float val = 0.0f;
      if (lane < i) {
        float acc = 0.0f;
        for (uint m = lane; m < i; ++m) {
          acc = fma(
              Tm[(b0 + i) * C + (b0 + m)], Tm[(b0 + m) * C + (b0 + lane)], acc);
        }
        val = -acc;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < i) {
        Tm[(b0 + i) * C + (b0 + lane)] = val;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    // Off-diagonal 16x16 blocks: T10 = -T11 @ A10 @ T00, T32 = -T33 @ A32 @
    // T22.
    constexpr auto d16 = matmul2d_descriptor(
        16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d16, execution_simdgroup> op16;
    if (sg == 0u || sg == 2u) {
      const uint pair_id = sg >> 1;
      const uint r_hi = (pair_id * 2u + 1u) * 16u;
      const uint c_lo = (pair_id * 2u) * 16u;
      tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_a(
          Tm + r_hi * C + c_lo, dextents<int32_t, 2>(C, 16));
      tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_lo(
          Tm + c_lo * C + c_lo, dextents<int32_t, 2>(C, 16));
      tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_hi(
          Tm + r_hi * C + r_hi, dextents<int32_t, 2>(C, 16));
      tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline> t_b(
          Tmp + pair_id * 256u, extents<int32_t, 16, 16>());
      op16.run(t_a, t_lo, t_b);
      auto ls = t_hi.slice(0, 0);
      auto rs = t_b.slice(0, 0);
      auto neg_t = op16.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(ls)>,
          metal::remove_addrspace_t<decltype(rs)>,
          float>();
      op16.run(t_hi, t_b, neg_t);
#pragma clang loop unroll(full)
      for (ushort i = 0; i < neg_t.get_capacity(); ++i) {
        neg_t[i] = -neg_t[i];
      }
      neg_t.store(t_a);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    // Off-diagonal 32x32 block: T21 = -T22 @ (A21 @ T11).
    constexpr auto d32 = matmul2d_descriptor(
        32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d32, execution_simdgroups<4>> op32;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_a21(
        Tm + 32u * C, dextents<int32_t, 2>(C, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t11(
        Tm, dextents<int32_t, 2>(C, 32));
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> t_tmp(
        Tmp, extents<int32_t, 32, 32>());
    op32.run(t_a21, t_t11, t_tmp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t22(
        Tm + 32u * C + 32u, dextents<int32_t, 2>(C, 32));
    auto ls = t_t22.slice(0, 0);
    auto rs = t_tmp.slice(0, 0);
    auto neg_t21 = op32.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ls)>,
        metal::remove_addrspace_t<decltype(rs)>,
        float>();
    op32.run(t_t22, t_tmp, neg_t21);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < neg_t21.get_capacity(); ++i) {
      neg_t21[i] = -neg_t21[i];
    }
    neg_t21.store(t_a21);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Cast Tm -> BF16 T_bf in Arena[0..8KB]; scale Q_c and load beta*V ->
  // KV_sm.
  threadgroup bfloat* T_bf = reinterpret_cast<threadgroup bfloat*>(Arena);
  threadgroup bfloat* KV_sm = T_bf + 4096u;
  {
    const uint rw = tid >> 1;
    const uint c32 = (tid & 1u) << 5;
    bfloat4 tb[8];
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      threadgroup const float* src = Tm + rw * C + c32 + j * 4u;
      tb[j] = bfloat4(
          bfloat(src[0]), bfloat(src[1]), bfloat(src[2]), bfloat(src[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat4* dst =
        reinterpret_cast<threadgroup bfloat4*>(T_bf + rw * C + c32);
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      dst[j] = tb[j];
    }
  }
  {
    const uint q_r = tid >> 5;
    const uint q_c = (tid & 31u) << 2;
#pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint tc = q_r + ti * 4u;
      if (tc < C_TOK) {
        const float eq = ExpG[3u * tc + 2u];
        device bfloat4* qp =
            reinterpret_cast<device bfloat4*>(Q_c + ulong(tc) * DK + q_c);
        *qp = bfloat4(float4(*qp) * eq);
      }
    }
    const uint v_r = tid >> 4;
    const uint v_c = (tid & 15u) << 2;
#pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = v_r + ti * 8u;
      const bfloat4 vv = *(device const bfloat4*)(V_c + ulong(p) * DV + v_c);
      *(threadgroup bfloat4*)(KV_sm + p * 64u + v_c) =
          bfloat4(float4(vv) * Bt[p]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_64 = matmul2d_descriptor(
      64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_64, execution_simdgroups<4>> op_64;
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tt(
      T_bf, extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tkv_sm(
      KV_sm, extents<int32_t, 64, 64>());
  {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu_out(
        U_c, dextents<int32_t, 2>(DV, C));
    op_64.run(tt, tkv_sm, tu_out);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Transpose KdT_c and compute W_c = T_bf @ diag(beta*exp(G)) K_c.
  const float g_end = Gp[C - 1u];
  const uint r_ld = tid >> 4;
  const uint c_ld = (tid & 15u) << 2;
#pragma unroll
  for (uint half_d = 0u; half_d < 2u; ++half_d) {
    const uint d0 = half_d * 64u;
    bfloat4 ks_reg[8];
#pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = r_ld + ti * 8u;
      const float ek = metal::exp(g_end - Gp[p]);
      const float bw = Bt[p] * ExpG[p];
      const float4 kv =
          float4(*(device const bfloat4*)(K_c + ulong(p) * DK + d0 + c_ld));
      *(threadgroup bfloat4*)(KV_sm + p * 68u + c_ld) = bfloat4(kv * ek);
      ks_reg[ti] = bfloat4(kv * bw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint di = 0u; di < 8u; ++di) {
      const uint d = r_ld + di * 8u;
      bfloat4 out4;
      out4[0] = KV_sm[(c_ld + 0u) * 68u + d];
      out4[1] = KV_sm[(c_ld + 1u) * 68u + d];
      out4[2] = KV_sm[(c_ld + 2u) * 68u + d];
      out4[3] = KV_sm[(c_ld + 3u) * 68u + d];
      *(device bfloat4*)(KdT_c + ulong(d0 + d) * C + c_ld) = out4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = r_ld + ti * 8u;
      *(threadgroup bfloat4*)(KV_sm + p * 64u + c_ld) = ks_reg[ti];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw_out(
        W_c + d0, dextents<int32_t, 2>(DK, C));
    op_64.run(tt, tkv_sm, tw_out);
    if (half_d == 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Stage 3: Chunkwise recurrence with state [DV=64, DK=128] in fp32 registers.
// Also fuses SiLU gating into tmp_u [B, T, H, 64] and updates conv_out.
// Grid: (2, H, B), TG: (128, 1, 1).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_gdp_chunk_recur_nax(
    const device T* xq [[buffer(0)]],
    const device T* xk [[buffer(1)]],
    const device T* xv [[buffer(2)]],
    const device T* conv_in [[buffer(3)]],
    const device T* gate [[buffer(4)]],
    const device uchar* scr [[buffer(5)]],
    const device float* state_in [[buffer(6)]],
    device T* tmp_u [[buffer(7)]],
    device T* conv_out [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    const constant KqGdpChunkArgs& a [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace kq_gdp;
  constexpr uint C = C_STEP;
  constexpr uint LD = 36u;
  const uint sub = tg.x;
  const uint h = tg.y;
  const uint b = tg.z;
  const uint H = uint(a.H);
  const uint T_len = uint(a.T);
  const uint NC = uint(a.NC);
  if (sub >= 2u || h >= H || b >= uint(a.B)) {
    return;
  }
  const uint v0 = sub * 32u;
  const uint bh = b * H + h;
  const uint q_pad = NC * C_QT;
  const uint k_pad = NC * C;
  const short2 hm = nax_home(ushort(lane));

  device const bfloat* Qd_h =
      reinterpret_cast<device const bfloat*>(scr + a.off_q) +
      ulong(bh) * q_pad * DK;
  device const bfloat* W_h =
      reinterpret_cast<device const bfloat*>(scr + a.off_w) +
      ulong(bh) * k_pad * DK;
  device const bfloat* U_h =
      reinterpret_cast<device const bfloat*>(scr + a.off_u) +
      ulong(bh) * k_pad * DV;
  device const bfloat* KdT_h =
      reinterpret_cast<device const bfloat*>(scr + a.off_kdt) +
      ulong(bh) * NC * DK * C;
  device const bfloat* M_h =
      reinterpret_cast<device const bfloat*>(scr + a.off_m) +
      ulong(bh) * NC * C_QT * C;
  device const float* Gend_h =
      reinterpret_cast<device const float*>(scr + a.off_gend) + ulong(bh) * NC;

  threadgroup bfloat Hb[DK * LD];
  threadgroup bfloat Unet[C * LD];

  using namespace mpp::tensor_ops;
  constexpr auto shape_nn = matmul2d_descriptor(
      16,
      32,
      16,
      false,
      false,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_nn, execution_simdgroup> op;
  auto left =
      op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right =
      op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto h0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>,
      float>();
  auto h1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>,
      float>();

  const uint dk0 = sg * 32u;
  const device float* S_in = state_in + ulong(bh) * (DV * DK);
  auto load_h = [&](thread metal::remove_addrspace_t<decltype(h0)>& hh,
                    uint dkb) {
    const uint k_a = dkb + uint(hm.y);
    const uint k_b = k_a + 8u;
    const uint v_a = v0 + uint(hm.x);
    const uint v_b = v_a + 16u;
#pragma unroll
    for (short e = 0; e < 4; ++e) {
      hh[e] = S_in[ulong(v_a + uint(e)) * DK + k_a];
      hh[4 + e] = S_in[ulong(v_a + uint(e)) * DK + k_b];
      hh[8 + e] = S_in[ulong(v_b + uint(e)) * DK + k_a];
      hh[12 + e] = S_in[ulong(v_b + uint(e)) * DK + k_b];
    }
  };
  load_h(h0, dk0);
  load_h(h1, dk0 + 16u);

  auto load_tg_r = [&](thread metal::remove_addrspace_t<decltype(right)>& dst_r,
                       threadgroup const bfloat* bp,
                       uint k0) {
    threadgroup const bfloat* q0 = bp + (k0 + uint(hm.y)) * LD + uint(hm.x);
    threadgroup const bfloat* q1 = q0 + 16u;
    const bfloat4 a0 = *(threadgroup const bfloat4*)q0;
    const bfloat4 a1 = *(threadgroup const bfloat4*)(q0 + 8u * LD);
    const bfloat4 b0 = *(threadgroup const bfloat4*)q1;
    const bfloat4 b1 = *(threadgroup const bfloat4*)(q1 + 8u * LD);
    dst_r[0] = a0[0];
    dst_r[1] = a0[1];
    dst_r[2] = a0[2];
    dst_r[3] = a0[3];
    dst_r[4] = a1[0];
    dst_r[5] = a1[1];
    dst_r[6] = a1[2];
    dst_r[7] = a1[3];
    dst_r[8] = b0[0];
    dst_r[9] = b0[1];
    dst_r[10] = b0[2];
    dst_r[11] = b0[3];
    dst_r[12] = b1[0];
    dst_r[13] = b1[1];
    dst_r[14] = b1[2];
    dst_r[15] = b1[3];
  };
  auto load_dev_l = [&](thread metal::remove_addrspace_t<decltype(left)>& dst_l,
                        device const bfloat* mat,
                        uint ld,
                        uint r0,
                        uint k0) {
    device const bfloat* p0 =
        mat + ulong(r0 + uint(hm.y)) * ld + k0 + uint(hm.x);
    const bfloat4 v0b = *(device const bfloat4*)p0;
    const bfloat4 v1b = *(device const bfloat4*)(p0 + 8u * ld);
    dst_l[0] = v0b[0];
    dst_l[1] = v0b[1];
    dst_l[2] = v0b[2];
    dst_l[3] = v0b[3];
    dst_l[4] = v1b[0];
    dst_l[5] = v1b[1];
    dst_l[6] = v1b[2];
    dst_l[7] = v1b[3];
  };

  const ulong b_tok = ulong(b) * T_len;
  const ulong HDV = ulong(H) * DV;
  const uint r_sg = sg * 16u;
  for (uint ch = 0u; ch < NC; ++ch) {
    auto stage_h = [&](const thread metal::remove_addrspace_t<decltype(h0)>& hh,
                       uint dkb) {
      threadgroup bfloat* qa = Hb + (dkb + uint(hm.y)) * LD + uint(hm.x);
      threadgroup bfloat* qb = qa + 8u * LD;
      *(threadgroup bfloat4*)qa =
          bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
      *(threadgroup bfloat4*)(qa + 16u) =
          bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
      *(threadgroup bfloat4*)qb =
          bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
      *(threadgroup bfloat4*)(qb + 16u) = bfloat4(
          bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
    };
    stage_h(h0, dk0);
    stage_h(h1, dk0 + 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* W_c = W_h + ulong(ch) * C * DK;
    device const bfloat* U_c = U_h + ulong(ch) * C * DV;
    device const bfloat* Qd_c = Qd_h + ulong(ch) * C_QT * DK;
    device const bfloat* KdT_c = KdT_h + ulong(ch) * DK * C;
    device const bfloat* M_c = M_h + ulong(ch) * C_QT * C;

    auto u_acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>,
        float>();
    auto o_acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>,
        float>();
#pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
      u_acc[e] = 0.0f;
      o_acc[e] = 0.0f;
    }

    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_tg_r(right, Hb, k0);
      load_dev_l(left, W_c, DK, r_sg, k0);
      op.run(left, right, u_acc);
      if (sg < 2u) {
        load_dev_l(left, Qd_c, DK, r_sg, k0);
        op.run(left, right, o_acc);
      }
    }
    {
      const uint ra = r_sg + uint(hm.y);
      const uint rb = ra + 8u;
      const uint ca = uint(hm.x);
      const uint cb = ca + 16u;
      device const bfloat* ua = U_c + ulong(ra) * DV + v0;
      device const bfloat* ub = U_c + ulong(rb) * DV + v0;
      threadgroup bfloat* da = Unet + ra * LD;
      threadgroup bfloat* db = Unet + rb * LD;
      *(threadgroup bfloat4*)(da + ca) = bfloat4(
          float4(*(device const bfloat4*)(ua + ca)) -
          float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
      *(threadgroup bfloat4*)(da + cb) = bfloat4(
          float4(*(device const bfloat4*)(ua + cb)) -
          float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
      *(threadgroup bfloat4*)(db + ca) = bfloat4(
          float4(*(device const bfloat4*)(ub + ca)) -
          float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
      *(threadgroup bfloat4*)(db + cb) = bfloat4(
          float4(*(device const bfloat4*)(ub + cb)) -
          float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
      const uint t_lim = (sg == 0u) ? 48u : 64u;
      for (uint t0 = 0u; t0 < t_lim; t0 += 16u) {
        load_dev_l(left, M_c, C, r_sg, t0);
        load_tg_r(right, Unet, t0);
        op.run(left, right, o_acc);
      }
      const uint ra = r_sg + uint(hm.y);
      const uint rb = ra + 8u;
      const uint ca = v0 + uint(hm.x);
      const uint cb = ca + 16u;
      if (ra < C_TOK) {
        const uint tc = ch * C_TOK + ra;
        if (tc < T_len) {
          const ulong tok = b_tok + tc;
          const device T* gp = gate + tok * HDV + ulong(h) * DV;
          device T* up = tmp_u + tok * HDV + ulong(h) * DV;
#pragma unroll
          for (short e = 0; e < 4; ++e) {
            up[ca + uint(e)] =
                T(float(bfloat(o_acc[e])) * gdp_silu(float(gp[ca + uint(e)])));
            up[cb + uint(e)] =
                T(float(bfloat(o_acc[8 + e])) *
                  gdp_silu(float(gp[cb + uint(e)])));
          }
        }
      }
      if (rb < C_TOK) {
        const uint tc = ch * C_TOK + rb;
        if (tc < T_len) {
          const ulong tok = b_tok + tc;
          const device T* gp = gate + tok * HDV + ulong(h) * DV;
          device T* up = tmp_u + tok * HDV + ulong(h) * DV;
#pragma unroll
          for (short e = 0; e < 4; ++e) {
            up[ca + uint(e)] =
                T(float(bfloat(o_acc[4 + e])) *
                  gdp_silu(float(gp[ca + uint(e)])));
            up[cb + uint(e)] =
                T(float(bfloat(o_acc[12 + e])) *
                  gdp_silu(float(gp[cb + uint(e)])));
          }
        }
      }
    }

    const float g_end = Gend_h[ch];
#pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
      h0[e] *= g_end;
      h1[e] *= g_end;
    }
    for (uint t0 = 0u; t0 < C; t0 += 16u) {
      load_tg_r(right, Unet, t0);
      load_dev_l(left, KdT_c, C, dk0, t0);
      op.run(left, right, h0);
      load_dev_l(left, KdT_c, C, dk0 + 16u, t0);
      op.run(left, right, h1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* S_out = state_out + ulong(bh) * (DV * DK);
  auto store_h = [&](const thread metal::remove_addrspace_t<decltype(h0)>& hh,
                     uint dkb) {
    const uint k_a = dkb + uint(hm.y);
    const uint k_b = k_a + 8u;
    const uint v_a = v0 + uint(hm.x);
    const uint v_b = v_a + 16u;
#pragma unroll
    for (short e = 0; e < 4; ++e) {
      S_out[ulong(v_a + uint(e)) * DK + k_a] = hh[e];
      S_out[ulong(v_a + uint(e)) * DK + k_b] = hh[4 + e];
      S_out[ulong(v_b + uint(e)) * DK + k_a] = hh[8 + e];
      S_out[ulong(v_b + uint(e)) * DK + k_b] = hh[12 + e];
    }
  };
  store_h(h0, dk0);
  store_h(h1, dk0 + 16u);

  // Update conv_out [B, 3, c_all] for this head's q, k, v slices (any T >= 1).
  if (sub == 0u) {
    const ulong Cq = ulong(a.q_stride);
    const ulong Ck = ulong(a.k_stride);
    const ulong Cv = ulong(a.v_stride);
    const ulong Call = ulong(a.c_all);
    const device T* cb_in = conv_in + ulong(b) * NS * Call;
    device T* cb_out = conv_out + ulong(b) * NS * Call;
    for (uint slot = 0u; slot < NS; ++slot) {
      const int src_t = int(T_len) - int(NS) + int(slot);
      device T* dst = cb_out + ulong(slot) * Call;
      const ulong cq = ulong(h) * DK + tid;
      if (src_t < 0) {
        const device T* cs = cb_in + ulong(NS + src_t) * Call;
        dst[cq] = cs[cq];
        for (uint u = 0u; u < NH; ++u) {
          const ulong ck = Cq + (ulong(u) * H + h) * DK + tid;
          dst[ck] = cs[ck];
          if (tid < DV) {
            const ulong cv = Cq + Ck + (ulong(u) * H + h) * DV + tid;
            dst[cv] = cs[cv];
          }
        }
      } else {
        const ulong tok = b_tok + ulong(src_t);
        dst[cq] = xq[tok * Cq + cq];
        for (uint u = 0u; u < NH; ++u) {
          const ulong ck_loc = (ulong(u) * H + h) * DK + tid;
          dst[Cq + ck_loc] = xk[tok * Ck + ck_loc];
          if (tid < DV) {
            const ulong cv_loc = (ulong(u) * H + h) * DV + tid;
            dst[Cq + Ck + cv_loc] = xv[tok * Cv + cv_loc];
          }
        }
      }
    }
  }
}

// Stage 4: Per-head RMSNorm over DV = 64 scaled by ssm_norm.
// Grid: (T, B, 1), TG: (H * 32, 1, 1), clamped to 256 if H > 8 (loop over h).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_gdp_out_norm(
    device T* out [[buffer(0)]],
    const device T* ssm_norm [[buffer(1)]],
    const constant KqGdpChunkArgs& a [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  using namespace kq_gdp;
  const uint t = tg.x;
  const uint b = tg.y;
  const uint H = uint(a.H);
  if (t >= uint(a.T) || b >= uint(a.B)) {
    return;
  }
  const ulong HDV = ulong(H) * DV;
  const ulong tok_off = (ulong(b) * uint(a.T) + t) * HDV;
  const uint d0 = lane * 2u;
  for (uint h = sg; h < H; h += nsg) {
    device T* op = out + tok_off + ulong(h) * DV + d0;
    const float v0 = float(op[0]);
    const float v1 = float(op[1]);
    const float ss = simd_sum(v0 * v0 + v1 * v1);
    const float inv = metal::precise::rsqrt(ss / float(DV) + a.norm_eps);
    const device T* wp = ssm_norm + ulong(h) * DV + d0;
    op[0] = T(v0 * inv * float(wp[0]));
    op[1] = T(v1 * inv * float(wp[1]));
  }
}

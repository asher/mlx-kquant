// Slotted single-token GDN decode kernel: reads/writes pooled conv_state
// [Cap, K-1, conv_dim] (ping-pong buffers) and mutates pooled recurrent state
// [Cap, Hv, Dv, Dk] in-place at slots[b_idx]. Geometry parameters are passed
// as Metal function constants so all inner loops and st_cur[RIF][n_per_t]
// stay register-resident without stack spills.

#pragma once

#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

constant bool kq_gdns_tiled_fc [[function_constant(452)]];
constant bool kq_gdns_gate_sigmoid_fc [[function_constant(453)]];
constant bool kq_gdns_qkvz_packed_fc [[function_constant(454)]];
constant int kq_gdns_ba_fold_fc [[function_constant(455)]];
constant bool kq_gdns_st_f32_fc [[function_constant(456)]];
constant bool kq_gdns_x_f32_fc [[function_constant(457)]];
constant bool kq_gdns_nw_f32_fc [[function_constant(458)]];
constant int kq_gdns_dk_fc [[function_constant(459)]];
constant int kq_gdns_dv_fc [[function_constant(460)]];
constant int kq_gdns_ksize_fc [[function_constant(461)]];
constant int kq_gdns_sg_fc [[function_constant(462)]];
constant int kq_gdns_ng_fc [[function_constant(463)]];
constant int kq_gdns_hk_fc [[function_constant(464)]];
constant int kq_gdns_hv_fc [[function_constant(465)]];

constant bool kq_gdns_tiled =
    is_function_constant_defined(kq_gdns_tiled_fc) ? kq_gdns_tiled_fc : true;
constant bool kq_gdns_gate_sigmoid =
    is_function_constant_defined(kq_gdns_gate_sigmoid_fc)
    ? kq_gdns_gate_sigmoid_fc
    : false;
constant bool kq_gdns_qkvz_packed =
    is_function_constant_defined(kq_gdns_qkvz_packed_fc)
    ? kq_gdns_qkvz_packed_fc
    : false;
constant int kq_gdns_ba_fold =
    is_function_constant_defined(kq_gdns_ba_fold_fc) ? kq_gdns_ba_fold_fc : 0;
constant bool kq_gdns_st_f32 =
    is_function_constant_defined(kq_gdns_st_f32_fc) ? kq_gdns_st_f32_fc : true;
constant bool kq_gdns_x_f32 =
    is_function_constant_defined(kq_gdns_x_f32_fc) ? kq_gdns_x_f32_fc : false;
constant bool kq_gdns_nw_f32 =
    is_function_constant_defined(kq_gdns_nw_f32_fc) ? kq_gdns_nw_f32_fc : false;
constant int kq_gdns_dk =
    is_function_constant_defined(kq_gdns_dk_fc) ? kq_gdns_dk_fc : 128;
constant int kq_gdns_dv =
    is_function_constant_defined(kq_gdns_dv_fc) ? kq_gdns_dv_fc : 128;
constant int kq_gdns_ksize =
    is_function_constant_defined(kq_gdns_ksize_fc) ? kq_gdns_ksize_fc : 4;
constant int kq_gdns_sg =
    is_function_constant_defined(kq_gdns_sg_fc) ? kq_gdns_sg_fc : 8;
constant int kq_gdns_ng =
    is_function_constant_defined(kq_gdns_ng_fc) ? kq_gdns_ng_fc : 32;
constant int kq_gdns_hk =
    is_function_constant_defined(kq_gdns_hk_fc) ? kq_gdns_hk_fc : 16;
constant int kq_gdns_hv =
    is_function_constant_defined(kq_gdns_hv_fc) ? kq_gdns_hv_fc : 32;

struct KqGdnDecodeSlottedArgs {
  int B;
  int cap;
  int Hk;
  int Hv;
  int XK;
  float norm_eps;
};

template <typename InT>
[[kernel]] void kq_gdn_decode_slotted(
    const device InT* conv_in [[buffer(0)]],
    const device InT* qkv [[buffer(1)]],
    const device float* conv_weight [[buffer(2)]],
    const device void* a_raw [[buffer(3)]],
    const device void* b_raw [[buffer(4)]],
    const device float* A_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device void* state_in [[buffer(7)]],
    const device InT* z [[buffer(8)]],
    const device void* norm_weight_raw [[buffer(9)]],
    const device int32_t* slots [[buffer(10)]],
    const device void* ba_raw [[buffer(11)]],
    const device void* x_raw [[buffer(12)]],
    device InT* y [[buffer(13)]],
    device InT* conv_out [[buffer(14)]],
    device void* state_out [[buffer(15)]],
    const constant KqGdnDecodeSlottedArgs& p [[buffer(16)]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int Hk = kq_gdns_hk;
  const int Hv = kq_gdns_hv;
  const int Dk = kq_gdns_dk;
  const int Dv = kq_gdns_dv;
  const int K_size = kq_gdns_ksize;
  const int SG = kq_gdns_sg;
  const int NG = kq_gdns_ng;
  const int XK = p.XK;
  const int n_per_t = Dk >> 5;
  const int key_dim = Hk * Dk;
  const int value_dim = Hv * Dv;
  const int conv_dim = 2 * key_dim + value_dim;
  const int n_dv = Dv / SG;
  const int gs = Dv / NG;
  const int rif = ((n_dv & 1) == 0) ? 2 : 1;
  const float inv_scale = metal::fast::rsqrt(float(Dk));

  const uint lane = tid_in_tg.x;
  const uint sg = tid_in_tg.y;
  const uint hv_idx = tgid.y;
  const uint b_idx = tgid.z;
  const uint n = b_idx * uint(Hv) + hv_idx;
  const int slot = slots[b_idx];
  if (slot < 0 || slot >= p.cap) {
    const uint t = sg * 32u + lane;
    const uint total_t = uint(SG) * 32u;
    for (uint r = t; r < uint(Dv); r += total_t) {
      y[size_t(n) * size_t(Dv) + size_t(r)] = InT(0.0f);
    }
    return;
  }
  const uint hk_idx =
      kq_gdns_tiled ? (hv_idx % uint(Hk)) : (hv_idx / uint(Hv / Hk));
  const size_t n_slot = size_t(slot) * size_t(Hv) + size_t(hv_idx);

  threadgroup float q_sh[128];
  threadgroup float k_sh[128];
  threadgroup float v_sh[128];
  threadgroup float g_sh_arr[32];
  threadgroup float g_val_sh;
  threadgroup float beta_val_sh;

  const device InT* cs =
      conv_in + size_t(slot) * size_t(K_size - 1) * size_t(conv_dim);
  const size_t qkv_stride =
      kq_gdns_qkvz_packed ? size_t(conv_dim + value_dim) : size_t(conv_dim);
  const device InT* cq = qkv + size_t(b_idx) * qkv_stride;
  device InT* co =
      conv_out + size_t(slot) * size_t(K_size - 1) * size_t(conv_dim);

  auto ci_at = [&](int w, int ch) -> float {
    return w < K_size - 1 ? float(cs[size_t(w) * conv_dim + ch])
                          : float(cq[ch]);
  };

  if (sg == 0) {
    float qn[4], kn[4];
    float qsq = 0.0f, ksq = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
      const int dk = n_per_t * int(lane) + i;
      const int qch = int(hk_idx) * Dk + dk;
      const int kch = key_dim + qch;
      float qa = 0.0f, ka = 0.0f;
      for (int w = 0; w < K_size; ++w) {
        qa += ci_at(w, qch) * conv_weight[size_t(w) * conv_dim + qch];
        ka += ci_at(w, kch) * conv_weight[size_t(w) * conv_dim + kch];
      }
      qa = float(InT(qa));
      ka = float(InT(ka));
      const float qs =
          qa * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-qa));
      const float ks =
          ka * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-ka));
      qn[i] = qs;
      kn[i] = ks;
      qsq += qs * qs;
      ksq += ks * ks;
    }
    qsq = simd_sum(qsq);
    ksq = simd_sum(ksq);
    const float qscale = inv_scale * inv_scale *
        metal::fast::rsqrt(metal::precise::divide(qsq, float(Dk)) + 1e-6f);
    const float kscale = inv_scale *
        metal::fast::rsqrt(metal::precise::divide(ksq, float(Dk)) + 1e-6f);
    for (int i = 0; i < n_per_t; ++i) {
      q_sh[n_per_t * int(lane) + i] = qn[i] * qscale;
      k_sh[n_per_t * int(lane) + i] = kn[i] * kscale;
    }
    if (kq_gdns_tiled ? (hv_idx < uint(Hk)) : (hv_idx % uint(Hv / Hk) == 0)) {
      for (int i = 0; i < n_per_t; ++i) {
        const int qch = int(hk_idx) * Dk + n_per_t * int(lane) + i;
        const int kch = key_dim + qch;
        for (int w = 0; w + 1 < K_size; ++w) {
          co[size_t(w) * conv_dim + qch] = InT(ci_at(w + 1, qch));
          co[size_t(w) * conv_dim + kch] = InT(ci_at(w + 1, kch));
        }
      }
    }
  }

  if (sg == (SG > 1 ? 1u : 0u)) {
    float bv = 0.0f, av = 0.0f;
    if (kq_gdns_ba_fold == 2) {
      const int is_a = lane >= 16u ? 1 : 0;
      const int lr = int(lane) & 15;
      const int row_bytes = (XK >> 5) * 34;
      const device uint8_t* wr = static_cast<const device uint8_t*>(ba_raw) +
          size_t(is_a * Hv + int(hv_idx)) * size_t(row_bytes);
      const device InT* xr =
          static_cast<const device InT*>(x_raw) + size_t(b_idx) * size_t(XK);
      float res = 0.0f;
      for (int k0 = 0; k0 < XK; k0 += 128) {
        const int kg = k0 + lr * 8;
        const int blk = kg >> 5;
        const int within = kg & 31;
        const device uint8_t* blk_p = wr + blk * 34;
        const ushort dh_bits = ushort(blk_p[0]) | (ushort(blk_p[1]) << 8);
        const float d = float(as_type<half>(dh_bits));
        const device char* qp =
            reinterpret_cast<const device char*>(blk_p + 2 + within);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          partial = metal::fma(float(xr[kg + j]), float(qp[j]), partial);
        }
        res = metal::fma(d, partial, res);
      }
      for (int off = 8; off >= 1; off >>= 1) {
        res += simd_shuffle_xor(res, ushort(off));
      }
      const float ra = simd_shuffle_down(res, ushort(16));
      bv = float(InT(res));
      av = float(InT(ra));
    } else if (kq_gdns_ba_fold == 1) {
      float res = 0.0f;
      if (lane < 16u) {
        const int lr = int(lane) & 7;
        const device InT* wr = static_cast<const device InT*>(ba_raw) +
            size_t(lane < 8u ? int(hv_idx) : Hv + int(hv_idx)) * size_t(XK);
        if (kq_gdns_x_f32) {
          const device float* xr = static_cast<const device float*>(x_raw) +
              size_t(b_idx) * size_t(XK);
          for (int k0 = 0; k0 < XK; k0 += 64) {
            const int k = k0 + lr * 8;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (k + j < XK) {
                acc += float(wr[k + j]) * xr[k + j];
              }
            }
            res += acc;
          }
        } else {
          const device InT* xr = static_cast<const device InT*>(x_raw) +
              size_t(b_idx) * size_t(XK);
          for (int k0 = 0; k0 < XK; k0 += 64) {
            const int k = k0 + lr * 8;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (k + j < XK) {
                acc += float(wr[k + j]) * float(xr[k + j]);
              }
            }
            res += acc;
          }
        }
      }
      for (int off = 4; off >= 1; off >>= 1) {
        res += simd_shuffle_down(res, ushort(off));
      }
      const float ra = simd_shuffle_down(res, ushort(8));
      bv = kq_gdns_x_f32 ? res : float(InT(res));
      av = kq_gdns_x_f32 ? ra : float(InT(ra));
    } else {
      const size_t idx = size_t(b_idx) * size_t(Hv) + size_t(hv_idx);
      if (kq_gdns_x_f32) {
        bv = static_cast<const device float*>(b_raw)[idx];
        av = static_cast<const device float*>(a_raw)[idx];
      } else {
        bv = float(static_cast<const device InT*>(b_raw)[idx]);
        av = float(static_cast<const device InT*>(a_raw)[idx]);
      }
    }
    if (lane == 0u) {
      const float ab = av + dt_bias[hv_idx];
      const float sp =
          ab > 20.0f ? ab : metal::fast::log(1.0f + metal::fast::exp(ab));
      g_val_sh = metal::fast::exp(-metal::fast::exp(A_log[hv_idx]) * sp);
      beta_val_sh = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-bv));
    }
  }

  for (int td = int(lane); td < n_dv; td += 32) {
    const int dv = int(sg) * n_dv + td;
    const int vch = 2 * key_dim + int(hv_idx) * Dv + dv;
    float va = 0.0f;
    for (int w = 0; w < K_size; ++w) {
      va += ci_at(w, vch) * conv_weight[size_t(w) * conv_dim + vch];
    }
    va = float(InT(va));
    v_sh[dv] = va * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-va));
    for (int w = 0; w + 1 < K_size; ++w) {
      co[size_t(w) * conv_dim + vch] = InT(ci_at(w + 1, vch));
    }
  }

  const bool vec4 = kq_gdns_st_f32 && (Dk == 128);
  const device float* st_in_f32 = static_cast<const device float*>(state_in);
  const device InT* st_in_t = static_cast<const device InT*>(state_in);
  device float* st_out_f32 = static_cast<device float*>(state_out);
  device InT* st_out_t = static_cast<device InT*>(state_out);

  auto load_state_v4 = [&](int dv) -> float4 {
    const size_t off = (n_slot * size_t(Dv) + size_t(dv)) * size_t(Dk);
    if (vec4) {
      return *reinterpret_cast<const device float4*>(
          st_in_f32 + off + 4 * lane);
    }
    float4 v(0.0f);
    if (kq_gdns_st_f32) {
      for (int i = 0; i < n_per_t; ++i) {
        v[i] = st_in_f32[off + size_t(n_per_t * int(lane) + i)];
      }
    } else {
      for (int i = 0; i < n_per_t; ++i) {
        v[i] = float(st_in_t[off + size_t(n_per_t * int(lane) + i)]);
      }
    }
    return v;
  };
  auto store_state_v4 = [&](int dv, float4 v) {
    const size_t off = (n_slot * size_t(Dv) + size_t(dv)) * size_t(Dk);
    if (vec4) {
      *reinterpret_cast<device float4*>(st_out_f32 + off + 4 * lane) = v;
    } else if (kq_gdns_st_f32) {
      for (int i = 0; i < n_per_t; ++i) {
        st_out_f32[off + size_t(n_per_t * int(lane) + i)] = v[i];
      }
    } else {
      for (int i = 0; i < n_per_t; ++i) {
        st_out_t[off + size_t(n_per_t * int(lane) + i)] = InT(v[i]);
      }
    }
  };

  // Keep state rows in explicit float4 scalar registers (zero stack spilling).
  float4 sc0 = load_state_v4(int(sg) * n_dv);
  float4 sc1 = (rif == 2) ? load_state_v4(int(sg) * n_dv + 1) : float4(0.0f);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float g = g_val_sh;
  const float beta = beta_val_sh;
  float4 qv(0.0f), kv(0.0f);
  if (Dk == 128) {
    qv = float4(
        q_sh[4 * int(lane) + 0],
        q_sh[4 * int(lane) + 1],
        q_sh[4 * int(lane) + 2],
        q_sh[4 * int(lane) + 3]);
    kv = float4(
        k_sh[4 * int(lane) + 0],
        k_sh[4 * int(lane) + 1],
        k_sh[4 * int(lane) + 2],
        k_sh[4 * int(lane) + 3]);
  } else {
    for (int i = 0; i < n_per_t; ++i) {
      qv[i] = q_sh[n_per_t * int(lane) + i];
      kv[i] = k_sh[n_per_t * int(lane) + i];
    }
  }

  for (int td = 0; td < n_dv; td += rif) {
    const int dv0 = int(sg) * n_dv + td;
    float4 sn0(0.0f), sn1(0.0f);
    if (td + rif < n_dv) {
      sn0 = load_state_v4(dv0 + rif);
      if (rif == 2) {
        sn1 = load_state_v4(dv0 + rif + 1);
      }
    }
    sc0 *= g;
    float m0 = dot(sc0, kv);
    if (rif == 2) {
      sc1 *= g;
      float m1 = dot(sc1, kv);
      const float2 m2 = simd_sum(float2(m0, m1));
      const float d0 = (v_sh[dv0] - m2.x) * beta;
      const float d1 = (v_sh[dv0 + 1] - m2.y) * beta;
      sc0 += kv * d0;
      sc1 += kv * d1;
      const float2 o2 = simd_sum(float2(dot(sc0, qv), dot(sc1, qv)));
      store_state_v4(dv0, sc0);
      store_state_v4(dv0 + 1, sc1);
      if (lane == 0u) {
        v_sh[dv0] = o2.x;
        v_sh[dv0 + 1] = o2.y;
      }
    } else {
      m0 = simd_sum(m0);
      const float d0 = (v_sh[dv0] - m0) * beta;
      sc0 += kv * d0;
      const float o0 = simd_sum(dot(sc0, qv));
      store_state_v4(dv0, sc0);
      if (lane == 0u) {
        v_sh[dv0] = o0;
      }
    }
    if (td + rif < n_dv) {
      sc0 = sn0;
      sc1 = sn1;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint t = sg * 32u + lane;
  const uint total_t = uint(SG) * 32u;
  for (uint gi = t; gi < uint(NG); gi += total_t) {
    float s = 0.0f;
    for (int i = 0; i < gs; ++i) {
      const float o = v_sh[int(gi) * gs + i];
      s = metal::fma(o, o, s);
    }
    g_sh_arr[gi] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int s = 0; s < NG; ++s) {
    tot += g_sh_arr[s];
  }
  const float rms_denom =
      metal::fast::rsqrt(metal::precise::divide(tot, float(Dv)) + p.norm_eps);

  for (uint r = t; r < uint(Dv); r += total_t) {
    const float nw = kq_gdns_nw_f32
        ? static_cast<const device float*>(norm_weight_raw)[r]
        : float(static_cast<const device InT*>(norm_weight_raw)[r]);
    const float xn = v_sh[r] * rms_denom * nw;
    const float zv = kq_gdns_qkvz_packed
        ? float(cq[size_t(conv_dim) + size_t(hv_idx) * size_t(Dv) + size_t(r)])
        : float(z[size_t(n) * size_t(Dv) + size_t(r)]);
    const float sig =
        metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-zv));
    const float gate = kq_gdns_gate_sigmoid ? sig : zv * sig;
    y[size_t(n) * size_t(Dv) + size_t(r)] = InT(gate * xn);
  }
}

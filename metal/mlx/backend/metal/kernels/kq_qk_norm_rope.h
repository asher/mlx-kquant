// Fused per-head RMSNorm and optional interleaved RoPE of attention q and k,
// both in one dispatch:
//
//   y = x * rsqrt(mean(x^2) + eps) * w
//   mode 0 (table):  cos[l, i], sin[l, i] from tables
//   mode 1 (direct): theta = (offsets[b * off_stride] + l) * rope_scale *
//                    base^(-2i / D), interleaved pairs rotated in place
//   mode 2 (none):   no rotation (norm + transpose only)
//
// q is [B, L, Hq, D] and k is [B, L, Hk, D], read in place through their
// strides (slices of a fused qkv output need no copy). q_out [B, Hq, L, D]
// and k_out [B, Hk, L, D] are row-contiguous in attention layout. Norm weights
// are [D] in float32 (kq_qknr_w_f32=true) or T (kq_qknr_w_f32=false).
//
// One threadgroup per (b, l) row. A group of KQ_QKNR_LPR lanes covers one
// head row of D, EPL = D / KQ_QKNR_LPR elements per lane, so a simdgroup
// covers 32 / KQ_QKNR_LPR head rows per pass and the simdgroups walk all
// Hq + Hk head rows of q, then k. A lane computes or loads its cos, sin and
// weight values once per row and reuses them across heads. All math in f32,
// one round at the write.

#pragma once

#define KQ_QKNR_LPR 16
#define KQ_QKNR_UNROLL 2

constant bool kq_qknr_vec [[function_constant(350)]];
constant int kq_qknr_rope_mode_fc [[function_constant(351)]];
constant int kq_qknr_rope_mode =
    is_function_constant_defined(kq_qknr_rope_mode_fc) ? kq_qknr_rope_mode_fc
                                                       : 0;
constant bool kq_qknr_w_f32_fc [[function_constant(352)]];
constant bool kq_qknr_w_f32 =
    is_function_constant_defined(kq_qknr_w_f32_fc) ? kq_qknr_w_f32_fc : true;

// Mirror of the host-side KQQkNormRopeParams (kquant_qk_norm_rope.cpp); the
// layouts must match field for field. Strides are in elements.
struct KQQkNormRopeParams {
  int64_t q_b;
  int64_t q_l;
  int64_t q_h;
  int64_t q_d;
  int64_t k_b;
  int64_t k_l;
  int64_t k_h;
  int64_t k_d;
  int L;
  int Hq;
  int Hk;
  int off_stride;
  float eps;
  float neg_log2_base_step;
  float rope_scale;
  int pad;
};

template <typename T, int EPL, int VW>
METAL_FUNC void kq_qknr_load(const device T* src, int64_t sd, thread float* x) {
  if (kq_qknr_vec) {
    using V = metal::vec<T, VW>;
    for (int i = 0; i < EPL; i += VW) {
      const V v = *reinterpret_cast<const device V*>(src + i);
      for (int t = 0; t < VW; ++t) {
        x[i + t] = float(v[t]);
      }
    }
  } else {
    for (int i = 0; i < EPL; ++i) {
      x[i] = float(src[i * sd]);
    }
  }
}

template <typename T, int D>
[[kernel]] void kq_qk_norm_rope(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device void* qw_raw [[buffer(2)]],
    const device void* kw_raw [[buffer(3)]],
    const device float* cosv [[buffer(4)]],
    const device float* sinv [[buffer(5)]],
    device T* q_out [[buffer(6)]],
    device T* k_out [[buffer(7)]],
    const constant KQQkNormRopeParams& p [[buffer(8)]],
    const device int* offsets [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int LPR = KQ_QKNR_LPR;
  constexpr int EPL = D / LPR;
  constexpr int VW = (EPL % 4 == 0) ? 4 : 2;
  constexpr int RPS = 32 / LPR;
  constexpr int U = KQ_QKNR_UNROLL;
  static_assert(D % (2 * LPR) == 0 && EPL % VW == 0, "unsupported head dim");

  const int L = p.L;
  const int Hq = p.Hq;
  const int Hk = p.Hk;
  const int total_h = Hq + Hk;
  const int b = int(row) / L;
  const int l = int(row) - b * L;
  const int c0 = (int(lane) % LPR) * EPL;

  float cs[EPL / 2], sn[EPL / 2], wq[EPL], wk[EPL];
  if (kq_qknr_rope_mode == 0) {
    const device float* cr = cosv + int64_t(l) * (D / 2) + c0 / 2;
    const device float* sr = sinv + int64_t(l) * (D / 2) + c0 / 2;
    for (int i = 0; i < EPL / 2; ++i) {
      cs[i] = cr[i];
      sn[i] = sr[i];
    }
  } else if (kq_qknr_rope_mode == 1) {
    const int pos = offsets[b * p.off_stride] + l;
    const float fpos = float(pos) * p.rope_scale;
    for (int i = 0; i < EPL / 2; ++i) {
      const int pair_idx = c0 / 2 + i;
      const float inv_freq =
          metal::precise::exp2(float(pair_idx) * p.neg_log2_base_step);
      const float theta = fpos * inv_freq;
      sn[i] = metal::precise::sincos(theta, cs[i]);
    }
  }
  if (kq_qknr_w_f32) {
    const device float* qw = (const device float*)qw_raw;
    const device float* kw = (const device float*)kw_raw;
    for (int i = 0; i < EPL; ++i) {
      wq[i] = qw[c0 + i];
      wk[i] = kw[c0 + i];
    }
  } else {
    const device T* qw = (const device T*)qw_raw;
    const device T* kw = (const device T*)kw_raw;
    for (int i = 0; i < EPL; ++i) {
      wq[i] = float(qw[c0 + i]);
      wk[i] = float(kw[c0 + i]);
    }
  }

  const device T* qr = q + b * p.q_b + l * p.q_l + c0 * p.q_d;
  const device T* kr = k + b * p.k_b + l * p.k_l + c0 * p.k_d;
  // Output row (b, 0, l) of [B, H, L, D]; head h adds h * L * D.
  const int64_t q_obase = (int64_t(b) * Hq * L + l) * D + c0;
  const int64_t k_obase = (int64_t(b) * Hk * L + l) * D + c0;
  const int64_t ohead = int64_t(L) * D;
  const int step = int(nsg) * RPS;

  for (int j0 = int(sg) * RPS + int(lane) / LPR; j0 < total_h; j0 += step * U) {
    float x[U][EPL];
    bool act[U], isk[U];
    int hh[U];
    for (int u = 0; u < U; ++u) {
      const int j = j0 + u * step;
      act[u] = j < total_h;
      isk[u] = j >= Hq;
      hh[u] = isk[u] ? j - Hq : j;
      if (act[u]) {
        const device T* src = isk[u] ? kr + hh[u] * p.k_h : qr + hh[u] * p.q_h;
        kq_qknr_load<T, EPL, VW>(src, isk[u] ? p.k_d : p.q_d, x[u]);
      } else {
        for (int i = 0; i < EPL; ++i) {
          x[u][i] = 0.0f;
        }
      }
    }
    for (int u = 0; u < U; ++u) {
      float ss = 0.0f;
      for (int i = 0; i < EPL; ++i) {
        ss = metal::fma(x[u][i], x[u][i], ss);
      }
      for (int o = LPR / 2; o >= 1; o >>= 1) {
        ss += simd_shuffle_xor(ss, ushort(o));
      }
      if (!act[u]) {
        continue;
      }
      const float inv = metal::precise::rsqrt(ss / float(D) + p.eps);
      float y[EPL];
      for (int i = 0; i < EPL; ++i) {
        y[i] = x[u][i] * inv * (isk[u] ? wk[i] : wq[i]);
      }
      device T* dst = isk[u] ? k_out + k_obase + hh[u] * ohead
                             : q_out + q_obase + hh[u] * ohead;
      using V = metal::vec<T, VW>;
      if (kq_qknr_rope_mode == 2) {
        for (int i = 0; i < EPL; i += VW) {
          V v;
          for (int t = 0; t < VW; ++t) {
            v[t] = T(y[i + t]);
          }
          *reinterpret_cast<device V*>(dst + i) = v;
        }
      } else {
        for (int i = 0; i < EPL; i += VW) {
          V v;
          for (int t = 0; t < VW; t += 2) {
            const int e = i + t;
            const float a = y[e];
            const float c = y[e + 1];
            v[t] = T(a * cs[e / 2] - c * sn[e / 2]);
            v[t + 1] = T(a * sn[e / 2] + c * cs[e / 2]);
          }
          *reinterpret_cast<device V*>(dst + i) = v;
        }
      }
    }
  }
}

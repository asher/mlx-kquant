// Fused per-head RMSNorm and optional interleaved RoPE of attention q and k,
// both in one dispatch:
//
//   y = x * rsqrt(mean(x^2) + eps) * w
//   mode 0 (table):  cos[l, i], sin[l, i] from tables
//   mode 1 (direct): theta = (offsets[b * off_stride] + l) * rope_scale *
//                    base^(-2i / D), interleaved pairs rotated in place
//   mode 2 (none):   no rotation (norm + transpose only, f32 rounding)
//   mode 3 (neox):   direct non-interleaved split-half RoPE on the first
//                    rotary_dims channels (rotary_dims / 2 a power-of-2
//                    multiple of EPL), matching stock rms_norm -> rope
//                    intermediate T rounding.
//   mode 4 (neox_none): no rotation, norm + transpose only with stock
//                    rms_norm T(w * float(T(x * inv))) rounding.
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
// weight values once per row and reuses them across heads. Modes 0..2 keep
// f32 math with one round at the write; mode 3 rounds to T after rms_norm to
// match mx.fast.rms_norm followed by mx.fast.rope.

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
constant bool kq_qknr_one_pass_fc [[function_constant(353)]];
constant bool kq_qknr_one_pass =
    is_function_constant_defined(kq_qknr_one_pass_fc) ? kq_qknr_one_pass_fc
                                                      : false;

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
  int rotary_dims;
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
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int LPR = KQ_QKNR_LPR;
  constexpr int EPL = D / LPR;
  constexpr int VW = (EPL % 4 == 0) ? 4 : 2;
  constexpr int RPS = 32 / LPR;
  constexpr int U = KQ_QKNR_UNROLL;
  static_assert(D % (2 * LPR) == 0 && EPL % VW == 0, "unsupported head dim");

  const uint row = tgid.x;
  const int L = p.L;
  const int Hq = p.Hq;
  const int Hk = p.Hk;
  const int total_h = Hq + Hk;
  const int b = int(row) / L;
  const int l = int(row) - b * L;
  const int local_lane = int(lane) % LPR;
  const int c0 = local_lane * EPL;

  const int neox_half = p.rotary_dims / 2;
  const int neox_half_lanes = neox_half / EPL;

  float cs[EPL], sn[EPL];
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
  } else if (kq_qknr_rope_mode == 3) {
    if (local_lane < 2 * neox_half_lanes) {
      const int pos = offsets[b * p.off_stride] + l;
      const float fpos = float(pos) * p.rope_scale;
      const int fbase = local_lane < neox_half_lanes ? c0 : c0 - neox_half;
      for (int i = 0; i < EPL; ++i) {
        const float inv_freq =
            metal::precise::exp2(float(fbase + i) * p.neg_log2_base_step);
        const float theta = fpos * inv_freq;
        sn[i] = metal::precise::sincos(theta, cs[i]);
      }
    }
  }

  const device T* qr = q + b * p.q_b + l * p.q_l + c0 * p.q_d;
  const device T* kr = k + b * p.k_b + l * p.k_l + c0 * p.k_d;
  // Output row (b, 0, l) of [B, H, L, D]; head h adds h * L * D.
  const int64_t q_obase = (int64_t(b) * Hq * L + l) * D + c0;
  const int64_t k_obase = (int64_t(b) * Hk * L + l) * D + c0;
  const int64_t ohead = int64_t(L) * D;

  // One-pass decode path: grid.y covers head pairs (1 simdgroup = 2 heads per
  // threadgroup) so each thread loads only its own weight vector and 1 head of
  // activations, eliminating register spills at D=256 and spreading decode
  // heads across GPU cores.
  if (kq_qknr_one_pass) {
    const int j = int(tgid.y) * RPS + int(lane) / LPR;
    const bool act = j < total_h;
    const bool isk = j >= Hq;
    const int hh = isk ? j - Hq : j;
    float w[EPL];
    if (kq_qknr_w_f32) {
      const device float* wp = (const device float*)(isk ? kw_raw : qw_raw);
      for (int i = 0; i < EPL; ++i) {
        w[i] = wp[c0 + i];
      }
    } else {
      const device T* wp = (const device T*)(isk ? kw_raw : qw_raw);
      for (int i = 0; i < EPL; ++i) {
        w[i] = float(wp[c0 + i]);
      }
    }
    float x[EPL];
    if (act) {
      const device T* src = isk ? kr + hh * p.k_h : qr + hh * p.q_h;
      kq_qknr_load<T, EPL, VW>(src, isk ? p.k_d : p.q_d, x);
    } else {
      for (int i = 0; i < EPL; ++i) {
        x[i] = 0.0f;
      }
    }
    float ss = 0.0f;
    for (int i = 0; i < EPL; ++i) {
      ss = metal::fma(x[i], x[i], ss);
    }
    for (int o = LPR / 2; o >= 1; o >>= 1) {
      ss += simd_shuffle_xor(ss, ushort(o));
    }
    const float inv = metal::precise::rsqrt(ss / float(D) + p.eps);
    device T* dst =
        isk ? k_out + k_obase + hh * ohead : q_out + q_obase + hh * ohead;
    using V = metal::vec<T, VW>;
    if (kq_qknr_rope_mode == 3) {
      for (int i = 0; i < EPL; ++i) {
        x[i] = float(T(w[i] * float(T(x[i] * inv))));
      }
      // Keep simd_shuffle_xor convergent across all 32 lanes; shuffle VW
      // elements at a time to avoid holding an extra EPL array in registers.
      for (int i = 0; i < EPL; i += VW) {
        float part[VW];
        for (int t = 0; t < VW; ++t) {
          part[t] = simd_shuffle_xor(x[i + t], ushort(neox_half_lanes));
        }
        if (act) {
          V v;
          if (local_lane < neox_half_lanes) {
            for (int t = 0; t < VW; ++t) {
              v[t] = T(x[i + t] * cs[i + t] - part[t] * sn[i + t]);
            }
          } else if (local_lane < 2 * neox_half_lanes) {
            for (int t = 0; t < VW; ++t) {
              v[t] = T(part[t] * sn[i + t] + x[i + t] * cs[i + t]);
            }
          } else {
            for (int t = 0; t < VW; ++t) {
              v[t] = T(x[i + t]);
            }
          }
          *reinterpret_cast<device V*>(dst + i) = v;
        }
      }
      return;
    }
    if (!act) {
      return;
    }
    if (kq_qknr_rope_mode == 4) {
      for (int i = 0; i < EPL; i += VW) {
        V v;
        for (int t = 0; t < VW; ++t) {
          v[t] = T(w[i + t] * float(T(x[i + t] * inv)));
        }
        *reinterpret_cast<device V*>(dst + i) = v;
      }
      return;
    }
    for (int i = 0; i < EPL; ++i) {
      x[i] = x[i] * inv * w[i];
    }
    if (kq_qknr_rope_mode == 2) {
      for (int i = 0; i < EPL; i += VW) {
        V v;
        for (int t = 0; t < VW; ++t) {
          v[t] = T(x[i + t]);
        }
        *reinterpret_cast<device V*>(dst + i) = v;
      }
    } else {
      for (int i = 0; i < EPL; i += VW) {
        V v;
        for (int t = 0; t < VW; t += 2) {
          const int e = i + t;
          const float a = x[e];
          const float c = x[e + 1];
          v[t] = T(a * cs[e / 2] - c * sn[e / 2]);
          v[t + 1] = T(a * sn[e / 2] + c * cs[e / 2]);
        }
        *reinterpret_cast<device V*>(dst + i) = v;
      }
    }
    return;
  }

  float wq[EPL], wk[EPL];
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

  const int step = int(nsg) * RPS;

  for (int j_base = int(sg) * RPS; j_base < total_h; j_base += step * U) {
    float x[U][EPL];
    bool act[U], isk[U];
    int hh[U];
    for (int u = 0; u < U; ++u) {
      const int j = j_base + int(lane) / LPR + u * step;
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
      if (kq_qknr_rope_mode == 3) {
        const float inv = metal::precise::rsqrt(ss / float(D) + p.eps);
        for (int i = 0; i < EPL; ++i) {
          const float wi = isk[u] ? wk[i] : wq[i];
          x[u][i] = float(T(wi * float(T(x[u][i] * inv))));
        }
        device T* dst = isk[u] ? k_out + k_obase + hh[u] * ohead
                               : q_out + q_obase + hh[u] * ohead;
        using V = metal::vec<T, VW>;
        // Keep simd_shuffle_xor convergent across all lanes in the simdgroup.
        for (int i = 0; i < EPL; i += VW) {
          float part[VW];
          for (int t = 0; t < VW; ++t) {
            part[t] = simd_shuffle_xor(x[u][i + t], ushort(neox_half_lanes));
          }
          if (act[u]) {
            V v;
            if (local_lane < neox_half_lanes) {
              for (int t = 0; t < VW; ++t) {
                v[t] = T(x[u][i + t] * cs[i + t] - part[t] * sn[i + t]);
              }
            } else if (local_lane < 2 * neox_half_lanes) {
              for (int t = 0; t < VW; ++t) {
                v[t] = T(part[t] * sn[i + t] + x[u][i + t] * cs[i + t]);
              }
            } else {
              for (int t = 0; t < VW; ++t) {
                v[t] = T(x[u][i + t]);
              }
            }
            *reinterpret_cast<device V*>(dst + i) = v;
          }
        }
        continue;
      }
      if (!act[u]) {
        continue;
      }
      const float inv = metal::precise::rsqrt(ss / float(D) + p.eps);
      device T* dst = isk[u] ? k_out + k_obase + hh[u] * ohead
                             : q_out + q_obase + hh[u] * ohead;
      using V = metal::vec<T, VW>;
      if (kq_qknr_rope_mode == 4) {
        for (int i = 0; i < EPL; i += VW) {
          V v;
          for (int t = 0; t < VW; ++t) {
            const float wi = isk[u] ? wk[i + t] : wq[i + t];
            v[t] = T(wi * float(T(x[u][i + t] * inv)));
          }
          *reinterpret_cast<device V*>(dst + i) = v;
        }
        continue;
      }
      float y[EPL];
      for (int i = 0; i < EPL; ++i) {
        y[i] = x[u][i] * inv * (isk[u] ? wk[i] : wq[i]);
      }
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

// Chunked gated delta rule (GDN: scalar per-head decay) prefill on the
// tensor-op (NAX) tiles of MLX's steel attention (MIT; see
// mlx_kquant/licenses/). Three-stage chunk-parallel WY decomposition over
// 32-token chunks:
//
//   Stage 1 (kq_gdn_chunk_prep_nax): 1 TG per (batch, head, chunk), 128
//     threads. Computes K@K^T -> A^T, K@Q^T -> P^T, solves (I + A^T) X = I,
//     forms M = diag(beta) X, and computes W_pre = M^T (diag(eg) K) [32x128]
//     and U_pre^T = V^T M [128x32] in parallel across all chunks.
//   Stage 2 (kq_gdn_chunk_state_nax): 8 TGs per (batch, head), 1 simdgroup
//     (32 threads, 16 value rows) per TG, zero threadgroup memory and zero
//     barriers. Walks the chunks sequentially with the [16x128] state slice
//     in fp32 registers:
//       U^T       = U_pre^T - S W_pre^T
//       O_inter^T = (S Q^T) diag(eg)
//       S         = exp(gamma_31) S + (U^T diag(ex)) K
//   Stage 3 (kq_gdn_chunk_out_nax): 1 TG per (batch, head, chunk), 128
//     threads. Computes O^T = O_inter^T + U^T P^T and stores y coalesced.
//
// q, k [B, T, Hk, 128] and v [B, T, Hv, 128] in T (Hv % Hk == 0);
// state [B, Hv, 128, 128] fp32; any T >= 1 (bounds-checked in-kernel).

#pragma once

#include <metal_stdlib>

#include "mlx/backend/metal/kernels/steel/attn/nax.h"
#include "mlx/backend/metal/kernels/steel/utils.h"
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;
using namespace mlx::steel;

namespace kq_gdn {

constant constexpr int C = 32; // tokens per chunk
constant constexpr int D = 128; // Dk == Dv
constant constexpr int SLD = D + 8; // staged tile row stride (16-bit elements)
constant constexpr int MLD = C + 4; // 32 x 32 fp32 matrix row stride

using ffrag = BaseNAXFrag::dtype_frag_t<float>;

template <typename T>
using tfrag = BaseNAXFrag::dtype_frag_t<T>;

template <typename T>
METAL_FUNC void
split_hi_lo(const thread ffrag& f, thread tfrag<T>& hi, thread tfrag<T>& lo) {
  hi = tfrag<T>(f);
  lo = tfrag<T>(f - ffrag(hi));
}

template <typename T>
METAL_FUNC void load_frag4(thread tfrag<T>& f, const threadgroup T* p) {
  using v4 = metal::vec<T, 4>;
  const short2 sc = BaseNAXFrag::get_coord();
  p += sc.y * SLD + sc.x;
  f = tfrag<T>(
      *reinterpret_cast<const threadgroup v4*>(p),
      *reinterpret_cast<const threadgroup v4*>(p + 8 * SLD));
}

template <typename DstT, typename SrcT>
METAL_FUNC void
load_dev4(thread tfrag<DstT>& f, const device SrcT* p, const size_t stride) {
  using v4s = metal::vec<SrcT, 4>;
  using v4d = metal::vec<DstT, 4>;
  const short2 sc = BaseNAXFrag::get_coord();
  p += size_t(sc.y) * stride + sc.x;
  f = tfrag<DstT>(
      v4d(*reinterpret_cast<const device v4s*>(p)),
      v4d(*reinterpret_cast<const device v4s*>(p + size_t(8) * stride)));
}

template <typename DstT, typename SrcT>
METAL_FUNC void load_dev4_rows(
    thread tfrag<DstT>& f,
    const device SrcT* p,
    const size_t stride,
    const int lim_rows) {
  using v4s = metal::vec<SrcT, 4>;
  using v4d = metal::vec<DstT, 4>;
  const short2 sc = BaseNAXFrag::get_coord();
  const int r0 = sc.y;
  const int r1 = sc.y + 8;
  v4d lo = (r0 < lim_rows) ? v4d(*reinterpret_cast<const device v4s*>(
                                 p + size_t(r0) * stride + sc.x))
                           : v4d(0);
  v4d hi = (r1 < lim_rows) ? v4d(*reinterpret_cast<const device v4s*>(
                                 p + size_t(r1) * stride + sc.x))
                           : v4d(0);
  f = tfrag<DstT>(lo, hi);
}

template <typename SrcT>
METAL_FUNC void
load_dev4_f(thread ffrag& f, const device SrcT* p, const size_t stride) {
  using v4s = metal::vec<SrcT, 4>;
  const short2 sc = BaseNAXFrag::get_coord();
  p += size_t(sc.y) * stride + sc.x;
  f = ffrag(
      float4(*reinterpret_cast<const device v4s*>(p)),
      float4(*reinterpret_cast<const device v4s*>(p + size_t(8) * stride)));
}

template <typename DstT>
METAL_FUNC void
store_dev4(const thread ffrag& f, device DstT* p, const size_t stride) {
  using v4d = metal::vec<DstT, 4>;
  const short2 sc = BaseNAXFrag::get_coord();
  p += size_t(sc.y) * stride + sc.x;
  *reinterpret_cast<device v4d*>(p) =
      v4d(DstT(f[0]), DstT(f[1]), DstT(f[2]), DstT(f[3]));
  *reinterpret_cast<device v4d*>(p + size_t(8) * stride) =
      v4d(DstT(f[4]), DstT(f[5]), DstT(f[6]), DstT(f[7]));
}

template <typename T>
METAL_FUNC void mma_bt(
    thread ffrag& c0,
    thread ffrag& c1,
    const thread tfrag<T>& a,
    const threadgroup T* bt,
    const short kk) {
  tfrag<T> b0, b1;
  load_frag4(b0, bt + kk * 16);
  load_frag4(b1, bt + 16 * SLD + kk * 16);
  BaseNAXFrag::mma(
      c0,
      c1,
      a,
      metal::bool_constant<false>{},
      b0,
      b1,
      metal::bool_constant<true>{});
}

template <typename ST, typename SrcT, typename STile>
METAL_FUNC void mma_s_dev_bt(
    thread ffrag& c0,
    thread ffrag& c1,
    const thread STile& S,
    const device SrcT* bt,
    const size_t stride,
    const int lim_rows) {
  ffrag d0 = ffrag(0), d1 = ffrag(0);
  c0 = ffrag(0);
  c1 = ffrag(0);
  const bool full = lim_rows >= C;
  STEEL_PRAGMA_UNROLL
  for (short kk = 0; kk < 8; kk += 2) {
    const tfrag<ST> a0 = tfrag<ST>(S.frag_at(0, kk));
    const tfrag<ST> a1 = tfrag<ST>(S.frag_at(0, kk + 1));
    tfrag<ST> b0, b1, b2, b3;
    if (full) {
      load_dev4<ST, SrcT>(b0, bt + kk * 16, stride);
      load_dev4<ST, SrcT>(b1, bt + size_t(16) * stride + kk * 16, stride);
      load_dev4<ST, SrcT>(b2, bt + (kk + 1) * 16, stride);
      load_dev4<ST, SrcT>(b3, bt + size_t(16) * stride + (kk + 1) * 16, stride);
    } else {
      load_dev4_rows<ST, SrcT>(b0, bt + kk * 16, stride, lim_rows);
      load_dev4_rows<ST, SrcT>(
          b1, bt + size_t(16) * stride + kk * 16, stride, lim_rows - 16);
      load_dev4_rows<ST, SrcT>(b2, bt + (kk + 1) * 16, stride, lim_rows);
      load_dev4_rows<ST, SrcT>(
          b3, bt + size_t(16) * stride + (kk + 1) * 16, stride, lim_rows - 16);
    }
    BaseNAXFrag::mma(
        c0,
        c1,
        a0,
        metal::bool_constant<false>{},
        b0,
        b1,
        metal::bool_constant<true>{});
    BaseNAXFrag::mma(
        d0,
        d1,
        a1,
        metal::bool_constant<false>{},
        b2,
        b3,
        metal::bool_constant<true>{});
  }
  c0 += d0;
  c1 += d1;
}

template <typename T>
METAL_FUNC T gdn_sigmoid(T x) {
  const float xf = float(x);
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(xf)));
  return T((xf < 0.0f) ? y : 1.0f - y);
}

METAL_FUNC float gdn_log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::infinity()) {
    return metal::numeric_limits<float>::infinity();
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::log(xp1) / (xp1 - 1.0f));
}

METAL_FUNC float gdn_logaddexp(float x, float y) {
  if (metal::isnan(x) || metal::isnan(y)) {
    return metal::numeric_limits<float>::quiet_NaN();
  }
  constexpr float inf = metal::numeric_limits<float>::infinity();
  float maxval = metal::max(x, y);
  float minval = metal::min(x, y);
  return (minval == -inf || maxval == inf)
      ? maxval
      : (maxval + gdn_log1p(metal::exp(minval - maxval)));
}

} // namespace kq_gdn

// ---- Stage 1: per-chunk parallel WY preparation ---------------------------
template <typename T, bool GATED>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_gdn_chunk_prep_nax(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device void* gate_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]],
    const device float* a_log [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    device bfloat16_t* w_buf [[buffer(7)]],
    device bfloat16_t* u_buf [[buffer(8)]],
    device float* p_buf [[buffer(9)]],
    device float* gam_buf [[buffer(10)]],
    const constant int& T_len [[buffer(11)]],
    const constant int& Hk [[buffer(12)]],
    const constant int& Hv [[buffer(13)]],
    const constant int& NC [[buffer(14)]],
    const constant int& tiled [[buffer(15)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  using namespace kq_gdn;
  using ST = bfloat16_t;
  using tf = tfrag<ST>;
  using v4_in = metal::vec<T, 4>;
  using v4_st = metal::vec<ST, 4>;

  threadgroup ST st0[C * SLD]; // K -> Khat [32 x 128]
  threadgroup ST st1[C * SLD]; // Q -> V    [32 x 128]
  threadgroup float mA[C * MLD]; // A^T -> M = diag(beta) T^T
  threadgroup float mP[C * MLD]; // P^T -> M^T
  threadgroup float bet[C];
  threadgroup float gam[C];
  threadgroup float eg[C];

  const int chunk_id = int(tgid.x);
  const int head_linear = chunk_id / NC;
  const int c_idx = chunk_id % NC;
  const int b = head_linear / Hv;
  const int hv = head_linear % Hv;
  const int hk = tiled ? (hv % Hk) : (hv / (Hv / Hk));
  const int t0 = c_idx * C;
  const int sg = int(simd_group_id);

  const size_t HkD = size_t(Hk) * D;
  const size_t HvD = size_t(Hv) * D;

  const device T* qb = q + (size_t(b) * T_len * Hk + hk) * D;
  const device T* kb = k + (size_t(b) * T_len * Hk + hk) * D;
  const device T* vb = v + (size_t(b) * T_len * Hv + hv) * D;
  const device float* lgb =
      static_cast<const device float*>(gate_in) + size_t(b) * T_len * Hv + hv;
  const device float* betb = beta_in + size_t(b) * T_len * Hv + hv;
  const device T* bab =
      static_cast<const device T*>(gate_in) + size_t(b) * T_len * (2 * Hv);

  const float a_neg = GATED ? -metal::precise::exp(a_log[hv]) : 0.0f;
  const float dt_h = GATED ? dt_bias[hv] : 0.0f;

  const short2 sc = BaseNAXFrag::get_coord();
  const int st_r0 = int(tid) >> 5; // 0..3
  const int st_c4 = (int(tid) & 31) * 4; // 0..124
  const int bs_col = int(tid) >> 2; // 0..31
  const int bs_p = int(tid) & 3; // 0..3

  // 1. Stage K -> st0, Q -> st1, and compute gates + prefix sum gamma.
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 8; ++i) {
    const int r = i * 4 + st_r0;
    const int tok = t0 + r;
    v4_st kv = v4_st(0);
    v4_st qv = v4_st(0);
    if (tok < T_len) {
      kv = v4_st(*reinterpret_cast<const device v4_in*>(
          kb + size_t(tok) * HkD + st_c4));
      qv = v4_st(*reinterpret_cast<const device v4_in*>(
          qb + size_t(tok) * HkD + st_c4));
    }
    *reinterpret_cast<threadgroup v4_st*>(st0 + r * SLD + st_c4) = kv;
    *reinterpret_cast<threadgroup v4_st*>(st1 + r * SLD + st_c4) = qv;
  }

  if (tid < uint(C)) {
    const int r = int(tid);
    const int tok = t0 + r;
    float lg_r = 0.0f;
    float bt_r = 0.0f;
    if (tok < T_len) {
      if (GATED) {
        const size_t bi = size_t(tok) * (2u * Hv);
        const float av = float(bab[bi + Hv + hv]);
        lg_r = a_neg * gdn_logaddexp(av + dt_h, 0.0f);
        bt_r = float(gdn_sigmoid<T>(bab[bi + hv]));
      } else {
        const size_t gi = size_t(tok) * Hv;
        lg_r = lgb[gi];
        bt_r = betb[gi];
      }
    }
    bet[r] = bt_r;
    const float g_pref = simd_prefix_inclusive_sum(lg_r);
    gam[r] = g_pref;
    eg[r] = metal::exp(g_pref);
    gam_buf[size_t(chunk_id) * C + r] = g_pref;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. K @ K^T -> mA (sg 0..1) and K @ Q^T -> mP (sg 2..3).
  ffrag c0 = ffrag(0), c1 = ffrag(0);
  const bool is_a = sg < 2;
  const threadgroup ST* rhs = is_a ? st0 : st1;
  const int k_row0 = (sg & 1) * 16;
  STEEL_PRAGMA_UNROLL
  for (short kk = 0; kk < 8; ++kk) {
    tf a;
    load_frag4(a, st0 + k_row0 * SLD + kk * 16);
    mma_bt<ST>(c0, c1, a, rhs, kk);
  }
  {
    threadgroup float* dst = (is_a ? mA : mP) + k_row0 * MLD;
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < 2; ++nn) {
      const thread ffrag& cf = nn == 0 ? c0 : c1;
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < 8; ++e) {
        const int rl = sc.y + (e >> 2) * 8;
        const int r = k_row0 + rl;
        const int s = nn * 16 + sc.x + (e & 3);
        float out_v = 0.0f;
        if (is_a ? (s > r) : (s >= r)) {
          const float dec = metal::exp(gam[s] - gam[r]);
          out_v = is_a ? (bet[s] * dec * cf[e]) : (dec * cf[e]);
        }
        dst[rl * MLD + s] = out_v;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Store P^T coalesced to p_buf, stage V -> st1, scale st0 -> Khat,
  //    and solve (I + A^T) X = I in registers.
  {
    const int pr = int(tid) >> 3; // 0..15 (2 rows per thread)
    const int pc4 = (int(tid) & 7) * 4; // 0..28
    device float* pb = p_buf + size_t(chunk_id) * (C * C);
    *reinterpret_cast<device float4*>(pb + pr * C + pc4) =
        *reinterpret_cast<const threadgroup float4*>(mP + pr * MLD + pc4);
    *reinterpret_cast<device float4*>(pb + (pr + 16) * C + pc4) =
        *reinterpret_cast<const threadgroup float4*>(
            mP + (pr + 16) * MLD + pc4);
  }

  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 8; ++i) {
    const int r = i * 4 + st_r0;
    const int tok = t0 + r;
    const float egr = eg[r];
    v4_st kv =
        *reinterpret_cast<const threadgroup v4_st*>(st0 + r * SLD + st_c4);
    *reinterpret_cast<threadgroup v4_st*>(st0 + r * SLD + st_c4) =
        v4_st(float4(kv) * egr);
    v4_st vv = v4_st(0);
    if (tok < T_len) {
      vv = v4_st(*reinterpret_cast<const device v4_in*>(
          vb + size_t(tok) * HvD + st_c4));
    }
    *reinterpret_cast<threadgroup v4_st*>(st1 + r * SLD + st_c4) = vv;
  }

  float xr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  STEEL_PRAGMA_UNROLL
  for (int r = C - 1; r >= 0; --r) {
    float acc = 0.0f;
    STEEL_PRAGMA_UNROLL
    for (int m = 0; m < 8; ++m) {
      const int s = bs_p + 4 * m;
      if (s > r) {
        acc += mA[r * MLD + s] * xr[m];
      }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (bs_p == (r & 3)) {
      xr[r >> 2] = (r == bs_col ? 1.0f : 0.0f) - acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // mA = M = diag(beta) T^T; mP = M^T (reusing mP after p_buf store).
  STEEL_PRAGMA_UNROLL
  for (int m = 0; m < 8; ++m) {
    const int s = bs_p + 4 * m;
    const float mv = bet[s] * xr[m];
    mA[s * MLD + bs_col] = mv;
    mP[bs_col * MLD + s] = mv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. sg 0..1: W_pre = M^T @ Khat [32 x 128] -> w_buf (stride 128).
  //    sg 2..3: U_pre^T = V^T @ M  [128 x 32] -> u_buf (stride 32).
  if (sg < 2) {
    const int row0 = sg * 16;
    ffrag w0 = ffrag(0), w1 = ffrag(0), w2 = ffrag(0), w3 = ffrag(0);
    ffrag w4 = ffrag(0), w5 = ffrag(0), w6 = ffrag(0), w7 = ffrag(0);
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < 2; ++kk) {
      ffrag af;
      tf ah, al;
      BaseNAXFrag::load(af, mP + row0 * MLD + kk * 16, Int<MLD>{}, Int<1>{});
      split_hi_lo<ST>(af, ah, al);
      tf b0, b1;
      load_frag4(b0, st0 + kk * 16 * SLD + 0 * 16);
      load_frag4(b1, st0 + kk * 16 * SLD + 1 * 16);
      BaseNAXFrag::mma(
          w0,
          w1,
          ah,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          w0,
          w1,
          al,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});

      load_frag4(b0, st0 + kk * 16 * SLD + 2 * 16);
      load_frag4(b1, st0 + kk * 16 * SLD + 3 * 16);
      BaseNAXFrag::mma(
          w2,
          w3,
          ah,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          w2,
          w3,
          al,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});

      load_frag4(b0, st0 + kk * 16 * SLD + 4 * 16);
      load_frag4(b1, st0 + kk * 16 * SLD + 5 * 16);
      BaseNAXFrag::mma(
          w4,
          w5,
          ah,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          w4,
          w5,
          al,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});

      load_frag4(b0, st0 + kk * 16 * SLD + 6 * 16);
      load_frag4(b1, st0 + kk * 16 * SLD + 7 * 16);
      BaseNAXFrag::mma(
          w6,
          w7,
          ah,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          w6,
          w7,
          al,
          metal::bool_constant<false>{},
          b0,
          b1,
          metal::bool_constant<false>{});
    }
    device ST* wp = w_buf + size_t(chunk_id) * (C * D) + size_t(row0) * D;
    store_dev4<ST>(w0, wp + 0 * 16, D);
    store_dev4<ST>(w1, wp + 1 * 16, D);
    store_dev4<ST>(w2, wp + 2 * 16, D);
    store_dev4<ST>(w3, wp + 3 * 16, D);
    store_dev4<ST>(w4, wp + 4 * 16, D);
    store_dev4<ST>(w5, wp + 5 * 16, D);
    store_dev4<ST>(w6, wp + 6 * 16, D);
    store_dev4<ST>(w7, wp + 7 * 16, D);
  } else {
    // Load M [32 x 32] hi/lo fragments once, reuse across all 4 value strips.
    tf m00h, m00l, m01h, m01l, m10h, m10l, m11h, m11l;
    {
      ffrag bf;
      BaseNAXFrag::load(bf, mA + 0 * 16 * MLD + 0, Int<MLD>{}, Int<1>{});
      split_hi_lo<ST>(bf, m00h, m00l);
      BaseNAXFrag::load(bf, mA + 0 * 16 * MLD + 16, Int<MLD>{}, Int<1>{});
      split_hi_lo<ST>(bf, m01h, m01l);
      BaseNAXFrag::load(bf, mA + 1 * 16 * MLD + 0, Int<MLD>{}, Int<1>{});
      split_hi_lo<ST>(bf, m10h, m10l);
      BaseNAXFrag::load(bf, mA + 1 * 16 * MLD + 16, Int<MLD>{}, Int<1>{});
      split_hi_lo<ST>(bf, m11h, m11l);
    }
    device ST* ub = u_buf + size_t(chunk_id) * (D * C);
    const int dv_base = (sg - 2) * 64;
    STEEL_PRAGMA_UNROLL
    for (int s = 0; s < 4; ++s) {
      const int dv0 = dv_base + s * 16;
      ffrag u0 = ffrag(0), u1 = ffrag(0);
      tf v0, v1;
      BaseNAXFrag::load(v0, st1 + 0 * 16 * SLD + dv0, Int<1>{}, Int<SLD>{});
      BaseNAXFrag::load(v1, st1 + 1 * 16 * SLD + dv0, Int<1>{}, Int<SLD>{});
      BaseNAXFrag::mma(
          u0,
          u1,
          v0,
          metal::bool_constant<false>{},
          m00h,
          m01h,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          u0,
          u1,
          v0,
          metal::bool_constant<false>{},
          m00l,
          m01l,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          u0,
          u1,
          v1,
          metal::bool_constant<false>{},
          m10h,
          m11h,
          metal::bool_constant<false>{});
      BaseNAXFrag::mma(
          u0,
          u1,
          v1,
          metal::bool_constant<false>{},
          m10l,
          m11l,
          metal::bool_constant<false>{});
      store_dev4<ST>(u0, ub + size_t(dv0) * C, C);
      store_dev4<ST>(u1, ub + size_t(dv0) * C + 16, C);
    }
  }
}

// ---- Stage 2: inter-chunk state scan (1 simdgroup/TG, 0 barriers, 0 TG mem)
template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void kq_gdn_chunk_state_nax(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device bfloat16_t* w_buf [[buffer(2)]],
    const device bfloat16_t* u_buf [[buffer(3)]],
    const device float* gam_buf [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat16_t* u_out [[buffer(6)]],
    device bfloat16_t* o_inter [[buffer(7)]],
    device float* state_out [[buffer(8)]],
    const constant int& T_len [[buffer(9)]],
    const constant int& Hk [[buffer(10)]],
    const constant int& Hv [[buffer(11)]],
    const constant int& NC [[buffer(12)]],
    const constant int& tiled [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  using namespace kq_gdn;
  using ST = bfloat16_t;
  using tf = tfrag<ST>;
  using stile_t = NAXTile<float, 1, 8>;

  const int head_linear = int(tgid.x) >> 3;
  const int strip = int(tgid.x) & 7;
  const int dv0 = strip * 16;
  const int b = head_linear / Hv;
  const int hv = head_linear % Hv;
  const int hk = tiled ? (hv % Hk) : (hv / (Hv / Hk));

  const size_t HkD = size_t(Hk) * D;
  const device T* qb = q + (size_t(b) * T_len * Hk + hk) * D;
  const device T* kb = k + (size_t(b) * T_len * Hk + hk) * D;
  const size_t soff = (size_t(head_linear) * D + dv0) * D;

  stile_t S;
  S.load(state_in + soff, D);

  const short2 sc = BaseNAXFrag::get_coord();

  for (int c = 0; c < NC; ++c) {
    const int t0 = c * C;
    const int lim = T_len - t0;
    const size_t chunk_id = size_t(head_linear) * NC + c;

    // 1. Load scalar chunk decay factors from gam_buf [32].
    const device float* gp = gam_buf + chunk_id * C;
    const float g31 = gp[C - 1];
    const float gc = metal::exp(g31);
    float eg0[4], eg1[4], ex0[4], ex1[4];
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      const float g0 = gp[sc.x + j];
      const float g1 = gp[16 + sc.x + j];
      eg0[j] = metal::exp(g0);
      eg1[j] = metal::exp(g1);
      ex0[j] = metal::exp(g31 - g0);
      ex1[j] = metal::exp(g31 - g1);
    }

    // 2. U^T = U_pre^T - S @ W_pre^T; O_inter^T = (S @ Q^T) * diag(eg).
    ffrag z0, z1, o0, o1;
    mma_s_dev_bt<ST, ST>(z0, z1, S, w_buf + chunk_id * (C * D), D, C);
    mma_s_dev_bt<ST, T>(o0, o1, S, qb + size_t(t0) * HkD, HkD, lim);

    ffrag up0, up1;
    const device ST* up = u_buf + chunk_id * (D * C) + size_t(dv0) * C;
    load_dev4_f<ST>(up0, up, C);
    load_dev4_f<ST>(up1, up + 16, C);
    ffrag u0 = up0 - z0;
    ffrag u1 = up1 - z1;

    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < 8; ++e) {
      const short j = e & 3;
      o0[e] *= eg0[j];
      o1[e] *= eg1[j];
    }

    device ST* uo = u_out + chunk_id * (D * C) + size_t(dv0) * C;
    device ST* oi = o_inter + chunk_id * (D * C) + size_t(dv0) * C;
    store_dev4<ST>(u0, uo, C);
    store_dev4<ST>(u1, uo + 16, C);
    store_dev4<ST>(o0, oi, C);
    store_dev4<ST>(o1, oi + 16, C);

    // 3. S = gc * S + (U^T * diag(ex)) @ K.
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < 8; ++kk) {
      S.frag_at(0, kk) *= gc;
    }
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < 8; ++e) {
      const short j = e & 3;
      u0[e] *= ex0[j];
      u1[e] *= ex1[j];
    }
    const device T* kp = kb + size_t(t0) * HkD;
    const bool full = lim >= C;
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < 2; ++kk) {
      const tf uh = tf(kk == 0 ? u0 : u1);
      const device T* kr = kp + size_t(kk * 16) * HkD;
      const int rlim = lim - kk * 16;
      STEEL_PRAGMA_UNROLL
      for (short nn = 0; nn < 8; nn += 2) {
        tf b0, b1;
        if (full) {
          load_dev4<ST, T>(b0, kr + nn * 16, HkD);
          load_dev4<ST, T>(b1, kr + (nn + 1) * 16, HkD);
        } else {
          load_dev4_rows<ST, T>(b0, kr + nn * 16, HkD, rlim);
          load_dev4_rows<ST, T>(b1, kr + (nn + 1) * 16, HkD, rlim);
        }
        BaseNAXFrag::mma(
            S.frag_at(0, nn),
            S.frag_at(0, nn + 1),
            uh,
            metal::bool_constant<false>{},
            b0,
            b1,
            metal::bool_constant<false>{});
      }
    }
  }

  S.store(state_out + soff, D);
}

// ---- Stage 3: per-chunk parallel output O = O_inter + P U -----------------
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_gdn_chunk_out_nax(
    const device bfloat16_t* u_out [[buffer(0)]],
    const device bfloat16_t* o_inter [[buffer(1)]],
    const device float* p_buf [[buffer(2)]],
    device T* y [[buffer(3)]],
    const constant int& T_len [[buffer(4)]],
    const constant int& Hv [[buffer(5)]],
    const constant int& NC [[buffer(6)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  using namespace kq_gdn;
  using ST = bfloat16_t;
  using tf = tfrag<ST>;
  using v4_in = metal::vec<T, 4>;

  threadgroup T st_out[C * SLD];

  const int chunk_id = int(tgid.x);
  const int head_linear = chunk_id / NC;
  const int c_idx = chunk_id % NC;
  const int b = head_linear / Hv;
  const int hv = head_linear % Hv;
  const int t0 = c_idx * C;
  const int sg = int(simd_group_id);

  // Load P^T [32 x 32] hi/lo once for both strips.
  tf p00h, p00l, p01h, p01l, p10h, p10l, p11h, p11l;
  {
    const device float* pb = p_buf + size_t(chunk_id) * (C * C);
    ffrag bf;
    BaseNAXFrag::load(bf, pb + 0 * 16 * C + 0, Int<C>{}, Int<1>{});
    split_hi_lo<ST>(bf, p00h, p00l);
    BaseNAXFrag::load(bf, pb + 0 * 16 * C + 16, Int<C>{}, Int<1>{});
    split_hi_lo<ST>(bf, p01h, p01l);
    BaseNAXFrag::load(bf, pb + 1 * 16 * C + 0, Int<C>{}, Int<1>{});
    split_hi_lo<ST>(bf, p10h, p10l);
    BaseNAXFrag::load(bf, pb + 1 * 16 * C + 16, Int<C>{}, Int<1>{});
    split_hi_lo<ST>(bf, p11h, p11l);
  }

  const device ST* ub = u_out + size_t(chunk_id) * (D * C);
  const device ST* ob = o_inter + size_t(chunk_id) * (D * C);
  STEEL_PRAGMA_UNROLL
  for (int s = 0; s < 2; ++s) {
    const int dv0 = sg * 32 + s * 16;
    ffrag o0, o1;
    load_dev4_f<ST>(o0, ob + size_t(dv0) * C, C);
    load_dev4_f<ST>(o1, ob + size_t(dv0) * C + 16, C);
    tf u0, u1;
    load_dev4<ST, ST>(u0, ub + size_t(dv0) * C, C);
    load_dev4<ST, ST>(u1, ub + size_t(dv0) * C + 16, C);
    BaseNAXFrag::mma(
        o0,
        o1,
        u0,
        metal::bool_constant<false>{},
        p00h,
        p01h,
        metal::bool_constant<false>{});
    BaseNAXFrag::mma(
        o0,
        o1,
        u0,
        metal::bool_constant<false>{},
        p00l,
        p01l,
        metal::bool_constant<false>{});
    BaseNAXFrag::mma(
        o0,
        o1,
        u1,
        metal::bool_constant<false>{},
        p10h,
        p11h,
        metal::bool_constant<false>{});
    BaseNAXFrag::mma(
        o0,
        o1,
        u1,
        metal::bool_constant<false>{},
        p10l,
        p11l,
        metal::bool_constant<false>{});
    BaseNAXFrag::store(o0, st_out + dv0, Int<1>{}, Int<SLD>{});
    BaseNAXFrag::store(o1, st_out + 16 * SLD + dv0, Int<1>{}, Int<SLD>{});
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t HvD = size_t(Hv) * D;
  device T* yb = y + (size_t(b) * T_len * Hv + hv) * D;
  const int st_r0 = int(tid) >> 5; // 0..3
  const int st_c4 = (int(tid) & 31) * 4; // 0..124
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 8; ++i) {
    const int r = i * 4 + st_r0;
    const int tok = t0 + r;
    if (tok < T_len) {
      *reinterpret_cast<device v4_in*>(yb + size_t(tok) * HvD + st_c4) =
          *reinterpret_cast<const threadgroup v4_in*>(st_out + r * SLD + st_c4);
    }
  }
}

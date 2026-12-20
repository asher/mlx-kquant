#pragma once

#include "mlx/backend/metal/kernels/kq_rms_rows.h"
#include "mlx/backend/metal/kernels/kq_verify_nax.h"

// Dense row-class kernels: quantized_matmul at 1 to 16 rows of x on NAX
// GPUs, reading the GGUF wire blocks in place.
//
// A threadgroup owns 32 weight rows. Each of its nsg simdgroups decodes
// every weight of those rows in its share of K once, straight into the
// right operand of a matmul2d 16x32x16, and one NAX op applies the decoded
// weights to all the rows of x: lane (fm, q) loads activation row fm into
// left elements 0..3 and row fm + 8 into 4..7, and holds destination rows
// fm and fm + 8. Simdgroup g takes units g, g + nsg, ... of K, and the
// threadgroup sums the simdgroups' tiles in simdgroup order through
// threadgroup memory, so a call is one dispatch with no partials in device
// memory.
//
// Rows past M are zero in the left operand, and the NAX op sums each row
// of the destination alone, so a row's bits do not depend on M. The row
// class (function constant 41, rows 9 to 16) only adds the loads and
// stores of rows 8..15, and nsg (function constant 43) depends on N, K and
// the codec only.
//
// Two decode forms: the codecs of kq_verify_nax.h decode a lane's words of
// a unit straight into half pairs (KqXxxNax), and every other codec
// dequantizes 16 weights at a time with its mat-vec chunk decode
// (KqXxxExt::deq_chunk16, natural order) into half registers.

constant bool kq_rows16_fc [[function_constant(41)]];
constant bool kq_rows16 =
    is_function_constant_defined(kq_rows16_fc) && kq_rows16_fc;
constant int kq_rows_nsg_fc [[function_constant(43)]];
constant int kq_rows_nsg =
    is_function_constant_defined(kq_rows_nsg_fc) ? kq_rows_nsg_fc : 4;
// The weights of a dispatch (function constant 44): 2 to 4 run the multi
// form, where threadgroup t serves the weight whose tg_end is the first
// past t. Function constant 43 is then the nsg all the weights share, or 0
// where each weight takes its own from nsgs: a threadgroup launches the
// largest, and the simdgroups past a weight's own nsg hold no units.
constant int kq_rows_multi_fc [[function_constant(44)]];
constant bool kq_rows_multi =
    is_function_constant_defined(kq_rows_multi_fc) && kq_rows_multi_fc > 1;
// K split over threadgroup rows (function constant 45, 1 when unset):
// threadgroup (t, j) sums units [j U / split, (j + 1) U / split) of the U
// units of row tile t and stores them, times the codec's multiplier, at y
// as float32 partials [split, M, N]; the host's split-K fold adds them in
// split order and applies the output scale.
constant int kq_rows_split_fc [[function_constant(45)]];
constant int kq_rows_split =
    is_function_constant_defined(kq_rows_split_fc) ? kq_rows_split_fc : 1;
// Batched gather_qmm over B slices in grid.z (function constant 47):
// slice tid.z indexes x[lhs_idx[tid.z * lhs_istride] * x_bstride] and
// w[rhs_idx[tid.z * rhs_istride] * w_bstride] and writes y[tid.z * M * N].
constant bool kq_rows_batch_fc [[function_constant(47)]];
constant bool kq_rows_batch =
    is_function_constant_defined(kq_rows_batch_fc) && kq_rows_batch_fc;

// Left elements 0..3 of step s unpacked from one 16-byte load of steps
// (s & ~1) and (s | 1), in xstep's order.
template <typename T>
METAL_FUNC vec<T, 4> kq_rows_x16_unpack(uint4 xu, short s) {
  const vec<T, 2> a = as_type<vec<T, 2>>((s & 1) ? xu.z : xu.x);
  const vec<T, 2> c = as_type<vec<T, 2>>((s & 1) ? xu.w : xu.y);
  return vec<T, 4>(a[0], c[0], a[1], c[1]);
}

// Sums the nsg simdgroups' tiles in simdgroup order and stores rows below
// M. A simdgroup at or past nsg (the multi form) holds a zero tile, meets
// the barriers and stores nothing. Lane (fm, fn) holds rows fm + 8h, columns
// 16f + fn + j, at element 8f + 4h + j. Under kq_rows16 with a fixed nsg
// in 2..8, red holds nsg tiles of all 16 rows so the reduction takes one
// barrier; otherwise red holds nsg tiles of 8 rows and rows 8..15 follow
// rows 0..7 in the same order. Under kq_rms_epi the 16-bit stores go to yc
// (kq_rms_store).
template <typename U, bool kOutScale, typename CC>
METAL_FUNC void kq_rows_store(
    thread CC& cc,
    threadgroup float* red,
    device U* y,
    kq_rms_cptr yc,
    const int N,
    const int M,
    const int n0,
    short fm,
    short fn,
    uint simd_gid,
    uint simd_lid,
    const int nsg,
    float out_mul,
    const device float* out_scale) {
  const short rh = kq_rows16 ? 2 : 1;
  const bool live = int(simd_gid) < nsg;
  if (kq_rows16 && kq_rows_nsg > 1 && kq_rows_nsg <= 8) {
    for (short h = 0; h < 2; ++h) {
      for (short f = 0; f < 2; ++f) {
        for (short j = 0; j < 4; ++j) {
          red[simd_gid * 512 + (8 * h + fm) * 32 + 16 * f + fn + j] =
              cc[f * 8 + 4 * h + j];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = live ? simd_gid * 32 + simd_lid : 512; e < 512;
         e += 32 * nsg) {
      const int m = e / 32;
      const int n = n0 + (e % 32);
      if (m >= M || n >= N) {
        continue;
      }
      float v = 0.0f;
      for (short g = 0; g < nsg; ++g) {
        v += red[g * 512 + e];
      }
      v *= out_mul;
      if constexpr (kOutScale) {
        if (kq_has_out_scale) {
          v *= kq_out_scale_col(out_scale, n);
        }
      }
      kq_rms_store(y, yc, static_cast<int64_t>(m) * N + n, static_cast<U>(v));
    }
    return;
  }
  for (short h = 0; h < rh; ++h) {
    if (nsg == 1) {
      const int m = fm + 8 * h;
      if (m >= M || !live) {
        continue;
      }
      for (short f = 0; f < 2; ++f) {
        for (short j = 0; j < 4; ++j) {
          const int n = n0 + 16 * f + fn + j;
          if (n < N) {
            float v = cc[f * 8 + 4 * h + j] * out_mul;
            if constexpr (kOutScale) {
              if (kq_has_out_scale) {
                v *= kq_out_scale_col(out_scale, n);
              }
            }
            kq_rms_store(
                y, yc, static_cast<int64_t>(m) * N + n, static_cast<U>(v));
          }
        }
      }
      continue;
    }
    if (h > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short f = 0; f < 2; ++f) {
      for (short j = 0; j < 4; ++j) {
        red[simd_gid * 256 + fm * 32 + 16 * f + fn + j] = cc[f * 8 + 4 * h + j];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = live ? simd_gid * 32 + simd_lid : 256; e < 256;
         e += 32 * nsg) {
      const int m = 8 * h + e / 32;
      const int n = n0 + (e % 32);
      if (m >= M || n >= N) {
        continue;
      }
      float v = 0.0f;
      for (short g = 0; g < nsg; ++g) {
        v += red[g * 256 + e];
      }
      v *= out_mul;
      if constexpr (kOutScale) {
        if (kq_has_out_scale) {
          v *= kq_out_scale_col(out_scale, n);
        }
      }
      kq_rms_store(y, yc, static_cast<int64_t>(m) * N + n, static_cast<U>(v));
    }
  }
}

// kq_rows_store to y, or under a K split to the float32 partials of share
// tid.y, with the codec's multiplier and without the output scale.
template <typename U, bool kOutScale, typename CC>
METAL_FUNC void kq_rows_store_out(
    thread CC& cc,
    threadgroup float* red,
    device U* y,
    kq_rms_cptr yc,
    const int N,
    const int M,
    const int n0,
    short fm,
    short fn,
    uint simd_gid,
    uint simd_lid,
    const int nsg,
    float out_mul,
    const device float* out_scale,
    uint3 tid) {
  if (kq_rows_split > 1) {
    kq_rows_store<float, false>(
        cc,
        red,
        reinterpret_cast<device float*>(y) +
            static_cast<int64_t>(tid.y) * M * N,
        yc,
        N,
        M,
        n0,
        fm,
        fn,
        simd_gid,
        simd_lid,
        nsg,
        out_mul,
        out_scale);
    return;
  }
  kq_rows_store<U, kOutScale>(
      cc,
      red,
      y,
      yc,
      N,
      M,
      n0,
      fm,
      fn,
      simd_gid,
      simd_lid,
      nsg,
      out_mul,
      out_scale);
}

// The lane geometry, the NAX operands and the lane's rows of x and of the
// weight, shared by both decode forms.
#define KQ_ROWS_NAX_SETUP                                                  \
  namespace to = mpp::tensor_ops;                                          \
  const int n0 = tid.x * 32;                                               \
  const short qid = simd_lid >> 2;                                         \
  const short fm = (qid & 4) | ((simd_lid >> 1) & 3);                      \
  const short fn = ((qid & 2) | (simd_lid & 1)) * 4;                       \
  const short q = fn >> 2;                                                 \
  constexpr auto desc = to::matmul2d_descriptor(                           \
      16,                                                                  \
      32,                                                                  \
      16,                                                                  \
      false,                                                               \
      true,                                                                \
      true,                                                                \
      to::matmul2d_descriptor::mode::multiply_accumulate);                 \
  to::matmul2d<desc, execution_simdgroup> op;                              \
  auto ca = op.template get_left_input_cooperative_tensor<T, W, float>();  \
  auto cb = op.template get_right_input_cooperative_tensor<T, W, float>(); \
  auto cc = op.template get_destination_cooperative_tensor<                \
      decltype(ca),                                                        \
      decltype(cb),                                                        \
      float>();                                                            \
  for (short i = 0; i < 16; ++i) {                                         \
    cc[i] = 0.0f;                                                          \
  }                                                                        \
  for (short i = 0; i < 8; ++i) {                                          \
    ca[i] = T(0);                                                          \
  }                                                                        \
  const bool xlo = fm < M;                                                 \
  const bool xhi = kq_rows16 && fm + 8 < M;                                \
  const device T* xr0 = x + static_cast<int64_t>(xlo ? fm : 0) * K;        \
  const device T* xr1 = x + static_cast<int64_t>(xhi ? fm + 8 : 0) * K;    \
  /* Row r of the lane is n0 + fm + 8r, clamped into the last row tile. */ \
  const int nl = min(n0 + fm, N - 1);                                      \
  const device uint8_t* wr = w + static_cast<int64_t>(nl) * row_bytes;     \
  auto row = [&](short r) {                                                \
    return wr + static_cast<int64_t>(min(8 * r, N - 1 - nl)) * row_bytes;  \
  };

// Codecs of kq_verify_nax.h: a unit's words per row, decoded per step.
template <typename T, typename Codec, bool kOutScale = false>
METAL_FUNC void kq_rows_nax_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    kq_rms_cptr yc,
    const int K,
    const int N,
    const int M,
    const int nsg,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  typedef half W;
  constexpr int BK = Codec::block_k;
  constexpr int UB = Codec::ub;
  constexpr int SPB = BK / 16;
  constexpr int KS = UB * BK;
  constexpr bool kCanX16 = (SPB % 2 == 0) && kq_vnax_x16_pairs<Codec, SPB>();
  static_assert(Codec::x_ahead || kCanX16, "x16 loads step pairs");
  constexpr short kStepChunk = (SPB >= 4 && (SPB % 4 == 0)) ? 4 : SPB;
  const int row_bytes = (K / BK) * Codec::block_bytes;
  KQ_ROWS_NAX_SETUP

  const int units = K / KS;
  const int ku0 = int(tid.y) * units / kq_rows_split;
  const int ku1 = (int(tid.y) + 1) * units / kq_rows_split;
  // A simdgroup at or past nsg (the multi form) holds no units.
  for (int ui = int(simd_gid) < nsg ? ku0 + int(simd_gid) : ku1; ui < ku1;
       ui += nsg) {
    const int kb = ui * KS;
#pragma unroll
    for (short u = 0; u < UB; ++u) {
      const int kbu = kb + u * BK;
      typename Codec::Words wv[4];
#pragma unroll
      for (short r = 0; r < 4; ++r) {
        wv[r] = Codec::load(row(r), ui * UB + u, q);
      }
#pragma unroll
      for (short s0 = 0; s0 < SPB; s0 += kStepChunk) {
        if constexpr (kCanX16 && (kStepChunk % 2 == 0)) {
          if (kq_vnax_x16) {
            constexpr short kPairs = kStepChunk / 2;
            uint4 xa0[kPairs];
            uint4 xa1[kPairs];
#pragma unroll
            for (short p = 0; p < kPairs; ++p) {
              const int off = kbu + Codec::xoff(q, s0 + 2 * p);
              xa0[p] = xlo ? *(const device uint4*)(xr0 + off) : uint4(0);
              if (kq_rows16) {
                xa1[p] = xhi ? *(const device uint4*)(xr1 + off) : uint4(0);
              }
            }
#pragma unroll
            for (short ds = 0; ds < kStepChunk; ++ds) {
              const short s = s0 + ds;
              const vec<T, 4> a0 = kq_rows_x16_unpack<T>(xa0[ds >> 1], ds);
              ca[0] = a0[0];
              ca[1] = a0[1];
              ca[2] = a0[2];
              ca[3] = a0[3];
              if (kq_rows16) {
                const vec<T, 4> a1 = kq_rows_x16_unpack<T>(xa1[ds >> 1], ds);
                ca[4] = a1[0];
                ca[5] = a1[1];
                ca[6] = a1[2];
                ca[7] = a1[3];
              }
#pragma unroll
              for (short r = 0; r < 4; ++r) {
#pragma unroll
                for (short jp = 0; jp < 2; ++jp) {
                  const half2 v = Codec::pair(wv[r], 2 * s + jp);
                  cb[4 * r + 2 * jp] = v.x;
                  cb[4 * r + 2 * jp + 1] = v.y;
                }
              }
              op.run(ca, cb, cc);
            }
            continue;
          }
        }
        vec<T, 4> xv0[kStepChunk];
        vec<T, 4> xv1[kStepChunk];
#pragma unroll
        for (short ds = 0; ds < kStepChunk; ++ds) {
          const short s = s0 + ds;
          xv0[ds] =
              xlo ? Codec::template xstep<T>(xr0 + kbu, q, s) : vec<T, 4>(0);
          if (kq_rows16) {
            xv1[ds] =
                xhi ? Codec::template xstep<T>(xr1 + kbu, q, s) : vec<T, 4>(0);
          }
        }
#pragma unroll
        for (short ds = 0; ds < kStepChunk; ++ds) {
          const short s = s0 + ds;
          const vec<T, 4> a0 = xv0[ds];
          ca[0] = a0[0];
          ca[1] = a0[1];
          ca[2] = a0[2];
          ca[3] = a0[3];
          if (kq_rows16) {
            const vec<T, 4> a1 = xv1[ds];
            ca[4] = a1[0];
            ca[5] = a1[1];
            ca[6] = a1[2];
            ca[7] = a1[3];
          }
#pragma unroll
          for (short r = 0; r < 4; ++r) {
#pragma unroll
            for (short jp = 0; jp < 2; ++jp) {
              const half2 v = Codec::pair(wv[r], 2 * s + jp);
              cb[4 * r + 2 * jp] = v.x;
              cb[4 * r + 2 * jp + 1] = v.y;
            }
          }
          op.run(ca, cb, cc);
        }
      }
    }
  }
  kq_rows_store_out<T, kOutScale>(
      cc,
      red,
      y,
      yc,
      N,
      M,
      n0,
      fm,
      fn,
      simd_gid,
      simd_lid,
      nsg,
      KqVnaxOutMul<Codec>::value,
      out_scale,
      tid);
}

// Every other codec: a unit is UB blocks, UB * BK weights (UB 0 takes
// the fewest blocks that reach 128 weights). Lane quad q owns weights
// [q * LW, (q + 1) * LW) of the unit, LW = UB * BK / 4, and step s their
// 4s..4s + 3. Each 16-weight chunk (half a chunk where LW is 8) is
// dequantized once per row into half registers when the lane reaches it.
template <typename Ext, int UB>
constexpr int kq_rows_gen_ub() {
  return UB > 0 ? UB : (Ext::superblock >= 128 ? 1 : 128 / Ext::superblock);
}

template <bool B, typename X, typename Y>
struct kq_rows_pick {
  typedef X type;
};
template <typename X, typename Y>
struct kq_rows_pick<false, X, Y> {
  typedef Y type;
};

// kWide holds the weights in x's type instead of half: a codec whose block
// scale is a power of two of any exponent (mxfp4) keeps every weight exact
// in bfloat16, where half would overflow or flush it.
template <
    typename T,
    typename Ext,
    bool kOutScale = false,
    int UB_ = 0,
    bool kWide = false>
METAL_FUNC void kq_rows_gen_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    kq_rms_cptr yc,
    const int K,
    const int N,
    const int M,
    const int nsg,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  typedef typename kq_rows_pick<kWide, T, half>::type W;
  constexpr int BK = Ext::superblock;
  constexpr int UB = kq_rows_gen_ub<Ext, UB_>();
  constexpr int UK = UB * BK;
  constexpr int SPB = UK / 16;
  constexpr int LW = UK / 4;
  static_assert(LW % 8 == 0, "a lane's weights are whole 16-byte x loads");
  static_assert(LW < 16 || BK % 16 == 0, "chunks stay inside one block");
  const int row_bytes = (K / BK) * Ext::block_bytes;
  KQ_ROWS_NAX_SETUP

  const int units = K / UK;
  const int ku0 = int(tid.y) * units / kq_rows_split;
  const int ku1 = (int(tid.y) + 1) * units / kq_rows_split;
  constexpr short kGenChunk = LW >= 16 ? 4 : SPB;
  static_assert(
      SPB % kGenChunk == 0 && kGenChunk % 2 == 0,
      "gen preload chunks are whole 16-byte x pairs");
  for (int ui = int(simd_gid) < nsg ? ku0 + int(simd_gid) : ku1; ui < ku1;
       ui += nsg) {
    const int kb = ui * UK;
#pragma unroll
    for (short s0 = 0; s0 < SPB; s0 += kGenChunk) {
      vec<W, 4> wh[4][4];
      const short o = q * LW + 4 * s0;
      const short blk = LW >= 16 ? o / BK : 0;
      const short chunk = LW >= 16 ? (o % BK) / 16 : q >> 1;
      const int64_t boff =
          static_cast<int64_t>(ui * UB + blk) * Ext::block_bytes;
#pragma unroll
      for (short r = 0; r < 4; ++r) {
        float4x4 reg;
        Ext::deq_chunk16(row(r) + boff, chunk, reg);
#pragma unroll
        for (short i = 0; i < 4; ++i) {
          wh[r][i] = vec<W, 4>(reg[i]);
        }
      }
      if (kq_vnax_x16) {
        constexpr short kPairs = kGenChunk / 2;
        uint4 xa0[kPairs];
        uint4 xa1[kPairs];
#pragma unroll
        for (short p = 0; p < kPairs; ++p) {
          const int off = kb + o + 8 * p;
          xa0[p] = xlo ? *(const device uint4*)(xr0 + off) : uint4(0);
          if (kq_rows16) {
            xa1[p] = xhi ? *(const device uint4*)(xr1 + off) : uint4(0);
          }
        }
#pragma unroll
        for (short ds = 0; ds < kGenChunk; ++ds) {
          const vec<T, 4> a0 = (ds & 1) ? as_type<vec<T, 4>>(xa0[ds >> 1].zw)
                                        : as_type<vec<T, 4>>(xa0[ds >> 1].xy);
          ca[0] = a0[0];
          ca[1] = a0[1];
          ca[2] = a0[2];
          ca[3] = a0[3];
          if (kq_rows16) {
            const vec<T, 4> a1 = (ds & 1) ? as_type<vec<T, 4>>(xa1[ds >> 1].zw)
                                          : as_type<vec<T, 4>>(xa1[ds >> 1].xy);
            ca[4] = a1[0];
            ca[5] = a1[1];
            ca[6] = a1[2];
            ca[7] = a1[3];
          }
#pragma unroll
          for (short r = 0; r < 4; ++r) {
            const vec<W, 4> v =
                LW >= 16 ? wh[r][ds] : ((q & 1) ? wh[r][2 + ds] : wh[r][ds]);
            cb[4 * r] = v[0];
            cb[4 * r + 1] = v[1];
            cb[4 * r + 2] = v[2];
            cb[4 * r + 3] = v[3];
          }
          op.run(ca, cb, cc);
        }
      } else {
        uint2 xv0[kGenChunk];
        uint2 xv1[kGenChunk];
#pragma unroll
        for (short ds = 0; ds < kGenChunk; ++ds) {
          const int off = kb + o + 4 * ds;
          xv0[ds] = xlo ? *(const device uint2*)(xr0 + off) : uint2(0);
          if (kq_rows16) {
            xv1[ds] = xhi ? *(const device uint2*)(xr1 + off) : uint2(0);
          }
        }
#pragma unroll
        for (short ds = 0; ds < kGenChunk; ++ds) {
          const vec<T, 4> a0 = as_type<vec<T, 4>>(xv0[ds]);
          ca[0] = a0[0];
          ca[1] = a0[1];
          ca[2] = a0[2];
          ca[3] = a0[3];
          if (kq_rows16) {
            const vec<T, 4> a1 = as_type<vec<T, 4>>(xv1[ds]);
            ca[4] = a1[0];
            ca[5] = a1[1];
            ca[6] = a1[2];
            ca[7] = a1[3];
          }
#pragma unroll
          for (short r = 0; r < 4; ++r) {
            const vec<W, 4> v =
                LW >= 16 ? wh[r][ds] : ((q & 1) ? wh[r][2 + ds] : wh[r][ds]);
            cb[4 * r] = v[0];
            cb[4 * r + 1] = v[1];
            cb[4 * r + 2] = v[2];
            cb[4 * r + 3] = v[3];
          }
          op.run(ca, cb, cc);
        }
      }
    }
  }
  kq_rows_store_out<T, kOutScale>(
      cc,
      red,
      y,
      yc,
      N,
      M,
      n0,
      fm,
      fn,
      simd_gid,
      simd_lid,
      nsg,
      1.0f,
      out_scale,
      tid);
}

// One block per unit, for a K that is whole blocks but not whole units of
// the form above (codecs under 128 weights a block).
template <typename T, typename Ext, bool kOutScale = false, bool kWide = false>
METAL_FUNC void kq_rows_gen1_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    kq_rms_cptr yc,
    const int K,
    const int N,
    const int M,
    const int nsg,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  kq_rows_gen_impl<T, Ext, kOutScale, 1, kWide>(
      w, x, y, yc, K, N, M, nsg, red, tid, simd_gid, simd_lid, out_scale);
}

// Entry points: grid (ceil(N / 32), split, 1), 32 * nsg threads, and
// threadgroup memory of nsg * 2 KiB under kq_rows16 with a fixed nsg in
// 2..8 (one-barrier 16-row reduction) or nsg * 1 KiB otherwise. OS 1 gives
// the kernel the output scale. The
// multi form (kq_rows_multi) binds up to four weights and outputs that
// share x: weight i takes ceil(N_i / 32) threadgroups after those of the
// weights before it, with its own N and nsg, so each output holds the
// bits of its single call. EPI 1 adds the RMSNorm epilogue of
// kq_rms_rows.h (function constant 46, one weight, no K split): the
// threadgroup that arrives last norms the M rows of y in place.
#define KQ_ROWS_MULTI_BUF(TYPE, NAME, SLOT) \
  TYPE NAME [[buffer(SLOT), function_constant(kq_rows_multi)]]
constant bool kq_rows_multi_os = kq_rows_multi && kq_has_out_scale;
#define KQ_ROWS_MULTI_OS_ARG_0
#define KQ_ROWS_MULTI_OS_ARG_1                             \
  ,                                                        \
      const device float *out_scale1                       \
      [[buffer(29), function_constant(kq_rows_multi_os)]], \
      const device float *out_scale2                       \
      [[buffer(28), function_constant(kq_rows_multi_os)]], \
      const device float *out_scale3                       \
      [[buffer(27), function_constant(kq_rows_multi_os)]]
#define KQ_ROWS_MULTI_OS_PTR_0
#define KQ_ROWS_MULTI_OS_PTR_1   \
  ,                              \
      (i == 0       ? out_scale  \
           : i == 1 ? out_scale1 \
           : i == 2 ? out_scale2 \
                    : out_scale3)
#define KQ_RMS_BUF(TYPE, NAME, SLOT) \
  TYPE NAME [[buffer(SLOT), function_constant(kq_rms_epi)]]
#define KQ_ROWS_BATCH_BUF(TYPE, NAME, SLOT) \
  TYPE NAME [[buffer(SLOT), function_constant(kq_rows_batch)]]
#define KQ_RMS_ARG_0
#define KQ_RMS_ARG_1                               \
  , KQ_RMS_BUF(const device T*, nw, 17),           \
      KQ_RMS_BUF(device atomic_uint*, arrive, 18), \
      KQ_RMS_BUF(const constant float&, eps, 19),  \
      uint3 tgs [[threadgroups_per_grid]]
#define KQ_RMS_TAIL_0
#define KQ_RMS_TAIL_1                                                         \
  if (kq_rms_epi &&                                                           \
      kq_rms_arrive(                                                          \
          arrive,                                                             \
          tgs.x,                                                              \
          reinterpret_cast<threadgroup uint*>(red + 40),                      \
          simd_gid,                                                           \
          simd_lid)) {                                                        \
    kq_rms_rows<T>(yc, nw, M, N0, eps, red, simd_gid, simd_lid, kq_rows_nsg); \
  }

#define KQ_DEFINE_ROWS_KERNEL_ARGS(NAME, IMPL, OS, EPI, ...)                   \
  template <typename T>                                                        \
  [[kernel]] void kq_##NAME##_rows(                                            \
      const device uint8_t* w0,                                                \
      const device uint8_t* /* scales */,                                      \
      const device T* x,                                                       \
      device T* y0,                                                            \
      const constant int& K,                                                   \
      const constant int& N0,                                                  \
      const constant int& M,                                                   \
      KQ_ROWS_MULTI_BUF(const device uint8_t*, w1, 7),                         \
      KQ_ROWS_MULTI_BUF(const device uint8_t*, w2, 8),                         \
      KQ_ROWS_MULTI_BUF(const device uint8_t*, w3, 9),                         \
      KQ_ROWS_MULTI_BUF(device T*, y1, 10),                                    \
      KQ_ROWS_MULTI_BUF(device T*, y2, 11),                                    \
      KQ_ROWS_MULTI_BUF(device T*, y3, 12),                                    \
      KQ_ROWS_MULTI_BUF(const constant int4&, n_rows, 13),                     \
      KQ_ROWS_MULTI_BUF(const constant int4&, tg_end, 14),                     \
      KQ_ROWS_MULTI_BUF(const constant int4&, nsgs, 15),                       \
      KQ_RMS_BUF(kq_rms_cptr, yc, 16),                                         \
      KQ_ROWS_BATCH_BUF(const device uint32_t*, lhs_idx, 20),                  \
      KQ_ROWS_BATCH_BUF(const device uint32_t*, rhs_idx, 21),                  \
      KQ_ROWS_BATCH_BUF(const constant int64_t&, x_bstride, 22),               \
      KQ_ROWS_BATCH_BUF(const constant int64_t&, w_bstride, 23),               \
      KQ_ROWS_BATCH_BUF(const constant int64_t&, lhs_istride, 24),             \
      KQ_ROWS_BATCH_BUF(const constant int64_t&, rhs_istride, 25),             \
      threadgroup float* red [[threadgroup(0)]],                               \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS               \
          KQ_ROWS_MULTI_OS_ARG_##OS KQ_RMS_ARG_##EPI) {                        \
    if (!kq_rows_multi) {                                                      \
      const device uint8_t* wb = w0;                                           \
      const device T* xb = x;                                                  \
      device T* yb = y0;                                                       \
      if (kq_rows_batch) {                                                     \
        const int64_t b = static_cast<int64_t>(tid.z);                         \
        const int64_t li = static_cast<int64_t>(lhs_idx[b * lhs_istride]);     \
        const int64_t ri = static_cast<int64_t>(rhs_idx[b * rhs_istride]);     \
        xb += li * x_bstride;                                                  \
        wb += ri * w_bstride;                                                  \
        yb += b * static_cast<int64_t>(M) * N0;                                \
      }                                                                        \
      IMPL<T, __VA_ARGS__>(                                                    \
          wb,                                                                  \
          xb,                                                                  \
          yb,                                                                  \
          yc,                                                                  \
          K,                                                                   \
          N0,                                                                  \
          M,                                                                   \
          kq_rows_nsg,                                                         \
          red,                                                                 \
          tid,                                                                 \
          simd_gid,                                                            \
          simd_lid KQ_OS_PTR_##OS);                                            \
      KQ_RMS_TAIL_##EPI;                                                       \
      return;                                                                  \
    }                                                                          \
    const int t = int(tid.x);                                                  \
    /* tg_end is cumulative, so the weight is the ends passed. */              \
    const short i =                                                            \
        short(t >= tg_end[0]) + short(t >= tg_end[1]) + short(t >= tg_end[2]); \
    const int t0 = i == 0 ? 0 : tg_end[i - 1];                                 \
    IMPL<T, __VA_ARGS__>(                                                      \
        i == 0       ? w0                                                      \
            : i == 1 ? w1                                                      \
            : i == 2 ? w2                                                      \
                     : w3,                                                     \
        x,                                                                     \
        i == 0       ? y0                                                      \
            : i == 1 ? y1                                                      \
            : i == 2 ? y2                                                      \
                     : y3,                                                     \
        yc,                                                                    \
        K,                                                                     \
        n_rows[i],                                                             \
        M,                                                                     \
        kq_rows_nsg > 0 ? kq_rows_nsg : nsgs[i],                               \
        red,                                                                   \
        uint3(uint(t - t0), tid.y, tid.z),                                     \
        simd_gid,                                                              \
        simd_lid KQ_ROWS_MULTI_OS_PTR_##OS);                                   \
  }

#define KQ_DEFINE_ROWS_KERNEL(NAME, IMPL, TRAITS, OS) \
  KQ_DEFINE_ROWS_KERNEL_ARGS(NAME, IMPL, OS, 0, TRAITS, OS)

// kq_verify_nax.h decode forms.
KQ_DEFINE_ROWS_KERNEL(pq2_0, kq_rows_nax_impl, KqPq2_0Nax, 0)
KQ_DEFINE_ROWS_KERNEL(q2_0, kq_rows_nax_impl, KqQ2_0Nax, 0)
KQ_DEFINE_ROWS_KERNEL(nvfp4, kq_rows_nax_impl, KqNvfp4Nax, 1)
KQ_DEFINE_ROWS_KERNEL(nvfp4_sb, kq_rows_nax_impl, KqNvfp4SbNax, 1)
KQ_DEFINE_ROWS_KERNEL(q4_0, kq_rows_nax_impl, KqQ4_0Nax, 0)
KQ_DEFINE_ROWS_KERNEL(q4_0_sb, kq_rows_nax_impl, KqQ4_0SbNax, 0)
KQ_DEFINE_ROWS_KERNEL(q4_1, kq_rows_nax_impl, KqQ4_1Nax, 0)
KQ_DEFINE_ROWS_KERNEL(q4_1_sb, kq_rows_nax_impl, KqQ4_1SbNax, 0)
// q8_0 carries the RMSNorm epilogue (EPI 1).
KQ_DEFINE_ROWS_KERNEL_ARGS(q8_0, kq_rows_nax_impl, 0, 1, KqQ8_0Nax, 0)
KQ_DEFINE_ROWS_KERNEL(q4_k, kq_rows_nax_impl, KqQ4_KNax, 0)
KQ_DEFINE_ROWS_KERNEL(q5_k, kq_rows_nax_impl, KqQ5_KNax, 0)
KQ_DEFINE_ROWS_KERNEL(q6_k, kq_rows_nax_impl, KqQ6_KNax, 0)
KQ_DEFINE_ROWS_KERNEL(q3_k, kq_rows_nax_impl, KqQ3_KNax, 0)
KQ_DEFINE_ROWS_KERNEL(q2_k, kq_rows_nax_impl, KqQ2_KNax, 0)
KQ_DEFINE_ROWS_KERNEL(iq4_xs, kq_rows_nax_impl, KqIq4XsNax, 0)
KQ_DEFINE_ROWS_KERNEL(iq4_nl, kq_rows_nax_impl, KqIq4NlNax, 0)

// Chunk decode forms (_gen): every codec with a mat-vec chunk decode.
KQ_DEFINE_ROWS_KERNEL(q2_k_gen, kq_rows_gen_impl, KqQ2_KExt, 0)
KQ_DEFINE_ROWS_KERNEL(q3_k_gen, kq_rows_gen_impl, KqQ3_KExt, 0)
KQ_DEFINE_ROWS_KERNEL(q4_k_gen, kq_rows_gen_impl, KqQ4_KExt, 0)
KQ_DEFINE_ROWS_KERNEL(q5_k_gen, kq_rows_gen_impl, KqQ5_KExt, 0)
KQ_DEFINE_ROWS_KERNEL(q6_k_gen, kq_rows_gen_impl, KqQ6_KExt, 0)
KQ_DEFINE_ROWS_KERNEL(q4_0_gen, kq_rows_gen_impl, KqQ4_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q4_1_gen, kq_rows_gen_impl, KqQ4_1Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q5_0_gen, kq_rows_gen_impl, KqQ5_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q5_1_gen, kq_rows_gen_impl, KqQ5_1Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q8_0_gen, kq_rows_gen_impl, KqQ8_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(iq4_nl_gen, kq_rows_gen_impl, KqIq4_nlExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq4_xs_gen, kq_rows_gen_impl, KqIq4_xsExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq3_s_gen, kq_rows_gen_impl, KqIq3_sExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq3_xxs_gen, kq_rows_gen_impl, KqIq3_xxsExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq2_xxs_gen, kq_rows_gen_impl, KqIq2_xxsExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq2_xs_gen, kq_rows_gen_impl, KqIq2_xsExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq2_s_gen, kq_rows_gen_impl, KqIq2_sExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq1_s_gen, kq_rows_gen_impl, KqIq1_sExt, 0)
KQ_DEFINE_ROWS_KERNEL(iq1_m_gen, kq_rows_gen_impl, KqIq1_mExt, 0)
KQ_DEFINE_ROWS_KERNEL(stq1_0_gen, kq_rows_gen_impl, KqStq1_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(pq2_0_gen, kq_rows_gen_impl, KqPq2_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q2_0_gen, kq_rows_gen_impl, KqQ2_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(ptq1_0_gen, kq_rows_gen_impl, KqPtq1_0Ext, 0)
// mxfp4 with the weights in x's type (kWide).
KQ_DEFINE_ROWS_KERNEL_ARGS(
    mxfp4_gen,
    kq_rows_gen_impl,
    0,
    0,
    KqMxfp4Ext,
    false,
    0,
    true)
KQ_DEFINE_ROWS_KERNEL(nvfp4_gen, kq_rows_gen_impl, KqNvfp4Ext, 1)

// One block per unit, codecs under 128 weights a block.
KQ_DEFINE_ROWS_KERNEL(q4_0_gen1, kq_rows_gen1_impl, KqQ4_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q4_1_gen1, kq_rows_gen1_impl, KqQ4_1Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q5_0_gen1, kq_rows_gen1_impl, KqQ5_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q5_1_gen1, kq_rows_gen1_impl, KqQ5_1Ext, 0)
KQ_DEFINE_ROWS_KERNEL(q8_0_gen1, kq_rows_gen1_impl, KqQ8_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL(iq4_nl_gen1, kq_rows_gen1_impl, KqIq4_nlExt, 0)
KQ_DEFINE_ROWS_KERNEL(q2_0_gen1, kq_rows_gen1_impl, KqQ2_0Ext, 0)
KQ_DEFINE_ROWS_KERNEL_ARGS(
    mxfp4_gen1,
    kq_rows_gen1_impl,
    0,
    0,
    KqMxfp4Ext,
    false,
    true)
KQ_DEFINE_ROWS_KERNEL(nvfp4_gen1, kq_rows_gen1_impl, KqNvfp4Ext, 1)

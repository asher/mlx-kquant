// Sparse decode attention over two key sources: a window [W, D] read whole
// and a pool [P, D] read through a per-query index list [N]. K == V (the
// absorbed-MLA latent).
//
// Split kernel: one threadgroup per (HG-head group, query, key split), two
// simdgroups per 8 heads (each owns one half of D). Blocks of 8 key rows are
// staged through one threadgroup buffer shared by every simdgroup, scored
// against the 8 queries of each simdgroup with simdgroup matrix ops (partial
// scores summed across the two halves), run through an exp2-space online
// softmax held per row in the fragment layout, and accumulated into fp32
// output tiles. The next block's rows are fetched into registers while the
// current block computes. Masked or out-of-range rows score kNegBig and
// weigh zero, which matches an additive -inf mask without inf arithmetic.
// A lone split (p->direct) normalizes in place, sinks included, and writes
// the output rows itself; otherwise the merge kernel renormalizes the split
// partials with the head's sink counted once. PK reads the pool in the
// latent_fp4_pack form (Pool holds the code bytes, PoolScales the scale
// bytes) and dequantizes each row chunk as it stages.
#pragma once

#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#include "mlx/backend/metal/kernels/kq_latent_fp4.h"
#include "mlx/backend/metal/kernels/kq_sdpa_sparse_decode_params.h"

constant constexpr float kSdpaSparseNegBig = -1e30f;

#define KQ_UNROLL _Pragma("clang loop unroll(full)")

// Gate pool-mode references by template specialization so _nopool
// instantiations (D in {128, 256} and unreachable D=576 PK) never reference
// function constant 17.
template <bool POOL_CAP>
struct KqSparsePoolCap {
  static inline bool enabled() {
    return false;
  }

  static inline bool resolve_page(
      const device int32_t*,
      const constant KQPoolSparseMeta&,
      int32_t,
      int64_t,
      int32_t,
      thread int32_t&,
      thread int32_t&,
      thread int32_t&) {
    return false;
  }

  template <typename T, int D, bool PK>
  static inline bool row_ptrs(
      const device int32_t*,
      const constant KQPoolSparseMeta&,
      int32_t,
      int64_t,
      int32_t,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      const device uint8_t*,
      thread const device T*&,
      thread const device uchar*&,
      thread const device uchar*&) {
    return false;
  }
};

template <>
struct KqSparsePoolCap<true> {
  static inline bool enabled() {
    return pool_mode;
  }

  static inline bool resolve_page(
      const device int32_t* table,
      const constant KQPoolSparseMeta& pm,
      int32_t trow,
      int64_t logical_row,
      int32_t max_pages,
      thread int32_t& out_ext,
      thread int32_t& out_slot,
      thread int32_t& out_r_in_page) {
    return kq_pool_sparse_resolve_page(
        table,
        pm,
        trow,
        logical_row,
        max_pages,
        out_ext,
        out_slot,
        out_r_in_page);
  }

  template <typename T, int D, bool PK>
  static inline bool row_ptrs(
      const device int32_t* table,
      const constant KQPoolSparseMeta& pm,
      int32_t trow,
      int64_t logical_row,
      int32_t max_pages,
      const device uint8_t* s0,
      const device uint8_t* s1,
      const device uint8_t* s2,
      const device uint8_t* s3,
      const device uint8_t* s4,
      const device uint8_t* s5,
      const device uint8_t* s6,
      const device uint8_t* s7,
      const device uint8_t* s8,
      const device uint8_t* s9,
      const device uint8_t* s10,
      const device uint8_t* s11,
      const device uint8_t* s12,
      const device uint8_t* s13,
      const device uint8_t* s14,
      const device uint8_t* s15,
      thread const device T*& row_ptr,
      thread const device uchar*& code_ptr,
      thread const device uchar*& scale_ptr) {
    return kq_pool_sparse_row_ptrs<T, D, PK>(
        table,
        pm,
        trow,
        logical_row,
        max_pages,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
        row_ptr,
        code_ptr,
        scale_ptr);
  }
};

template <typename T, typename IdxT, int D, int HG, bool PK, bool POOL_CAP>
inline void kq_sdpa_sparse_decode_split_impl(
    const device T* Q,
    const device T* Win,
    const device IdxT* Idx,
    const device uint8_t* WinMaskOrLeftPad,
    const device bool* SelMask,
    device float* Oacc,
    device float* Ms,
    device float* Ls,
    const constant KQSdpaSparseDecodeParams* p,
    const device T* Sinks,
    device T* O,
    const device float* RopeFreqs,
    const device int* RopeOffsets,
    const device int32_t* table,
    const device int32_t* params,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    threadgroup T* Ks,
    threadgroup float* Sx,
    uint3 tid,
    uint simd_gid,
    uint lane) {
  constexpr int KB = 8; // keys per block
  constexpr int KT = KB / 8; // 8-key tiles per block
  constexpr int NSG = HG / 4; // simdgroups: two per 8-head subgroup
  constexpr int NTH = NSG * 32;
  constexpr int LD = D + 8; // padded row (bank spread, 16-byte aligned)
  constexpr int DH = D / 2; // dims per simdgroup
  constexpr int NT = DH / 8; // 8x8 tiles per simdgroup along D
  constexpr int CHR = D / 8; // 16-byte chunks per row
  constexpr int SV = (KB * CHR + NTH - 1) / NTH; // staged chunks per thread
  static_assert(HG % 8 == 0, "head groups are 8-head tiles");
  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;
  using PoolCap = KqSparsePoolCap<POOL_CAP>;
  const bool in_pool = PoolCap::enabled();

  const int s = int(tid.x);
  const int h0 = int(tid.y) * HG;
  const int b = int(tid.z) / p->L;
  const int l = int(tid.z) % p->L;
  const int g = int(simd_gid);
  const int hs = g >> 1; // 8-head subgroup of this simdgroup
  const int dh = g & 1; // D half of this simdgroup
  const int H = p->H;
  const int tix = g * 32 + int(lane);

  // Queries, 8 heads per round through the key buffer (rows past H repeat
  // the last head; their partials are never read).
  MatT Qt[NT];
  {
    const device T* qb =
        Q + int64_t(b) * p->q_strides[0] + int64_t(l) * p->q_strides[2];
    for (int sg = 0; sg < HG / 8; ++sg) {
      for (int v = tix; v < 8 * CHR; v += NTH) {
        const int r = v / CHR;
        const int c = v % CHR;
        const int h = metal::min(h0 + sg * 8 + r, H - 1);
        const device T* qsrc = qb + int64_t(h) * p->q_strides[1] + c * 8;
        if (kq_sdpa_has_rg && p->has_q_rope && c * 8 >= p->rope_nope_d) {
          const int pair0 = (c * 8 - p->rope_nope_d) >> 1;
          const float pos = float(RopeOffsets[b] + l);
          const device metal::vec<T, 4>* s4 =
              reinterpret_cast<const device metal::vec<T, 4>*>(qsrc);
          const float4 a = float4(s4[0]);
          const float4 b4 = float4(s4[1]);
          const float t0 = pos / RopeFreqs[pair0 + 0];
          const float t1 = pos / RopeFreqs[pair0 + 1];
          const float t2 = pos / RopeFreqs[pair0 + 2];
          const float t3 = pos / RopeFreqs[pair0 + 3];
          float sn0, c0, sn1, c1, sn2, c2, sn3, c3;
          kq_sdpa_fast_sincos(t0, sn0, c0);
          kq_sdpa_fast_sincos(t1, sn1, c1);
          kq_sdpa_fast_sincos(t2, sn2, c2);
          kq_sdpa_fast_sincos(t3, sn3, c3);
          threadgroup metal::vec<T, 4>* d4 =
              reinterpret_cast<threadgroup metal::vec<T, 4>*>(
                  Ks + r * LD + c * 8);
          d4[0] = metal::vec<T, 4>(float4(
              a.x * c0 - a.y * sn0,
              a.x * sn0 + a.y * c0,
              a.z * c1 - a.w * sn1,
              a.z * sn1 + a.w * c1));
          d4[1] = metal::vec<T, 4>(float4(
              b4.x * c2 - b4.y * sn2,
              b4.x * sn2 + b4.y * c2,
              b4.z * c3 - b4.w * sn3,
              b4.z * sn3 + b4.w * c3));
        } else {
          const uint4 x = *reinterpret_cast<const device uint4*>(qsrc);
          *reinterpret_cast<threadgroup uint4*>(Ks + r * LD + c * 8) = x;
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (hs == sg) {
        KQ_UNROLL
        for (int t = 0; t < NT; ++t) {
          simdgroup_load(Qt[t], Ks + dh * DH + t * 8, LD);
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
  MatF Ot[NT];
  KQ_UNROLL
  for (int t = 0; t < NT; ++t) {
    Ot[t] = MatF(0.0f);
  }

  // Fragment layout of an 8x8 simdgroup matrix: this lane holds row fm,
  // columns fn and fn + 1; lanes lane^1 and lane^8 share the row.
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  float m_row = kSdpaSparseNegBig;
  float l_row = 0.0f;

  int32_t trow = 0;
  int32_t row_P = p->P;
  int32_t max_pages = 0;
  bool row_len_oob = false;
  if (in_pool) {
    trow = params[p->pm.row_slot + b];
    const int32_t raw_tok = params[p->pm.len_slot + b];
    const int64_t cap_tok =
        int64_t(p->pm.table_cols) * int64_t(p->pm.pool_page_rows);
    if (trow < 0 || trow >= p->pm.table_rows || raw_tok < 0 ||
        int64_t(raw_tok) > cap_tok || p->pm.tokens_per_row <= 0) {
      row_len_oob = true;
      row_P = 0;
    } else {
      row_P = raw_tok / p->pm.tokens_per_row;
      if (row_P > p->P) {
        row_len_oob = true;
        row_P = 0;
      }
    }
    max_pages = row_P > 0 ? ((row_P - 1) / p->pm.stream_page_rows + 1) : 0;
  }
  bool bad_page = in_pool && row_len_oob;

  const int W = p->W;
  const int total = W + p->N;
  const int k0 = s * p->keys_per_split;
  const int k1 = metal::min(total, k0 + p->keys_per_split);
  const device T* win_b = Win + size_t(b) * p->win_strides[0];
  const device T* Pool = reinterpret_cast<const device T*>(s0);
  const device uchar* PoolScales = s1;
  const device T* pool_b =
      in_pool ? nullptr : (Pool + size_t(b) * p->pool_strides[0]);
  const device uchar* pool_c = in_pool
      ? nullptr
      : (reinterpret_cast<const device uchar*>(Pool) +
         size_t(b) * (p->pool_strides[0] / 2));
  const device uchar* pool_s =
      in_pool ? nullptr : (PoolScales + size_t(b) * (p->pool_strides[0] / 16));
  const device IdxT* idx_bl =
      Idx + size_t(b) * p->idx_strides[0] + size_t(l) * p->idx_strides[1];
  const device bool* wm = p->has_win_mask
      ? reinterpret_cast<const device bool*>(WinMaskOrLeftPad) +
          size_t(b) * p->win_mask_strides[0] +
          size_t(l) * p->win_mask_strides[1]
      : nullptr;
  const device bool* sm = p->has_sel_mask
      ? SelMask + size_t(b) * p->sel_mask_strides[0] +
          size_t(l) * p->sel_mask_strides[1]
      : nullptr;
  // Dead slots in contiguous mode stage a row that exists so every load stays
  // unconditional. In pool mode, dead/unmapped slots stage zeros so no slab
  // pointer is ever dereferenced on an unmapped slot.
  const bool safe_pk = !in_pool && PK && W == 0;
  const device T* safe_row = in_pool ? nullptr
      : W > 0                        ? win_b
      : PK                           ? reinterpret_cast<const device T*>(pool_c)
                                     : pool_b;
  const float sl2 = p->scale_log2;

  // Rows of block j0 (uniform across the threadgroup) into registers: a
  // 16-byte chunk of T, or (PK) its code word in .x and scale byte in .y.
  uint4 pre[SV];
  bool pkf[SV];
  int okbits = 0;
#define KQ_SPARSE_FETCH(j0)                                            \
  {                                                                    \
    const device T* rows[KB];                                          \
    const device uchar* srows[KB];                                     \
    int pkbits = 0;                                                    \
    okbits = 0;                                                        \
    KQ_UNROLL                                                          \
    for (int k = 0; k < KB; ++k) {                                     \
      const int j = (j0) + k;                                          \
      bool v = j < k1;                                                 \
      const device T* row = safe_row;                                  \
      const device uchar* srow = pool_s;                               \
      bool pk = safe_pk;                                               \
      if (v) {                                                         \
        if (j < W) {                                                   \
          v = (wm == nullptr) || wm[j];                                \
          row = win_b + size_t(j) * p->win_strides[1];                 \
          pk = false;                                                  \
        } else {                                                       \
          const int n = j - W;                                         \
          v = (sm == nullptr) || sm[n];                                \
          if (v) {                                                     \
            const int64_t r = int64_t(idx_bl[n]);                      \
            v = r >= 0 && r < int64_t(row_P);                          \
            if (v) {                                                   \
              if (in_pool) {                                           \
                const device T* prow_ptr = nullptr;                    \
                const device uchar* pc_ptr = nullptr;                  \
                const device uchar* ps_ptr = nullptr;                  \
                if (PoolCap::template row_ptrs<T, D, PK>(              \
                        table,                                         \
                        p->pm,                                         \
                        trow,                                          \
                        r,                                             \
                        max_pages,                                     \
                        s0,                                            \
                        s1,                                            \
                        s2,                                            \
                        s3,                                            \
                        s4,                                            \
                        s5,                                            \
                        s6,                                            \
                        s7,                                            \
                        s8,                                            \
                        s9,                                            \
                        s10,                                           \
                        s11,                                           \
                        s12,                                           \
                        s13,                                           \
                        s14,                                           \
                        s15,                                           \
                        prow_ptr,                                      \
                        pc_ptr,                                        \
                        ps_ptr)) {                                     \
                  if (PK) {                                            \
                    row = reinterpret_cast<const device T*>(pc_ptr);   \
                    srow = ps_ptr;                                     \
                    pk = true;                                         \
                  } else {                                             \
                    row = prow_ptr;                                    \
                  }                                                    \
                } else {                                               \
                  bad_page = true;                                     \
                  v = false;                                           \
                  row = nullptr;                                       \
                  srow = nullptr;                                      \
                  pk = false;                                          \
                }                                                      \
              } else if (PK) {                                         \
                row = reinterpret_cast<const device T*>(               \
                    pool_c + size_t(r) * (D / 2));                     \
                srow = pool_s + size_t(r) * (D / 16);                  \
                pk = true;                                             \
              } else {                                                 \
                row = pool_b + size_t(r) * p->pool_strides[1];         \
              }                                                        \
            }                                                          \
          }                                                            \
        }                                                              \
      }                                                                \
      okbits |= int(v) << k;                                           \
      pkbits |= int(pk) << k;                                          \
      rows[k] = row;                                                   \
      srows[k] = srow;                                                 \
    }                                                                  \
    KQ_UNROLL                                                          \
    for (int i = 0; i < SV; ++i) {                                     \
      const int v = tix + i * NTH;                                     \
      if (v < KB * CHR) {                                              \
        const int k = v / CHR;                                         \
        const int c = v % CHR;                                         \
        const bool slot_ok = ((okbits >> k) & 1) != 0;                 \
        pkf[i] = PK && ((pkbits >> k) & 1) && (!in_pool || slot_ok);   \
        if (in_pool && !slot_ok) {                                     \
          pre[i] = uint4(0);                                           \
        } else if (pkf[i]) {                                           \
          pre[i].x = reinterpret_cast<const device uint*>(rows[k])[c]; \
          pre[i].y = srows[k][c / 2];                                  \
        } else {                                                       \
          pre[i] = reinterpret_cast<const device uint4*>(rows[k])[c];  \
        }                                                              \
      }                                                                \
    }                                                                  \
  }

  if (!(in_pool && row_len_oob)) {
    if (k0 < k1) {
      KQ_SPARSE_FETCH(k0);
    }
    for (int j0 = k0; j0 < k1; j0 += KB) {
      KQ_UNROLL
      for (int i = 0; i < SV; ++i) {
        const int v = tix + i * NTH;
        if (v < KB * CHR) {
          const uint4 x = pkf[i] ? as_type<uint4>(kq_fp4_chunk8<T>(
                                       pre[i].x, kq_fp4_e4m3_decode(pre[i].y)))
                                 : pre[i];
          *reinterpret_cast<threadgroup uint4*>(
              Ks + (v / CHR) * LD + (v % CHR) * 8) = x;
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const int cur_ok = okbits;
      if (j0 + KB < k1) {
        KQ_SPARSE_FETCH(j0 + KB);
      }

      // Partial scores over this half of D, then the other half's.
      MatF St[KT];
      KQ_UNROLL
      for (int kt = 0; kt < KT; ++kt) {
        St[kt] = MatF(0.0f);
        KQ_UNROLL
        for (int t = 0; t < NT; ++t) {
          MatT Kt;
          simdgroup_load(
              Kt, Ks + kt * 8 * LD + dh * DH + t * 8, LD, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(St[kt], Qt[t], Kt, St[kt]);
        }
        Sx[(g * 32 + int(lane)) * (2 * KT) + 2 * kt] =
            St[kt].thread_elements()[0];
        Sx[(g * 32 + int(lane)) * (2 * KT) + 2 * kt + 1] =
            St[kt].thread_elements()[1];
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      float sc[2 * KT];
      bool ok[2 * KT];
      float mb = kSdpaSparseNegBig;
      KQ_UNROLL
      for (int kt = 0; kt < KT; ++kt) {
        ok[2 * kt] = (cur_ok >> (kt * 8 + fn)) & 1;
        ok[2 * kt + 1] = (cur_ok >> (kt * 8 + fn + 1)) & 1;
        sc[2 * kt] = ok[2 * kt]
            ? (St[kt].thread_elements()[0] +
               Sx[((g ^ 1) * 32 + int(lane)) * (2 * KT) + 2 * kt]) *
                sl2
            : kSdpaSparseNegBig;
        sc[2 * kt + 1] = ok[2 * kt + 1]
            ? (St[kt].thread_elements()[1] +
               Sx[((g ^ 1) * 32 + int(lane)) * (2 * KT) + 2 * kt + 1]) *
                sl2
            : kSdpaSparseNegBig;
        mb = metal::max(mb, metal::max(sc[2 * kt], sc[2 * kt + 1]));
      }

      // Online softmax per row (the 4 lanes of a row hold the same state).
      mb = metal::max(mb, simd_shuffle_xor(mb, 1));
      mb = metal::max(mb, simd_shuffle_xor(mb, 8));
      const float m_new = metal::max(m_row, mb);
      const float alpha = fast::exp2(m_row - m_new);
      float ps = 0.0f;
      MatT Pt[KT];
      KQ_UNROLL
      for (int kt = 0; kt < KT; ++kt) {
        const float p0 = ok[2 * kt] ? fast::exp2(sc[2 * kt] - m_new) : 0.0f;
        const float p1 =
            ok[2 * kt + 1] ? fast::exp2(sc[2 * kt + 1] - m_new) : 0.0f;
        ps += p0 + p1;
        Pt[kt].thread_elements()[0] = T(p0);
        Pt[kt].thread_elements()[1] = T(p1);
      }
      ps += simd_shuffle_xor(ps, 1);
      ps += simd_shuffle_xor(ps, 8);
      l_row = l_row * alpha + ps;
      m_row = m_new;
      KQ_UNROLL
      for (int t = 0; t < NT; ++t) {
        Ot[t].thread_elements()[0] *= alpha;
        Ot[t].thread_elements()[1] *= alpha;
      }
      KQ_UNROLL
      for (int kt = 0; kt < KT; ++kt) {
        KQ_UNROLL
        for (int t = 0; t < NT; ++t) {
          MatT Kt;
          simdgroup_load(Kt, Ks + kt * 8 * LD + dh * DH + t * 8, LD);
          simdgroup_multiply_accumulate(Ot[t], Pt[kt], Kt, Ot[t]);
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
#undef KQ_SPARSE_FETCH

  const int hq = h0 + hs * 8; // first head of this simdgroup
  if (p->direct) {
    // The only split: normalize here, the sink as one more logit.
    const int h = hq + fm;
    float m_all = m_row;
    float l_all = l_row;
    if (p->has_sinks) {
      const float sink_m = M_LOG2E_F * float(Sinks[metal::min(h, H - 1)]);
      m_all = metal::max(m_row, sink_m);
      l_all = l_row * fast::exp2(m_row - m_all) + fast::exp2(sink_m - m_all);
    }
    const float wgt = l_all > 0.0f ? fast::exp2(m_row - m_all) / l_all : 0.0f;
    if (h < H) {
      size_t row_off;
      if (kq_sdpa_has_rg && p->o_groups > 0) {
        const int hpg = H / p->o_groups;
        const int gg = h / hpg;
        const int hgi = h % hpg;
        row_off = p->o_group_first
            ? (((size_t(gg) * p->B + b) * p->L + l) * hpg + hgi) * p->Do
            : (((size_t(b) * p->o_groups + gg) * p->L + l) * hpg + hgi) * p->Do;
      } else {
        row_off = size_t(b) * p->o_strides[0] + size_t(h) * p->o_strides[1] +
            size_t(l) * p->o_strides[2];
      }
      device T* out = O + row_off + dh * DH;
      KQ_UNROLL
      for (int t = 0; t < NT; ++t) {
        // A score-only tail (p->Do < D) has no output columns.
        if (dh * DH + t * 8 < p->Do) {
          metal::vec<T, 2> o2;
          if (in_pool && bad_page) {
            o2 = metal::vec<T, 2>(T(NAN), T(NAN));
          } else {
            o2 = metal::vec<T, 2>(
                T(Ot[t].thread_elements()[0] * wgt),
                T(Ot[t].thread_elements()[1] * wgt));
            const int col = dh * DH + t * 8 + fn;
            if (kq_sdpa_has_rg && p->has_o_inv_rope && col >= p->rope_nope_d) {
              const int pair = (col - p->rope_nope_d) >> 1;
              const float pos = float(RopeOffsets[b] + l);
              const float th = pos / RopeFreqs[pair];
              float sn, cs;
              kq_sdpa_fast_sincos(th, sn, cs);
              const float x0 = float(o2.x), x1 = float(o2.y);
              o2 =
                  metal::vec<T, 2>(T(x0 * cs + x1 * sn), T(-x0 * sn + x1 * cs));
            }
          }
          *reinterpret_cast<device metal::vec<T, 2>*>(out + t * 8 + fn) = o2;
        }
      }
    }
    return;
  }

  const size_t bls = (size_t(b) * p->L + l) * p->n_splits + s;
  device float* ob = Oacc + (bls * p->Hp + hq) * D + dh * DH;
  KQ_UNROLL
  for (int t = 0; t < NT; ++t) {
    simdgroup_store(Ot[t], ob + t * 8, D);
  }
  if (dh == 0 && fn == 0) {
    Ms[bls * p->Hp + hq + fm] = (in_pool && bad_page) ? NAN : m_row;
    Ls[bls * p->Hp + hq + fm] = (in_pool && bad_page) ? NAN : l_row;
  }
}

template <typename T, typename IdxT, int D, int HG, bool PK>
[[kernel, max_total_threads_per_threadgroup((HG / 4) * 32)]] void
kq_sdpa_sparse_decode_split_nopool(
    const device T* Q [[buffer(0)]],
    const device T* Win [[buffer(1)]],
    const device IdxT* Idx [[buffer(2)]],
    const device uint8_t* WinMaskOrLeftPad [[buffer(3)]],
    const device bool* SelMask [[buffer(4)]],
    device float* Oacc [[buffer(5)]],
    device float* Ms [[buffer(6)]],
    device float* Ls [[buffer(7)]],
    const constant KQSdpaSparseDecodeParams* p [[buffer(8)]],
    const device T* Sinks [[buffer(9)]],
    device T* O [[buffer(10)]],
    const device float* RopeFreqs
    [[buffer(11), function_constant(kq_sdpa_has_rg)]],
    const device int* RopeOffsets
    [[buffer(12), function_constant(kq_sdpa_has_rg)]],
    const device uint8_t* s0 [[buffer(15)]],
    const device uint8_t* s1 [[buffer(16)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int KB = 8;
  constexpr int KT = KB / 8;
  constexpr int NSG = HG / 4;
  constexpr int LD = D + 8;
  threadgroup T Ks[KB * LD];
  threadgroup float Sx[NSG * 32 * 2 * KT];
  kq_sdpa_sparse_decode_split_impl<T, IdxT, D, HG, PK, false>(
      Q,
      Win,
      Idx,
      WinMaskOrLeftPad,
      SelMask,
      Oacc,
      Ms,
      Ls,
      p,
      Sinks,
      O,
      RopeFreqs,
      RopeOffsets,
      nullptr,
      nullptr,
      s0,
      s1,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      Ks,
      Sx,
      tid,
      simd_gid,
      lane);
}

template <typename T, typename IdxT, int D, int HG, bool PK>
[[kernel, max_total_threads_per_threadgroup((HG / 4) * 32)]] void
kq_sdpa_sparse_decode_split_poolcap(
    const device T* Q [[buffer(0)]],
    const device T* Win [[buffer(1)]],
    const device IdxT* Idx [[buffer(2)]],
    const device uint8_t* WinMaskOrLeftPad [[buffer(3)]],
    const device bool* SelMask [[buffer(4)]],
    device float* Oacc [[buffer(5)]],
    device float* Ms [[buffer(6)]],
    device float* Ls [[buffer(7)]],
    const constant KQSdpaSparseDecodeParams* p [[buffer(8)]],
    const device T* Sinks [[buffer(9)]],
    device T* O [[buffer(10)]],
    const device float* RopeFreqs
    [[buffer(11), function_constant(kq_sdpa_has_rg)]],
    const device int* RopeOffsets
    [[buffer(12), function_constant(kq_sdpa_has_rg)]],
    const device int32_t* table [[buffer(13), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(14), function_constant(pool_mode)]],
    const device uint8_t* s0 [[buffer(15)]],
    const device uint8_t* s1 [[buffer(16)]],
    const device uint8_t* s2 [[buffer(17), function_constant(pool_mode)]],
    const device uint8_t* s3 [[buffer(18), function_constant(pool_mode)]],
    const device uint8_t* s4 [[buffer(19), function_constant(pool_mode)]],
    const device uint8_t* s5 [[buffer(20), function_constant(pool_mode)]],
    const device uint8_t* s6 [[buffer(21), function_constant(pool_mode)]],
    const device uint8_t* s7 [[buffer(22), function_constant(pool_mode)]],
    const device uint8_t* s8 [[buffer(23), function_constant(pool_mode)]],
    const device uint8_t* s9 [[buffer(24), function_constant(pool_mode)]],
    const device uint8_t* s10 [[buffer(25), function_constant(pool_mode)]],
    const device uint8_t* s11 [[buffer(26), function_constant(pool_mode)]],
    const device uint8_t* s12 [[buffer(27), function_constant(pool_mode)]],
    const device uint8_t* s13 [[buffer(28), function_constant(pool_mode)]],
    const device uint8_t* s14 [[buffer(29), function_constant(pool_mode)]],
    const device uint8_t* s15 [[buffer(30), function_constant(pool_mode)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int KB = 8;
  constexpr int KT = KB / 8;
  constexpr int NSG = HG / 4;
  constexpr int LD = D + 8;
  threadgroup T Ks[KB * LD];
  threadgroup float Sx[NSG * 32 * 2 * KT];
  kq_sdpa_sparse_decode_split_impl<T, IdxT, D, HG, PK, true>(
      Q,
      Win,
      Idx,
      WinMaskOrLeftPad,
      SelMask,
      Oacc,
      Ms,
      Ls,
      p,
      Sinks,
      O,
      RopeFreqs,
      RopeOffsets,
      table,
      params,
      s0,
      s1,
      s2,
      s3,
      s4,
      s5,
      s6,
      s7,
      s8,
      s9,
      s10,
      s11,
      s12,
      s13,
      s14,
      s15,
      Ks,
      Sx,
      tid,
      simd_gid,
      lane);
}

// One threadgroup of Do / 4 threads per (head, query, batch): every thread
// owns one float4 of the output row and renormalizes the n_splits partials
// with the running-max identity; the sink (if any) is one more logit. The
// columns of a score-only tail are never read: the NAX split kernel leaves
// them unwritten, and the merge needs only the output columns.
template <typename T, int D>
[[kernel]] void kq_sdpa_sparse_decode_merge(
    const device float* Oacc [[buffer(0)]],
    const device float* Ms [[buffer(1)]],
    const device float* Ls [[buffer(2)]],
    const device T* Sinks [[buffer(3)]],
    device T* O [[buffer(4)]],
    const constant KQSdpaSparseDecodeParams* p [[buffer(5)]],
    const device float* RopeFreqs
    [[buffer(6), function_constant(kq_sdpa_has_rg)]],
    const device int* RopeOffsets
    [[buffer(7), function_constant(kq_sdpa_has_rg)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  using V4 = metal::vec<T, 4>;
  const int h = int(tid.x);
  const int l = int(tid.y);
  const int b = int(tid.z);
  const int S = p->n_splits;
  const int Hp = p->Hp;
  const size_t ml_base = (size_t(b) * p->L + l) * size_t(S) * Hp + h;

  threadgroup float w_sh[33];
  if (t < 32) {
    // Lane t owns split t; the reductions ride simd shuffles.
    const bool live = int(t) < S;
    const float ms = live ? Ms[ml_base + size_t(t) * Hp] : kSdpaSparseNegBig;
    const float ls_t = live ? Ls[ml_base + size_t(t) * Hp] : 0.0f;
    const bool is_nan = live &&
        (((as_type<uint>(ms) & 0x7FFFFFFFu) > 0x7F800000u) ||
         ((as_type<uint>(ls_t) & 0x7FFFFFFFu) > 0x7F800000u));
    const bool any_nan = metal::simd_any(is_nan);
    if (t == 0) {
      w_sh[32] = any_nan ? 1.0f : 0.0f;
    }
    float m_all = simd_max(ms);
    float l_all = 0.0f;
    if (p->has_sinks) {
      const float sink_m = M_LOG2E_F * float(Sinks[h]);
      m_all = metal::max(m_all, sink_m);
      l_all = fast::exp2(sink_m - m_all);
    }
    const float w = live ? fast::exp2(ms - m_all) : 0.0f;
    const float lw = live ? ls_t * w : 0.0f;
    l_all += simd_sum(lw);
    w_sh[t] = l_all > 0.0f ? w / l_all : 0.0f;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  size_t row_off;
  if (kq_sdpa_has_rg && p->o_groups > 0) {
    const int hpg = p->H / p->o_groups;
    const int gg = h / hpg;
    const int hgi = h % hpg;
    row_off = p->o_group_first
        ? (((size_t(gg) * p->B + b) * p->L + l) * hpg + hgi) * p->Do
        : (((size_t(b) * p->o_groups + gg) * p->L + l) * hpg + hgi) * p->Do;
  } else {
    row_off = size_t(b) * p->o_strides[0] + size_t(h) * p->o_strides[1] +
        size_t(l) * p->o_strides[2];
  }
  if (w_sh[32] != 0.0f) {
    reinterpret_cast<device V4*>(O + row_off)[t] = V4(T(NAN));
    return;
  }

  const device float4* acc4 =
      reinterpret_cast<const device float4*>(Oacc + ml_base * D) + t;
  const size_t split_step = size_t(Hp) * D / 4;
  // Four splits' loads issue before their adds, so the walk waits on one
  // load latency a step instead of one a split; the adds keep split order,
  // so the sum is the one a split at a time gives.
  float4 acc = 0.0f;
  for (int s0 = 0; s0 < S; s0 += 4) {
    float4 v[4];
    for (int i = 0; i < 4; ++i) {
      v[i] = s0 + i < S ? acc4[size_t(s0 + i) * split_step] : float4(0.0f);
    }
    for (int i = 0; i < 4; ++i) {
      if (s0 + i < S) {
        acc += v[i] * w_sh[s0 + i];
      }
    }
  }
  V4 out4 = V4(acc);
  const int c0 = int(t) * 4;
  if (kq_sdpa_has_rg && p->has_o_inv_rope && c0 >= p->rope_nope_d) {
    const int pair0 = (c0 - p->rope_nope_d) >> 1;
    const float pos = float(RopeOffsets[b] + l);
    const float t0 = pos / RopeFreqs[pair0];
    const float t1 = pos / RopeFreqs[pair0 + 1];
    float sn0, cs0, sn1, cs1;
    kq_sdpa_fast_sincos(t0, sn0, cs0);
    kq_sdpa_fast_sincos(t1, sn1, cs1);
    const float4 fv = float4(out4);
    out4 =
        V4(T(fv.x * cs0 + fv.y * sn0),
           T(-fv.x * sn0 + fv.y * cs0),
           T(fv.z * cs1 + fv.w * sn1),
           T(-fv.z * sn1 + fv.w * cs1));
  }
  reinterpret_cast<device V4*>(O + row_off)[t] = out4;
}

constant constexpr int kSdpaSparsePrefillPass = 1024; // row-table entries
constant constexpr int kSdpaSparseDead = -2147483647 - 1;

// Prefill form: one threadgroup per (HG-head group, query), no key split.
// The keys are the query's own band of the window array, [pos - band + 1,
// pos] with pos = koff + l, then its listed pool rows. Each 8-head subgroup
// spreads over DS simdgroups (one D slice each, partial scores summed
// through Sx) and KB rows go through a staged buffer per block. Row
// addresses resolve once per pass into a threadgroup table (window rows as
// ~row, pool rows as row, dead slots as kSdpaSparseDead), so a block fetch
// reads the table instead of chasing the index and mask loads.
template <
    typename T,
    typename IdxT,
    int D,
    int HG,
    int DS,
    int KB,
    bool PK,
    bool POOL_CAP>
inline void kq_sdpa_sparse_prefill_impl(
    const device T* Q,
    const device T* Win,
    const device IdxT* Idx,
    const device bool* SelMask,
    const device T* Sinks,
    device T* O,
    const constant KQSdpaSparsePrefillParams* p,
    const device int* LeftPad,
    const device int32_t* table,
    const device int32_t* params,
    const device uint8_t* s0,
    const device uint8_t* s1,
    const device uint8_t* s2,
    const device uint8_t* s3,
    const device uint8_t* s4,
    const device uint8_t* s5,
    const device uint8_t* s6,
    const device uint8_t* s7,
    const device uint8_t* s8,
    const device uint8_t* s9,
    const device uint8_t* s10,
    const device uint8_t* s11,
    const device uint8_t* s12,
    const device uint8_t* s13,
    const device uint8_t* s14,
    const device uint8_t* s15,
    threadgroup T* Ks,
    threadgroup float* Sx,
    threadgroup int* tab,
    threadgroup int* tg_bad,
    uint3 tid,
    uint simd_gid,
    uint lane) {
  constexpr int KT = KB / 8; // 8-key tiles per block
  constexpr int NSG = (HG / 8) * DS; // simdgroups
  constexpr int NTH = NSG * 32;
  constexpr int LD = D + 8; // padded row (bank spread, 16-byte aligned)
  constexpr int DH = D / DS; // dims per simdgroup
  constexpr int NT = DH / 8; // 8x8 tiles per simdgroup along D
  constexpr int CHR = D / 8; // 16-byte chunks per row
  constexpr int SV = (KB * CHR + NTH - 1) / NTH; // staged chunks per thread
  constexpr int MAXK = kSdpaSparsePrefillPass;
  constexpr int DEAD = kSdpaSparseDead;
  static_assert(HG % 8 == 0, "head groups are 8-head tiles");
  static_assert(DH % 8 == 0, "D slices are 8-wide tiles");
  static_assert(KB % 8 == 0, "key blocks are 8-key tiles");
  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;
  using PoolCap = KqSparsePoolCap<POOL_CAP>;
  const bool in_pool = PoolCap::enabled();

  const int h0 = int(tid.y) * HG;
  const int b = int(tid.z) / p->L;
  const int l = int(tid.z) % p->L;
  const int g = int(simd_gid);
  const int hs = g / DS; // 8-head subgroup of this simdgroup
  const int dh = g % DS; // D slice of this simdgroup
  const int H = p->H;
  const int tix = g * 32 + int(lane);

  // Queries, 8 heads per round through the key buffer (rows past H repeat
  // the last head; their output is never written).
  MatT Qt[NT];
  {
    const device T* qb =
        Q + size_t(b) * p->q_strides[0] + size_t(l) * p->q_strides[2];
    for (int sg = 0; sg < HG / 8; ++sg) {
      for (int v = tix; v < 8 * CHR; v += NTH) {
        const int r = v / CHR;
        const int c = v % CHR;
        const int h = metal::min(h0 + sg * 8 + r, H - 1);
        const uint4 x = *reinterpret_cast<const device uint4*>(
            qb + size_t(h) * p->q_strides[1] + c * 8);
        *reinterpret_cast<threadgroup uint4*>(Ks + r * LD + c * 8) = x;
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (hs == sg) {
        KQ_UNROLL
        for (int t = 0; t < NT; ++t) {
          simdgroup_load(Qt[t], Ks + dh * DH + t * 8, LD);
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
  MatF Ot[NT];
  KQ_UNROLL
  for (int t = 0; t < NT; ++t) {
    Ot[t] = MatF(0.0f);
  }

  // Fragment layout of an 8x8 simdgroup matrix: this lane holds row fm,
  // columns fn and fn + 1; lanes lane^1 and lane^8 share the row.
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  float m_row = kSdpaSparseNegBig;
  float l_row = 0.0f;

  int32_t trow = 0;
  int32_t row_P = p->P;
  int32_t max_pages = 0;
  bool row_len_oob = false;
  if (in_pool) {
    trow = params[p->pm.row_slot + b];
    const int32_t raw_tok = params[p->pm.len_slot + b];
    const int64_t cap_tok =
        int64_t(p->pm.table_cols) * int64_t(p->pm.pool_page_rows);
    if (trow < 0 || trow >= p->pm.table_rows || raw_tok < 0 ||
        int64_t(raw_tok) > cap_tok || p->pm.tokens_per_row <= 0) {
      row_len_oob = true;
      row_P = 0;
    } else {
      row_P = raw_tok / p->pm.tokens_per_row;
      if (row_P > p->P) {
        row_len_oob = true;
        row_P = 0;
      }
    }
    max_pages = row_P > 0 ? ((row_P - 1) / p->pm.stream_page_rows + 1) : 0;
  }
  bool bad_page = in_pool && row_len_oob;

  const int pos = p->koff + l;
  const int lp = p->has_left_pad ? metal::max(0, LeftPad[b]) : 0;
  const int w0 = metal::max(lp, pos - p->band + 1);
  const int Wl = metal::max(0, pos + 1 - w0);
  const int total = Wl + p->N;
  const device T* win_b = Win + size_t(b) * p->win_strides[0];
  const device T* Pool = reinterpret_cast<const device T*>(s0);
  const device uchar* PoolScales = s1;
  const device T* pool_b =
      in_pool ? nullptr : (Pool + size_t(b) * p->pool_strides[0]);
  const device uchar* pool_c = in_pool
      ? nullptr
      : (reinterpret_cast<const device uchar*>(Pool) +
         size_t(b) * (p->pool_strides[0] / 2));
  const device uchar* pool_s =
      in_pool ? nullptr : (PoolScales + size_t(b) * (p->pool_strides[0] / 16));
  const device IdxT* idx_bl =
      Idx + size_t(b) * p->idx_strides[0] + size_t(l) * p->idx_strides[1];
  const device bool* sm = p->has_sel_mask
      ? SelMask + size_t(b) * p->sel_mask_strides[0] +
          size_t(l) * p->sel_mask_strides[1]
      : nullptr;
  const float sl2 = p->scale_log2;

  // Rows of block j0 into registers through the table. For live queries
  // (pos >= lp), dead slots stage the query's own window row so every load
  // stays unconditional without introducing values the query does not already
  // read. For left-padded queries (pos < lp), own_row is masked out and may
  // hold NaN/Inf, so dead slots stage zeros instead. A packed pool row lands
  // as its code word in .x and scale byte in .y.
  const device T* own_row = win_b + size_t(pos) * p->win_strides[1];
  const bool zero_dead = (pos < lp) || in_pool;
  uint4 pre[SV];
  bool pkf[SV];
#define KQ_SPARSE_PF_FETCH(j0)                                             \
  {                                                                        \
    KQ_UNROLL                                                              \
    for (int i = 0; i < SV; ++i) {                                         \
      const int v = tix + i * NTH;                                         \
      if (v < KB * CHR) {                                                  \
        const int j = (j0) + v / CHR;                                      \
        const int c = v % CHR;                                             \
        const int e = j < pe ? tab[j - pb] : DEAD;                         \
        pkf[i] = PK && e >= 0;                                             \
        if (in_pool && e >= 0) {                                           \
          const device T* prow_ptr = nullptr;                              \
          const device uchar* pc_ptr = nullptr;                            \
          const device uchar* ps_ptr = nullptr;                            \
          if (PoolCap::template row_ptrs<T, D, PK>(                        \
                  table,                                                   \
                  p->pm,                                                   \
                  trow,                                                    \
                  int64_t(e),                                              \
                  max_pages,                                               \
                  s0,                                                      \
                  s1,                                                      \
                  s2,                                                      \
                  s3,                                                      \
                  s4,                                                      \
                  s5,                                                      \
                  s6,                                                      \
                  s7,                                                      \
                  s8,                                                      \
                  s9,                                                      \
                  s10,                                                     \
                  s11,                                                     \
                  s12,                                                     \
                  s13,                                                     \
                  s14,                                                     \
                  s15,                                                     \
                  prow_ptr,                                                \
                  pc_ptr,                                                  \
                  ps_ptr)) {                                               \
            if (PK) {                                                      \
              pre[i].x = reinterpret_cast<const device uint*>(pc_ptr)[c];  \
              pre[i].y = ps_ptr[c / 2];                                    \
            } else {                                                       \
              pre[i] = reinterpret_cast<const device uint4*>(prow_ptr)[c]; \
            }                                                              \
          } else {                                                         \
            pkf[i] = false;                                                \
            pre[i] = uint4(0);                                             \
          }                                                                \
        } else if (pkf[i]) {                                               \
          pre[i].x = reinterpret_cast<const device uint*>(                 \
              pool_c + size_t(e) * (D / 2))[c];                            \
          pre[i].y = pool_s[size_t(e) * (D / 16) + c / 2];                 \
        } else if (e == DEAD && zero_dead) {                               \
          pre[i] = uint4(0);                                               \
        } else {                                                           \
          const device T* row = own_row;                                   \
          if (e >= 0) {                                                    \
            row = pool_b + size_t(e) * p->pool_strides[1];                 \
          } else if (e != DEAD) {                                          \
            row = win_b + size_t(~e) * p->win_strides[1];                  \
          }                                                                \
          pre[i] = reinterpret_cast<const device uint4*>(row)[c];          \
        }                                                                  \
      }                                                                    \
    }                                                                      \
  }

  if (!(in_pool && row_len_oob)) {
    for (int pb = 0; pb < total; pb += MAXK) {
      const int pe = metal::min(total, pb + MAXK);
      bool local_bad = false;
      for (int k = tix; k < pe - pb; k += NTH) {
        const int j = pb + k;
        int e = DEAD;
        if (j < Wl) {
          e = ~(w0 + j);
        } else {
          const int n = j - Wl;
          if (sm == nullptr || sm[n]) {
            const int64_t r = int64_t(idx_bl[n]);
            if (r >= 0 && r < int64_t(row_P)) {
              if (in_pool) {
                int32_t ext = 0;
                int32_t slot = 0;
                int32_t r_in_page = 0;
                if (PoolCap::resolve_page(
                        table,
                        p->pm,
                        trow,
                        r,
                        max_pages,
                        ext,
                        slot,
                        r_in_page)) {
                  e = int(r);
                } else {
                  local_bad = true;
                  e = DEAD;
                }
              } else {
                e = int(r);
              }
            }
          }
        }
        tab[k] = e;
      }
      if (in_pool) {
        const bool sg_bad = metal::simd_any(local_bad);
        if (lane == 0) {
          tg_bad[g] = sg_bad ? 1 : 0;
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (in_pool) {
        bool any_bad = false;
        KQ_UNROLL
        for (int s = 0; s < NSG; ++s) {
          if (tg_bad[s] != 0) {
            any_bad = true;
          }
        }
        if (any_bad) {
          bad_page = true;
          break;
        }
      }
      KQ_SPARSE_PF_FETCH(pb);
      for (int j0 = pb; j0 < pe; j0 += KB) {
        KQ_UNROLL
        for (int i = 0; i < SV; ++i) {
          const int v = tix + i * NTH;
          if (v < KB * CHR) {
            const uint4 x = pkf[i]
                ? as_type<uint4>(
                      kq_fp4_chunk8<T>(pre[i].x, kq_fp4_e4m3_decode(pre[i].y)))
                : pre[i];
            *reinterpret_cast<threadgroup uint4*>(
                Ks + (v / CHR) * LD + (v % CHR) * 8) = x;
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (j0 + KB < pe) {
          KQ_SPARSE_PF_FETCH(j0 + KB);
        }

        // Partial scores over this slice of D, then the other slices'.
        MatF St[KT];
        KQ_UNROLL
        for (int kt = 0; kt < KT; ++kt) {
          St[kt] = MatF(0.0f);
          KQ_UNROLL
          for (int t = 0; t < NT; ++t) {
            MatT Kt;
            simdgroup_load(
                Kt, Ks + kt * 8 * LD + dh * DH + t * 8, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(St[kt], Qt[t], Kt, St[kt]);
          }
          Sx[(g * 32 + int(lane)) * (2 * KT) + 2 * kt] =
              St[kt].thread_elements()[0];
          Sx[(g * 32 + int(lane)) * (2 * KT) + 2 * kt + 1] =
              St[kt].thread_elements()[1];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float sc[2 * KT];
        bool ok[2 * KT];
        float mb = kSdpaSparseNegBig;
        KQ_UNROLL
        for (int kt = 0; kt < KT; ++kt) {
          KQ_UNROLL
          for (int c = 0; c < 2; ++c) {
            const int j = j0 + kt * 8 + fn + c;
            const bool v = j < pe && tab[j - pb] != DEAD;
            float s = St[kt].thread_elements()[c];
            KQ_UNROLL
            for (int ds = 0; ds < DS; ++ds) {
              if (ds != dh) {
                s +=
                    Sx[((hs * DS + ds) * 32 + int(lane)) * (2 * KT) + 2 * kt +
                       c];
              }
            }
            ok[2 * kt + c] = v;
            sc[2 * kt + c] = v ? s * sl2 : kSdpaSparseNegBig;
            mb = metal::max(mb, sc[2 * kt + c]);
          }
        }

        // Online softmax per row (the 4 lanes of a row hold the same state).
        mb = metal::max(mb, simd_shuffle_xor(mb, 1));
        mb = metal::max(mb, simd_shuffle_xor(mb, 8));
        const float m_new = metal::max(m_row, mb);
        const float alpha = fast::exp2(m_row - m_new);
        float ps = 0.0f;
        MatT Pt[KT];
        KQ_UNROLL
        for (int kt = 0; kt < KT; ++kt) {
          const float p0 = ok[2 * kt] ? fast::exp2(sc[2 * kt] - m_new) : 0.0f;
          const float p1 =
              ok[2 * kt + 1] ? fast::exp2(sc[2 * kt + 1] - m_new) : 0.0f;
          ps += p0 + p1;
          Pt[kt].thread_elements()[0] = T(p0);
          Pt[kt].thread_elements()[1] = T(p1);
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l_row = l_row * alpha + ps;
        m_row = m_new;
        KQ_UNROLL
        for (int t = 0; t < NT; ++t) {
          Ot[t].thread_elements()[0] *= alpha;
          Ot[t].thread_elements()[1] *= alpha;
        }
        KQ_UNROLL
        for (int kt = 0; kt < KT; ++kt) {
          KQ_UNROLL
          for (int t = 0; t < NT; ++t) {
            MatT Kt;
            simdgroup_load(Kt, Ks + kt * 8 * LD + dh * DH + t * 8, LD);
            simdgroup_multiply_accumulate(Ot[t], Pt[kt], Kt, Ot[t]);
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
  }
#undef KQ_SPARSE_PF_FETCH

  // Normalize here, the sink as one more logit.
  const int h = h0 + hs * 8 + fm;
  float m_all = m_row;
  float l_all = l_row;
  if (p->has_sinks) {
    const float sink_m = M_LOG2E_F * float(Sinks[metal::min(h, H - 1)]);
    m_all = metal::max(m_row, sink_m);
    l_all = l_row * fast::exp2(m_row - m_all) + fast::exp2(sink_m - m_all);
  }
  const float wgt = l_all > 0.0f ? fast::exp2(m_row - m_all) / l_all : 0.0f;
  if (h < H) {
    device T* out = O + size_t(b) * p->o_strides[0] +
        size_t(h) * p->o_strides[1] + size_t(l) * p->o_strides[2] + dh * DH;
    KQ_UNROLL
    for (int t = 0; t < NT; ++t) {
      // A score-only tail (p->Do < D) has no output columns.
      if (dh * DH + t * 8 < p->Do) {
        metal::vec<T, 2> o2 = (in_pool && bad_page)
            ? metal::vec<T, 2>(T(NAN), T(NAN))
            : metal::vec<T, 2>(
                  T(Ot[t].thread_elements()[0] * wgt),
                  T(Ot[t].thread_elements()[1] * wgt));
        *reinterpret_cast<device metal::vec<T, 2>*>(out + t * 8 + fn) = o2;
      }
    }
  }
}

template <typename T, typename IdxT, int D, int HG, int DS, int KB, bool PK>
[[kernel, max_total_threads_per_threadgroup((HG / 8) * DS * 32)]] void
kq_sdpa_sparse_prefill_nopool(
    const device T* Q [[buffer(0)]],
    const device T* Win [[buffer(1)]],
    const device IdxT* Idx [[buffer(2)]],
    const device bool* SelMask [[buffer(3)]],
    const device T* Sinks [[buffer(4)]],
    device T* O [[buffer(5)]],
    const constant KQSdpaSparsePrefillParams* p [[buffer(6)]],
    const device int* LeftPad [[buffer(7)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int KT = KB / 8;
  constexpr int NSG = (HG / 8) * DS;
  constexpr int LD = D + 8;
  threadgroup T Ks[KB * LD];
  threadgroup float Sx[NSG * 32 * 2 * KT];
  threadgroup int tab[kSdpaSparsePrefillPass];
  kq_sdpa_sparse_prefill_impl<T, IdxT, D, HG, DS, KB, PK, false>(
      Q,
      Win,
      Idx,
      SelMask,
      Sinks,
      O,
      p,
      LeftPad,
      nullptr,
      nullptr,
      s0,
      s1,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      Ks,
      Sx,
      tab,
      nullptr,
      tid,
      simd_gid,
      lane);
}

template <typename T, typename IdxT, int D, int HG, int DS, int KB, bool PK>
[[kernel, max_total_threads_per_threadgroup((HG / 8) * DS * 32)]] void
kq_sdpa_sparse_prefill_poolcap(
    const device T* Q [[buffer(0)]],
    const device T* Win [[buffer(1)]],
    const device IdxT* Idx [[buffer(2)]],
    const device bool* SelMask [[buffer(3)]],
    const device T* Sinks [[buffer(4)]],
    device T* O [[buffer(5)]],
    const constant KQSdpaSparsePrefillParams* p [[buffer(6)]],
    const device int* LeftPad [[buffer(7)]],
    const device int32_t* table [[buffer(8), function_constant(pool_mode)]],
    const device int32_t* params [[buffer(9), function_constant(pool_mode)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12), function_constant(pool_mode)]],
    const device uint8_t* s3 [[buffer(13), function_constant(pool_mode)]],
    const device uint8_t* s4 [[buffer(14), function_constant(pool_mode)]],
    const device uint8_t* s5 [[buffer(15), function_constant(pool_mode)]],
    const device uint8_t* s6 [[buffer(16), function_constant(pool_mode)]],
    const device uint8_t* s7 [[buffer(17), function_constant(pool_mode)]],
    const device uint8_t* s8 [[buffer(18), function_constant(pool_mode)]],
    const device uint8_t* s9 [[buffer(19), function_constant(pool_mode)]],
    const device uint8_t* s10 [[buffer(20), function_constant(pool_mode)]],
    const device uint8_t* s11 [[buffer(21), function_constant(pool_mode)]],
    const device uint8_t* s12 [[buffer(22), function_constant(pool_mode)]],
    const device uint8_t* s13 [[buffer(23), function_constant(pool_mode)]],
    const device uint8_t* s14 [[buffer(24), function_constant(pool_mode)]],
    const device uint8_t* s15 [[buffer(25), function_constant(pool_mode)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int KT = KB / 8;
  constexpr int NSG = (HG / 8) * DS;
  constexpr int LD = D + 8;
  threadgroup T Ks[KB * LD];
  threadgroup float Sx[NSG * 32 * 2 * KT];
  threadgroup int tab[kSdpaSparsePrefillPass];
  threadgroup int tg_bad[NSG];
  kq_sdpa_sparse_prefill_impl<T, IdxT, D, HG, DS, KB, PK, true>(
      Q,
      Win,
      Idx,
      SelMask,
      Sinks,
      O,
      p,
      LeftPad,
      table,
      params,
      s0,
      s1,
      s2,
      s3,
      s4,
      s5,
      s6,
      s7,
      s8,
      s9,
      s10,
      s11,
      s12,
      s13,
      s14,
      s15,
      Ks,
      Sx,
      tab,
      tg_bad,
      tid,
      simd_gid,
      lane);
}

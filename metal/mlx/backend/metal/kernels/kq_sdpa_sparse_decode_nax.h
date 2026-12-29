// The sparse decode split kernel (kq_sdpa_sparse_decode.h) on the tensor-op
// (NAX) units, at a 512-wide latent with or without a score-only tail of 64.
// It writes the per-split partials that kq_sdpa_sparse_decode_merge reads,
// so the merge finishes either kernel; a lone split (p->direct) normalizes
// in place, sinks included, and writes O.
//
// One threadgroup per (32-head strip, query, key split). Eight simdgroups
// each own a 64-column eighth of the latent: the strip's queries over those
// columns stay in registers, and the 16 key rows of a tile load straight
// into fragment registers from where they lie, window rows by position and
// pool rows through the query's index list.
// The fragments serve both K and V. A simdgroup computes the partial
// S^T = K @ Q^T over its columns and parks it in threadgroup scratch; the
// partials are summed by sub-block and read back transposed (heads as
// rows) for the row softmax, then P @ V runs from the same fragments. A
// tail of 64 columns rides in the same eight simdgroups, 8 columns each in
// the low half of one more fragment whose high half is zero: it counts in
// the simdgroup's partial and has no output columns. A threadgroup stays
// at 256 threads, four to a GPU core; a ninth simdgroup for the tail packs
// three to a core and a block of queries that fills the GPU runs 1.4x
// slower.
//
// A masked, padded or out-of-range slot reads as a row of zeros that
// scores finite_min, so its weight is zero and a value it holds, finite or
// not, never counts.
//
// Under p->band the kernel is the split pass of sdpa_sparse_prefill: the
// window slots of query l are the rows [pos - band + 1, pos] of the window
// array, pos = koff + l, in place of the whole window and its mask.
#pragma once

#include "mlx/backend/metal/kernels/kq_latent_fp4.h"
#include "mlx/backend/metal/kernels/kq_sdpa_nax.h"
#include "mlx/backend/metal/kernels/kq_sdpa_sparse_decode_params.h"

template <typename T, typename IdxT, int TAIL, bool PK = false>
[[kernel, max_total_threads_per_threadgroup(256)]] void
kq_sdpa_sparse_decode_nax(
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
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  using namespace kq_sdpa_nax;
  constexpr int DL = 512; // latent columns: scored and summed
  constexpr int D = DL + TAIL; // row width
  constexpr int NSG = 8; // simdgroups
  constexpr int DE = DL / NSG; // output columns per simdgroup
  constexpr int TW = TAIL / NSG; // tail columns per simdgroup
  constexpr short kU = 16;
  constexpr int BK = 16; // keys per tile
  constexpr short TDE = DE / kU; // column fragments per simdgroup
  constexpr int BQ = 32; // heads per strip (two row fragments)
  constexpr int SLD = 34; // exchange slot row stride (floats)
  constexpr int SLOT = BK * SLD;
  constexpr float kEmpty = -1e30f; // kSdpaSparseNegBig of the merge
  static_assert(
      TAIL % (4 * NSG) == 0 && TW <= kU, "tail columns per simdgroup");
  using T4 = metal::vec<T, 4>;

  using otile_t = NAXTile<float, 2, TDE>;
  using stile_t = NAXTile<float, 2, 1>; // heads x keys
  using sttile_t = NAXTile<float, 1, 2>; // keys x heads
  using kfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;

  // A partial slot per simdgroup plus the result buffer, each [16 keys][34]
  // floats. One result buffer serves every tile: a step reads it before
  // the next step's first barrier and writes it after that step's second.
  threadgroup float slots[(NSG + 1) * SLOT];
  threadgroup float* res = slots + NSG * SLOT;

  const int part = int(simd_group_id); // column block
  // From this simdgroup's first column to its tail columns.
  const int tail_off = DL + part * TW - part * DE;
  const int s = int(tid.x);
  const int h0 = int(tid.y) * BQ;
  const int b = int(tid.z) / p->L;
  const int l = int(tid.z) % p->L;
  const int rows_valid = metal::clamp(p->H - h0, 0, BQ);

  // Window slots of this query and the row of the first.
  int W = p->W;
  int w0 = 0;
  if (p->band > 0) {
    const int pos = p->koff + l;
    const device int* LeftPad =
        reinterpret_cast<const device int*>(WinMaskOrLeftPad);
    const int lp = p->has_left_pad ? metal::max(0, LeftPad[b]) : 0;
    w0 = metal::max(lp, pos - p->band + 1);
    W = metal::max(0, pos + 1 - w0);
  }
  const int total = W + p->N;
  const int k0 = s * p->keys_per_split;
  const int k1 = metal::min(total, k0 + p->keys_per_split);

  int32_t trow = 0;
  int32_t row_P = p->P;
  int32_t max_pages = 0;
  bool row_len_oob = false;
  if (pool_mode) {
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
  bool bad_page = pool_mode && row_len_oob;

  const device T* win_b = Win + size_t(b) * p->win_strides[0];
  const device T* Pool = reinterpret_cast<const device T*>(s0);
  const device uchar* PoolScales = s1;
  const device T* pool_b =
      pool_mode ? nullptr : (Pool + size_t(b) * p->pool_strides[0]);
  const device uchar* pool_c = pool_mode
      ? nullptr
      : (reinterpret_cast<const device uchar*>(Pool) +
         size_t(b) * (p->pool_strides[0] / 2));
  const device uchar* pool_s = pool_mode
      ? nullptr
      : (PoolScales + size_t(b) * (p->pool_strides[0] / 16));
  const device IdxT* idx_bl =
      Idx + size_t(b) * p->idx_strides[0] + size_t(l) * p->idx_strides[1];
  const device bool* wm = (p->band == 0 && p->has_win_mask)
      ? reinterpret_cast<const device bool*>(WinMaskOrLeftPad) +
          size_t(b) * p->win_mask_strides[0] +
          size_t(l) * p->win_mask_strides[1]
      : nullptr;
  const device bool* sm_ = p->has_sel_mask
      ? SelMask + size_t(b) * p->sel_mask_strides[0] +
          size_t(l) * p->sel_mask_strides[1]
      : nullptr;
  const device T* safe_row =
      pool_mode ? nullptr : ((p->band > 0 || W > 0) ? win_b : pool_b);

  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;
  const int col0 = part * DE + sn;

  // Q fragments of this strip over this simdgroup's columns, resident for
  // the whole walk (heads past H zero).
  NAXTile<T, 2, TDE> Qtile;
  NAXTile<T, 2, 1> Qtail;
  {
    const device T* qbase = Q + int64_t(b) * p->q_strides[0] +
        int64_t(h0) * p->q_strides[1] + int64_t(l) * p->q_strides[2] +
        part * DE;
    const int q_ld = int(p->q_strides[1]);
    if (rows_valid == BQ) {
      Qtile.load(qbase, q_ld);
    } else {
      Qtile.load_rows(qbase, q_ld, short(rows_valid));
    }
    if (TAIL == 0 && kq_sdpa_has_rg && p->has_q_rope &&
        (part + 1) * DE > p->rope_nope_d) {
      const float pos = float(RopeOffsets[b] + l);
      STEEL_PRAGMA_UNROLL
      for (short dd = 0; dd < TDE; dd++) {
        const int c0 = part * DE + dd * kU + sn;
        if (c0 >= p->rope_nope_d) {
          const int pair0 = (c0 - p->rope_nope_d) >> 1;
          const float t0 = pos / RopeFreqs[pair0];
          const float t1 = pos / RopeFreqs[pair0 + 1];
          float sn0, cs0, sn1, cs1;
          kq_sdpa_fast_sincos(t0, sn0, cs0);
          kq_sdpa_fast_sincos(t1, sn1, cs1);
          STEEL_PRAGMA_UNROLL
          for (short r = 0; r < 2; r++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
              const float x0 = float(Qtile.frag_at(r, dd)[i * 4 + 0]);
              const float x1 = float(Qtile.frag_at(r, dd)[i * 4 + 1]);
              const float x2 = float(Qtile.frag_at(r, dd)[i * 4 + 2]);
              const float x3 = float(Qtile.frag_at(r, dd)[i * 4 + 3]);
              Qtile.frag_at(r, dd)[i * 4 + 0] = T(x0 * cs0 - x1 * sn0);
              Qtile.frag_at(r, dd)[i * 4 + 1] = T(x0 * sn0 + x1 * cs0);
              Qtile.frag_at(r, dd)[i * 4 + 2] = T(x2 * cs1 - x3 * sn1);
              Qtile.frag_at(r, dd)[i * 4 + 3] = T(x2 * sn1 + x3 * cs1);
            }
          }
        }
      }
    }
    if (TAIL > 0) {
      // The tail fragment by hand: its high columns, and heads past H, zero.
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
          const int row = r * kU + i * 8 + sm;
          T4 v = T4(0);
          if (sn < TW && row < rows_valid) {
            v = *((const device T4*)(qbase + int64_t(row) * q_ld + tail_off +
                                     sn));
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            Qtail.frag_at(r, 0)[i * 4 + j] = v[j];
          }
        }
      }
    }
  }

  otile_t Otile;
  Otile.clear();
  metal::vec<float, 4> max_score;
  metal::vec<float, 4> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 4; i++) {
    max_score[i] = Limits<float>::finite_min;
  }
  const float scale2 = p->scale_log2;

  // The row of key slot j, whether it counts, and (under PK) its packed code
  // and scale pointers when it comes from the pool.
  auto slot_row = [&](int j,
                      thread bool& ok,
                      thread bool& is_pk,
                      thread const device uchar*& crow,
                      thread const device uchar*& srow) -> const device T* {
    ok = j < k1;
    is_pk = false;
    crow = pool_c;
    srow = pool_s;
    const device T* row = safe_row;
    if (ok) {
      if (j < W) {
        ok = (wm == nullptr) || wm[j];
        row = win_b + size_t(w0 + j) * p->win_strides[1];
      } else {
        const int n = j - W;
        const int64_t r = int64_t(idx_bl[n]);
        ok = ((sm_ == nullptr) || sm_[n]) && r >= 0 && r < int64_t(row_P);
        if (pool_mode) {
          if (ok) {
            const device T* prow_ptr = nullptr;
            const device uchar* pc_ptr = nullptr;
            const device uchar* ps_ptr = nullptr;
            if (kq_pool_sparse_row_ptrs<T, D, PK>(
                    table,
                    p->pm,
                    trow,
                    r,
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
                    prow_ptr,
                    pc_ptr,
                    ps_ptr)) {
              if (PK) {
                is_pk = true;
                crow = pc_ptr + col0 / 2;
                srow = ps_ptr + part * TDE;
              } else {
                row = prow_ptr;
              }
            } else {
              bad_page = true;
              ok = false;
              row = nullptr;
            }
          }
        } else if (PK) {
          is_pk = true;
          if (ok) {
            crow = pool_c + size_t(r) * (p->pool_strides[1] / 2) + col0 / 2;
            srow = pool_s + size_t(r) * (p->pool_strides[1] / 16) + part * TDE;
          }
        } else {
          row = ok ? pool_b + size_t(r) * p->pool_strides[1] : safe_row;
        }
      }
    }
    return row;
  };

  auto slot_valid = [&](int j) -> bool {
    if (j >= k1) {
      return false;
    }
    if (j < W) {
      return (wm == nullptr) || wm[j];
    }
    const int n = j - W;
    const int64_t r = int64_t(idx_bl[n]);
    return ((sm_ == nullptr) || sm_[n]) && r >= 0 && r < int64_t(row_P);
  };

  // A tile in registers: this lane's two fragment rows (keys sm and sm + 8
  // of the tile) over the column fragments, plus the validity of its four
  // S columns (keys sn + jj). Every lane issues the same loads.
  struct Tile {
    kfrag_t kf[TDE];
    kfrag_t kt; // the tail columns, in the low half of a fragment
    bool cv[4];
  };
  auto load_tile = [&](int kt, thread Tile& t) {
    const device T* rows[2];
    const device uchar* crows[2];
    const device uchar* srows[2];
    bool rok[2];
    bool rpk[2];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
      rows[i] = slot_row(kt + sm + i * 8, rok[i], rpk[i], crows[i], srows[i]);
    }
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < 4; jj++) {
      t.cv[jj] = slot_valid(kt + sn + jj);
    }
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDE; dd++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        T4 v = T4(0);
        if (rok[i]) {
          if (PK && rpk[i]) {
            const ushort c16 = *reinterpret_cast<const device ushort*>(
                crows[i] + dd * (kU / 2));
            const float sc = kq_fp4_e4m3_decode(uint(srows[i][dd]));
            STEEL_PRAGMA_UNROLL
            for (short k = 0; k < 4; k++) {
              v[k] = T(kq_fp4_e2m1_val[(c16 >> (4 * k)) & 15u] * sc);
            }
          } else {
            v = *((const device T4*)(rows[i] + col0 + dd * kU));
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          t.kf[dd][i * 4 + j] = v[j];
        }
      }
    }
    if (TAIL > 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        T4 v = T4(0);
        if (sn < TW && rok[i]) {
          v = *((const device T4*)(rows[i] + col0 + tail_off));
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          t.kt[i * 4 + j] = v[j];
        }
      }
    }
  };

  auto step = [&](thread Tile& cur) {
    // Partial S^T = K @ Q^T over this simdgroup's columns: 16 keys x 32
    // heads.
    sttile_t STt;
    STt.clear();
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDE; dd++) {
      sttile_t::NAXFrag_t::mma(
          STt.frag_at(0, 0),
          STt.frag_at(0, 1),
          cur.kf[dd],
          metal::false_type{},
          Qtile.frag_at(0, dd),
          Qtile.frag_at(1, dd),
          metal::true_type{});
    }
    if (TAIL > 0) {
      sttile_t::NAXFrag_t::mma(
          STt.frag_at(0, 0),
          STt.frag_at(0, 1),
          cur.kt,
          metal::false_type{},
          Qtail.frag_at(0, 0),
          Qtail.frag_at(1, 0),
          metal::true_type{});
    }

    // Exchange: park the partial in this simdgroup's slot as [key][head],
    // sum the slots by sub-block into this tile's result buffer, then read
    // the total back transposed (heads as rows), scaled and masked.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STt.template store<float, SLD, 1>(slots + part * SLOT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      // Sub-block: keys 2 * part + (lane >> 4), heads
      // 2 * (lane & 15) + {0, 1}.
      const int key = 2 * part + int(simd_lane_id >> 4);
      const int head = 2 * int(simd_lane_id & 15);
      float a0 = 0, a1 = 0;
      STEEL_PRAGMA_UNROLL
      for (short q = 0; q < NSG; q++) {
        a0 += slots[q * SLOT + key * SLD + head];
        a1 += slots[q * SLOT + key * SLD + head + 1];
      }
      res[key * SLD + head] = a0;
      res[key * SLD + head + 1] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stile_t Stile;
    Stile.template load<float, 1, SLD>(res);
    STEEL_PRAGMA_UNROLL
    for (short ir = 0; ir < 2; ir++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < 4; jj++) {
          const short e = i * 4 + jj;
          Stile.frag_at(ir, 0)[e] = cur.cv[jj]
              ? Stile.frag_at(ir, 0)[e] * scale2
              : Limits<float>::finite_min;
        }
      }
    }

    // Online softmax (exp2 space). A row with no valid key yet keeps its
    // max at finite_min and contributes a zero P row.
    metal::vec<float, 4> new_max = max_score;
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    metal::vec<float, 4> factor;
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 4; r++) {
      if (new_max[r] > Limits<float>::finite_min) {
        factor[r] = fast::exp2(max_score[r] - new_max[r]);
        max_score[r] = new_max[r];
      } else {
        factor[r] = 1.0f;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < 4; jj++) {
          Stile.frag_at(r >> 1, 0)[(r & 1) * 4 + jj] = 0.0f;
        }
      }
    }
    sum_score = sum_score * factor;
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    // O += P @ V over this simdgroup's columns from the resident
    // fragments (K == V).
    STEEL_PRAGMA_UNROLL
    for (short ir = 0; ir < 2; ir++) {
      STEEL_PRAGMA_UNROLL
      for (short pp = 0; pp < TDE; pp += 2) {
        otile_t::NAXFrag_t::mma(
            Otile.frag_at(ir, pp),
            Otile.frag_at(ir, pp + 1),
            Stile.frag_at(ir, 0),
            metal::false_type{},
            cur.kf[pp],
            cur.kf[pp + 1],
            metal::false_type{});
      }
    }
  };

  // One tile in registers at a time. A second tile loaded ahead of the
  // matmuls costs more in registers than its early loads save: a block of
  // queries that fills the GPU ran 1.9x slower with it under a tail.
  if (!(pool_mode && row_len_oob)) {
    Tile tile;
    for (int kt = k0; kt < k1; kt += BK) {
      load_tile(kt, tile);
      step(tile);
    }
  }
  if (pool_mode) {
    bad_page = metal::simd_any(bad_page);
  }

  // Unnormalized partials [B, L, splits, Hp, D] and the row stats
  // [B, L, splits, Hp], the max in log2 units as the merge reads it.
  if (rows_valid <= 0) {
    return;
  }
  if (p->direct) {
    // The only split: normalize here, the sink as one more logit, and
    // write the output rows.
    if (pool_mode && bad_page) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        STEEL_PRAGMA_UNROLL
        for (short dd = 0; dd < TDE; dd++) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 8; j++) {
            Otile.frag_at(r, dd)[j] = NAN;
          }
        }
      }
    } else {
      metal::vec<float, 4> wgt;
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 4; r++) {
        const int h = h0 + (r >> 1) * kU + (r & 1) * 8 + sm;
        float m_all = max_score[r];
        float l_all = sum_score[r];
        if (p->has_sinks) {
          const float sink_m =
              M_LOG2E_F * float(Sinks[metal::min(h, p->H - 1)]);
          m_all = metal::max(max_score[r], sink_m);
          l_all = sum_score[r] * fast::exp2(max_score[r] - m_all) +
              fast::exp2(sink_m - m_all);
        }
        wgt[r] = l_all > 0.0f ? fast::exp2(max_score[r] - m_all) / l_all : 0.0f;
      }
      Otile.template row_bin_op<MulOp>(wgt);
    }
    if (!kq_sdpa_has_rg ||
        (!(TAIL == 0 && p->has_o_inv_rope) && p->o_groups == 0)) {
      device T* out = O + size_t(b) * p->o_strides[0] +
          size_t(h0) * p->o_strides[1] + size_t(l) * p->o_strides[2] +
          part * DE;
      Otile.store_rows(out, int(p->o_strides[1]), short(rows_valid));
    } else {
      const bool do_inv_rope =
          (TAIL == 0 && p->has_o_inv_rope) && !(pool_mode && bad_page);
      const float pos = do_inv_rope ? float(RopeOffsets[b] + l) : 0.0f;
      const int hpg = p->o_groups > 0 ? p->H / p->o_groups : 1;
      STEEL_PRAGMA_UNROLL
      for (short dd = 0; dd < TDE; dd++) {
        const int c0 = part * DE + dd * kU + sn;
        const bool rot = do_inv_rope && c0 >= p->rope_nope_d;
        float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
        if (rot) {
          const int pair0 = (c0 - p->rope_nope_d) >> 1;
          const float t0 = pos / RopeFreqs[pair0];
          const float t1 = pos / RopeFreqs[pair0 + 1];
          kq_sdpa_fast_sincos(t0, sn0, cs0);
          kq_sdpa_fast_sincos(t1, sn1, cs1);
        }
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; i++) {
            const int row = r * kU + i * 8 + sm;
            if (row < rows_valid) {
              const int h = h0 + row;
              size_t row_off;
              if (p->o_groups > 0) {
                const int gg = h / hpg;
                const int hgi = h % hpg;
                row_off = p->o_group_first
                    ? (((size_t(gg) * p->B + b) * p->L + l) * hpg + hgi) * p->Do
                    : (((size_t(b) * p->o_groups + gg) * p->L + l) * hpg +
                       hgi) *
                        p->Do;
              } else {
                row_off = size_t(b) * p->o_strides[0] +
                    size_t(h) * p->o_strides[1] + size_t(l) * p->o_strides[2];
              }
              T4 v4 =
                  T4(T(Otile.frag_at(r, dd)[i * 4 + 0]),
                     T(Otile.frag_at(r, dd)[i * 4 + 1]),
                     T(Otile.frag_at(r, dd)[i * 4 + 2]),
                     T(Otile.frag_at(r, dd)[i * 4 + 3]));
              if (rot) {
                float4 fv = float4(v4);
                v4 =
                    T4(T(fv.x * cs0 + fv.y * sn0),
                       T(-fv.x * sn0 + fv.y * cs0),
                       T(fv.z * cs1 + fv.w * sn1),
                       T(-fv.z * sn1 + fv.w * cs1));
              }
              *(device T4*)(O + row_off + c0) = v4;
            }
          }
        }
      }
    }
    return;
  }
  const size_t bls = (size_t(b) * p->L + l) * p->n_splits + s;
  device float* dst = Oacc + (bls * p->Hp + h0) * D + part * DE;
  Otile.store_rows(dst, D, short(rows_valid));
  if (part == 0 && sn == 0) {
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 4; r++) {
      const int row = (r >> 1) * kU + (r & 1) * 8 + sm;
      if (row < rows_valid) {
        const size_t po = bls * p->Hp + h0 + row;
        if (pool_mode && bad_page) {
          Ls[po] = NAN;
          Ms[po] = NAN;
        } else {
          Ls[po] = sum_score[r];
          Ms[po] =
              max_score[r] == Limits<float>::finite_min ? kEmpty : max_score[r];
        }
      }
    }
  }
}

// Tensor-op (NAX) index-gathered attention over a shared K/V latent, built
// on MLX's steel NAX attention tiles (MIT; see mlx_kquant/licenses/).
// The simdgroup-matrix form lives in kq_sdpa.h (kq_sdpa_fa_indexed_2pass_1)
// and serves GPUs without tensor-op hardware; both write the same per-split
// partials, so the shared kq_sdpa_gqa_2pass_2 merge finishes either.
//
// One threadgroup per (32-head strip, query, key split): eight simdgroups
// each own a 64-column eighth of the head dim, so Q (resident in
// registers), O and P @ V stay at 64 floats per thread at head_dim 512.
// Each simdgroup loads its 64 columns of the 16 gathered key rows of a
// tile straight into fragment registers through the query's index list,
// one tile ahead of the matmuls so the gathered-row latency overlaps the
// compute; the fragments serve both K and V, and every row's bytes are
// read once per threadgroup. A simdgroup computes S^T = K @ Q^T over its
// columns (the fragment form MLX's attention uses, keys as rows) and parks
// the partial in threadgroup scratch; the simdgroups sum the eight
// partials by sub-block and read the total back transposed (heads as
// rows) for the row softmax. A negative or out-of-range index entry
// zero-fills and masks.

#pragma once

#include <metal_stdlib>

#include "mlx/backend/metal/kernels/kq_sdpa_pool_meta.h"
#include "mlx/backend/metal/kernels/kq_sdpa_rows_meta.h"
#include "mlx/backend/metal/kernels/steel/attn/nax.h"
#include "mlx/backend/metal/kernels/steel/utils.h"
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;
using namespace mlx::steel;

constant int gqa_splits [[function_constant(2)]];
constant bool gqa_has_starts [[function_constant(4)]];
constant bool gqa_has_ends_fc [[function_constant(12)]];
constant bool gqa_has_ends =
    is_function_constant_defined(gqa_has_ends_fc) ? gqa_has_ends_fc : false;
// Per-row key ends of the fa_verify pass (buffer 5), set only by its host
// path: row b's keys run below ends[b], its causal block ends there, and N
// is the capacity. Compiled out when undefined.
constant bool verify_has_ends_fc [[function_constant(14)]];
constant bool verify_has_ends = is_function_constant_defined(verify_has_ends_fc)
    ? verify_has_ends_fc
    : false;
constant bool verify_has_window_fc [[function_constant(15)]];
constant bool verify_has_window =
    is_function_constant_defined(verify_has_window_fc) ? verify_has_window_fc
                                                       : false;
constant int verify_q_chunks_fc [[function_constant(16)]];
constant int verify_q_chunks =
    is_function_constant_defined(verify_q_chunks_fc) ? verify_q_chunks_fc : 1;

namespace kq_sdpa_nax {

struct MaxOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return metal::max(x, y);
  }
};
struct SumOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return x + y;
  }
};
struct MulOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return x * y;
  }
};
struct ExpSubOp {
  template <typename U>
  METAL_FUNC static constexpr U apply(U x, U y) {
    return fast::exp2(x - y);
  }
};

} // namespace kq_sdpa_nax

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
kq_sdpa_fa_indexed_nax_2pass_1(
    const device T* queries [[buffer(0)]],
    const device int32_t* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* sums [[buffer(3)]],
    device float* maxs [[buffer(4)]],
    const device int32_t* ends [[buffer(5)]],
    const constant KQSdpaFaIndexedMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr int D = 512;
  constexpr int NSG = 8; // simdgroups, one per 64-column eighth
  constexpr int DE = D / NSG; // columns per simdgroup
  constexpr short kU = 16;
  constexpr int BK = 16; // keys per tile
  constexpr short TDE = DE / kU; // 4 fragments of columns per simdgroup
  constexpr int BQ = 32; // heads per strip (two row fragments)
  constexpr int SLD = 34; // exchange slot row stride (floats)
  constexpr int SLOT = BK * SLD;
  using T4 = metal::vec<T, 4>;

  using otile_t = NAXTile<float, 2, TDE>;
  using stile_t = NAXTile<float, 2, 1>; // heads x keys
  using sttile_t = NAXTile<float, 1, 2>; // keys x heads
  using kfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;

  // Eight partial slots plus two result buffers (tile parity), each
  // [16 keys][34] floats.
  threadgroup float slots[(NSG + 2) * SLOT];
  threadgroup float* results = slots + NSG * SLOT;

  const int N = meta.N;
  const int n_heads = meta.n_heads;
  const int n_queries = meta.n_queries;
  const float scale = meta.scale;
  const size_t kv_seq_stride = size_t(meta.kv_seq_stride);
  const device T* kv = reinterpret_cast<const device T*>(s0);

  int kv_len = meta.kv_len;
  int32_t trow = 0;
  int32_t max_pages = 0;
  bool saw_bad_page = false;
  if (pool_mode) {
    trow = params[pm.row_slot];
    const int32_t raw_end = meta.has_ends ? ends[0] : params[pm.len_slot];
    const int64_t max_tok = metal::min(
        int64_t(meta.kv_len), int64_t(pm.table_cols) * pm.pool_page_rows);
    const bool row_len_oob = trow < 0 || trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    saw_bad_page = row_len_oob;
    kv_len = row_len_oob ? 0 : int(raw_end);
    max_pages = kv_len > 0 ? ((kv_len - 1) / pm.pool_page_rows + 1) : 0;
  }

  const short eighth = simd_group_id;
  const int h0 = int(tid.x) * BQ;
  const int query_idx = tid.y;
  const int split_idx = tid.z;
  const int rows_valid = metal::clamp(n_heads - h0, 0, BQ);

  const int chunk = ((N + gqa_splits * BK - 1) / (gqa_splits * BK)) * BK;
  const int k0 = split_idx * chunk;
  const int k1 = min(k0 + chunk, N);
  const device int32_t* idx_row = idx + (size_t)query_idx * N;

  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;
  const size_t col0 = size_t(eighth) * DE + sn;
  const device T* kvcol = kv + col0;

  // Q fragments of this strip over this simdgroup's columns, resident for
  // the whole walk (natural [1, Hq, Q, D] layout; heads past n_heads zero).
  NAXTile<T, 2, TDE> Qtile;
  {
    const int q_ld = n_queries * D;
    const device T* qbase =
        queries + ((size_t)h0 * n_queries + query_idx) * D + eighth * DE;
    if (rows_valid == BQ) {
      Qtile.load(qbase, q_ld);
    } else {
      Qtile.load_rows(qbase, q_ld, short(rows_valid));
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
  const float scale2 = scale * M_LOG2E_F;

  // A tile in registers: this lane's two fragment rows (keys sm and
  // sm + 8 of the tile) over the four column fragments, plus the validity
  // of its four S columns (keys sn + jj). In contiguous mode a padded,
  // out-of-range or past-the-split slot reads row 0 and selects zero; in
  // pool mode unmapped or dead slots never dereference slab pointers.
  struct Tile {
    kfrag_t kf[TDE];
    bool cv[4];
  };
  auto load_tile = [&](int kt, thread Tile& t) {
    int g[2];
    const device T* row_ptr[2] = {nullptr, nullptr};
    bool row_ok[2] = {false, false};
    bool local_bad = false;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
      const int slot = kt + sm + i * 8;
      const int gi = slot < k1 ? int(idx_row[slot]) : -1;
      g[i] = (gi >= 0 && gi < kv_len) ? gi : -1;
      if (pool_mode && g[i] >= 0) {
        const int32_t p_phys = g[i] / pm.pool_page_rows;
        const int32_t r_in_p = g[i] - p_phys * pm.pool_page_rows;
        const device T* kb_p = nullptr;
        const device T* vb_p = nullptr;
        if (kq_pool_page_ptrs<T, D>(
                table,
                pm,
                trow,
                p_phys,
                max_pages,
                0,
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
                kb_p,
                vb_p)) {
          row_ptr[i] = kb_p + uint64_t(r_in_p) * uint64_t(D) + col0;
          row_ok[i] = true;
        } else {
          local_bad = true;
        }
      }
    }
    if (pool_mode && simd_any(local_bad)) {
      saw_bad_page = true;
    }
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < 4; jj++) {
      const int slot = kt + sn + jj;
      const int gi = slot < k1 ? int(idx_row[slot]) : -1;
      t.cv[jj] = gi >= 0 && gi < kv_len;
    }
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDE; dd++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        T4 v = T4(T(0));
        if (pool_mode) {
          if (row_ok[i]) {
            v = *((const device T4*)(row_ptr[i] + dd * kU));
          }
        } else {
          v = *((const device T4*)(kvcol +
                                   (size_t)metal::max(g[i], 0) * kv_seq_stride +
                                   dd * kU));
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          t.kf[dd][i * 4 + j] =
              (pool_mode ? row_ok[i] : g[i] >= 0) ? v[j] : T(0);
        }
      }
    }
  };

  int parity = 0;
  auto step = [&](int /*kt*/, thread Tile& cur) {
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

    // Exchange: park the partial in slot `eighth` as [key][head], sum the
    // eight slots by sub-block into this tile's result buffer, then read
    // the total back transposed (heads as rows), scaled and masked.
    stile_t Stile;
    threadgroup float* res = results + parity * SLOT;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STt.template store<float, SLD, 1>(slots + eighth * SLOT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      // Sub-block: keys 2 * eighth + (lane >> 4), heads
      // 2 * (lane & 15) + {0, 1}.
      const int key = 2 * int(eighth) + int(simd_lane_id >> 4);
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
    Stile.template load<float, 1, SLD>(res);
    parity ^= 1;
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

    // O_eighth += P @ V[:, eighth] from the resident fragments (K == V).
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

  // Two tiles ping-pong through registers: the next tile's loads issue
  // before the current tile's step and land while it computes.
  Tile tA, tB;
  load_tile(k0, tA);
  for (int kt = k0; kt < k1; kt += 2 * BK) {
    if (kt + BK < k1) {
      load_tile(kt + BK, tB);
    }
    step(kt, tA);
    if (kt + BK >= k1) {
      break;
    }
    if (kt + 2 * BK < k1) {
      load_tile(kt + 2 * BK, tA);
    }
    step(kt + BK, tB);
  }

  // Unnormalized partials at row h * Q + j (head stride Q * splits * D);
  // the sn == 0 lanes of simdgroup 0 write the row stats with the max in
  // natural log for the shared merge.
  if (rows_valid > 0) {
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    if (bad) {
      STEEL_PRAGMA_UNROLL
      for (short ir = 0; ir < 2; ir++) {
        STEEL_PRAGMA_UNROLL
        for (short dd = 0; dd < TDE; dd++) {
          STEEL_PRAGMA_UNROLL
          for (short e = 0; e < 8; e++) {
            Otile.frag_at(ir, dd)[e] = nanf;
          }
        }
      }
    }
    const int ld = n_queries * gqa_splits * D;
    device float* dst = out +
        (((size_t)h0 * n_queries + query_idx) * gqa_splits + split_idx) * D +
        eighth * DE;
    Otile.store_rows(dst, ld, short(rows_valid));
    if (eighth == 0 && sn == 0) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 4; r++) {
        const int row = (r >> 1) * kU + (r & 1) * 8 + sm;
        if (row < rows_valid) {
          const size_t po =
              ((size_t)(h0 + row) * n_queries + query_idx) * gqa_splits +
              split_idx;
          sums[po] = bad ? nanf : sum_score[r];
          maxs[po] = bad ? nanf
                         : (max_score[r] == Limits<float>::finite_min
                                ? Limits<float>::finite_min
                                : max_score[r] * M_LN2_F);
        }
      }
    }
  }
}

// Decode-width (one query) GQA attention at head_dim 512 on the tensor-op
// units, pass 1 of the sdpa_decode_gqa split-K form. It writes the same
// per-split partials as kq_sdpa_gqa_2pass_1, so kq_sdpa_gqa_2pass_2 merges
// either. The scalar kernel does four multiply-adds per K/V byte on the
// shader ALUs and falls short of bandwidth when the GPU clock drops; here
// both matmuls run as 16x32x16 tensor ops with the group's q heads as the
// fragment rows (gqa <= 8, rows past it zero).
//
// One threadgroup per (kv head, batch row, key split), eight simdgroups, a
// tile of 256 keys. For S = Q K^T each simdgroup owns 32 keys over the full
// head dim, with Q staged once in threadgroup memory. The simdgroups
// exchange their tile maxima, park P (heads x 256 keys, float) in
// threadgroup memory, and for O += P V each owns a 64-column slice of the
// head dim over all 256 keys. Every K and V row is read once per
// threadgroup. Inside a fragment the 16-wide contraction index is a
// permutation of the head dim, and Q uses the same one: lane quad g reads
// dims 16g..16g+15 of each 64-dim block, 32 contiguous bytes per row.
//
// With starts (a left-padded batched KV cache), batch row b attends keys
// [starts[b], N). Whole tiles below the start are skipped, keys below it
// in the first tile are masked, and K and V rows are read from the start
// up, so the pad rows are never read.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void kq_sdpa_gqa_nax_2pass_1(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQSdpaGqaNaxMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr int D = 512;
  constexpr int NSG = 8;
  constexpr int KS = 32; // keys per simdgroup in S
  constexpr int BK = NSG * KS; // keys per tile
  constexpr int DC = D / NSG; // output columns per simdgroup in P V
  constexpr int GM = 8; // q heads per group (fragment rows used)
  constexpr int PLD = BK + 4; // P row stride (floats)
  using T4 = metal::vec<T, 4>;
  using frag_t = typename BaseNAXFrag::dtype_frag_t<T>;
  using ffrag_t = typename BaseNAXFrag::dtype_frag_t<float>;

  threadgroup T sQ[GM * D];
  threadgroup float sP[GM * PLD];
  threadgroup float sM[NSG * GM]; // tile maxima, then row sums

  const int N = meta.N;
  const int gqa = meta.gqa;
  const float scale = meta.scale;
  const size_t k_head_stride = size_t(meta.k_head_stride);
  const size_t k_seq_stride = size_t(meta.k_seq_stride);
  const size_t v_head_stride = size_t(meta.v_head_stride);
  const size_t v_seq_stride = size_t(meta.v_seq_stride);
  const size_t k_batch_stride = size_t(meta.k_batch_stride);
  const size_t v_batch_stride = size_t(meta.v_batch_stride);
  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);

  const int n_kv_heads = tpg.x;
  const int kv_head_idx = int(tid.x);
  const int batch_idx = int(tid.y);
  const size_t hb = (size_t)tid.y * n_kv_heads + tid.x;
  const size_t k_bh = tid.y * k_batch_stride + tid.x * k_head_stride;
  const size_t v_bh = tid.y * v_batch_stride + tid.x * v_head_stride;
  const int split_idx = tid.z;
  const short sg = simd_group_id;
  const short2 sc = BaseNAXFrag::get_coord();
  const short fm = sc.y; // head row of this lane (and fm + 8, unused)
  const short fn = sc.x;
  const short goff = (fn >> 2) * 16; // lane quad's 16-dim slice
  const bool row_lead = (simd_lane_id & 9) == 0; // fn == 0

  // Whole tiles per split: a partial tile costs as long as a full one.
  const int64_t chunk = ((int64_t(N) + int64_t(gqa_splits) * int64_t(BK) - 1) /
                         (int64_t(gqa_splits) * int64_t(BK))) *
      int64_t(BK);
  const int64_t k0 = int64_t(split_idx) * chunk;
  int Ne = N;
  const int32_t pool_trow = pool_mode ? params[pm.row_slot + batch_idx] : 0;
  bool row_len_oob = false;
  if (pool_mode) {
    const int32_t raw_end =
        gqa_has_ends ? ends[batch_idx] : params[pm.len_slot + batch_idx];
    const int64_t max_tok =
        metal::min(int64_t(N), int64_t(pm.table_cols) * pm.pool_page_rows);
    row_len_oob = pool_trow < 0 || pool_trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    Ne = row_len_oob ? 0 : int(raw_end);
  } else if (gqa_has_ends) {
    Ne = clamp(ends[batch_idx], 0, N);
  }
  const int64_t k1 = metal::min(k0 + chunk, int64_t(Ne));
  // First key of this batch row, and the first tile that holds one.
  const int row_start = gqa_has_starts ? max(0, starts[tid.y]) : 0;
  const int64_t kt0 = metal::max(k0, int64_t((row_start / BK) * BK));
  const int32_t pool_max_pages = pool_mode
      ? int32_t((int64_t(Ne) + pm.pool_page_rows - 1) / pm.pool_page_rows)
      : 0;

  // Partials row for head fm of this group ([B, Hq, 1, splits, D]).
  const size_t po = (hb * gqa + fm) * gqa_splits + split_idx;
  device float* dst = out + po * D + sg * DC + goff;

  if (metal::max(k0, int64_t(row_start)) >= k1) {
    // Empty split: pass 2 folds it at zero weight (or NaN if pool row length
    // exceeded max_kv_len / table capacity).
    if (fm < gqa) {
      const float nanf = as_type<float>(0x7fc00000u);
      const bool bad = pool_mode && row_len_oob;
      STEEL_PRAGMA_UNROLL
      for (short cc = 0; cc < 4; cc++) {
        *(device float4*)(dst + cc * 4) = bad ? float4(nanf) : float4(0);
      }
      if (sg == 0 && row_lead) {
        sums[po] = bad ? nanf : 0;
        maxs[po] = bad ? nanf : Limits<float>::finite_min;
      }
    }
    return;
  }

  {
    const device T4* q4 = (const device T4*)(queries + hb * gqa * D);
    threadgroup T4* sQ4 = (threadgroup T4*)sQ;
    for (int i = simd_lane_id + 32 * sg; i < GM * D / 4; i += 32 * NSG) {
      sQ4[i] = i < gqa * (D / 4) ? q4[i] : T4(T(0));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* kbase = keys + k_bh + goff;
  const device T* vbase = values + v_bh + sg * DC + goff;
  const threadgroup T* qrow = sQ + fm * D + goff;
  const float scale2 = scale * M_LOG2E_F;

  ffrag_t O[4];
  STEEL_PRAGMA_UNROLL
  for (short cc = 0; cc < 4; cc++) {
    O[cc] = ffrag_t(0);
  }
  float m_run = Limits<float>::finite_min; // row fm, log2 domain
  float l_run = 0; // this lane's share of row fm's sum

  int32_t cur_kp = -1;
  bool kp_ok = false;
  const device T* kp_kbase = nullptr;
  const device T* kp_vunused = nullptr;

  int32_t cur_vp = -1;
  bool vp_ok = false;
  bool saw_bad_page = false;
  const device T* vp_kunused = nullptr;
  const device T* vp_vbase = nullptr;

  // The first tile holds a key at or above row_start, so the running max is
  // finite from the first tile on.
  for (int64_t kt = kt0; kt < k1; kt += BK) {
    // S (heads x 32 keys) for this simdgroup's keys. Lane rows are keys
    // kb + fm, + 8, + 16, + 24; rows past Ne read row Ne - 1, rows below
    // row_start read row row_start, and both mask.
    const int64_t kb = kt + sg * KS;
    ffrag_t S0 = ffrag_t(0);
    ffrag_t S1 = ffrag_t(0);
    if (kb < k1 && kb + KS > int64_t(row_start)) {
      bool load_k = true;
      const device T* k_tile_base = kbase;
      size_t k_stride_eff = k_seq_stride;
      int64_t k_row_off = 0;
      if (pool_mode) {
        const int32_t kp = int32_t(kb / pm.pool_page_rows);
        if (kp != cur_kp) {
          cur_kp = kp;
          kp_ok = kq_pool_page_ptrs<T, D>(
              table,
              pm,
              pool_trow,
              kp,
              pool_max_pages,
              kv_head_idx,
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
              kp_kbase,
              kp_vunused);
        }
        load_k = kp_ok;
        if (kp_ok) {
          k_tile_base = kp_kbase + goff;
          k_stride_eff = D;
          k_row_off = int64_t(kp) * pm.pool_page_rows;
        } else {
          saw_bad_page = true;
        }
      }
      if (load_k) {
        const device T* kr[4];
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 4; r++) {
          const int64_t krow = metal::min(
              metal::max(kb + fm + 8 * r, int64_t(row_start)), int64_t(Ne - 1));
          kr[r] = k_tile_base + size_t(krow - k_row_off) * k_stride_eff;
        }
        STEEL_PRAGMA_UNROLL
        for (short blk = 0; blk < D / 64; blk++) {
          T4 kv[4][4];
          T4 qv[4];
          STEEL_PRAGMA_UNROLL
          for (short s = 0; s < 4; s++) {
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; r++) {
              kv[r][s] = *(const device T4*)(kr[r] + blk * 64 + s * 4);
            }
            qv[s] = *(const threadgroup T4*)(qrow + blk * 64 + s * 4);
          }
          STEEL_PRAGMA_UNROLL
          for (short s = 0; s < 4; s++) {
            frag_t a, b0, b1;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
              a[j] = qv[s][j];
              a[4 + j] = T(0);
              b0[j] = kv[0][s][j];
              b0[4 + j] = kv[1][s][j];
              b1[j] = kv[2][s][j];
              b1[4 + j] = kv[3][s][j];
            }
            BaseNAXFrag::mma(
                S0, S1, a, metal::false_type{}, b0, b1, metal::true_type{});
          }
        }
      }
    }

    // Scale and mask (keys kb + fn + j in S0, kb + 16 + fn + j in S1), then
    // the tile max of row fm across the simdgroups.
    float sv[8];
    float tmax = Limits<float>::finite_min;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; j++) {
      const int64_t ka = kb + fn + j;
      const int64_t kc = ka + 16;
      sv[j] = ka < k1 && ka >= int64_t(row_start) ? S0[j] * scale2
                                                  : Limits<float>::finite_min;
      sv[4 + j] = kc < k1 && kc >= int64_t(row_start)
          ? S1[j] * scale2
          : Limits<float>::finite_min;
      tmax = max(tmax, max(sv[j], sv[4 + j]));
    }
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
    if (row_lead) {
      sM[sg * GM + fm] = tmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float new_m = m_run;
    STEEL_PRAGMA_UNROLL
    for (short q = 0; q < NSG; q++) {
      new_m = max(new_m, sM[q * GM + fm]);
    }
    const float factor = fast::exp2(m_run - new_m);
    m_run = new_m;
    float4 p0, p1;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; j++) {
      p0[j] = fast::exp2(sv[j] - new_m);
      p1[j] = fast::exp2(sv[4 + j] - new_m);
    }
    l_run = l_run * factor + (p0[0] + p0[1] + p0[2] + p0[3]) +
        (p1[0] + p1[1] + p1[2] + p1[3]);
    *(threadgroup float4*)(sP + fm * PLD + sg * KS + fn) = p0;
    *(threadgroup float4*)(sP + fm * PLD + sg * KS + 16 + fn) = p1;
    STEEL_PRAGMA_UNROLL
    for (short cc = 0; cc < 4; cc++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        O[cc][j] *= factor;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += P V over the tile's keys for this simdgroup's 64 columns. Lane
    // rows are keys kt + 16 kc + fm and + 8; masked keys carry P = 0.
    STEEL_PRAGMA_UNROLL
    for (short kc = 0; kc < BK / 16; kc++) {
      const int64_t kbase_c = kt + kc * 16;
      if (kbase_c < k1 && kbase_c + 16 > int64_t(row_start)) {
        bool load_v = true;
        const device T* v_tile_base = vbase;
        size_t v_stride_eff = v_seq_stride;
        int64_t v_row_off = 0;
        if (pool_mode) {
          const int32_t vp = int32_t(kbase_c / pm.pool_page_rows);
          if (vp != cur_vp) {
            cur_vp = vp;
            vp_ok = kq_pool_page_ptrs<T, D>(
                table,
                pm,
                pool_trow,
                vp,
                pool_max_pages,
                kv_head_idx,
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
                vp_kunused,
                vp_vbase);
          }
          load_v = vp_ok;
          if (vp_ok) {
            v_tile_base = vp_vbase + sg * DC + goff;
            v_stride_eff = D;
            v_row_off = int64_t(vp) * pm.pool_page_rows;
          } else {
            saw_bad_page = true;
          }
        }
        if (load_v) {
          const int64_t r0 = kbase_c + fm;
          const int64_t c0 =
              metal::min(metal::max(r0, int64_t(row_start)), int64_t(Ne - 1));
          const int64_t c1 = metal::min(
              metal::max(r0 + 8, int64_t(row_start)), int64_t(Ne - 1));
          const device T* vr0 =
              v_tile_base + size_t(c0 - v_row_off) * v_stride_eff;
          const device T* vr1 =
              v_tile_base + size_t(c1 - v_row_off) * v_stride_eff;
          T4 v0[4], v1[4];
          STEEL_PRAGMA_UNROLL
          for (short s = 0; s < 4; s++) {
            v0[s] = *(const device T4*)(vr0 + s * 4);
            v1[s] = *(const device T4*)(vr1 + s * 4);
          }
          const float4 pa =
              *(const threadgroup float4*)(sP + fm * PLD + kc * 16 + fn);
          ffrag_t a;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            a[j] = pa[j];
            a[4 + j] = 0.0f;
          }
          STEEL_PRAGMA_UNROLL
          for (short pp = 0; pp < 2; pp++) {
            frag_t b0, b1;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
              b0[j] = v0[2 * pp][j];
              b0[4 + j] = v1[2 * pp][j];
              b1[j] = v0[2 * pp + 1][j];
              b1[4 + j] = v1[2 * pp + 1][j];
            }
            BaseNAXFrag::mma(
                O[2 * pp],
                O[2 * pp + 1],
                a,
                metal::false_type{},
                b0,
                b1,
                metal::false_type{});
          }
        }
      }
    }
  }

  // Row sums across the lane quad pair and the simdgroups; the max is the
  // same in every simdgroup.
  l_run += simd_shuffle_xor(l_run, ushort(1));
  l_run += simd_shuffle_xor(l_run, ushort(8));
  if (row_lead) {
    sM[sg * GM + fm] = l_run;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fm < gqa) {
    const float nanf = as_type<float>(0x7fc00000u);
    const bool bad = pool_mode && saw_bad_page;
    STEEL_PRAGMA_UNROLL
    for (short cc = 0; cc < 4; cc++) {
      *(device float4*)(dst + cc * 4) =
          bad ? float4(nanf) : float4(O[cc][0], O[cc][1], O[cc][2], O[cc][3]);
    }
    if (sg == 0 && row_lead) {
      float l = 0;
      STEEL_PRAGMA_UNROLL
      for (short q = 0; q < NSG; q++) {
        l += sM[q * GM + fm];
      }
      sums[po] = bad ? nanf : l;
      maxs[po] = bad ? nanf : m_run * M_LN2_F;
    }
  }
}

// Speculative-verify attention on the tensor-op units, pass 1 of the
// sdpa_fa_verify split-K form, after MLX's head-dim split NAX attention
// (attention_nax_dsplit). It writes the partials of
// kq_sdpa_fa_verify_2pass_1 (kq_sdpa.h), so kq_sdpa_gqa_2pass_2 merges
// either. The caller folds the GQA group into the query rows: q is
// [B, Hkv * verify_q_chunks, n_rows, D], and folded row r attends keys up to
// N - q_len + (r % q_len). sdpa_decode_gqa runs it at head_dim 128 with
// q_len 1 and the group as the rows. With starts, batch row b
// attends keys [starts[b], N): its tiles begin at the start, so pad rows
// are never read. With ends, ends[b] (clamped to N) takes the place of N
// for row b, and N only sizes the splits. With window > 0, each query row
// also skips keys older than its causal upper bound minus window.
//
// One threadgroup per (kv head, batch row, key split), WM x WN simdgroups.
// Simdgroup (row group, d group) owns query rows 16 * row group onward and
// the d group's D / WN columns: its Q slice stays in registers, it reads
// its columns of each 32-key K and V tile from device memory into
// fragments, and keeps O for its columns only. The WN partial scores of a
// row group are summed in threadgroup memory in a fixed order, and every
// d group runs the same row softmax on the sum. A tile past a row's limit
// leaves the row's running max at finite_min and its P row at zero; an
// empty split writes O = 0, sum = 0 and max = finite_min.
template <typename T, int D, int WM, int WN, bool PV_SPLIT = false>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void
kq_sdpa_fa_verify_2pass_1_nax(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQSdpaVerifyMeta& meta [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pm [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr short kU = 16;
  constexpr int BK = 32; // keys per tile
  constexpr short TK = BK / kU;
  constexpr short TDh = D / kU / WN; // column fragments per simdgroup
  constexpr int BDh = D / WN;
  static_assert(TDh % 2 == 0, "P @ V accumulates column fragments in pairs");

  using otile_t = NAXTile<float, 1, TDh>;
  using stile_t = NAXTile<float, 1, TK>;
  constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  threadgroup float s_xchg[WM][WN][TK * kEPF * 32];

  const int N = meta.N;
  const int q_len = meta.q_len;
  const int n_rows = meta.n_rows;
  const int window = meta.window;
  const float scale = meta.scale;
  const size_t k_head_stride = size_t(meta.k_head_stride);
  const size_t k_seq_stride = size_t(meta.k_seq_stride);
  const size_t v_head_stride = size_t(meta.v_head_stride);
  const size_t v_seq_stride = size_t(meta.v_seq_stride);
  const size_t k_batch_stride = size_t(meta.k_batch_stride);
  const size_t v_batch_stride = size_t(meta.v_batch_stride);
  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);

  const short row_group = simd_group_id / WN;
  const short d_group = simd_group_id % WN;
  const int n_q_groups = tpg.x;
  const int kv_head = int(tid.x) / verify_q_chunks;
  const int batch_idx = int(tid.y);
  const int split_idx = tid.z;
  const size_t qbh = (size_t)tid.y * n_q_groups + tid.x;
  const int tm = kU * row_group;

  const int64_t chunk = ((int64_t(N) + int64_t(gqa_splits) * int64_t(BK) - 1) /
                         (int64_t(gqa_splits) * int64_t(BK))) *
      int64_t(BK);
  int Ne = N;
  const int32_t pool_trow = pool_mode ? params[pm.row_slot + batch_idx] : 0;
  bool row_len_oob = false;
  if (pool_mode) {
    const int32_t raw_end =
        verify_has_ends ? ends[batch_idx] : params[pm.len_slot + batch_idx];
    const int64_t max_tok =
        metal::min(int64_t(N), int64_t(pm.table_cols) * pm.pool_page_rows);
    row_len_oob = pool_trow < 0 || pool_trow >= pm.table_rows ||
        int64_t(raw_end) < 0 || int64_t(raw_end) > max_tok;
    Ne = row_len_oob ? 0 : int(raw_end);
  } else if (verify_has_ends) {
    Ne = clamp(ends[batch_idx], 0, N);
  }
  const int64_t k1 =
      metal::min(int64_t(split_idx) * chunk + chunk, int64_t(Ne));
  const int k_lo_base = gqa_has_starts ? max(0, starts[tid.y]) : 0;
  const int k_win_min = verify_has_window
      ? int(metal::max(int64_t(k_lo_base), int64_t(Ne) - q_len - window + 1))
      : k_lo_base;
  const int64_t k0 = metal::max(int64_t(split_idx) * chunk, int64_t(k_win_min));
  const int32_t pool_max_pages = pool_mode
      ? int32_t((int64_t(Ne) + pm.pool_page_rows - 1) / pm.pool_page_rows)
      : 0;

  const int k_ld = pool_mode ? D : int(k_seq_stride);
  const int v_ld = pool_mode ? D : int(v_seq_stride);
  const device T* K = keys + tid.y * k_batch_stride + kv_head * k_head_stride +
      (size_t)k0 * k_seq_stride + d_group * BDh;
  const device T* V = values + tid.y * v_batch_stride +
      kv_head * v_head_stride + (size_t)k0 * v_seq_stride + d_group * BDh;

  const short2 sc = otile_t::NAXFrag_t::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;

  // Q slice resident in registers; rows past n_rows load as zero.
  const short q_rows = short(metal::clamp(n_rows - tm, 0, int(kU)));
  NAXTile<T, 1, 1> Qtiles[TDh];
  {
    const device T* qs = queries + (qbh * n_rows + tm) * D + d_group * BDh;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      Qtiles[id].load_rows(qs + id * kU, D, q_rows);
    }
  }

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0};
  // Highest (and optional sliding-window lowest) key of this lane's rows.
  int lim[kRowsPT];
  int lim_lo[kRowsPT];
  bool saw_bad_page[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<float>::finite_min;
    saw_bad_page[i] = pool_mode && row_len_oob;
    lim[i] = Ne - q_len + ((tm + sm + i * 8) % q_len);
    lim_lo[i] = verify_has_window
        ? int(metal::max(int64_t(k_lo_base), int64_t(lim[i]) - window + 1))
        : k_lo_base;
  }
  const int lim_min = Ne - q_len; // every row reaches it
  const int lo_max = verify_has_window
      ? int(metal::max(int64_t(-1), int64_t(Ne) - window))
      : -1;
  const float scale2 = scale * M_LOG2E_F;

  int32_t cur_pool_page = -1;
  bool pool_page_ok = false;
  const device T* k_page_base = nullptr;
  const device T* v_page_base = nullptr;

  for (int64_t kt = k0; kt < k1;) {
    const int page_step =
        pool_mode ? (pm.pool_page_rows - int(kt % pm.pool_page_rows)) : BK;
    const int step = min(BK, page_step);
    const int krem = int(metal::min(k1 - kt, int64_t(step)));
    const bool full = krem == BK;
    if (pool_mode) {
      const int32_t p = int32_t(kt / pm.pool_page_rows);
      const int r_in_page = int(kt - int64_t(p) * pm.pool_page_rows);
      if (p != cur_pool_page) {
        cur_pool_page = p;
        pool_page_ok = kq_pool_page_ptrs<T, D>(
            table,
            pm,
            pool_trow,
            p,
            pool_max_pages,
            kv_head,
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
            k_page_base,
            v_page_base);
      }
      if (!pool_page_ok) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; ++i) {
          const int64_t tile_lo = metal::max(kt, int64_t(lim_lo[i]));
          const int64_t tile_hi = metal::min(kt + krem - 1, int64_t(lim[i]));
          if (tile_lo <= tile_hi) {
            saw_bad_page[i] = true;
          }
        }
        kt += step;
        continue;
      }
      K = k_page_base + size_t(r_in_page) * D + d_group * BDh;
      V = v_page_base + size_t(r_in_page) * D + d_group * BDh;
    }

    stile_t Stile;
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<T, 2, 1> Ktile;
        const device T* kp = K + ik * kU * k_ld + id * kU;
        if (full) {
          Ktile.load(kp, k_ld);
        } else {
          Ktile.load_rows(kp, k_ld, short(krem - ik * kU));
        }
        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, ik),
            Stile.frag_at(0, ik + 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      }
    }

    if (WN > 1) {
      // Sum the WN partial scores of the row group in a fixed order.
      threadgroup float* slot = s_xchg[row_group][d_group];
      const short base = short(simd_lane_id) * (TK * kEPF);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          slot[base + ik * kEPF + i] = Stile.frag_at(0, ik)[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& s = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          s[i] = s_xchg[row_group][0][base + ik * kEPF + i];
        }
        STEEL_PRAGMA_UNROLL
        for (short p = 1; p < WN; p++) {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kEPF; i++) {
            s[i] += s_xchg[row_group][p][base + ik * kEPF + i];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale2;
    }
    // Only the split tail, a causal tail tile, or a window leading tile masks.
    if (!full || kt + BK - 1 > int64_t(lim_min) ||
        (verify_has_window && kt < int64_t(lo_max))) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const int64_t c = kt + ik * kU + sn + jj;
            const short loc = ii * stile_t::kFragThrCols + jj;
            if (c >= kt + krem || c > int64_t(lim[ii]) ||
                (verify_has_window && c < int64_t(lim_lo[ii]))) {
              fg[loc] = Limits<float>::finite_min;
            }
          }
        }
      }
    }

    // Online softmax (exp2 space). A row with no valid key yet keeps its
    // max at finite_min and contributes a zero P row.
    metal::vec<float, kRowsPT> new_max = max_score;
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    metal::vec<float, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      if (new_max[i] > Limits<float>::finite_min) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      } else {
        factor[i] = 1.0f;
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            Stile.frag_at(0, ik)[i * stile_t::kFragThrCols + jj] = 0.0f;
          }
        }
      }
    }
    sum_score = sum_score * factor;
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O += P @ V over this simdgroup's columns. The tensor op takes a float
    // P at reduced precision; with PV_SPLIT, P runs as two T parts, hi and
    // lo, which keeps the simdgroup kernel's rounding at a second matmul.
    using pfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;
    pfrag_t p_hi[TK], p_lo[TK];
    if (PV_SPLIT) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          const float x = Stile.frag_at(0, ik)[i];
          p_hi[ik][i] = T(x);
          p_lo[ik][i] = T(x - float(p_hi[ik][i]));
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<T, 1, 2> Vtile;
        const device T* vp = V + ik * kU * v_ld + id * kU;
        if (full) {
          Vtile.load(vp, v_ld);
        } else {
          Vtile.load_rows(vp, v_ld, short(krem - ik * kU));
        }
        if (PV_SPLIT) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            otile_t::NAXFrag_t::mma(
                Otile.frag_at(0, id),
                Otile.frag_at(0, id + 1),
                h == 0 ? p_hi[ik] : p_lo[ik],
                metal::false_type{},
                Vtile.frag_at(0, 0),
                Vtile.frag_at(0, 1),
                metal::false_type{});
          }
        } else {
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    if (!pool_mode) {
      K += BK * k_ld;
      V += BK * v_ld;
    }
    kt += step;
  }

  // Unnormalized partials [B, Hkv, n_rows, splits, D]; d group 0 writes the
  // row stats, with the max in natural log for the shared merge.
  if (q_rows > 0) {
    const float nanf = as_type<float>(0x7fc00000u);
    if (pool_mode) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        if (saw_bad_page[i]) {
          STEEL_PRAGMA_UNROLL
          for (short id = 0; id < TDh; id++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < otile_t::kFragThrCols; jj++) {
              Otile.frag_at(0, id)[i * otile_t::kFragThrCols + jj] = nanf;
            }
          }
        }
      }
    }
    device float* dst = out +
        ((qbh * n_rows + tm) * gqa_splits + split_idx) * D + d_group * BDh;
    Otile.store_rows(dst, gqa_splits * D, q_rows);
    if (d_group == 0 && sn == 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        const int row = tm + sm + i * 8;
        if (row < n_rows) {
          const size_t po = (qbh * n_rows + row) * gqa_splits + split_idx;
          const bool bad = pool_mode && saw_bad_page[i];
          sums[po] = bad ? nanf : sum_score[i];
          maxs[po] = bad ? nanf
                         : (max_score[i] == Limits<float>::finite_min
                                ? Limits<float>::finite_min
                                : max_score[i] * M_LN2_F);
        }
      }
    }
  }
}

// Shared-tile pass 1 of sdpa_paged_rows on the tensor-op units. It walks
// what kq_sdpa_paged_rows_u (kq_sdpa.h) walks: the same grid, the same
// split of the key axis, the union of a window's page lists marked and
// compacted the same way, and the same partials, so kq_sdpa_gqa_2pass_2
// merges either. The window's gqa * win rows are folded head-major, window
// query fastest. Simdgroup (row group, d group) owns 16 of them and D / WN
// columns: its Q slice stays in registers, and it reads its columns of a
// tile's 32 key rows from device memory straight into fragments through the
// compacted page list, so K and V take no staging pass. With WN 2, d group
// 1 parks its partial scores in threadgroup memory and d group 0 adds them
// to its own and parks the sum for both. A key counts for a row when the
// row's query listed its page and it lies below the query's end; rows at or
// past the window's last end are never read.
template <typename T, int D, int PR, int WN>
[[kernel, max_total_threads_per_threadgroup(512)]] void
kq_sdpa_paged_rows_u_nax(
    const device T* queries [[buffer(0)]],
    device float* out [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device float* maxs [[buffer(3)]],
    const device int* pages [[buffer(4)]],
    const device int* ends [[buffer(5)]],
    const constant KQPagedRowsMeta& pm [[buffer(6)]],
    const device int32_t* table [[buffer(7)]],
    const device int32_t* params [[buffer(8)]],
    const constant KQPoolSDPAMeta& pool_meta [[buffer(9)]],
    const device uint8_t* s0 [[buffer(10)]],
    const device uint8_t* s1 [[buffer(11)]],
    const device uint8_t* s2 [[buffer(12)]],
    const device uint8_t* s3 [[buffer(13)]],
    const device uint8_t* s4 [[buffer(14)]],
    const device uint8_t* s5 [[buffer(15)]],
    const device uint8_t* s6 [[buffer(16)]],
    const device uint8_t* s7 [[buffer(17)]],
    const device uint8_t* s8 [[buffer(18)]],
    const device uint8_t* s9 [[buffer(19)]],
    const device uint8_t* s10 [[buffer(20)]],
    const device uint8_t* s11 [[buffer(21)]],
    const device uint8_t* s12 [[buffer(22)]],
    const device uint8_t* s13 [[buffer(23)]],
    const device uint8_t* s14 [[buffer(24)]],
    const device uint8_t* s15 [[buffer(25)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr short kU = 16;
  constexpr int BK = 32; // keys per tile
  constexpr int PPT = BK / PR; // pages per tile
  constexpr short TK = BK / kU;
  constexpr short TDh = D / kU / WN; // column fragments per simdgroup
  constexpr int BDh = D / WN;
  constexpr int WM_MAX = 8; // row groups, 128 rows
  static_assert(WN == 1 || WN == 2, "one or two d groups");
  static_assert(TK == 2, "a tile is one 16x32 score fragment pair");
  static_assert(TDh % 2 == 0, "P @ V accumulates column fragments in pairs");
  static_assert(
      PR % 4 == 0 && BK % PR == 0, "a lane's 4 score columns share a page");
  using T4 = metal::vec<T, 4>;
  using otile_t = NAXTile<float, 1, TDh>;
  using stile_t = NAXTile<float, 1, TK>;
  using kfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;
  constexpr short kEPF = stile_t::kElemsPerFrag;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  threadgroup float s_xchg[WN > 1 ? WM_MAX : 1][TK * kEPF * 32];
  threadgroup atomic_uint marks[KQ_PR_UNION_MAX];
  // Bucket-scan mode stores ulist[0..KQ_PR_UNION_MAX-1] and
  // umask[KQ_PR_UNION_MAX..2*KQ_PR_UNION_MAX-1]. Deep-context bitonic union
  // packs (pg << 4) | mask into ubuf[0..2051] in one O(1)-depth pass.
  constexpr int kBitonicMax = 2048;
  static_assert(
      kBitonicMax + 4 >= 2 * KQ_PR_UNION_MAX,
      "ubuf must fit both bucket-scan and bitonic union layouts");
  threadgroup uint ubuf[kBitonicMax + 4];
  threadgroup int ucount[1];

  const int nq = pm.q_len;
  const int W = pm.win;
  const int G = pm.gqa;
  const int n_win = (nq + W - 1) / W;
  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y / n_win;
  const int l0 = (tid.y % n_win) * W;
  const int wl = min(W, nq - l0); // queries in this window
  const int split_idx = tid.z;
  const int num_q_heads = int(tpg.x) * G;
  const int N = pm.N;
  const int n_pages = pm.n_pages;
  const int n_all = n_pages + pm.tail_page;
  const int base_len = pm.base_len;
  const int flat = int(simd_group_id) * 32 + int(simd_lane_id);
  const int NT = int(tptg.x * tptg.y);
  const short row_group = short(simd_group_id) / WN;
  const short d_group = short(simd_group_id) % WN;
  const int tm = kU * row_group;
  const int n_rows = G * wl;

  const device int* plist = pages +
      ((size_t)(batch_idx * pm.page_heads +
                (pm.page_heads > 1 ? kv_head_idx : 0)) *
       nq) *
          n_pages;
  const device int* wends = ends + batch_idx * nq;
  const int32_t trow = pool_mode ? params[pool_meta.row_slot + batch_idx] : 0;
  const int64_t max_tok = pool_mode
      ? metal::min(
            int64_t(N),
            int64_t(pool_meta.table_cols) * pool_meta.pool_page_rows)
      : int64_t(N);
  auto q_end_at = [&](int l_idx, thread bool& oob) -> int {
    if (pool_mode) {
      const int32_t raw_e =
          pm.has_ends ? wends[l_idx] : params[pool_meta.len_slot + batch_idx];
      oob = trow < 0 || trow >= pool_meta.table_rows || int64_t(raw_e) < 0 ||
          int64_t(raw_e) > max_tok;
      return oob ? 0 : int(raw_e);
    }
    oob = false;
    return wends[l_idx];
  };
  int wend = 0;
  for (int j = 0; j < wl; j++) {
    bool tmp_oob = false;
    wend = max(wend, q_end_at(l0 + j, tmp_oob));
  }
  const int row_end = min(wend, N);
  const int32_t win_max_pages = (pool_mode && row_end > 0)
      ? ((row_end - 1) / pool_meta.pool_page_rows + 1)
      : 0;

  // This split's pages, as kq_sdpa_paged_rows_u takes them.
  const int np_tok = pool_mode ? row_end : N;
  const int NP = np_tok > 0 ? ((np_tok - 1) / PR + 1) : 0;
  const int n_gran = (NP + PPT - 1) / PPT;
  const int nr = ((n_gran + gqa_splits - 1) / gqa_splits) * PPT;
  const int stride = PPT * gqa_splits;

  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;

  // This lane's rows, tm + sm and tm + sm + 8: window query lq of head g.
  bool live[kRowsPT];
  uint qbit[kRowsPT];
  int lim[kRowsPT];
  size_t qrow[kRowsPT];
  bool saw_bad_page[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const int r = tm + sm + i * 8;
    live[i] = r < n_rows;
    const int rr = live[i] ? r : 0;
    const int g = rr / wl;
    const int lq = rr - g * wl;
    qbit[i] = live[i] ? 1u << lq : 0u;
    bool roob = false;
    const int qe = q_end_at(l0 + lq, roob);
    saw_bad_page[i] = pool_mode && live[i] && roob;
    lim[i] = min(qe, N) - 1;
    qrow[i] =
        (size_t)(batch_idx * num_q_heads + kv_head_idx * G + g) * nq + l0 + lq;
  }

  // Q slice in registers; rows past the window's zero.
  kfrag_t Qf[TDh];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const device T* qp = queries + qrow[i] * D + d_group * BDh + sn;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      const T4 v = *((const device T4*)(qp + id * kU));
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        Qf[id][i * 4 + j] = live[i] ? v[j] : T(0);
      }
    }
  }

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<float>::finite_min;
  }
  const float scale2 = pm.scale * M_LOG2E_F;

  const size_t col0 = d_group * BDh + sn;
  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* keys_tail = reinterpret_cast<const device T*>(s2);
  const device T* values_tail = reinterpret_cast<const device T*>(s3);
  const device T* kbase =
      keys + batch_idx * pm.k_batch + (size_t)kv_head_idx * pm.k_head + col0;
  const device T* vbase =
      values + batch_idx * pm.v_batch + (size_t)kv_head_idx * pm.v_head + col0;
  const device T* ktail = keys_tail + batch_idx * pm.kt_batch +
      (size_t)kv_head_idx * pm.kt_head + col0;
  const device T* vtail = values_tail + batch_idx * pm.vt_batch +
      (size_t)kv_head_idx * pm.vt_head + col0;

  const bool use_bitonic = nr > 2 * KQ_PR_UNION_MAX && W <= 4 &&
      wl * n_pages <= kBitonicMax && NP < (1 << 27);

  for (int r0 = 0; r0 < nr; r0 += KQ_PR_UNION_MAX) {
    if (use_bitonic) {
      // O(1)-depth page union: filter this split's pages once, bitonic-sort
      // in threadgroup memory, compact duplicates, and fold tail pages.
      if (flat == 0) {
        atomic_store_explicit(&marks[0], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < wl * n_pages; i += NT) {
        const int mq = i / n_pages;
        const int pi = i - mq * n_pages;
        const int pg = plist[(size_t)(l0 + mq) * n_pages + pi];
        if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
          const uint pos =
              atomic_fetch_add_explicit(&marks[0], 1u, memory_order_relaxed);
          ubuf[pos] = (uint(pg) << 4) | (1u << mq);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int m = int(atomic_load_explicit(&marks[0], memory_order_relaxed));
      int p2 = m > 0 ? 1 : 0;
      while (p2 < m) {
        p2 <<= 1;
      }
      for (int i = m + flat; i < p2; i += NT) {
        ubuf[i] = 0xFFFFFFFFu;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          for (int pair = flat; pair < (p2 >> 1); pair += NT) {
            const int low = pair & (j - 1);
            const int idx = ((pair - low) << 1) | low;
            const int ixj = idx | j;
            const bool asc = (idx & k) == 0;
            const uint a = ubuf[idx];
            const uint b = ubuf[ixj];
            if ((a > b) == asc) {
              ubuf[idx] = b;
              ubuf[ixj] = a;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      if (flat == 0) {
        int out_n = 0;
        for (int i = 0; i < m; ++i) {
          const uint v = ubuf[i];
          const uint pg = v >> 4;
          if (out_n > 0 && (ubuf[out_n - 1] >> 4) == pg) {
            ubuf[out_n - 1] |= (v & 0xFu);
          } else {
            ubuf[out_n++] = v;
          }
        }
        if (pm.tail_page) {
          for (int mq = 0; mq < wl; ++mq) {
            bool tmp_oob = false;
            const int pg = q_end_at(l0 + mq, tmp_oob) / PR;
            if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
              const uint bit = 1u << mq;
              int lo = 0;
              int hi = out_n;
              while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((ubuf[mid] >> 4) < uint(pg)) {
                  lo = mid + 1;
                } else {
                  hi = mid;
                }
              }
              if (lo < out_n && (ubuf[lo] >> 4) == uint(pg)) {
                ubuf[lo] |= bit;
              } else {
                for (int s = out_n; s > lo; --s) {
                  ubuf[s] = ubuf[s - 1];
                }
                ubuf[lo] = (uint(pg) << 4) | bit;
                out_n++;
              }
            }
          }
        }
        ucount[0] = out_n;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      const int rn = min(nr - r0, KQ_PR_UNION_MAX);
      // Mark, per page of the round, which of the window's queries listed it.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < rn; i += NT) {
        atomic_store_explicit(&marks[i], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = flat; i < wl * n_all; i += NT) {
        const int mq = i / n_all;
        const int pi = i - mq * n_all;
        const int ml = l0 + mq;
        bool tmp_oob = false;
        const int pg = pi < n_pages ? plist[(size_t)ml * n_pages + pi]
                                    : q_end_at(ml, tmp_oob) / PR;
        if (pg >= 0 && pg < NP && (pg / PPT) % gqa_splits == split_idx) {
          const int slot = (pg / stride) * PPT + pg % PPT - r0;
          if (slot >= 0 && slot < rn) {
            atomic_fetch_or_explicit(
                &marks[slot], 1u << mq, memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Compact the marked pages, in key order.
      if (simd_group_id == 0) {
        int base = 0;
        for (int j0 = 0; j0 < rn; j0 += 32) {
          const int i = j0 + int(simd_lane_id);
          const uint m = i < rn
              ? atomic_load_explicit(&marks[i], memory_order_relaxed)
              : 0u;
          const int hit = m != 0u ? 1 : 0;
          const int at = base + simd_prefix_exclusive_sum(hit);
          if (hit) {
            const int si = r0 + i;
            ubuf[at] = uint((si / PPT) * stride + split_idx * PPT + si % PPT);
            ubuf[KQ_PR_UNION_MAX + at] = m;
          }
          base += simd_sum(hit);
        }
        if (simd_lane_id == 0) {
          ucount[0] = base;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int cnt = ucount[0];

    for (int t0 = 0; t0 < cnt; t0 += PPT) {
      if (pool_mode) {
        const uint my_bits = qbit[0] | qbit[1];
        for (short sl = 0; sl < PPT; sl++) {
          const int pi = t0 + sl;
          if (pi < cnt) {
            const int pg = use_bitonic ? int(ubuf[pi] >> 4) : int(ubuf[pi]);
            const uint msk =
                use_bitonic ? (ubuf[pi] & 0xFu) : ubuf[KQ_PR_UNION_MAX + pi];
            if (pg >= 0 && pg * PR < row_end && (msk & my_bits) != 0u) {
              const int32_t p_phys = (pg * PR) / pool_meta.pool_page_rows;
              int32_t ext = 0;
              int32_t pslot = 0;
              if (!kq_pool_resolve_page(
                      table,
                      pool_meta,
                      trow,
                      p_phys,
                      win_max_pages,
                      ext,
                      pslot)) {
                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < kRowsPT; ii++) {
                  if ((msk & qbit[ii]) != 0u && pg * PR <= lim[ii]) {
                    saw_bad_page[ii] = true;
                  }
                }
              }
            }
          }
        }
      }
      // This lane's K / V rows of the tile, keys kf * 16 + sm + 8 i. In
      // contiguous mode a dead row reads row 0 and selects zero; in pool
      // mode dead or unmapped rows never dereference slab pointers.
      const device T* kp[TK][2];
      const device T* vp[TK][2];
      bool kok[TK][2];
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
          const int j = kf * kU + sm + i * 8;
          const int pi = t0 + j / PR;
          const int pg = pi < cnt
              ? (use_bitonic ? int(ubuf[pi] >> 4) : int(ubuf[pi]))
              : -1;
          const int kg = pg * PR + j % PR;
          kok[kf][i] = pg >= 0 && kg < row_end;
          if (pool_mode) {
            kp[kf][i] = nullptr;
            vp[kf][i] = nullptr;
            if (kok[kf][i]) {
              const int32_t p_phys = kg / pool_meta.pool_page_rows;
              const int32_t r_in_p = kg - p_phys * pool_meta.pool_page_rows;
              const device T* kb_p = nullptr;
              const device T* vb_p = nullptr;
              if (kq_pool_page_ptrs<T, D>(
                      table,
                      pool_meta,
                      trow,
                      p_phys,
                      win_max_pages,
                      kv_head_idx,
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
                      kb_p,
                      vb_p)) {
                const uint64_t roff = uint64_t(r_in_p) * uint64_t(D) + col0;
                kp[kf][i] = kb_p + roff;
                vp[kf][i] = vb_p + roff;
              } else {
                kok[kf][i] = false;
              }
            }
          } else {
            const int kc = kok[kf][i] ? kg : 0;
            const bool in_base = kc < base_len;
            kp[kf][i] = in_base ? kbase + (size_t)kc * pm.k_seq
                                : ktail + (size_t)(kc - base_len) * pm.kt_seq;
            vp[kf][i] = in_base ? vbase + (size_t)kc * pm.v_seq
                                : vtail + (size_t)(kc - base_len) * pm.vt_seq;
          }
        }
      }
      // This lane's score columns kf * 16 + sn + jj, all on one page: the
      // page's first such key (-1 past the list) and its query marks.
      int ckg[TK];
      uint cmask[TK];
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        const int j = kf * kU + sn;
        const int pi = t0 + j / PR;
        const int pg =
            pi < cnt ? (use_bitonic ? int(ubuf[pi] >> 4) : int(ubuf[pi])) : -1;
        ckg[kf] = pg >= 0 ? pg * PR + j % PR : -1;
        cmask[kf] = pi < cnt
            ? (use_bitonic ? (ubuf[pi] & 0xFu) : ubuf[KQ_PR_UNION_MAX + pi])
            : 0u;
      }

      // Partial S = Q K^T over this simdgroup's columns: 16 rows x 32 keys.
      stile_t Stile;
      Stile.clear();
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        kfrag_t kfr[TK];
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; kf++) {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; i++) {
            const T4 v = (!pool_mode || kok[kf][i])
                ? *((const device T4*)(kp[kf][i] + id * kU))
                : T4(T(0));
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
              kfr[kf][i * 4 + j] = kok[kf][i] ? v[j] : T(0);
            }
          }
        }
        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, 0),
            Stile.frag_at(0, 1),
            Qf[id],
            metal::false_type{},
            kfr[0],
            kfr[1],
            metal::true_type{});
      }

      if (WN > 1) {
        // d group 0's partial plus d group 1's, in that order, for both.
        threadgroup float* slot = s_xchg[row_group];
        const short base = short(simd_lane_id) * (TK * kEPF);
        if (d_group == 1) {
          STEEL_PRAGMA_UNROLL
          for (short kf = 0; kf < TK; kf++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kEPF; i++) {
              slot[base + kf * kEPF + i] = Stile.frag_at(0, kf)[i];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d_group == 0) {
          STEEL_PRAGMA_UNROLL
          for (short kf = 0; kf < TK; kf++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kEPF; i++) {
              const float s =
                  Stile.frag_at(0, kf)[i] + slot[base + kf * kEPF + i];
              Stile.frag_at(0, kf)[i] = s;
              slot[base + kf * kEPF + i] = s;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d_group == 1) {
          STEEL_PRAGMA_UNROLL
          for (short kf = 0; kf < TK; kf++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kEPF; i++) {
              Stile.frag_at(0, kf)[i] = slot[base + kf * kEPF + i];
            }
          }
        }
      }

      // Scale; a key counts for a row when the row's query listed its page
      // and it lies at or below the query's last key.
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        thread auto& fg = Stile.frag_at(0, kf);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kRowsPT; ii++) {
          const bool member = ckg[kf] >= 0 && (cmask[kf] & qbit[ii]) != 0u;
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < 4; jj++) {
            const short loc = ii * 4 + jj;
            fg[loc] = member && ckg[kf] + jj <= lim[ii]
                ? fg[loc] * scale2
                : Limits<float>::finite_min;
          }
        }
      }

      // Online softmax (exp2 space). A row with no key yet keeps its max at
      // finite_min and contributes a zero P row.
      metal::vec<float, kRowsPT> new_max = max_score;
      Stile.template row_reduce<MaxOp>(new_max);
      Stile.template row_bin_op<ExpSubOp>(new_max);
      metal::vec<float, kRowsPT> factor;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        if (new_max[i] > Limits<float>::finite_min) {
          factor[i] = fast::exp2(max_score[i] - new_max[i]);
          max_score[i] = new_max[i];
        } else {
          factor[i] = 1.0f;
          STEEL_PRAGMA_UNROLL
          for (short kf = 0; kf < TK; kf++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 4; jj++) {
              Stile.frag_at(0, kf)[i * 4 + jj] = 0.0f;
            }
          }
        }
      }
      sum_score = sum_score * factor;
      Stile.template row_reduce<SumOp>(sum_score);
      Otile.template row_bin_op<MulOp>(factor);

      // O += P @ V over this simdgroup's columns.
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; kf++) {
          kfrag_t v0, v1;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; i++) {
            const T4 a = (!pool_mode || kok[kf][i])
                ? *((const device T4*)(vp[kf][i] + id * kU))
                : T4(T(0));
            const T4 b = (!pool_mode || kok[kf][i])
                ? *((const device T4*)(vp[kf][i] + (id + 1) * kU))
                : T4(T(0));
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
              v0[i * 4 + j] = kok[kf][i] ? a[j] : T(0);
              v1[i * 4 + j] = kok[kf][i] ? b[j] : T(0);
            }
          }
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, kf),
              metal::false_type{},
              v0,
              v1,
              metal::false_type{});
        }
      }
    }
    if (use_bitonic) {
      break;
    }
  }

  // Unnormalized partials [B, Hq, q_len, gqa_splits, D]; d group 0 writes
  // the row stats, with the max in natural log for the shared merge.
  const float nanf = as_type<float>(0x7fc00000u);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    if (!live[i]) {
      continue;
    }
    const bool bad = pool_mode && saw_bad_page[i];
    const size_t po = qrow[i] * gqa_splits + split_idx;
    device float* orow = out + po * D + col0;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      const thread auto& fg = Otile.frag_at(0, id);
      *((device float4*)(orow + id * kU)) = bad
          ? float4(nanf)
          : float4(fg[i * 4], fg[i * 4 + 1], fg[i * 4 + 2], fg[i * 4 + 3]);
    }
    if (d_group == 0 && sn == 0) {
      sums[po] = bad ? nanf : sum_score[i];
      maxs[po] = bad ? nanf
                     : (max_score[i] == Limits<float>::finite_min
                            ? Limits<float>::finite_min
                            : max_score[i] * M_LN2_F);
    }
  }
}

// Single-pass, head-dim-split (WN=2, 2 simdgroups/TG = 64 threads) tensor-op
// prefill kernel for sdpa_paged_rows. Splits D=256 across 2 simdgroups (TDh=8)
// so Otile (64 floats/thread) and Q (Qtiles[8]) stay register-resident without
// spilling, while avoiding the 2-pass float32 partials buffer and merge kernel.
template <typename T, int D, int PR>
[[kernel, max_total_threads_per_threadgroup(64)]] void
kq_sdpa_paged_rows_1pass_nax(
    const device T* queries [[buffer(0)]],
    device T* out [[buffer(1)]],
    const device int* pages [[buffer(2)]],
    const device int* ends [[buffer(3)]],
    const constant KQPagedRowsMeta& pm [[buffer(4)]],
    const device int32_t* table [[buffer(5)]],
    const device int32_t* params [[buffer(6)]],
    const constant KQPoolSDPAMeta& pool_meta [[buffer(7)]],
    const device uint8_t* s0 [[buffer(8)]],
    const device uint8_t* s1 [[buffer(9)]],
    const device uint8_t* s2 [[buffer(10)]],
    const device uint8_t* s3 [[buffer(11)]],
    const device uint8_t* s4 [[buffer(12)]],
    const device uint8_t* s5 [[buffer(13)]],
    const device uint8_t* s6 [[buffer(14)]],
    const device uint8_t* s7 [[buffer(15)]],
    const device uint8_t* s8 [[buffer(16)]],
    const device uint8_t* s9 [[buffer(17)]],
    const device uint8_t* s10 [[buffer(18)]],
    const device uint8_t* s11 [[buffer(19)]],
    const device uint8_t* s12 [[buffer(20)]],
    const device uint8_t* s13 [[buffer(21)]],
    const device uint8_t* s14 [[buffer(22)]],
    const device uint8_t* s15 [[buffer(23)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr short kU = 16;
  constexpr int BK = 32; // keys per tile
  constexpr int PPT = BK / PR; // pages per tile
  constexpr short TK = BK / kU;
  constexpr int WN = 2;
  constexpr short TDh = D / kU / WN;
  constexpr int BDh = D / WN;
  constexpr int kFastMaxPages = 4096;
  constexpr int kFastWords = kFastMaxPages / 8; // 8 4-bit pages per uint
  constexpr int kMaxUnion = 2052; // up to 2048 pages + 4 tail pages
  static_assert(TK == 2, "a tile is one 16x32 score fragment pair");
  static_assert(TDh % 2 == 0, "P @ V accumulates column fragments in pairs");
  static_assert(
      PR % 4 == 0 && BK % PR == 0, "a lane's 4 score columns share a page");
  using T4 = metal::vec<T, 4>;
  using otile_t = NAXTile<float, 1, TDh>;
  using stile_t = NAXTile<float, 1, TK>;
  using kfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;
  constexpr short kEPF = stile_t::kElemsPerFrag;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  threadgroup float s_xchg[TK * kEPF * 32];
  threadgroup atomic_uint marks[kFastWords];
  threadgroup uint ubuf[kMaxUnion];
  threadgroup int ucount[1];

  const int nq = pm.q_len;
  const int W = pm.win;
  const int G = pm.gqa;
  const int n_win = (nq + W - 1) / W;
  const int kv_head_idx = int(tid.x);
  const int batch_idx = int(tid.y) / n_win;
  const int l0 = (int(tid.y) % n_win) * W;
  const int wl = min(W, nq - l0);
  const int num_q_heads = int(tpg.x) * G;
  const int N = pm.N;
  const int n_pages = pm.n_pages;
  const int n_all = n_pages + pm.tail_page;
  const int base_len = pm.base_len;
  const int lane = int(simd_lane_id);
  const int d_group = int(simd_group_id);
  const int flat = d_group * 32 + lane;
  const int n_rows = G * wl;

  const device int* plist = pages +
      ((size_t)(batch_idx * pm.page_heads +
                (pm.page_heads > 1 ? kv_head_idx : 0)) *
       nq) *
          n_pages;
  const device int* wends = ends + batch_idx * nq;
  const int32_t trow = pool_mode ? params[pool_meta.row_slot + batch_idx] : 0;
  const int64_t max_tok = pool_mode
      ? metal::min(
            int64_t(N),
            int64_t(pool_meta.table_cols) * pool_meta.pool_page_rows)
      : int64_t(N);
  auto q_end_at = [&](int l_idx, thread bool& oob) -> int {
    if (pool_mode) {
      const int32_t raw_e =
          pm.has_ends ? wends[l_idx] : params[pool_meta.len_slot + batch_idx];
      oob = trow < 0 || trow >= pool_meta.table_rows || int64_t(raw_e) < 0 ||
          int64_t(raw_e) > max_tok;
      return oob ? 0 : int(raw_e);
    }
    oob = false;
    return wends[l_idx];
  };
  int wend = 0;
  for (int j = 0; j < wl; j++) {
    bool tmp_oob = false;
    wend = max(wend, q_end_at(l0 + j, tmp_oob));
  }
  const int row_end = min(wend, N);
  const int32_t win_max_pages = (pool_mode && row_end > 0)
      ? ((row_end - 1) / pool_meta.pool_page_rows + 1)
      : 0;
  const int np_tok = pool_mode ? row_end : N;
  const int NP = np_tok > 0 ? ((np_tok - 1) / PR + 1) : 0;

  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;
  const size_t col0 = size_t(d_group) * BDh + sn;

  bool live[kRowsPT];
  uint qbit[kRowsPT];
  int lim[kRowsPT];
  size_t qrow[kRowsPT];
  bool saw_bad_page[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const int r = sm + i * 8;
    live[i] = r < n_rows;
    const int rr = live[i] ? r : 0;
    const int g = rr / wl;
    const int lq = rr - g * wl;
    qbit[i] = live[i] ? (1u << lq) : 0u;
    bool roob = false;
    const int qe = q_end_at(l0 + lq, roob);
    saw_bad_page[i] = pool_mode && live[i] && roob;
    lim[i] = min(qe, N) - 1;
    qrow[i] =
        (size_t)(batch_idx * num_q_heads + kv_head_idx * G + g) * nq + l0 + lq;
  }

  // Keep this simdgroup's D/2 Q slice resident in registers (8 fragments).
  kfrag_t Qf[TDh];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const device T* qp = queries + qrow[i] * D + col0;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      const T4 v = *((const device T4*)(qp + id * kU));
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        Qf[id][i * 4 + j] = live[i] ? v[j] : T(0);
      }
    }
  }

  // Build sorted unique page union for this window in ubuf[0..cnt-1]:
  // each entry packs (pg << 4) | query_mask4.
  if (NP <= kFastMaxPages) {
    const int n_words = (NP + 7) >> 3;
    for (int i = flat; i < n_words; i += 64) {
      atomic_store_explicit(&marks[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int total_in = wl * n_all;
    for (int i = flat; i < total_in; i += 64) {
      const int mq = i / n_all;
      const int pi = i - mq * n_all;
      const int ml = l0 + mq;
      bool tmp_oob = false;
      const int qe = pi < n_pages ? 0 : q_end_at(ml, tmp_oob);
      const int pg = pi < n_pages ? plist[(size_t)ml * n_pages + pi]
                                  : (qe > 0 ? qe / PR : -1);
      if (pg >= 0 && pg < NP) {
        const uint shift = uint(pg & 7) * 4u;
        atomic_fetch_or_explicit(
            &marks[pg >> 3], (1u << mq) << shift, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d_group == 0) {
      int base = 0;
      for (int w0 = 0; w0 < n_words; w0 += 32) {
        const int wi = w0 + lane;
        const uint word = wi < n_words
            ? atomic_load_explicit(&marks[wi], memory_order_relaxed)
            : 0u;
        uint nz =
            (word | (word >> 1) | (word >> 2) | (word >> 3)) & 0x11111111u;
        const int pop = int(metal::popcount(nz));
        int at = base + int(simd_prefix_exclusive_sum(pop));
        while (nz != 0u) {
          const uint bit_pos = metal::ctz(nz);
          const uint pg = uint(wi) * 8u + (bit_pos >> 2);
          const uint mask4 = (word >> bit_pos) & 0xFu;
          ubuf[at++] = (pg << 4) | mask4;
          nz &= nz - 1u;
        }
        base += int(simd_sum(pop));
      }
      if (lane == 0) {
        ucount[0] = base;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    if (flat == 0) {
      atomic_store_explicit(&marks[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int total_in = wl * n_pages;
    for (int i = flat; i < total_in; i += 64) {
      const int mq = i / n_pages;
      const int pi = i - mq * n_pages;
      const int pg = plist[(size_t)(l0 + mq) * n_pages + pi];
      if (pg >= 0 && pg < NP) {
        const uint pos =
            atomic_fetch_add_explicit(&marks[0], 1u, memory_order_relaxed);
        ubuf[pos] = (uint(pg) << 4) | (1u << mq);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int m = int(atomic_load_explicit(&marks[0], memory_order_relaxed));
    int p2 = m > 0 ? 1 : 0;
    while (p2 < m) {
      p2 <<= 1;
    }
    for (int i = m + flat; i < p2; i += 64) {
      ubuf[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= p2; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int pair = flat; pair < (p2 >> 1); pair += 64) {
          const int low = pair & (j - 1);
          const int idx = ((pair - low) << 1) | low;
          const int ixj = idx | j;
          const bool asc = (idx & k) == 0;
          const uint a = ubuf[idx];
          const uint b = ubuf[ixj];
          if ((a > b) == asc) {
            ubuf[idx] = b;
            ubuf[ixj] = a;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (flat == 0) {
      int out_n = 0;
      for (int i = 0; i < m; ++i) {
        const uint v = ubuf[i];
        const uint pg = v >> 4;
        if (out_n > 0 && (ubuf[out_n - 1] >> 4) == pg) {
          ubuf[out_n - 1] |= (v & 0xFu);
        } else {
          ubuf[out_n++] = v;
        }
      }
      if (pm.tail_page) {
        for (int mq = 0; mq < wl; ++mq) {
          bool tmp_oob = false;
          const int we = q_end_at(l0 + mq, tmp_oob);
          const int pg = we > 0 ? we / PR : -1;
          if (pg >= 0 && pg < NP) {
            const uint bit = 1u << mq;
            int lo = 0;
            int hi = out_n;
            while (lo < hi) {
              const int mid = (lo + hi) >> 1;
              if ((ubuf[mid] >> 4) < uint(pg)) {
                lo = mid + 1;
              } else {
                hi = mid;
              }
            }
            if (lo < out_n && (ubuf[lo] >> 4) == uint(pg)) {
              ubuf[lo] |= bit;
            } else {
              for (int s = out_n; s > lo; --s) {
                ubuf[s] = ubuf[s - 1];
              }
              ubuf[lo] = (uint(pg) << 4) | bit;
              out_n++;
            }
          }
        }
      }
      ucount[0] = out_n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int cnt = ucount[0];

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<float>::finite_min;
  }
  const float scale2 = pm.scale * M_LOG2E_F;

  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* keys_tail = reinterpret_cast<const device T*>(s2);
  const device T* values_tail = reinterpret_cast<const device T*>(s3);
  const device T* kbase =
      keys + batch_idx * pm.k_batch + (size_t)kv_head_idx * pm.k_head + col0;
  const device T* vbase =
      values + batch_idx * pm.v_batch + (size_t)kv_head_idx * pm.v_head + col0;
  const device T* ktail = keys_tail + batch_idx * pm.kt_batch +
      (size_t)kv_head_idx * pm.kt_head + col0;
  const device T* vtail = values_tail + batch_idx * pm.vt_batch +
      (size_t)kv_head_idx * pm.vt_head + col0;

  for (int t0 = 0; t0 < cnt; t0 += PPT) {
    if (pool_mode) {
      const uint my_bits = qbit[0] | qbit[1];
      for (short sl = 0; sl < PPT; sl++) {
        const int pi = t0 + sl;
        if (pi < cnt) {
          const uint entry = ubuf[pi];
          const int pg = int(entry >> 4);
          const uint msk = entry & 0xFu;
          if (pg >= 0 && pg * PR < row_end && (msk & my_bits) != 0u) {
            const int32_t p_phys = (pg * PR) / pool_meta.pool_page_rows;
            int32_t ext = 0;
            int32_t pslot = 0;
            if (!kq_pool_resolve_page(
                    table,
                    pool_meta,
                    trow,
                    p_phys,
                    win_max_pages,
                    ext,
                    pslot)) {
              STEEL_PRAGMA_UNROLL
              for (short ii = 0; ii < kRowsPT; ii++) {
                if ((msk & qbit[ii]) != 0u && pg * PR <= lim[ii]) {
                  saw_bad_page[ii] = true;
                }
              }
            }
          }
        }
      }
    }
    int krow[TK][2];
    bool kok[TK][2];
    const device T* kp[TK][2];
    const device T* vp_pool[TK][2];
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; kf++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        const int j = kf * kU + sm + i * 8;
        const int pi = t0 + j / PR;
        const int pg = pi < cnt ? int(ubuf[pi] >> 4) : -1;
        const int kg = pg * PR + j % PR;
        kok[kf][i] = pg >= 0 && kg < row_end;
        if (pool_mode) {
          krow[kf][i] = 0;
          kp[kf][i] = nullptr;
          vp_pool[kf][i] = nullptr;
          if (kok[kf][i]) {
            const int32_t p_phys = kg / pool_meta.pool_page_rows;
            const int32_t r_in_p = kg - p_phys * pool_meta.pool_page_rows;
            const device T* kb_p = nullptr;
            const device T* vb_p = nullptr;
            if (kq_pool_page_ptrs<T, D>(
                    table,
                    pool_meta,
                    trow,
                    p_phys,
                    win_max_pages,
                    kv_head_idx,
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
                    kb_p,
                    vb_p)) {
              const uint64_t roff = uint64_t(r_in_p) * uint64_t(D) + col0;
              kp[kf][i] = kb_p + roff;
              vp_pool[kf][i] = vb_p + roff;
            } else {
              kok[kf][i] = false;
            }
          }
        } else {
          const int kc = kok[kf][i] ? kg : 0;
          krow[kf][i] = kc;
          kp[kf][i] = kc < base_len
              ? kbase + (size_t)kc * pm.k_seq
              : ktail + (size_t)(kc - base_len) * pm.kt_seq;
          vp_pool[kf][i] = nullptr;
        }
      }
    }

    int ckg[TK];
    uint cmask[TK];
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; kf++) {
      const int j = kf * kU + sn;
      const int pi = t0 + j / PR;
      const uint entry = pi < cnt ? ubuf[pi] : 0u;
      ckg[kf] = pi < cnt ? int(entry >> 4) * PR + j % PR : -1;
      cmask[kf] = pi < cnt ? (entry & 0xFu) : 0u;
    }

    // Partial S = Q @ K^T over this simdgroup's D/2 slice.
    stile_t Stile;
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      kfrag_t k0, k1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        const T4 a0 = (!pool_mode || kok[0][i])
            ? *((const device T4*)(kp[0][i] + id * kU))
            : T4(T(0));
        const T4 a1 = (!pool_mode || kok[1][i])
            ? *((const device T4*)(kp[1][i] + id * kU))
            : T4(T(0));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          k0[i * 4 + j] = kok[0][i] ? a0[j] : T(0);
          k1[i * 4 + j] = kok[1][i] ? a1[j] : T(0);
        }
      }
      stile_t::NAXFrag_t::mma(
          Stile.frag_at(0, 0),
          Stile.frag_at(0, 1),
          Qf[id],
          metal::false_type{},
          k0,
          k1,
          metal::true_type{});
    }

    // Exchange partial scores across the 2 D-groups.
    const short sbase = short(lane) * (TK * kEPF);
    if (d_group == 1) {
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          s_xchg[sbase + kf * kEPF + i] = Stile.frag_at(0, kf)[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d_group == 0) {
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          const float s =
              Stile.frag_at(0, kf)[i] + s_xchg[sbase + kf * kEPF + i];
          Stile.frag_at(0, kf)[i] = s;
          s_xchg[sbase + kf * kEPF + i] = s;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d_group == 1) {
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          Stile.frag_at(0, kf)[i] = s_xchg[sbase + kf * kEPF + i];
        }
      }
    }

    // Mask and scale.
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; kf++) {
      thread auto& fg = Stile.frag_at(0, kf);
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < kRowsPT; ii++) {
        const bool member = ckg[kf] >= 0 && (cmask[kf] & qbit[ii]) != 0u;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < 4; jj++) {
          const short loc = ii * 4 + jj;
          fg[loc] = member && ckg[kf] + jj <= lim[ii]
              ? fg[loc] * scale2
              : Limits<float>::finite_min;
        }
      }
    }

    // Online softmax.
    metal::vec<float, kRowsPT> new_max = max_score;
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    metal::vec<float, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      if (new_max[i] > Limits<float>::finite_min) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      } else {
        factor[i] = 1.0f;
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; kf++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < 4; jj++) {
            Stile.frag_at(0, kf)[i * 4 + jj] = 0.0f;
          }
        }
      }
    }
    sum_score = sum_score * factor;
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    // O += P @ V over this simdgroup's D/2 slice.
    const device T* vp[TK][2];
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; kf++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        if (pool_mode) {
          vp[kf][i] = vp_pool[kf][i];
        } else {
          const int kc = krow[kf][i];
          vp[kf][i] = kc < base_len
              ? vbase + (size_t)kc * pm.v_seq
              : vtail + (size_t)(kc - base_len) * pm.vt_seq;
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; kf++) {
        kfrag_t v0, v1;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
          const T4 a = (!pool_mode || kok[kf][i])
              ? *((const device T4*)(vp[kf][i] + id * kU))
              : T4(T(0));
          const T4 b = (!pool_mode || kok[kf][i])
              ? *((const device T4*)(vp[kf][i] + (id + 1) * kU))
              : T4(T(0));
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            v0[i * 4 + j] = kok[kf][i] ? a[j] : T(0);
            v1[i * 4 + j] = kok[kf][i] ? b[j] : T(0);
          }
        }
        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id),
            Otile.frag_at(0, id + 1),
            Stile.frag_at(0, kf),
            metal::false_type{},
            v0,
            v1,
            metal::false_type{});
      }
    }
  }

  // Normalize and write final outputs directly to `out`.
  const T nan_t = T(as_type<float>(0x7fc00000u));
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    if (!live[i]) {
      continue;
    }
    const bool bad = pool_mode && saw_bad_page[i];
    const float inv = sum_score[i] > 0.0f ? (1.0f / sum_score[i]) : 0.0f;
    device T* orow = out + qrow[i] * D + col0;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id++) {
      const thread auto& fg = Otile.frag_at(0, id);
      *((device T4*)(orow + id * kU)) = bad ? T4(nan_t)
                                            : T4(T(fg[i * 4] * inv),
                                                 T(fg[i * 4 + 1] * inv),
                                                 T(fg[i * 4 + 2] * inv),
                                                 T(fg[i * 4 + 3] * inv));
    }
  }
}

// Builds a compact per-query 8-block tile mask (1 byte per BK=32 tile of eight
// PR=4 pages) and per-(16-query simdgroup, tile) skip/full metadata for
// kq_sdpa_qsa_bmask_nax. Supports N <= 16384 (n_tiles <= 512).
// sg_meta bits: 0 = all 16 queries empty (skip tile), bits [7:0] = OR of the
// 16 query byte masks (active pages in tile), bit 8 (0x100) = all 16 queries
// 0xFF and strictly causal (skip per-query mask).
[[kernel, max_total_threads_per_threadgroup(128)]] void kq_qsa_block_mask_build(
    const device int* pages [[buffer(0)]],
    const device int* ends [[buffer(1)]],
    device uchar* tile_mask [[buffer(2)]],
    device ushort* sg_meta [[buffer(3)]],
    const constant int& qL [[buffer(4)]],
    const constant int& n_pages [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& n_tiles [[buffer(7)]],
    const constant int& page_heads [[buffer(8)]],
    const constant int& tail_page [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr int kMaxWords = 128; // 128 * 32 = 4096 pages = 16384 keys
  threadgroup atomic_uint bits[16][kMaxWords];

  const int q_sg = int(tid.x);
  const int bh = int(tid.y);
  const int batch_idx = bh / page_heads;
  const int q0 = q_sg * 16;
  const int ql_valid = min(16, qL - q0);
  if (ql_valid <= 0) {
    return;
  }

  const int n_words = (n_tiles + 3) >> 2;
  const int NP = (N + 3) >> 2;
  const int total_words = ql_valid * n_words;
  for (int i = int(lid); i < total_words; i += 128) {
    const int mq = i / n_words;
    const int w = i - mq * n_words;
    atomic_store_explicit(&bits[mq][w], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int* plist = pages + (size_t(bh) * qL + q0) * n_pages;
  const device int* wends = ends + size_t(batch_idx) * qL + q0;
  const int n_all = n_pages + tail_page;
  const int total_in = ql_valid * n_all;
  for (int i = int(lid); i < total_in; i += 128) {
    const int mq = i / n_all;
    const int pi = i - mq * n_all;
    const int pg = pi < n_pages ? plist[size_t(mq) * n_pages + pi]
                                : (wends[mq] > 0 ? (wends[mq] >> 2) : -1);
    if (pg >= 0 && pg < NP) {
      atomic_fetch_or_explicit(
          &bits[mq][pg >> 5], 1u << (pg & 31), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int min_end = N;
  for (int mq = 0; mq < ql_valid; ++mq) {
    min_end = min(min_end, wends[mq]);
  }
  const int n_qsg = (qL + 15) >> 4;
  device uchar* tm_base = tile_mask + (size_t(bh) * qL + q0) * n_tiles;
  device ushort* sm_base = sg_meta + (size_t(bh) * n_qsg + q_sg) * n_tiles;

  for (int t = int(lid); t < n_tiles; t += 128) {
    const int w_idx = t >> 2;
    const uint shift = uint(t & 3) * 8u;
    uchar any_m = 0;
    uchar all_m = 0xFFu;
    for (int mq = 0; mq < ql_valid; ++mq) {
      const uint w =
          atomic_load_explicit(&bits[mq][w_idx], memory_order_relaxed);
      const uchar b = uchar((w >> shift) & 0xFFu);
      tm_base[size_t(mq) * n_tiles + t] = b;
      any_m |= b;
      all_m &= b;
    }
    const bool full_causal = ((t + 1) * 32) <= min_end;
    const ushort meta = any_m == 0
        ? ushort(0)
        : ushort(any_m | ((all_m == 0xFFu && full_causal) ? 0x100u : 0u));
    sm_base[t] = meta;
  }
}

// Head-dim-split (WM=1, WN=2, BQ=16, BK=32, 64 threads/TG, 8 KB double-buffered
// TG mem) NAX FlashAttention driven by kq_qsa_block_mask_build's compact tile
// bitmask + skip/full meta. Matches MLX attention_nax_dsplit's zero-spill
// register working set (Otile TDh=8 + Qtiles[8]) with only 1 barrier per tile
// (parity-double-buffered s_xchg) and hoisted full-tile K/V loads.
template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(64)]] void kq_sdpa_qsa_bmask_nax(
    const device T* queries [[buffer(0)]],
    device T* out [[buffer(1)]],
    const device uchar* tile_mask [[buffer(2)]],
    const device ushort* sg_meta [[buffer(3)]],
    const device int* ends [[buffer(4)]],
    const constant KQPagedRowsMeta& pm [[buffer(5)]],
    const device int32_t* table [[buffer(6)]],
    const device int32_t* params [[buffer(7)]],
    const constant KQPoolSDPAMeta& pool_meta [[buffer(8)]],
    const device uint8_t* s0 [[buffer(9)]],
    const device uint8_t* s1 [[buffer(10)]],
    const device uint8_t* s2 [[buffer(11)]],
    const device uint8_t* s3 [[buffer(12)]],
    const device uint8_t* s4 [[buffer(13)]],
    const device uint8_t* s5 [[buffer(14)]],
    const device uint8_t* s6 [[buffer(15)]],
    const device uint8_t* s7 [[buffer(16)]],
    const device uint8_t* s8 [[buffer(17)]],
    const device uint8_t* s9 [[buffer(18)]],
    const device uint8_t* s10 [[buffer(19)]],
    const device uint8_t* s11 [[buffer(20)]],
    const device uint8_t* s12 [[buffer(21)]],
    const device uint8_t* s13 [[buffer(22)]],
    const device uint8_t* s14 [[buffer(23)]],
    const device uint8_t* s15 [[buffer(24)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using namespace kq_sdpa_nax;
  constexpr int BK = 32;
  constexpr short kU = 16;
  constexpr short TK = BK / kU;
  constexpr int WN = 2;
  constexpr short TDh = D / kU / WN;
  constexpr int BDh = D / WN;
  static_assert(TK == 2, "BK=32 -> 2 score column fragments");
  static_assert(TDh % 2 == 0, "P @ V accumulates column fragments in pairs");
  using otile_t = NAXTile<float, 1, TDh>;
  using stile_t = NAXTile<float, 1, TK>;
  constexpr short kEPF = stile_t::kElemsPerFrag;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  // Parity-double-buffered score exchange: 1 barrier per active tile.
  threadgroup float s_xchg[2][WN][TK * kEPF * 32];

  const int qL = pm.q_len;
  const int N = pm.N;
  const int n_tiles = (N + BK - 1) / BK;
  const int n_qsg = (qL + 15) >> 4;
  const int q_sg = int(tid.x);
  const int q_base = q_sg * 16;
  if (q_base >= qL) {
    return;
  }

  const int d_group = int(simd_group_id);
  const int q_head = int(tid.y);
  const int batch_idx = int(tid.z);
  const int num_q_heads = int(tpg.y);
  const int kv_head = q_head / pm.gqa;
  const int p_head = pm.page_heads > 1 ? kv_head : 0;
  const int bh = batch_idx * pm.page_heads + p_head;
  const short q_rem = short(min(16, qL - q_base));

  const short2 sc = BaseNAXFrag::get_coord();
  const short sm = sc.y;
  const short sn = sc.x;

  const device int* wends = ends + size_t(batch_idx) * qL;
  const int32_t trow = pool_mode ? params[pool_meta.row_slot + batch_idx] : 0;
  const int64_t max_tok = pool_mode
      ? metal::min(
            int64_t(N),
            int64_t(pool_meta.table_cols) * pool_meta.pool_page_rows)
      : int64_t(N);
  const bool trow_oob = pool_mode && (trow < 0 || trow >= pool_meta.table_rows);
  int max_end = 0;
  for (int r = 0; r < int(q_rem); ++r) {
    const int32_t re = wends[q_base + r];
    if (!pool_mode ||
        (!trow_oob && int64_t(re) >= 0 && int64_t(re) <= max_tok)) {
      max_end = max(max_end, min(int(re), N));
    }
  }
  const int kb_lim = min(n_tiles, (max_end + BK - 1) / BK);
  const int32_t win_max_pages = (pool_mode && max_end > 0)
      ? ((max_end - 1) / pool_meta.pool_page_rows + 1)
      : 0;

  int lim[kRowsPT];
  bool saw_bad[kRowsPT];
  const int q_row0 = q_base + sm;
  const int q_row1 = q_base + sm + 8;
  const int32_t re0 = q_row0 < qL ? wends[q_row0] : 0;
  const int32_t re1 = q_row1 < qL ? wends[q_row1] : 0;
  saw_bad[0] = pool_mode && q_row0 < qL &&
      (trow_oob || int64_t(re0) < 0 || int64_t(re0) > max_tok);
  saw_bad[1] = pool_mode && q_row1 < qL &&
      (trow_oob || int64_t(re1) < 0 || int64_t(re1) > max_tok);
  lim[0] = (q_row0 < qL && !saw_bad[0]) ? (min(int(re0), N) - 1) : -1;
  lim[1] = (q_row1 < qL && !saw_bad[1]) ? (min(int(re1), N) - 1) : -1;

  const size_t q_off =
      ((size_t(batch_idx) * num_q_heads + q_head) * qL + q_base) * D +
      size_t(d_group) * BDh;
  const device T* Q = queries + q_off;
  device T* O = out + q_off;
  const device T* keys = reinterpret_cast<const device T*>(s0);
  const device T* values = reinterpret_cast<const device T*>(s1);
  const device T* K_base = keys + batch_idx * pm.k_batch +
      size_t(kv_head) * pm.k_head + size_t(d_group) * BDh;
  const device T* V_base = values + batch_idx * pm.v_batch +
      size_t(kv_head) * pm.v_head + size_t(d_group) * BDh;
  const size_t k_seq = pool_mode ? size_t(D) : pm.k_seq;
  const size_t v_seq = pool_mode ? size_t(D) : pm.v_seq;

  const device ushort* sm_ptr = sg_meta + (size_t(bh) * n_qsg + q_sg) * n_tiles;
  const device uchar* tm_row0 =
      tile_mask + (size_t(bh) * qL + min(q_row0, qL - 1)) * n_tiles;
  const device uchar* tm_row1 =
      tile_mask + (size_t(bh) * qL + min(q_row1, qL - 1)) * n_tiles;

  // Keep Q slice resident in registers across all key tiles.
  NAXTile<T, 1, 1> Qtiles[TDh];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; ++id) {
    if (q_rem < 16) {
      Qtiles[id].load_rows(Q + id * 16, D, q_rem);
    } else {
      Qtiles[id].load(Q + id * 16, D);
    }
  }

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<float>::finite_min;
  }
  const float scale2 = pm.scale * M_LOG2E_F;
  const short blk_off = sn >> 2;
  const short sbase = short(simd_lane_id) * (TK * kEPF);
  int parity = 0;

  using T4 = metal::vec<T, 4>;
  using kfrag_t = typename BaseNAXFrag::dtype_frag_t<T>;

  for (int kb = 0; kb < kb_lim; ++kb) {
    // Uniform across both D-groups (both own the exact same 16 queries).
    const ushort meta = sm_ptr[kb];
    if (meta == 0u) {
      continue;
    }
    const int k0 = kb * BK;
    const short k_rem = short(min(BK, max_end - k0));
    if (k_rem <= 0) {
      continue;
    }
    const bool is_full = (meta & 0x100u) != 0u;
    const uchar pmask = uchar(meta & 0xFFu);
    const bool dense_tile = (k_rem == BK) && (pmask == 0xFFu);
    const device T* K = nullptr;
    const device T* V = nullptr;
    if (pool_mode) {
      const int32_t p_phys = k0 / pool_meta.pool_page_rows;
      const int32_t r0_phys = k0 - p_phys * pool_meta.pool_page_rows;
      const device T* kb_p = nullptr;
      const device T* vb_p = nullptr;
      if (!kq_pool_page_ptrs<T, D>(
              table,
              pool_meta,
              trow,
              p_phys,
              win_max_pages,
              kv_head,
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
              kb_p,
              vb_p)) {
        const uchar mm[2] = {
            q_row0 < qL ? tm_row0[kb] : uchar(0),
            q_row1 < qL ? tm_row1[kb] : uchar(0)};
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          if (is_full) {
            if (k0 <= lim[ii]) {
              saw_bad[ii] = true;
            }
          } else if (mm[ii] != 0u) {
            for (short b = 0; b < 8; ++b) {
              if (((mm[ii] >> b) & 1u) != 0u && k0 + b * 4 <= lim[ii]) {
                saw_bad[ii] = true;
              }
            }
          }
        }
        continue;
      }
      const uint64_t roff =
          uint64_t(r0_phys) * uint64_t(D) + size_t(d_group) * BDh;
      K = kb_p + roff;
      V = vb_p + roff;
    } else {
      K = K_base + size_t(k0) * k_seq;
      V = V_base + size_t(k0) * v_seq;
    }

    bool kok[TK][2];
    if (!dense_tile) {
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; ++kf) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
          const short row = kf * kU + sm + i * 8;
          kok[kf][i] = (row < k_rem) && (((pmask >> (row >> 2)) & 1u) != 0u);
        }
      }
    }

    stile_t Stile;
    Stile.clear();

    // Partial S = Q @ K^T for this D/2 slice (hoist full-tile check).
    if (dense_tile) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; ++id) {
        NAXTile<T, 2, 1> Ktile;
        Ktile.load(K + id * 16, k_seq);
        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, 0),
            Stile.frag_at(0, 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; ++id) {
        kfrag_t kfr[TK];
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; ++kf) {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; ++i) {
            const short row = kf * kU + sm + i * 8;
            const T4 v = kok[kf][i]
                ? *((const device T4*)(K + size_t(row) * k_seq + id * kU + sn))
                : T4(T(0));
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              kfr[kf][i * 4 + j] = v[j];
            }
          }
        }
        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, 0),
            Stile.frag_at(0, 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            kfr[0],
            kfr[1],
            metal::true_type{});
      }
    }

    // 1-barrier score exchange using parity-double-buffered s_xchg[parity].
    threadgroup float* my_slot = s_xchg[parity][d_group];
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; ++kf) {
      const thread auto& s = Stile.frag_at(0, kf);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; ++i) {
        my_slot[sbase + kf * kEPF + i] = s[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* sx0 = s_xchg[parity][0];
    const threadgroup float* sx1 = s_xchg[parity][1];
    STEEL_PRAGMA_UNROLL
    for (short kf = 0; kf < TK; ++kf) {
      thread auto& s = Stile.frag_at(0, kf);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; ++i) {
        const short idx = sbase + kf * kEPF + i;
        s[i] = sx0[idx] + sx1[idx];
      }
    }
    parity ^= 1;

    if (is_full) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kElemsPerTile; ++i) {
        Stile.elems()[i] *= scale2;
      }
    } else {
      const uchar mm[2] = {
          q_row0 < qL ? tm_row0[kb] : uchar(0),
          q_row1 < qL ? tm_row1[kb] : uchar(0)};
      STEEL_PRAGMA_UNROLL
      for (short kf = 0; kf < TK; ++kf) {
        thread auto& fg = Stile.frag_at(0, kf);
        const short bit = kf * 4 + blk_off;
        const int kc = k0 + kf * 16 + sn;
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          const bool active = ((mm[ii] >> bit) & 1u) != 0u;
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < 4; ++jj) {
            const short loc = ii * 4 + jj;
            fg[loc] = (active && kc + jj <= lim[ii])
                ? fg[loc] * scale2
                : Limits<float>::finite_min;
          }
        }
      }
    }

    // Online softmax.
    metal::vec<float, kRowsPT> new_max = max_score;
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    metal::vec<float, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      if (new_max[i] > Limits<float>::finite_min) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      } else {
        factor[i] = 1.0f;
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; ++kf) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < 4; ++jj) {
            Stile.frag_at(0, kf)[i * 4 + jj] = 0.0f;
          }
        }
      }
    }
    sum_score = sum_score * factor;
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);

    // O += P @ V for this D/2 slice (hoist full-tile check).
    if (dense_tile) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; ++kf) {
          NAXTile<T, 1, 2> Vtile;
          Vtile.load(V + kf * 16 * v_seq + id * 16, v_seq);
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, kf),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        STEEL_PRAGMA_UNROLL
        for (short kf = 0; kf < TK; ++kf) {
          kfrag_t v0, v1;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; ++i) {
            const short row = kf * kU + sm + i * 8;
            const T4 a = kok[kf][i]
                ? *((const device T4*)(V + size_t(row) * v_seq + id * kU + sn))
                : T4(T(0));
            const T4 b = kok[kf][i]
                ? *((const device T4*)(V + size_t(row) * v_seq + (id + 1) * kU +
                                       sn))
                : T4(T(0));
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              v0[i * 4 + j] = a[j];
              v1[i * 4 + j] = b[j];
            }
          }
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, kf),
              metal::false_type{},
              v0,
              v1,
              metal::false_type{});
        }
      }
    }
  }

  // Normalize and store directly to O.
  metal::vec<float, kRowsPT> inv_sum;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    inv_sum[i] = sum_score[i] > 0.0f ? (1.0f / sum_score[i]) : 0.0f;
  }
  Otile.template row_bin_op<MulOp>(inv_sum);
  if (pool_mode && (saw_bad[0] || saw_bad[1])) {
    const float nanf = as_type<float>(0x7fc00000u);
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; ++id) {
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        if (saw_bad[ii]) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            Otile.frag_at(0, id)[ii * 4 + j] = nanf;
          }
        }
      }
    }
  }
  if (q_rem < 16) {
    Otile.store_rows(O, D, q_rem);
  } else {
    Otile.store(O, D);
  }
}

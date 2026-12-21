// Single-pass NAX qmm built on MLX's steel-GEMM / NAX kernel framework
// (MIT) - see mlx_kquant/licenses/mlx-LICENSE.
#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/kq_quantized.h"

using namespace metal;
using namespace mlx::steel;

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];
// gather_qmm_seg grid layout: 0 = (column, tile); GX > 0 = tile t on grid x
// t % GX and (t / GX, column) on y.
constant int kq_seg_gx [[function_constant(203)]];
// gather_qmm_seg row map: x is the unsorted activations and sorted row r
// reads x row x_rows[r].
constant bool kq_seg_xmap [[function_constant(204)]];
// moe_store_seg_pair: a tile of at most this many rows (1 or 2) runs the
// column path, each thread one column of gate or up in registers; 0 off.
constant int kq_seg_colr_fc [[function_constant(205)]];
constant int kq_seg_colr =
    is_function_constant_defined(kq_seg_colr_fc) ? kq_seg_colr_fc : 0;
// moe_store_seg and moe_store_seg_pair: a 64-row tile of at most this many
// rows decodes its weights straight into the tensor-op fragments; 0 off.
constant int kq_seg_dr_fc [[function_constant(206)]];
constant int kq_seg_dr =
    is_function_constant_defined(kq_seg_dr_fc) ? kq_seg_dr_fc : 0;
// gather_qmm_seg fused clamped_relu2 epilogue: relu(limit * tanh(x / limit))^2
// (or relu(x)^2 when limit == 0).
constant bool kq_seg_relu2_fc [[function_constant(207)]];
constant bool kq_seg_relu2 =
    is_function_constant_defined(kq_seg_relu2_fc) ? kq_seg_relu2_fc : false;

// Multiplies a NAX accumulator tile by the output scale (kq_out_scale.h)
// before the store. col0 is the output column of the tile's first column,
// and sn columns from it are valid.
template <typename Tile>
METAL_FUNC void
kq_nax_out_scale(thread Tile& D, const device float* s, int col0, short sn) {
  if (kq_out_scale_cols) {
    // The column scales as a tile whose rows all read the same columns (a
    // row stride of 0).
    Tile S;
    if (sn == Tile::kCols) {
      S.load(s + col0, 0);
    } else {
      S.load_safe(s + col0, 0, short2(sn, Tile::kRows));
    }
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < Tile::kNumFrags; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < Tile::kElemsPerFrag; ++e) {
        D.val_frags[f][e] *= S.val_frags[f][e];
      }
    }
  } else {
    const float sc = s[0];
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < Tile::kNumFrags; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < Tile::kElemsPerFrag; ++e) {
        D.val_frags[f][e] *= sc;
      }
    }
  }
}

#define KQ_OS_PTR_OR_NULL_0 nullptr
#define KQ_OS_PTR_OR_NULL_1 out_scale

// Compact per-threadgroup SRAM copy of IQ2/IQ3 grid tables for BM >= 128 NAX
// tiles (where constant-cache serialization bottlenecks dequant while 1..8 KB
// of TG SRAM fits alongside Ws). Smaller BM tiles skip TG caching to preserve
// threadgroup occupancy.
template <typename LoaderW>
struct KqNaxLutTraits {
  MLX_MTL_CONST int kEntries = 0;
  MLX_MTL_CONST int kAlloc = 1;
  using EntryT = uint;
  static METAL_FUNC void
  load(threadgroup EntryT* /*dst*/, uint /*tid*/, uint /*nt*/) {}
};

template <typename LoaderW>
struct KqNaxIsPairLoader {
  MLX_MTL_CONST bool value = false;
};

template <bool kUseLut, typename LoaderW, typename LutT>
METAL_FUNC void kq_nax_loader_unsafe(
    thread LoaderW& loader,
    const threadgroup LutT* tg_lut) {
  if constexpr (kUseLut && KqNaxLutTraits<LoaderW>::kEntries > 0) {
    loader.load_unsafe(tg_lut);
  } else {
    loader.load_unsafe();
  }
}

template <bool kUseLut, typename LoaderW, typename LutT>
METAL_FUNC void kq_nax_loader_safe(
    thread LoaderW& loader,
    short2 dim,
    const threadgroup LutT* tg_lut) {
  if constexpr (kUseLut && KqNaxLutTraits<LoaderW>::kEntries > 0) {
    loader.load_safe(dim, tg_lut);
  } else {
    loader.load_safe(dim);
  }
}

template <
    typename T,
    typename LoaderW,
    const bool aligned_N,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2,
    const bool use_db = false,
    const bool tail_ksplit = false,
    typename U = T,
    const bool kOutScale = false,
    const bool kUseTgLut = false>
METAL_FUNC void kq_qmm_t_nax_tgp_impl(
    const device uint8_t* w,
    const device T* x,
    device U* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const int k_len = -1,
    const device float* out_scale = nullptr,
    threadgroup typename KqNaxLutTraits<LoaderW>::EntryT* tg_lut = nullptr) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  if constexpr (kUseTgLut && KqNaxLutTraits<LoaderW>::kEntries > 0) {
    KqNaxLutTraits<LoaderW>::load(tg_lut, lid, WM * WN * SIMD_SIZE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    (void)lid;
    (void)tg_lut;
  }

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  // k_len < 0 walks the full reduction; the split-k wrapper passes a slice
  // length while K keeps supplying the (full) row strides.
  const int k_bound = k_len < 0 ? K : k_len;

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = w;

  x += y_row * static_cast<int64_t>(K);
  wl += static_cast<int64_t>(y_col) * K_w;
  y += y_row * static_cast<int64_t>(N) + y_col;

  LoaderW loader_w(wl, K, Ws, simd_gid, simd_lid);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  // K-split for short matmuls: when all M rows fit one SG-row, SG-row 1
  // would multiply padding. Both SG-rows then take rows 0..SM-1 and split
  // each BK step's two SK substeps, and SG-row 1's partial Dtile is summed
  // into SG-row 0's through Ws after the K walk. The plain tile applies it
  // only when M fits one SG-row: on the short last row-tile of a taller M
  // the full tiles set the time and the split measured slower. The split-K
  // wrapper (tail_ksplit) applies it per row-tile, since its grid runs many
  // waves and the padding MMA of a short last tile adds to the total (M5
  // Max, q4_k 17408x5120 at M 33-48, 1.13x). Needs the float reduction to
  // fit one Ws buffer, which holds for BM=32 and BM=64 at 2-byte T.
  constexpr int kRedFloats = WN * TM * TN * 16 * 16;
  constexpr bool kCanKSplit = WM == 2 && BK == 2 * SK &&
      kRedFloats * sizeof(float) <= BN * BK_padded * sizeof(T);
  const bool ksplit = kCanKSplit && (tail_ksplit ? M - y_row : M) <= SM;
  const short sg_row = simd_gid / WN;
  const short tm = ksplit ? 0 : SM * sg_row;
  const short kk_first = ksplit ? SK * sg_row : 0;
  const short kk_stride = ksplit ? BK : SK;
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  // Clamp to SM/SN in int before narrowing to short - a bare short() cast of
  // the raw remaining-row/col span overflows once M (or N) exceeds 32767,
  // corrupting the leading tiles of a single large matmul.
  const short sgp_sm = short(min(int(SM), M - (y_row + tm)));
  // TG-UNIFORM alignment branch: with multiple SG-rows (WM>1) a per-SG
  // predicate (sgp_sm != SM) sends simdgroups of the same threadgroup down
  // different dispatch_bool bodies whenever the M-tile is partial but one
  // SG-row is full (e.g. M=24 in a BM=32 tile), which measures ~35% slower
  // than either uniform path. The safe path costs ~3%, so branch on the
  // tile, clamp per SG.
  const bool is_unaligned_sm = (M - y_row) < BM;
  // Row-live guard: a simdgroup row whose rows all lie at or beyond M keeps
  // its share of the weight decode and every barrier, and skips the A load,
  // the MMA and the store. Uniform per simdgroup, since a simdgroup row
  // shares one tm. Lets a BM=128 tile carry a last row tile of 64 rows or
  // fewer with the loads and MMA of one BM=64 tile.
  const bool sg_live = tm < M - y_row;

  const short sgp_sn = aligned_N ? SN : short(min(int(SN), N - (y_col + tn)));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - (y_col)));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      if constexpr (use_db) {
        static_assert(
            !use_db || LoaderW::db_safe,
            "double-buffered Ws requires a kt-position-generic loader");
        // Double-buffered Ws: the loader for step s+1 issues before the MMA
        // of step s reads buffer s, one barrier per step instead of two.
        // Measured +7-14% on the small-M tile (the kernel is latency-bound,
        // not issue-bound). Two loader instances, one per buffer; next()
        // advances one BK tile, so each loader double-next()s to stride its
        // own (even or odd) tiles. Requires a kt-position-generic loader
        // (db_safe): a pair-cache replay would read a never-filled cache on
        // the odd-tile instance. use_db is passed by the kernel wrapper and
        // must match its Ws allocation (kWsBufs).
        constexpr int WS_STRIDE = BN * BK_padded;
        LoaderW loader_w1(wl, K, Ws + WS_STRIDE, simd_gid, simd_lid);
        loader_w1.next();
        const int n_steps = k_bound / BK;
        if constexpr (kAlignedN.value) {
          kq_nax_loader_unsafe<kUseTgLut>(loader_w, tg_lut);
        } else {
          kq_nax_loader_safe<kUseTgLut>(loader_w, short2(BK, tgp_bn), tg_lut);
        }
        loader_w.next();
        loader_w.next();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int step = 0; step < n_steps; step++) {
          if (step + 1 < n_steps) {
            if (step & 1) {
              if constexpr (kAlignedN.value) {
                kq_nax_loader_unsafe<kUseTgLut>(loader_w, tg_lut);
              } else {
                kq_nax_loader_safe<kUseTgLut>(
                    loader_w, short2(BK, tgp_bn), tg_lut);
              }
              loader_w.next();
              loader_w.next();
            } else {
              if constexpr (kAlignedN.value) {
                kq_nax_loader_unsafe<kUseTgLut>(loader_w1, tg_lut);
              } else {
                kq_nax_loader_safe<kUseTgLut>(
                    loader_w1, short2(BK, tgp_bn), tg_lut);
              }
              loader_w1.next();
              loader_w1.next();
            }
          }

          const threadgroup T* Wcur = Ws + (step & 1) * WS_STRIDE;

          STEEL_PRAGMA_NO_UNROLL
          for (int kk1 = kk_first; sg_live && kk1 < BK; kk1 += kk_stride) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<T, BK_padded, 1>(
                const_cast<threadgroup T*>(Wcur) + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<transpose_a>{},
                Btile,
                metal::bool_constant<transpose_b>{});

            (void)compiler_barrier;
          }

          x += BK;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      } else {
        for (int k = 0; k < k_bound; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if constexpr (kAlignedN.value) {
            kq_nax_loader_unsafe<kUseTgLut>(loader_w, tg_lut);
          } else {
            kq_nax_loader_safe<kUseTgLut>(loader_w, short2(BK, tgp_bn), tg_lut);
          }

          threadgroup_barrier(mem_flags::mem_threadgroup);

          STEEL_PRAGMA_NO_UNROLL
          for (int kk1 = kk_first; sg_live && kk1 < BK; kk1 += kk_stride) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<transpose_a>{},
                Btile,
                metal::bool_constant<transpose_b>{});

            (void)compiler_barrier;
          }

          x += BK;
          loader_w.next();
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kCanKSplit) {
        if (ksplit) {
          constexpr short NE = decltype(Dtile)::kElemsPerFrag;
          constexpr short NF = decltype(Dtile)::kNumFrags;
          static_assert(
              WN * NF * NE * SIMD_SIZE == kRedFloats, "K-split layout");
          threadgroup float* red = reinterpret_cast<threadgroup float*>(Ws) +
              (simd_gid % WN) * (NF * NE * SIMD_SIZE) + simd_lid;
          if (sg_row == 1) {
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < NF; ++f) {
              STEEL_PRAGMA_UNROLL
              for (short e = 0; e < NE; ++e) {
                red[(f * NE + e) * SIMD_SIZE] = Dtile.val_frags[f][e];
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg_row == 1) {
            return;
          }
          STEEL_PRAGMA_UNROLL
          for (short f = 0; f < NF; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < NE; ++e) {
              Dtile.val_frags[f][e] += red[(f * NE + e) * SIMD_SIZE];
            }
          }
        }
      }

      if constexpr (kOutScale) {
        if (kq_has_out_scale) {
          kq_nax_out_scale(Dtile, out_scale, y_col + tn, sgp_sn);
        }
      }

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + tm * N + tn, N);
      } else if (kAlignedM.value && sgp_sn == SN) {
        Dtile.store(y + tm * N + tn, N);
      } else if (sg_live) {
        Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <
    typename T,
    typename LoaderW,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2>
METAL_FUNC void kq_qmm_n_nax_tgp_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;
  (void)M;

  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  constexpr int BN_padded = (BN + 16 / sizeof(T));

  auto wl = w;

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  wl += (y_col / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += y_row * static_cast<int64_t>(N) + y_col;

  LoaderW loader_w(
      wl, N, Ws, simd_gid, simd_lid, y_col % LoaderW::weights_per_block);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  const short ldb_tgp = BN_padded;

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = false;

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  // Dispatch gates NAX entry on K%BK==0.
  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_w.load_unsafe();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<T, TM, TK> Atile;
      NAXTile<T, TK, TN> Btile;

      volatile int compiler_barrier;

      Atile.load(x + kk1, K);
      Btile.template load<T, BN_padded, 1>(Ws + tn + kk1 * ldb_tgp);

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});

      (void)compiler_barrier;
    }

    x += BK;
    loader_w.next();
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  Dtile.store(y + tm * N + tn, N);
}

// Q8_0: 34 bytes per 32-weight block. [fp16 d][int8 q[32]]

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ8_0BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q8_0_GROUP; // 32
  MLX_MTL_CONST int bytes_per_block = KQ_Q8_0_BLOCK_BYTES; // 34

  static_assert(
      BCOLS % weights_per_block == 0,
      "Q8_0 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "Q8_0 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxQ8_0BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)(block_addr + KQ_Q8_0_D_OFFSET));
    const device int8_t* q =
        (const device int8_t*)(block_addr + KQ_Q8_0_Q_OFFSET + within);
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (within == 0): 16 aligned ushorts (q
      // sits at +2 of a 34-byte block) replace 32 single-byte loads.
      const device ushort* q16 = (const device ushort*)q;
#pragma unroll
      for (short s = 0; s < 16; s++) {
        const ushort v = q16[s];
        dst[2 * s + 0] = T(d * float(int8_t(v & 0xFFu)));
        dst[2 * s + 1] = T(d * float(int8_t(v >> 8)));
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(d * float(q[i]));
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

// Row-tile traversal swizzle for M > 64: launch order is x-fastest, so
// with grid (n_tiles, y_tiles) every row-tile streams the whole weight
// matrix from DRAM (weight-normalized bandwidth divides by y_tiles;
// measured near-constant ~270-282 GB/s real traffic M65-256). The host
// folds 2^log row-tiles into grid.x (grid.x = n_tiles << log); this remap
// makes consecutive launches cover the folded row-tiles of one shared
// BN-column weight band (~268KB at BN=64), so tiles 2..2^log hit SLC.
// No-op when grid.x == n_tiles. Folded padding rows (r.y beyond the real
// row-tile count) must early-return in the wrapper -- threadgroup-uniform,
// so in-impl barriers stay safe.
METAL_FUNC uint3 kq_swizzle_tid(uint3 tid, uint3 tgp_grid, int N, int BN) {
  const uint n_tiles = uint((N + BN - 1) / BN);
  if (tgp_grid.x <= n_tiles) {
    return tid;
  }
  const uint log = uint(31 - clz(tgp_grid.x / n_tiles));
  const uint mask = (1u << log) - 1;
  uint3 r = tid;
  r.y = (tid.y << log) + (tid.x & mask);
  r.x = tid.x >> log;
  return r;
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM,
    int BN,
    int WM,
    int WN,
    bool use_db = false>
[[kernel]] void kq_q8_0_qmm_t_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tgp_grid [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 NAX kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 NAX kernel requires bits=8");

  tid = kq_swizzle_tid(tid, tgp_grid, N, BN);
  if (int(tid.y) * BM >= M) {
    return;
  }

  constexpr int BK = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using LoaderW = KqNaxQ8_0BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  // DB is implicit at BM == 32 and opt-in (use_db, the name-suffixed _db
  // instantiations) at BM == 64 for the M33-64 dispatch band only: as a
  // blanket BM == 64 default the doubled Ws footprint cut occupancy and
  // regressed M96+ and prefill 3-7% (measured).
  static_assert(
      !use_db || LoaderW::db_safe, "use_db requires a db_safe loader");
  constexpr int kWsBufs = (LoaderW::db_safe && (BM == 32 || use_db)) ? 2 : 1;
  threadgroup T Ws[kWsBufs * BN * BK_padded];

  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }

  kq_qmm_t_nax_tgp_impl<
      T,
      LoaderW,
      aligned_N,
      BM,
      BK,
      BN,
      WM,
      WN,
      kWsBufs == 2>(w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmm_n_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 NAX kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 NAX kernel requires bits=8");

  constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Ws[BK * BN_padded];

  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }

  using LoaderW = KqNaxQ8_0BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(
      w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int BM,
    int BN,
    int WM,
    int WN>
[[kernel]] void kq_q8_0_gather_qmm_t_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 NAX kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 NAX kernel requires bits=8");

  constexpr int BK = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using LoaderW = KqNaxQ8_0BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  // Gather stays single-buffered at BM=64: the MoE gather surface has its
  // own certified tuning and has not been re-measured with DB.
  constexpr int kWsBufs = (LoaderW::db_safe && BM == 32) ? 2 : 1;
  threadgroup T Ws[kWsBufs * BN * BK_padded];

  kq_adjust_matrix_offsets<T>(
      x,
      w,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      tid);

  kq_qmm_t_nax_tgp_impl<
      T,
      LoaderW,
      aligned_N,
      BM,
      BK,
      BN,
      WM,
      WN,
      kWsBufs == 2>(w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q8_0_gather_qmm_n_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 NAX kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 NAX kernel requires bits=8");

  constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Ws[BK * BN_padded];

  kq_adjust_matrix_offsets<T>(
      x,
      w,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      tid);

  using LoaderW = KqNaxQ8_0BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(
      w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

// Q5_1: 24 bytes per 32-weight block. [fp16 d][fp16 m][qh[4]][qs[16]]

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ5_1BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q5_1_GROUP; // 32
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_1_BLOCK_BYTES; // 24

  static_assert(
      BCOLS % weights_per_block == 0,
      "Q5_1 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "Q5_1 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxQ5_1BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)(block_addr + KQ_Q5_1_D_OFFSET));
    const float m = float(*(const device half*)(block_addr + KQ_Q5_1_M_OFFSET));
    const uint32_t qh =
        *(const device uint32_t*)(block_addr + KQ_Q5_1_QH_OFFSET);
    const device uint8_t* qs = block_addr + KQ_Q5_1_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (within == 0): 8 aligned ushorts (qs
      // sits at +8 of a 24-byte block) replace 32 single-byte loads.
      const device ushort* qs16 = (const device ushort*)qs;
#pragma unroll
      for (short s = 0; s < 8; s++) {
        const ushort v = qs16[s];
        const uint32_t x0 = (v & 0x000Fu) | (((qh >> (2 * s)) << 4) & 0x10u);
        const uint32_t x1 =
            ((v >> 8) & 0x000Fu) | (((qh >> (2 * s + 1)) << 4) & 0x10u);
        const uint32_t x16 =
            ((v >> 4) & 0x000Fu) | (((qh >> (2 * s + 16)) << 4) & 0x10u);
        const uint32_t x17 =
            uint32_t(v >> 12) | (((qh >> (2 * s + 17)) << 4) & 0x10u);
        dst[2 * s + 0] = T(d * float(x0) + m);
        dst[2 * s + 1] = T(d * float(x1) + m);
        dst[2 * s + 16] = T(d * float(x16) + m);
        dst[2 * s + 17] = T(d * float(x17) + m);
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const uint32_t hi = ((qh >> j) << 4) & 0x10u;
        const uint8_t lo = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        const float q5 = float(uint32_t(lo) | hi);
        dst[i] = T(d * q5 + m);
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM,
    int BN,
    int WM,
    int WN,
    bool use_db = false>
[[kernel]] void kq_q5_1_qmm_t_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tgp_grid [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 NAX kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 NAX kernel requires bits=5");

  tid = kq_swizzle_tid(tid, tgp_grid, N, BN);
  if (int(tid.y) * BM >= M) {
    return;
  }

  constexpr int BK = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using LoaderW = KqNaxQ5_1BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  static_assert(
      !use_db || LoaderW::db_safe, "use_db requires a db_safe loader");
  constexpr int kWsBufs = (LoaderW::db_safe && (BM == 32 || use_db)) ? 2 : 1;
  threadgroup T Ws[kWsBufs * BN * BK_padded];

  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }

  kq_qmm_t_nax_tgp_impl<
      T,
      LoaderW,
      aligned_N,
      BM,
      BK,
      BN,
      WM,
      WN,
      kWsBufs == 2>(w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmm_n_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 NAX kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 NAX kernel requires bits=5");

  constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Ws[BK * BN_padded];

  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }

  using LoaderW = KqNaxQ5_1BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(
      w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int BM,
    int BN,
    int WM,
    int WN>
[[kernel]] void kq_q5_1_gather_qmm_t_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 NAX kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 NAX kernel requires bits=5");

  constexpr int BK = 64;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using LoaderW = KqNaxQ5_1BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  // Gather stays single-buffered at BM=64: the MoE gather surface has its
  // own certified tuning and has not been re-measured with DB.
  constexpr int kWsBufs = (LoaderW::db_safe && BM == 32) ? 2 : 1;
  threadgroup T Ws[kWsBufs * BN * BK_padded];

  kq_adjust_matrix_offsets<T>(
      x,
      w,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      tid);

  kq_qmm_t_nax_tgp_impl<
      T,
      LoaderW,
      aligned_N,
      BM,
      BK,
      BN,
      WM,
      WN,
      kWsBufs == 2>(w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q5_1_gather_qmm_n_nax(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 NAX kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 NAX kernel requires bits=5");

  constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Ws[BK * BN_padded];

  kq_adjust_matrix_offsets<T>(
      x,
      w,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      tid);

  using LoaderW = KqNaxQ5_1BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(
      w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ4_0BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q4_0_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_Q4_0_BLOCK_BYTES;

  static_assert(
      BCOLS % weights_per_block == 0,
      "Q4_0 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "Q4_0 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxQ4_0BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)(block_addr + KQ_Q4_0_D_OFFSET));
    const device uint8_t* qs = block_addr + KQ_Q4_0_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (the qmm_t tile shape; within == 0).
      // Pull the 16 data bytes as 8 aligned ushorts (qs sits at +2 of an
      // 18-byte block, so 2-byte alignment always holds) and extract the
      // nibbles in registers: the general path issues 32 single-byte
      // device loads per block and reads every byte twice.
      const device ushort* qs16 = (const device ushort*)qs;
#pragma unroll
      for (short s = 0; s < 8; s++) {
        const ushort v = qs16[s];
        dst[2 * s + 0] = T(d * float(int(v & 0x000Fu) - 8));
        dst[2 * s + 1] = T(d * float(int((v >> 8) & 0x000Fu) - 8));
        dst[2 * s + 16] = T(d * float(int((v >> 4) & 0x000Fu) - 8));
        dst[2 * s + 17] = T(d * float(int(v >> 12) - 8));
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const int x = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        dst[i] = T(d * float(int(x) - 8));
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ4_1BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q4_1_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_Q4_1_BLOCK_BYTES;

  static_assert(
      BCOLS % weights_per_block == 0,
      "Q4_1 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "Q4_1 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxQ4_1BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)(block_addr + KQ_Q4_1_D_OFFSET));
    const float m = float(*(const device half*)(block_addr + KQ_Q4_1_M_OFFSET));
    const device uint8_t* qs = block_addr + KQ_Q4_1_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (within == 0): 8 aligned ushorts (qs
      // sits at +4 of a 20-byte block) replace 32 single-byte loads.
      const device ushort* qs16 = (const device ushort*)qs;
#pragma unroll
      for (short s = 0; s < 8; s++) {
        const ushort v = qs16[s];
        dst[2 * s + 0] = T(d * float(v & 0x000Fu) + m);
        dst[2 * s + 1] = T(d * float((v >> 8) & 0x000Fu) + m);
        dst[2 * s + 16] = T(d * float((v >> 4) & 0x000Fu) + m);
        dst[2 * s + 17] = T(d * float(v >> 12) + m);
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const int x = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        dst[i] = T(d * float(x) + m);
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ5_0BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q5_0_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_0_BLOCK_BYTES;

  static_assert(
      BCOLS % weights_per_block == 0,
      "Q5_0 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "Q5_0 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxQ5_0BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)(block_addr + KQ_Q5_0_D_OFFSET));
    const device uint8_t* qh_p = block_addr + KQ_Q5_0_QH_OFFSET;
    const device ushort* qh16 = (const device ushort*)qh_p;
    const uint32_t qh = uint32_t(qh16[0]) | (uint32_t(qh16[1]) << 16);
    const device uint8_t* qs = block_addr + KQ_Q5_0_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (within == 0): 8 aligned ushorts (qs
      // sits at +6 of a 22-byte block) replace 32 single-byte loads.
      const device ushort* qs16 = (const device ushort*)qs;
#pragma unroll
      for (short s = 0; s < 8; s++) {
        const ushort v = qs16[s];
        const uint32_t x0 = (v & 0x000Fu) | (((qh >> (2 * s)) << 4) & 0x10u);
        const uint32_t x1 =
            ((v >> 8) & 0x000Fu) | (((qh >> (2 * s + 1)) << 4) & 0x10u);
        const uint32_t x16 =
            ((v >> 4) & 0x000Fu) | (((qh >> (2 * s + 16)) << 4) & 0x10u);
        const uint32_t x17 =
            uint32_t(v >> 12) | (((qh >> (2 * s + 17)) << 4) & 0x10u);
        dst[2 * s + 0] = T(d * (float(x0) - 16.0f));
        dst[2 * s + 1] = T(d * (float(x1) - 16.0f));
        dst[2 * s + 16] = T(d * (float(x16) - 16.0f));
        dst[2 * s + 17] = T(d * (float(x17) - 16.0f));
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const uint32_t hi = ((qh >> j) << 4) & 0x10u;
        const uint8_t lo = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        const float q5 = float(uint32_t(lo) | hi);
        dst[i] = T(d * (q5 - 16.0f));
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ4_KBlockLoader {
  // Double-buffer safe: no replay cache; (sb_base, src) is a pure position
  // counter that stays consistent under any next() sequence, including the
  // construct + single next() + double-next() walk of the DB loop.
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q4_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q4_K_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;

  static_assert(
      BCOLS == 64,
      "Q4_K NAX loader requires BCOLS == 64 (two sub-blocks per K-tile).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  MLX_MTL_CONST short bytes_per_thread = n_reads / 2;
  static_assert(
      n_reads == sub_block_size,
      "Q4_K NAX loader expects n_reads == 32 (half pair per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_sb_base;

  const short thread_idx;
  const short bi;
  const short bj_byte;

  threadgroup T* dst;
  const device uint8_t* src;
  short sb_base;

  KqNaxQ4_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_sb_base(reduction_dim == 0 ? (col_in_block / sub_block_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj_byte((thread_idx % TCOLS) * bytes_per_thread),
        dst(dst_ + bi * dst_ld + bj_byte),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        sb_base(0) {}

  void load_unsafe() const thread {
    const short pair_base = (reduction_dim == 0) ? fixed_sb_base : sb_base;

    const float d = float(*(const device half*)(src + KQ_Q4_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q4_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q4_K_SCALES_OFFSET;

    uint8_t sc6_lo, mn6_lo, sc6_hi, mn6_hi;
    kq_get_scale_min_k4(pair_base + 0, scales12, sc6_lo, mn6_lo);
    kq_get_scale_min_k4(pair_base + 1, scales12, sc6_hi, mn6_hi);
    const float eff_scale_lo = d * float(sc6_lo);
    const float eff_min_lo = dmin * float(mn6_lo);
    const float eff_scale_hi = d * float(sc6_hi);
    const float eff_min_hi = dmin * float(mn6_hi);

    const short pair = pair_base / 2;
    const device uint8_t* qs = src + KQ_Q4_K_QS_OFFSET + pair * 32 + bj_byte;

    static_assert(
        bytes_per_thread == 16,
        "Q4_K NAX vector load assumes bytes_per_thread == 16 (uint4).");
    const uint4 qs_v = *reinterpret_cast<const device uint4*>(qs);
    const thread uint8_t* qs_b = reinterpret_cast<const thread uint8_t*>(&qs_v);

#pragma unroll
    for (short i = 0; i < bytes_per_thread; i++) {
      const uint8_t b = qs_b[i];
      dst[i] = T(eff_scale_lo * float(b & 0x0F) - eff_min_lo);
      dst[sub_block_size + i] = T(eff_scale_hi * float(b >> 4) - eff_min_hi);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < bytes_per_thread; i++) {
        dst[i] = T(0);
        dst[sub_block_size + i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      sb_base += 2;
      if (sb_base == sub_blocks_per_block) {
        sb_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// Q5_K: 176 bytes per 256-weight super-block. Q4_K layout + qh[32] high bits.

// Q4_K on a K tile of 128: one tile is the sub-blocks 4h to 4h + 3 of half
// h, the qs pairs 2h and 2h + 1. Two threads share a row, 16 positions l
// each. A thread reads qs[64h + l] and qs[64h + 32 + l] and the four scale
// and min pairs of its half once per tile, where the BK=64 loader reads two
// pairs on each of its two tiles.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ4_KHalfLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q4_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q4_K_BLOCK_BYTES;
  static_assert(BCOLS == 128, "Q4_K half loader requires BCOLS == 128.");
  static_assert(reduction_dim == 1, "Q4_K half loader serves qmm_t only.");
  static_assert(BROWS * 2 == tgp_size, "Q4_K half loader: 2 threads per row.");

  MLX_MTL_CONST short TCOLS = 2;
  MLX_MTL_CONST short n_pos = 16;
  // load_unsafe depends on half_idx only.
  MLX_MTL_CONST bool db_safe = true;

  const short thread_idx;
  const short bi;
  const short lj;

  threadgroup T* dst;
  const device uint8_t* src;
  short half_idx;

  KqNaxQ4_KHalfLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        lj((thread_idx % TCOLS) * n_pos),
        dst(dst_ + bi * dst_ld + lj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        half_idx(0) {}

  void load_unsafe() thread {
    const float d = float(*(const device half*)(src + KQ_Q4_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q4_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q4_K_SCALES_OFFSET;
    float es[4], em[4];
#pragma unroll
    for (short q = 0; q < 4; q++) {
      uint8_t sc6, mn6;
      kq_get_scale_min_k4(half_idx * 4 + q, scales12, sc6, mn6);
      es[q] = d * float(sc6);
      em[q] = dmin * float(mn6);
    }
    const device uint8_t* qs = src + KQ_Q4_K_QS_OFFSET + half_idx * 64 + lj;
    const uint4 a_v = *reinterpret_cast<const device uint4*>(qs);
    const uint4 b_v = *reinterpret_cast<const device uint4*>(qs + 32);
    const thread uint8_t* a = reinterpret_cast<const thread uint8_t*>(&a_v);
    const thread uint8_t* b = reinterpret_cast<const thread uint8_t*>(&b_v);
#pragma unroll
    for (short j = 0; j < n_pos; j++) {
      dst[j] = T(es[0] * float(a[j] & 0x0F) - em[0]);
      dst[32 + j] = T(es[1] * float(a[j] >> 4) - em[1]);
      dst[64 + j] = T(es[2] * float(b[j] & 0x0F) - em[2]);
      dst[96 + j] = T(es[3] * float(b[j] >> 4) - em[3]);
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short j = 0; j < n_pos; j++) {
        dst[j] = T(0);
        dst[32 + j] = T(0);
        dst[64 + j] = T(0);
        dst[96 + j] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    half_idx += 1;
    if (half_idx == 2) {
      half_idx = 0;
      src += bytes_per_block;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ5_KBlockLoader {
  // Double-buffer safe: qh is read fresh per call (the former qh cache was
  // filled only at sb_base == 0, which replays garbage on the odd-tile DB
  // loader instance; per the q6_k precedent the re-read is free under
  // weight streaming, the cache only added state).
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q5_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_K_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;

  static_assert(BCOLS == 64, "Q5_K NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  MLX_MTL_CONST short bytes_per_thread = n_reads / 2;
  static_assert(n_reads == sub_block_size, "Q5_K NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_sb_base;

  const short thread_idx;
  const short bi;
  const short bj_byte;

  threadgroup T* dst;
  const device uint8_t* src;
  short sb_base;

  KqNaxQ5_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_sb_base(reduction_dim == 0 ? (col_in_block / sub_block_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj_byte((thread_idx % TCOLS) * bytes_per_thread),
        dst(dst_ + bi * dst_ld + bj_byte),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        sb_base(0) {}

  void load_unsafe() const thread {
    static_assert(
        bytes_per_thread == 16,
        "Q5_K NAX vector load assumes bytes_per_thread == 16 (uint4).");

    const short pair_base = (reduction_dim == 1) ? sb_base : fixed_sb_base;

    const float d = float(*(const device half*)(src + KQ_Q5_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q5_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q5_K_SCALES_OFFSET;

    uint8_t sc6_lo, mn6_lo, sc6_hi, mn6_hi;
    kq_get_scale_min_k4(pair_base + 0, scales12, sc6_lo, mn6_lo);
    kq_get_scale_min_k4(pair_base + 1, scales12, sc6_hi, mn6_hi);
    const float eff_scale_lo = d * float(sc6_lo);
    const float eff_min_lo = dmin * float(mn6_lo);
    const float eff_scale_hi = d * float(sc6_hi);
    const float eff_min_hi = dmin * float(mn6_hi);

    const short pair = pair_base / 2;
    const device uint8_t* qs = src + KQ_Q5_K_QS_OFFSET + pair * 32 + bj_byte;
    const device uint8_t* qh = src + KQ_Q5_K_QH_OFFSET + bj_byte;

    const uint4 qs_v = *reinterpret_cast<const device uint4*>(qs);
    const thread uint8_t* qs_b = reinterpret_cast<const thread uint8_t*>(&qs_v);

    const uint4 qh_v = *reinterpret_cast<const device uint4*>(qh);
    const thread uint8_t* qh_b = reinterpret_cast<const thread uint8_t*>(&qh_v);

#pragma unroll
    for (short i = 0; i < bytes_per_thread; i++) {
      const uint8_t b = qs_b[i];
      const uint8_t h = qh_b[i];
      const uint8_t q4_lo = b & 0x0F;
      const uint8_t q4_hi = b >> 4;
      const uint8_t hi_lo = (h >> pair_base) & 1u;
      const uint8_t hi_hi = (h >> (pair_base + 1)) & 1u;
      const uint8_t q5_lo = q4_lo | (hi_lo << 4);
      const uint8_t q5_hi = q4_hi | (hi_hi << 4);
      dst[i] = T(eff_scale_lo * float(q5_lo) - eff_min_lo);
      dst[sub_block_size + i] = T(eff_scale_hi * float(q5_hi) - eff_min_hi);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < bytes_per_thread; i++) {
        dst[i] = T(0);
        dst[sub_block_size + i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      sb_base += 2;
      if (sb_base == sub_blocks_per_block) {
        sb_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// Q5_K on a K tile of 128: one tile is the sub-blocks 4h to 4h + 3 of half
// h, two qs pairs, plus the high bits. Two threads share a row, 16 positions
// l each. A thread reads qs[64h + l] and qs[64h + 32 + l] for the low bits
// and qh[l] once per tile for bits 4h to 4h + 3, where the BK=64 loader
// reads qh[l] on all four tiles of the super-block.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ5_KHalfLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q5_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_K_BLOCK_BYTES;
  static_assert(BCOLS == 128, "Q5_K half loader requires BCOLS == 128.");
  static_assert(reduction_dim == 1, "Q5_K half loader serves qmm_t only.");
  static_assert(BROWS * 2 == tgp_size, "Q5_K half loader: 2 threads per row.");

  MLX_MTL_CONST short TCOLS = 2;
  MLX_MTL_CONST short n_pos = 16;
  // load_unsafe depends on half_idx only.
  MLX_MTL_CONST bool db_safe = true;

  const short thread_idx;
  const short bi;
  const short lj;

  threadgroup T* dst;
  const device uint8_t* src;
  short half_idx;

  KqNaxQ5_KHalfLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        lj((thread_idx % TCOLS) * n_pos),
        dst(dst_ + bi * dst_ld + lj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        half_idx(0) {}

  void load_unsafe() thread {
    const float d = float(*(const device half*)(src + KQ_Q5_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q5_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q5_K_SCALES_OFFSET;
    float es[4], em[4];
#pragma unroll
    for (short q = 0; q < 4; q++) {
      uint8_t sc6, mn6;
      kq_get_scale_min_k4(half_idx * 4 + q, scales12, sc6, mn6);
      es[q] = d * float(sc6);
      em[q] = dmin * float(mn6);
    }
    const device uint8_t* qs = src + KQ_Q5_K_QS_OFFSET + half_idx * 64 + lj;
    const device uint8_t* qh = src + KQ_Q5_K_QH_OFFSET + lj;
    const uint4 a_v = *reinterpret_cast<const device uint4*>(qs);
    const uint4 b_v = *reinterpret_cast<const device uint4*>(qs + 32);
    const uint4 h_v = *reinterpret_cast<const device uint4*>(qh);
    const thread uint8_t* a = reinterpret_cast<const thread uint8_t*>(&a_v);
    const thread uint8_t* b = reinterpret_cast<const thread uint8_t*>(&b_v);
    const thread uint8_t* hb = reinterpret_cast<const thread uint8_t*>(&h_v);
    const short hs = half_idx * 4;
#pragma unroll
    for (short j = 0; j < n_pos; j++) {
      const uint8_t h = hb[j] >> hs;
      const uint8_t q0 = (a[j] & 0x0F) | ((h & 1u) << 4);
      const uint8_t q1 = (a[j] >> 4) | (((h >> 1) & 1u) << 4);
      const uint8_t q2 = (b[j] & 0x0F) | (((h >> 2) & 1u) << 4);
      const uint8_t q3 = (b[j] >> 4) | (((h >> 3) & 1u) << 4);
      dst[j] = T(es[0] * float(q0) - em[0]);
      dst[32 + j] = T(es[1] * float(q1) - em[1]);
      dst[64 + j] = T(es[2] * float(q2) - em[2]);
      dst[96 + j] = T(es[3] * float(q3) - em[3]);
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short j = 0; j < n_pos; j++) {
        dst[j] = T(0);
        dst[32 + j] = T(0);
        dst[64 + j] = T(0);
        dst[96 + j] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    half_idx += 1;
    if (half_idx == 2) {
      half_idx = 0;
      src += bytes_per_block;
    }
  }
};

// Q6_K: 210 bytes per 256-weight super-block. Reversed field order:
//   [ql[128]][qh[64]][int8 scales[16]][fp16 d]

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ6_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q6_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q6_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "Q6_K NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "Q6_K NAX expects n_reads == 32.");

  // Double-buffer safe: load_unsafe is kt-position-generic (no pair-cache;
  // it was removed when the double-buffered loop landed -- the two-instance
  // even/odd tile walk never revisits kt_base+2, and dequant ALU measured
  // free, so the cache only added state).
  MLX_MTL_CONST bool db_safe = true;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxQ6_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() thread {
    const short base = reduction_dim == 1 ? kt_base : fixed_kt_base;
    const short kt = base + (bj / k_tile_size);
    const short half_idx = kt / 4;
    const short quadrant = kt - half_idx * 4;

    const float d = float(*(const device half*)(src + KQ_Q6_K_D_OFFSET));
    const device int8_t* scales =
        (const device int8_t*)(src + KQ_Q6_K_SCALES_OFFSET);

    const device uint8_t* ql_base =
        src + KQ_Q6_K_QL_OFFSET + half_idx * 64 + (quadrant & 1) * 32;
    const device uint8_t* qh_base = src + KQ_Q6_K_QH_OFFSET + half_idx * 32;

    const bool is_high_nibble = (quadrant >= 2);
    const short qh_shift = quadrant * 2;
    const float eff_scale_lo = d * float(scales[kt * 2 + 0]);
    const float eff_scale_hi = d * float(scales[kt * 2 + 1]);

#pragma unroll
    for (short i = 0; i < n_reads; i++) {
      const float eff_scale = (i >= 16) ? eff_scale_hi : eff_scale_lo;
      const uint8_t low4 =
          is_high_nibble ? (ql_base[i] >> 4) : (ql_base[i] & 0x0F);
      const uint8_t high2 = (uint8_t)((qh_base[i] >> qh_shift) & 0x03);
      const int8_t q6 = (int8_t)(low4 | (high2 << 4)) - (int8_t)32;
      dst[i] = T(eff_scale * float(q6));
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// Q6_K on a K tile of 128: one tile is one half of a super-block (64 bytes
// of ql, 32 of qh, 8 scales). Two threads share a row, 16 positions l each.
// A thread reads ql[l], ql[32 + l] and qh[l] once and writes the weights l,
// l + 32, l + 64 and l + 96 of the half. The BK=64 loader reads each of
// these bytes on two tiles. The dequant arithmetic is the same, so the
// weights in Ws are bit-identical.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ6_KHalfLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q6_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q6_K_BLOCK_BYTES;
  static_assert(BCOLS == 128, "Q6_K half loader requires BCOLS == 128.");
  static_assert(reduction_dim == 1, "Q6_K half loader serves qmm_t only.");
  static_assert(BROWS * 2 == tgp_size, "Q6_K half loader: 2 threads per row.");

  MLX_MTL_CONST short TCOLS = 2;
  MLX_MTL_CONST short n_pos = 16;
  // load_unsafe depends on half_idx only.
  MLX_MTL_CONST bool db_safe = true;

  const short thread_idx;
  const short bi;
  const short lj;

  threadgroup T* dst;
  const device uint8_t* src;
  short half_idx;

  KqNaxQ6_KHalfLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        lj((thread_idx % TCOLS) * n_pos),
        dst(dst_ + bi * dst_ld + lj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        half_idx(0) {}

  // Codes of four positions (bytes of c, 0..63) to (code - 32) * e in T,
  // stored in one write. A code or-ed into the mantissa of half 1024 is
  // 1024 + code exactly, so the float product rounds once to T as a
  // per-byte decode would.
  static void store4(threadgroup T* p, uint c, float e) {
    const uint even = c & 0x00FF00FFu;
    const uint odd = (c >> 8) & 0x00FF00FFu;
    const float2 fe =
        float2(as_type<half2>(even | 0x64006400u) - half2(1056.0h));
    const float2 fo =
        float2(as_type<half2>(odd | 0x64006400u) - half2(1056.0h));
    *(threadgroup vec<T, 2>*)p = vec<T, 2>(T(fe.x * e), T(fo.x * e));
    *(threadgroup vec<T, 2>*)(p + 2) = vec<T, 2>(T(fe.y * e), T(fo.y * e));
  }

  // Four positions a word: each 32-bit word of ql and qh bytes gives the
  // 6-bit codes of four positions in each quarter.
  void load_unsafe() thread {
    const float d = float(*(const device half*)(src + KQ_Q6_K_D_OFFSET));
    // Scale 2q + (l >= 16) of the half serves weight 32q + l.
    const device int8_t* scales =
        (const device int8_t*)(src + KQ_Q6_K_SCALES_OFFSET) + half_idx * 8 +
        lj / 16;
    float es[4];
#pragma unroll
    for (short q = 0; q < 4; q++) {
      es[q] = d * float(scales[q * 2]);
    }
    const device uint8_t* qlb = src + KQ_Q6_K_QL_OFFSET + half_idx * 64 + lj;
    const device uint8_t* qhb = src + KQ_Q6_K_QH_OFFSET + half_idx * 32 + lj;
#pragma unroll
    for (short v = 0; v < 4; v++) {
      const uint la = uint(qlb[4 * v]) | (uint(qlb[4 * v + 1]) << 8) |
          (uint(qlb[4 * v + 2]) << 16) | (uint(qlb[4 * v + 3]) << 24);
      const uint lb = uint(qlb[32 + 4 * v]) | (uint(qlb[33 + 4 * v]) << 8) |
          (uint(qlb[34 + 4 * v]) << 16) | (uint(qlb[35 + 4 * v]) << 24);
      const uint h = uint(qhb[4 * v]) | (uint(qhb[4 * v + 1]) << 8) |
          (uint(qhb[4 * v + 2]) << 16) | (uint(qhb[4 * v + 3]) << 24);
      store4(dst + 4 * v, (la & 0x0F0F0F0Fu) | ((h << 4) & 0x30303030u), es[0]);
      store4(
          dst + 32 + 4 * v,
          (lb & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u),
          es[1]);
      store4(
          dst + 64 + 4 * v,
          ((la >> 4) & 0x0F0F0F0Fu) | (h & 0x30303030u),
          es[2]);
      store4(
          dst + 96 + 4 * v,
          ((lb >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u),
          es[3]);
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short j = 0; j < n_pos; j++) {
        dst[j] = T(0);
        dst[32 + j] = T(0);
        dst[64 + j] = T(0);
        dst[96 + j] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    half_idx += 1;
    if (half_idx == 2) {
      half_idx = 0;
      src += bytes_per_block;
    }
  }
};

// Q3_K: 110 bytes per 256-weight super-block.
// [hmask[32]][qs[64]][scales[12]][fp16 d]

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ3_KBlockLoader {
  // Double-buffer safe: kt-position-generic load_unsafe (the former
  // pair-cache + hmask cache replayed on odd kt_base, which reads a
  // never-filled cache on the odd-tile DB loader instance; per the
  // q6_k/q5_k precedent the re-dequant is free under weight streaming).
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q3_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q3_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "Q3_K NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  MLX_MTL_CONST short bytes_per_thread = n_reads / 2;
  static_assert(n_reads == k_tile_size, "Q3_K NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj_byte;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxQ3_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj_byte((thread_idx % TCOLS) * bytes_per_thread),
        dst(dst_ + bi * dst_ld + bj_byte),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    const short base = reduction_dim == 1 ? kt_base : fixed_kt_base;
    const short outer_half = base / 4;
    const short scale_off = (bj_byte >= 16) ? 1 : 0;

    const float d = float(*(const device half*)(src + KQ_Q3_K_D_OFFSET));
    const device uint8_t* qs =
        src + KQ_Q3_K_QS_OFFSET + outer_half * 32 + bj_byte;
    const device uint8_t* hm = src + KQ_Q3_K_HMASK_OFFSET + bj_byte;

    const short kt = base;
    const float es = d *
        float((int)kq_q3_k_unpack_scale(
                  kt * 2 + scale_off, src + KQ_Q3_K_SCALES_OFFSET) -
              32);
    const short shift = (kt & 3) * 2;
    const short hbit = kt;

    const float es_b = d *
        float((int)kq_q3_k_unpack_scale(
                  (kt + 1) * 2 + scale_off, src + KQ_Q3_K_SCALES_OFFSET) -
              32);
    const short shift_b = ((kt + 1) & 3) * 2;
    const short hbit_b = kt + 1;

#pragma unroll
    for (short i = 0; i < bytes_per_thread; i++) {
      const uint8_t q = qs[i];
      const uint8_t h = hm[i];
      const uint8_t q2_a = (q >> shift) & 0x03;
      const uint8_t q2_b = (q >> shift_b) & 0x03;
      const int q3_a = (int)q2_a - (((h >> hbit) & 1) ? 0 : 4);
      const int q3_b = (int)q2_b - (((h >> hbit_b) & 1) ? 0 : 4);
      dst[i] = T(es * float(q3_a));
      dst[k_tile_size + i] = T(es_b * float(q3_b));
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < bytes_per_thread; i++) {
        dst[i] = T(0);
        dst[k_tile_size + i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// Q3_K on a K tile of 128: one tile is one half of a super-block (32 bytes
// of qs, the 32 hmask bytes, 8 scales). Two threads share a row, 16
// positions l each. A thread reads qs[32h + l] and hmask[l] once and writes
// the weights l, l + 32, l + 64 and l + 96 of the half. The BK=64 loader
// reads each qs byte on two tiles and each hmask byte on four.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ3_KHalfLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q3_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q3_K_BLOCK_BYTES;
  static_assert(BCOLS == 128, "Q3_K half loader requires BCOLS == 128.");
  static_assert(reduction_dim == 1, "Q3_K half loader serves qmm_t only.");
  static_assert(BROWS * 2 == tgp_size, "Q3_K half loader: 2 threads per row.");

  MLX_MTL_CONST short TCOLS = 2;
  MLX_MTL_CONST short n_pos = 16;
  // load_unsafe depends on half_idx only.
  MLX_MTL_CONST bool db_safe = true;

  const short thread_idx;
  const short bi;
  const short lj;

  threadgroup T* dst;
  const device uint8_t* src;
  short half_idx;

  KqNaxQ3_KHalfLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        lj((thread_idx % TCOLS) * n_pos),
        dst(dst_ + bi * dst_ld + lj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        half_idx(0) {}

  void load_unsafe() thread {
    const float d = float(*(const device half*)(src + KQ_Q3_K_D_OFFSET));
    // Scale 2kt + (l >= 16) serves weight 32kt + l.
    const short scale_off = lj / 16;
    float es[4];
#pragma unroll
    for (short q = 0; q < 4; q++) {
      const short kt = half_idx * 4 + q;
      es[q] = d *
          float((int)kq_q3_k_unpack_scale(
                    kt * 2 + scale_off, src + KQ_Q3_K_SCALES_OFFSET) -
                32);
    }
    const device uint8_t* qs = src + KQ_Q3_K_QS_OFFSET + half_idx * 32 + lj;
    const device uint8_t* hm = src + KQ_Q3_K_HMASK_OFFSET + lj;
    uint8_t qb[n_pos], hb[n_pos];
#pragma unroll
    for (short j = 0; j < n_pos; j++) {
      qb[j] = qs[j];
      hb[j] = hm[j];
    }
    const short hs = half_idx * 4;
#pragma unroll
    for (short j = 0; j < n_pos; j++) {
      const uint8_t q = qb[j];
      const uint8_t h = hb[j] >> hs;
#pragma unroll
      for (short p = 0; p < 4; p++) {
        const uint8_t q2 = (q >> (p * 2)) & 0x03;
        const int q3 = (int)q2 - (((h >> p) & 1) ? 0 : 4);
        dst[p * 32 + j] = T(es[p] * float(q3));
      }
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short j = 0; j < n_pos; j++) {
        dst[j] = T(0);
        dst[32 + j] = T(0);
        dst[64 + j] = T(0);
        dst[96 + j] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    half_idx += 1;
    if (half_idx == 2) {
      half_idx = 0;
      src += bytes_per_block;
    }
  }
};

// Q2_K: 84 bytes per 256-weight super-block. [scales[16]][qs[64]][fp16 d][fp16
// dmin]

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxQ2_KBlockLoader {
  // Double-buffer safe: kt-position-generic load_unsafe (former pair-cache
  // deleted, same treatment as q3_k).
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_Q2_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q2_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "Q2_K NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  MLX_MTL_CONST short bytes_per_thread = n_reads / 2;
  static_assert(n_reads == k_tile_size, "Q2_K NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj_byte;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxQ2_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj_byte((thread_idx % TCOLS) * bytes_per_thread),
        dst(dst_ + bi * dst_ld + bj_byte),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    const short base = reduction_dim == 1 ? kt_base : fixed_kt_base;
    const short outer_half = base / 4;
    const short scale_off = (bj_byte >= 16) ? 1 : 0;

    const float d = float(*(const device half*)(src + KQ_Q2_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q2_K_DMIN_OFFSET));
    const device uint8_t* qs =
        src + KQ_Q2_K_QS_OFFSET + outer_half * 32 + bj_byte;

    static_assert(
        bytes_per_thread == 16,
        "Q2_K NAX vector load assumes bytes_per_thread == 16.");
    uint8_t qs_b[bytes_per_thread];
#pragma unroll
    for (short v = 0; v < bytes_per_thread / 4; v++) {
      const uint qs_v = *reinterpret_cast<const device uint*>(qs + v * 4);
      *reinterpret_cast<thread uint*>(&qs_b[v * 4]) = qs_v;
    }

    const short kt = base;
    const uint8_t sc_a = src[KQ_Q2_K_SCALES_OFFSET + kt * 2 + scale_off];
    const uint8_t sc_b = src[KQ_Q2_K_SCALES_OFFSET + (kt + 1) * 2 + scale_off];
    const float es_a = d * float(sc_a & 0x0F);
    const float em_a = dmin * float(sc_a >> 4);
    const float es_b = d * float(sc_b & 0x0F);
    const float em_b = dmin * float(sc_b >> 4);
    const short shift_a = (kt & 3) * 2;
    const short shift_b = ((kt + 1) & 3) * 2;

#pragma unroll
    for (short v = 0; v < bytes_per_thread / 4; v++) {
      float4 fa, fb;
#pragma unroll
      for (short k = 0; k < 4; k++) {
        const uint8_t q = qs_b[4 * v + k];
        fa[k] = es_a * float((q >> shift_a) & 0x03) - em_a;
        fb[k] = es_b * float((q >> shift_b) & 0x03) - em_b;
      }
      *(threadgroup vec<T, 4>*)(dst + 4 * v) = vec<T, 4>(fa);
      *(threadgroup vec<T, 4>*)(dst + k_tile_size + 4 * v) = vec<T, 4>(fb);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < bytes_per_thread; i++) {
        dst[i] = T(0);
        dst[k_tile_size + i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// OS 1 gives qmm_t_nax and gather_qmm_t_nax the output scale
// (kq_out_scale.h).
#define KQ_NAX_DEFINE_KERNELS(codec, GROUP_CONST, bits_val, LOADER) \
  KQ_NAX_DEFINE_KERNELS_OS(codec, GROUP_CONST, bits_val, LOADER, 0)

#define KQ_NAX_DEFINE_KERNELS_OS(codec, GROUP_CONST, bits_val, LOADER, OS)    \
  template <                                                                  \
      typename T,                                                             \
      int group_size,                                                         \
      int bits,                                                               \
      bool aligned_N,                                                         \
      bool batched,                                                           \
      int BM,                                                                 \
      int BN,                                                                 \
      int WM,                                                                 \
      int WN,                                                                 \
      bool use_db = false>                                                    \
  [[kernel]] void kq_##codec##_qmm_t_nax(                                     \
      const device uint8_t* w,                                                \
      const device uint8_t* /* scales */,                                     \
      const device T* x,                                                      \
      device T* y,                                                            \
      const constant int& K,                                                  \
      const constant int& N,                                                  \
      const constant int& M,                                                  \
      const constant int& x_batch_ndims,                                      \
      const constant int* x_shape,                                            \
      const constant int64_t* x_strides,                                      \
      const constant int& w_batch_ndims,                                      \
      const constant int* w_shape,                                            \
      const constant int64_t* w_strides,                                      \
      const constant int64_t* /* s_strides */,                                \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint3 tgp_grid [[threadgroups_per_grid]],                               \
      uint lid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {           \
    static_assert(                                                            \
        group_size == GROUP_CONST,                                            \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);              \
    static_assert(                                                            \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);     \
    tid = kq_swizzle_tid(tid, tgp_grid, N, BN);                               \
    if (int(tid.y) * BM >= M) {                                               \
      return;                                                                 \
    }                                                                         \
    constexpr int BK = 64;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                          \
    using LoaderW = LOADER<                                                   \
        T,                                                                    \
        BN,                                                                   \
        BK,                                                                   \
        BK_padded,                                                            \
        /*reduction_dim=*/1,                                                  \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                    \
    static_assert(                                                            \
        !use_db || LoaderW::db_safe, "use_db requires a db_safe loader");     \
    constexpr int kWsBufs =                                                   \
        (LoaderW::db_safe && (BM == 32 || use_db)) ? 2 : 1;                   \
    threadgroup T Ws[kWsBufs * BN * BK_padded];                               \
    using LutTraits = KqNaxLutTraits<LoaderW>;                                \
    constexpr bool kUseTgLut = (BM >= 128) && (LutTraits::kEntries > 0);      \
    threadgroup                                                               \
        typename LutTraits::EntryT tg_lut[kUseTgLut ? LutTraits::kAlloc : 1]; \
    if constexpr (batched) {                                                  \
      kq_adjust_matrix_offsets<T>(                                            \
          x,                                                                  \
          w,                                                                  \
          y,                                                                  \
          M * N,                                                              \
          x_batch_ndims,                                                      \
          x_shape,                                                            \
          x_strides,                                                          \
          w_batch_ndims,                                                      \
          w_shape,                                                            \
          w_strides,                                                          \
          tid);                                                               \
    }                                                                         \
    kq_qmm_t_nax_tgp_impl<                                                    \
        T,                                                                    \
        LoaderW,                                                              \
        aligned_N,                                                            \
        BM,                                                                   \
        BK,                                                                   \
        BN,                                                                   \
        WM,                                                                   \
        WN,                                                                   \
        kWsBufs == 2,                                                         \
        false,                                                                \
        T,                                                                    \
        OS,                                                                   \
        kUseTgLut>(                                                           \
        w,                                                                    \
        x,                                                                    \
        y,                                                                    \
        Ws,                                                                   \
        K,                                                                    \
        N,                                                                    \
        M,                                                                    \
        tid,                                                                  \
        lid,                                                                  \
        simd_gid,                                                             \
        simd_lid,                                                             \
        -1,                                                                   \
        KQ_OS_PTR_OR_NULL_##OS,                                               \
        kUseTgLut ? tg_lut : nullptr);                                        \
  }                                                                           \
                                                                              \
  template <typename T, int group_size, int bits, bool batched>               \
  [[kernel]] void kq_##codec##_qmm_n_nax(                                     \
      const device uint8_t* w,                                                \
      const device uint8_t* /* scales */,                                     \
      const device T* x,                                                      \
      device T* y,                                                            \
      const constant int& K,                                                  \
      const constant int& N,                                                  \
      const constant int& M,                                                  \
      const constant int& x_batch_ndims,                                      \
      const constant int* x_shape,                                            \
      const constant int64_t* x_strides,                                      \
      const constant int& w_batch_ndims,                                      \
      const constant int* w_shape,                                            \
      const constant int64_t* w_strides,                                      \
      const constant int64_t* /* s_strides */,                                \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint lid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    static_assert(                                                            \
        group_size == GROUP_CONST,                                            \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);              \
    static_assert(                                                            \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);     \
    constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;                  \
    constexpr int BN_padded = (BN + 16 / sizeof(T));                          \
    threadgroup T Ws[BK * BN_padded];                                         \
    if constexpr (batched) {                                                  \
      kq_adjust_matrix_offsets<T>(                                            \
          x,                                                                  \
          w,                                                                  \
          y,                                                                  \
          M * N,                                                              \
          x_batch_ndims,                                                      \
          x_shape,                                                            \
          x_strides,                                                          \
          w_batch_ndims,                                                      \
          w_shape,                                                            \
          w_strides,                                                          \
          tid);                                                               \
    }                                                                         \
    using LoaderW = LOADER<                                                   \
        T,                                                                    \
        BK,                                                                   \
        BN,                                                                   \
        BN_padded,                                                            \
        /*reduction_dim=*/0,                                                  \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                    \
    kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(                    \
        w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);                  \
  }                                                                           \
                                                                              \
  template <                                                                  \
      typename T,                                                             \
      int group_size,                                                         \
      int bits,                                                               \
      bool aligned_N,                                                         \
      int BM,                                                                 \
      int BN,                                                                 \
      int WM,                                                                 \
      int WN>                                                                 \
  [[kernel]] void kq_##codec##_gather_qmm_t_nax(                              \
      const device uint8_t* w,                                                \
      const device uint8_t* /* scales */,                                     \
      const device T* x,                                                      \
      const device uint32_t* lhs_indices,                                     \
      const device uint32_t* rhs_indices,                                     \
      device T* y,                                                            \
      const constant int& K,                                                  \
      const constant int& N,                                                  \
      const constant int& M,                                                  \
      const constant int& x_batch_ndims,                                      \
      const constant int* x_shape,                                            \
      const constant int64_t* x_strides,                                      \
      const constant int& w_batch_ndims,                                      \
      const constant int* w_shape,                                            \
      const constant int64_t* w_strides,                                      \
      const constant int64_t* /* s_strides */,                                \
      const constant int& batch_ndims,                                        \
      const constant int* batch_shape,                                        \
      const constant int64_t* lhs_strides,                                    \
      const constant int64_t* rhs_strides,                                    \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint lid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {           \
    static_assert(                                                            \
        group_size == GROUP_CONST,                                            \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);              \
    static_assert(                                                            \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);     \
    constexpr int BK = 64;                                                    \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                          \
    using LoaderW = LOADER<                                                   \
        T,                                                                    \
        BN,                                                                   \
        BK,                                                                   \
        BK_padded,                                                            \
        /*reduction_dim=*/1,                                                  \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                    \
    constexpr int kWsBufs = (LoaderW::db_safe && BM == 32) ? 2 : 1;           \
    threadgroup T Ws[kWsBufs * BN * BK_padded];                               \
    const uint32_t kq_e = kq_adjust_matrix_offsets<T>(                        \
        x,                                                                    \
        w,                                                                    \
        lhs_indices,                                                          \
        rhs_indices,                                                          \
        y,                                                                    \
        M * N,                                                                \
        batch_ndims,                                                          \
        batch_shape,                                                          \
        lhs_strides,                                                          \
        rhs_strides,                                                          \
        x_batch_ndims,                                                        \
        x_shape,                                                              \
        x_strides,                                                            \
        w_batch_ndims,                                                        \
        w_shape,                                                              \
        w_strides,                                                            \
        tid);                                                                 \
    (void)kq_e;                                                               \
    kq_qmm_t_nax_tgp_impl<                                                    \
        T,                                                                    \
        LoaderW,                                                              \
        aligned_N,                                                            \
        BM,                                                                   \
        BK,                                                                   \
        BN,                                                                   \
        WM,                                                                   \
        WN,                                                                   \
        kWsBufs == 2,                                                         \
        false,                                                                \
        T,                                                                    \
        OS>(                                                                  \
        w,                                                                    \
        x,                                                                    \
        y,                                                                    \
        Ws,                                                                   \
        K,                                                                    \
        N,                                                                    \
        M,                                                                    \
        tid,                                                                  \
        lid,                                                                  \
        simd_gid,                                                             \
        simd_lid,                                                             \
        -1 KQ_OS_AT_##OS(kq_e, N));                                           \
  }                                                                           \
                                                                              \
  template <typename T, int group_size, int bits>                             \
  [[kernel]] void kq_##codec##_gather_qmm_n_nax(                              \
      const device uint8_t* w,                                                \
      const device uint8_t* /* scales */,                                     \
      const device T* x,                                                      \
      const device uint32_t* lhs_indices,                                     \
      const device uint32_t* rhs_indices,                                     \
      device T* y,                                                            \
      const constant int& K,                                                  \
      const constant int& N,                                                  \
      const constant int& M,                                                  \
      const constant int& x_batch_ndims,                                      \
      const constant int* x_shape,                                            \
      const constant int64_t* x_strides,                                      \
      const constant int& w_batch_ndims,                                      \
      const constant int* w_shape,                                            \
      const constant int64_t* w_strides,                                      \
      const constant int64_t* /* s_strides */,                                \
      const constant int& batch_ndims,                                        \
      const constant int* batch_shape,                                        \
      const constant int64_t* lhs_strides,                                    \
      const constant int64_t* rhs_strides,                                    \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint lid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    static_assert(                                                            \
        group_size == GROUP_CONST,                                            \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);              \
    static_assert(                                                            \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);     \
    constexpr int BM = 64, BK = 64, BN = 64, WM = 2, WN = 2;                  \
    constexpr int BN_padded = (BN + 16 / sizeof(T));                          \
    threadgroup T Ws[BK * BN_padded];                                         \
    kq_adjust_matrix_offsets<T>(                                              \
        x,                                                                    \
        w,                                                                    \
        lhs_indices,                                                          \
        rhs_indices,                                                          \
        y,                                                                    \
        M * N,                                                                \
        batch_ndims,                                                          \
        batch_shape,                                                          \
        lhs_strides,                                                          \
        rhs_strides,                                                          \
        x_batch_ndims,                                                        \
        x_shape,                                                              \
        x_strides,                                                            \
        w_batch_ndims,                                                        \
        w_shape,                                                              \
        w_strides,                                                            \
        tid);                                                                 \
    using LoaderW = LOADER<                                                   \
        T,                                                                    \
        BK,                                                                   \
        BN,                                                                   \
        BN_padded,                                                            \
        /*reduction_dim=*/0,                                                  \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                    \
    kq_qmm_n_nax_tgp_impl<T, LoaderW, BM, BK, BN, WM, WN>(                    \
        w, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);                  \
  }

// ---- IQ-codec NAX block loaders (load-only; ALU dequant re-tiled to BK=64)
// ---- iq4_nl (32-weight group): structurally KqNaxQ4_0BlockLoader with the
// non-linear kvalues_iq4nl codebook replacing the linear (x-8) dequant. Same
// 18-byte block (fp16 d @0, packed nibbles @2) and interleaved-nibble layout
// (weight j<16 -> qs[j]&0xF, weight 16+i -> qs[i]>>4).
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq4_nlBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ4_NL_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ4_NL_BLOCK_BYTES;

  static_assert(
      BCOLS % weights_per_block == 0,
      "IQ4_NL NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "IQ4_NL NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxIq4_nlBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const float d = float(*(const device half*)block_addr);
    const device uint8_t* qs = block_addr + KQ_IQ4_NL_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // One whole block per thread (within == 0): 8 aligned ushorts (qs
      // sits at +2 of an 18-byte block) replace 32 single-byte loads.
      const device ushort* qs16 = (const device ushort*)qs;
#pragma unroll
      for (short s = 0; s < 8; s++) {
        const ushort v = qs16[s];
        dst[2 * s + 0] = T(d * float(kvalues_iq4nl[v & 0x000Fu]));
        dst[2 * s + 1] = T(d * float(kvalues_iq4nl[(v >> 8) & 0x000Fu]));
        dst[2 * s + 16] = T(d * float(kvalues_iq4nl[(v >> 4) & 0x000Fu]));
        dst[2 * s + 17] = T(d * float(kvalues_iq4nl[v >> 12]));
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const int x = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        dst[i] = T(d * float(kvalues_iq4nl[x]));
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

// mxfp4 (32-weight block): KqNaxIq4_nlBlockLoader with the E8M0 scale byte
// for the fp16 d and the E2M1 decode for kvalues_iq4nl. qs sits at +1 of a
// 17-byte block, so the whole-block path reads eight aligned ushorts: from qs
// when it is even, else from the block start (the scale and codes 0-14) and
// code 15 as a byte. Code byte j holds weight j and weight j + 16.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxMxfp4BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_MXFP4_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_MXFP4_BLOCK_BYTES;

  static_assert(
      BCOLS % weights_per_block == 0,
      "MXFP4 NAX loader requires BCOLS to be a multiple of 32.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(
      n_reads <= weights_per_block,
      "MXFP4 NAX loader: n_reads must not exceed 32 (one block per thread).");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqNaxMxfp4BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int /* col_in_block */ = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? (BCOLS / weights_per_block) * bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const short block_idx = bj / weights_per_block;
    const short within = bj % weights_per_block;
    const device uint8_t* block_addr = src + block_idx * bytes_per_block;
    const device uint8_t* qs = block_addr + KQ_MXFP4_QS_OFFSET;
    if constexpr (n_reads == weights_per_block) {
      // Every other 17-byte block has qs at an even address: there qs is 8
      // aligned ushorts. Elsewhere the block's first 16 bytes are, and qs
      // byte 15 is read alone.
      uint8_t q[16];
      uint8_t e;
      if ((reinterpret_cast<uintptr_t>(qs) & 1) == 0) {
        const device ushort* p = (const device ushort*)qs;
        e = block_addr[0];
#pragma unroll
        for (short s = 0; s < 8; s++) {
          const ushort v = p[s];
          q[2 * s] = uint8_t(v);
          q[2 * s + 1] = uint8_t(v >> 8);
        }
      } else {
        const device ushort* p = (const device ushort*)block_addr;
        const ushort v0 = p[0];
        e = uint8_t(v0);
        q[0] = uint8_t(v0 >> 8);
#pragma unroll
        for (short s = 1; s < 8; s++) {
          const ushort v = p[s];
          q[2 * s - 1] = uint8_t(v);
          q[2 * s] = uint8_t(v >> 8);
        }
        q[15] = qs[15];
      }
      const float d = kq_fp_e8m0_scale(e);
#pragma unroll
      for (short j = 0; j < 16; j += 4) {
        const uint w0 = uint(q[j]) | (uint(q[j + 1]) << 16);
        const uint w1 = uint(q[j + 2]) | (uint(q[j + 3]) << 16);
        const float2 lo0 = kq_fp_e2m1_pair(w0);
        const float2 lo1 = kq_fp_e2m1_pair(w1);
        const float2 hi0 = kq_fp_e2m1_pair(w0 >> 4);
        const float2 hi1 = kq_fp_e2m1_pair(w1 >> 4);
        *(threadgroup vec<T, 4>*)(dst + j) =
            vec<T, 4>(float4(lo0.x, lo0.y, lo1.x, lo1.y) * d);
        *(threadgroup vec<T, 4>*)(dst + j + 16) =
            vec<T, 4>(float4(hi0.x, hi0.y, hi1.x, hi1.y) * d);
      }
    } else {
      const float d = kq_fp_e8m0_scale(block_addr[0]);
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const int j = within + i;
        const int x = (j < 16) ? (qs[j] & 0x0Fu) : (qs[j - 16] >> 4);
        dst[i] = T(d * kq_fp_e2m1_value(uint(x)));
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    src += tile_stride;
  }
};

// Superblock IQ NAX loaders. All eight model on KqNaxQ6_KBlockLoader: a 64-wide
// K-tile spans two 32-weight sub-blocks (BCOLS==64, n_reads==32, bj in {0,32}),
// the thread owns one whole sub-block selected by sb = base + bj/32, and next()
// strides two sub-blocks. The Q6_K pair-cache is dropped (correctness first;
// the redundant superblock-header read is an N5 profiling concern). The
// per-weight dequant body is a verbatim transcription of the validated ALU
// KqIq*BlockLoader (kq_quantized.h) with the within-sub-block index p == i.
// Grid/sign tables come in via kq_quantized.h.

// iq4_xs: superblock nibble decode (kvalues_iq4nl), 6-bit per-sub-block scale.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq4_xsBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ4_XS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ4_XS_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq4_xs NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq4_xs NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq4_xsBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const uint16_t scales_h = uint16_t(src[2]) | (uint16_t(src[3]) << 8);
    const device uint8_t* scales_l = src + KQ_IQ4_XS_SCALESL_OFFSET;
    const int ls = ((scales_l[sb / 2] >> (4 * (sb & 1))) & 0xf) |
        (((scales_h >> (2 * sb)) & 3) << 4);
    const float dl = d * float(ls - 32);
    // A byte holds two weights of the sub-block. The low nibble gives
    // weight b and the high nibble gives weight b + 16. Read the 16 quant
    // bytes with two uint2 loads and use both nibbles, instead of one byte
    // load per weight that drops a nibble. The quants of sub-block sb start
    // at byte 8 + 16 * sb of a 136-byte block. Both terms divide by 8, so
    // the uint2 loads are aligned.
    const device uint2* qw = reinterpret_cast<const device uint2*>(
        src + KQ_IQ4_XS_QS_OFFSET + sb * 16);
    const uint2 q01 = qw[0];
    const uint2 q23 = qw[1];
    const uint qword[4] = {q01.x, q01.y, q23.x, q23.y};
#pragma unroll
    for (short v = 0; v < 4; v++) {
      const uint q = qword[v];
      float4 lo, hi;
#pragma unroll
      for (short k = 0; k < 4; k++) {
        const uint b = (q >> (8 * k)) & 0xFFu;
        lo[k] = dl * float(kvalues_iq4nl[b & 0x0Fu]);
        hi[k] = dl * float(kvalues_iq4nl[b >> 4]);
      }
      *(threadgroup vec<T, 4>*)(dst + 4 * v) = vec<T, 4>(lo);
      *(threadgroup vec<T, 4>*)(dst + 16 + 4 * v) = vec<T, 4>(hi);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// iq3_xxs: sign folded into the grid bytes, as the iq2_xs loader.
// Byte j is 0xFF where bit j of 4-bit b is set, else 0. Replaces constant-
// table sign lookups with 32-bit ALU in the IQ2/IQ3 NAX block loaders.
inline uint kq_nax_sign4_mask(uint b) {
  return ((b * 0x00204081u) & 0x01010101u) * 0xFFu;
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq3_xxsBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ3_XXS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ3_XXS_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq3_xxs NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq3_xxs NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq3_xxsBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  template <typename GridPtr>
  void load_unsafe_from(GridPtr grid) const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ3_XXS_QS_OFFSET + sb * 8);
    const device uint16_t* gas16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ3_XXS_GAS_OFFSET + sb * 4);
    const uint aux32 = uint(gas16[0]) | (uint(gas16[1]) << 16);
    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint qpair = uint(qs16[l]);
      const uint g0 = grid[qpair & 0xFFu];
      const uint g1 = grid[qpair >> 8];
      const uint i7 = (aux32 >> (7 * l)) & 127u;
      const uint sg = i7 | ((popcount(i7) & 1u) << 7);
      const uint m0 = kq_nax_sign4_mask(sg & 0xFu);
      const uint m1 = kq_nax_sign4_mask(sg >> 4);
      const uint s0 = (g0 ^ m0) + (m0 & 0x01010101u);
      const uint s1 = (g1 ^ m1) + (m1 & 0x01010101u);
      *(threadgroup vec<T, 4>*)(dst + l * 8) =
          vec<T, 4>(float4(as_type<char4>(s0)) * db);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) =
          vec<T, 4>(float4(as_type<char4>(s1)) * db);
    }
  }

  void load_unsafe() const thread {
    load_unsafe_from(iq3xxs_grid);
  }

  void load_unsafe(const threadgroup uint* lut) const thread {
    load_unsafe_from(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void load_safe(short2 src_tile_dim, const threadgroup uint* lut)
      const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe(lut);
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxLutTraits<
    KqNaxIq3_xxsBlockLoader<T, BROWS, BCOLS, dst_ld, reduction_dim, tgp_size>> {
  MLX_MTL_CONST int kEntries = 256;
  MLX_MTL_CONST int kAlloc = 256;
  using EntryT = uint;
  static METAL_FUNC void load(threadgroup uint* dst, uint tid, uint nt) {
    for (uint i = tid; i < 256u; i += nt) {
      dst[i] = iq3xxs_grid[i];
    }
  }
};

// iq3_s: 3-bit grid (iq3s_grid) with qh high bit + per-byte signs.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq3_sBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ3_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ3_S_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq3_s NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq3_s NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq3_sBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  template <typename GridPtr>
  void load_unsafe_from(GridPtr grid) const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint8_t* scales = src + KQ_IQ3_S_SCALES_OFFSET;
    const float db =
        d * float(1 + 2 * ((scales[sb / 2] >> (4 * (sb & 1))) & 0xf));
    const uint qh = src[KQ_IQ3_S_QH_OFFSET + sb];
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ3_S_QS_OFFSET + sb * 8);
    const device uint16_t* sg16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ3_S_SIGNS_OFFSET + sb * 4);
    const uint sg32 = uint(sg16[0]) | (uint(sg16[1]) << 16);
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint qpair = uint(qs16[l]);
      const uint idx0 = (qpair & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
      const uint idx1 = (qpair >> 8) | ((qh << (7 - 2 * l)) & 256u);
      const uint g0 = grid[idx0];
      const uint g1 = grid[idx1];
      const uint sgb = (sg32 >> (8 * l)) & 0xFFu;
      const uint m0 = kq_nax_sign4_mask(sgb & 0xFu);
      const uint m1 = kq_nax_sign4_mask(sgb >> 4);
      const uint s0 = (g0 ^ m0) + (m0 & 0x01010101u);
      const uint s1 = (g1 ^ m1) + (m1 & 0x01010101u);
      *(threadgroup vec<T, 4>*)(dst + l * 8) =
          vec<T, 4>(float4(as_type<char4>(s0)) * db);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) =
          vec<T, 4>(float4(as_type<char4>(s1)) * db);
    }
  }

  void load_unsafe() const thread {
    load_unsafe_from(iq3s_grid);
  }

  void load_unsafe(const threadgroup uint* lut) const thread {
    load_unsafe_from(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void load_safe(short2 src_tile_dim, const threadgroup uint* lut)
      const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe(lut);
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxLutTraits<
    KqNaxIq3_sBlockLoader<T, BROWS, BCOLS, dst_ld, reduction_dim, tgp_size>> {
  MLX_MTL_CONST int kEntries = 512;
  MLX_MTL_CONST int kAlloc = 512;
  using EntryT = uint;
  static METAL_FUNC void load(threadgroup uint* dst, uint tid, uint nt) {
    for (uint i = tid; i < 512u; i += nt) {
      dst[i] = iq3s_grid[i];
    }
  }
};

// iq2_xxs: 2-bit grid (iq2xxs_grid uint64) + ksigns, signbits-packed scale.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq2_xxsBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_XXS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_XXS_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq2_xxs NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq2_xxs NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq2_xxsBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  template <typename GridPtr>
  void load_unsafe_from(GridPtr grid) const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ2_XXS_QS_OFFSET + sb * 8);
    const uint q32 = uint(qs16[0]) | (uint(qs16[1]) << 16);
    const uint32_t signbits = uint32_t(qs16[2]) | (uint32_t(qs16[3]) << 16);
    const float db = d * (0.5f + float(signbits >> 28)) * 0.25f;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint64_t g = grid[(q32 >> (8 * l)) & 0xFFu];
      const uint i7 = (signbits >> (7 * l)) & 127u;
      const uint sg = i7 | ((popcount(i7) & 1u) << 7);
      const uint m0 = kq_nax_sign4_mask(sg & 0xFu);
      const uint m1 = kq_nax_sign4_mask(sg >> 4);
      const uint s0 = (uint(g) ^ m0) + (m0 & 0x01010101u);
      const uint s1 = (uint(g >> 32) ^ m1) + (m1 & 0x01010101u);
      *(threadgroup vec<T, 4>*)(dst + l * 8) =
          vec<T, 4>(float4(as_type<char4>(s0)) * db);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) =
          vec<T, 4>(float4(as_type<char4>(s1)) * db);
    }
  }

  void load_unsafe() const thread {
    load_unsafe_from(iq2xxs_grid);
  }

  void load_unsafe(const threadgroup uint64_t* lut) const thread {
    load_unsafe_from(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void load_safe(short2 src_tile_dim, const threadgroup uint64_t* lut)
      const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe(lut);
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxLutTraits<
    KqNaxIq2_xxsBlockLoader<T, BROWS, BCOLS, dst_ld, reduction_dim, tgp_size>> {
  MLX_MTL_CONST int kEntries = 256;
  MLX_MTL_CONST int kAlloc = 256;
  using EntryT = uint64_t;
  static METAL_FUNC void load(threadgroup uint64_t* dst, uint tid, uint nt) {
    for (uint i = tid; i < 256u; i += nt) {
      dst[i] = iq2xxs_grid[i];
    }
  }
};

// iq2_xs: sign folded into the grid bytes (one table load per 8 weights,
// then a sign-extending byte extract per weight).
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq2_xsBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_XS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_XS_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq2_xs NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq2_xs NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq2_xsBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  template <typename GridPtr>
  void load_unsafe_from(GridPtr grid) const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ2_XS_QS_OFFSET + sb * 8);
    const uint8_t sc = src[KQ_IQ2_XS_SCALES_OFFSET + sb];
    const float dbl = d * (0.5f + float(sc & 0xf)) * 0.25f;
    const float dbh = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint q = uint(qs16[l]);
      const uint64_t g = grid[q & 511u];
      const uint i7 = q >> 9;
      const uint sg = i7 | ((popcount(i7) & 1u) << 7);
      const uint m0 = kq_nax_sign4_mask(sg & 0xFu);
      const uint m1 = kq_nax_sign4_mask(sg >> 4);
      const uint s0 = (uint(g) ^ m0) + (m0 & 0x01010101u);
      const uint s1 = (uint(g >> 32) ^ m1) + (m1 & 0x01010101u);
      const float db = (l < 2) ? dbl : dbh;
      *(threadgroup vec<T, 4>*)(dst + l * 8) =
          vec<T, 4>(float4(as_type<char4>(s0)) * db);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) =
          vec<T, 4>(float4(as_type<char4>(s1)) * db);
    }
  }

  void load_unsafe() const thread {
    load_unsafe_from(iq2xs_grid);
  }

  void load_unsafe(const threadgroup uint64_t* lut) const thread {
    load_unsafe_from(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void load_safe(short2 src_tile_dim, const threadgroup uint64_t* lut)
      const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe(lut);
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxLutTraits<
    KqNaxIq2_xsBlockLoader<T, BROWS, BCOLS, dst_ld, reduction_dim, tgp_size>> {
  MLX_MTL_CONST int kEntries = 512;
  MLX_MTL_CONST int kAlloc = 512;
  using EntryT = uint64_t;
  static METAL_FUNC void load(threadgroup uint64_t* dst, uint tid, uint nt) {
    for (uint i = tid; i < 512u; i += nt) {
      dst[i] = iq2xs_grid[i];
    }
  }
};

// iq2_s: 2-bit grid (iq2s_grid) with qh high bits + per-byte signs, nibble sc.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq2_sBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_S_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq2_s NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq2_s NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq2_sBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  template <typename GridPtr>
  void load_unsafe_from(GridPtr grid) const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ2_S_QS_OFFSET + sb * 4);
    const device uint16_t* sg16 = reinterpret_cast<const device uint16_t*>(
        src + KQ_IQ2_S_SIGNS_OFFSET + sb * 4);
    const uint q32 = uint(qs16[0]) | (uint(qs16[1]) << 16);
    const uint sg32 = uint(sg16[0]) | (uint(sg16[1]) << 16);
    const uint qh = src[KQ_IQ2_S_QH_OFFSET + sb];
    const uint8_t sc = src[KQ_IQ2_S_SCALES_OFFSET + sb];
    const float dbl = d * (0.5f + float(sc & 0xf)) * 0.25f;
    const float dbh = d * (0.5f + float(sc >> 4)) * 0.25f;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint idx =
          ((q32 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
      const uint64_t g = grid[idx];
      const uint sgb = (sg32 >> (8 * l)) & 0xFFu;
      const uint m0 = kq_nax_sign4_mask(sgb & 0xFu);
      const uint m1 = kq_nax_sign4_mask(sgb >> 4);
      const uint s0 = (uint(g) ^ m0) + (m0 & 0x01010101u);
      const uint s1 = (uint(g >> 32) ^ m1) + (m1 & 0x01010101u);
      const float db = (l < 2) ? dbl : dbh;
      *(threadgroup vec<T, 4>*)(dst + l * 8) =
          vec<T, 4>(float4(as_type<char4>(s0)) * db);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) =
          vec<T, 4>(float4(as_type<char4>(s1)) * db);
    }
  }

  void load_unsafe() const thread {
    load_unsafe_from(iq2s_grid);
  }

  void load_unsafe(const threadgroup uint64_t* lut) const thread {
    load_unsafe_from(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void load_safe(short2 src_tile_dim, const threadgroup uint64_t* lut)
      const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe(lut);
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxLutTraits<
    KqNaxIq2_sBlockLoader<T, BROWS, BCOLS, dst_ld, reduction_dim, tgp_size>> {
  MLX_MTL_CONST int kEntries = 1024;
  MLX_MTL_CONST int kAlloc = 1024;
  using EntryT = uint64_t;
  static METAL_FUNC void load(threadgroup uint64_t* dst, uint tid, uint nt) {
    for (uint i = tid; i < 1024u; i += nt) {
      dst[i] = iq2s_grid[i];
    }
  }
};

// iq1_s: 1-bit grid (iq1s_grid) with qh-derived scale + per-block delta sign.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq1_sBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ1_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ1_S_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq1_s NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq1_s NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq1_sBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const float d = float(*(const device half*)src);
    const device uint8_t* qhp = src + KQ_IQ1_S_QH_OFFSET + sb * 2;
    const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 8);
    const device uint8_t* qs = src + KQ_IQ1_S_QS_OFFSET + sb * 4;
    const float dl = d * float(2 * int((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const uint idx = uint(qs[l]) | (((qh >> (3 * l)) & 7) << 8);
      const uint64_t g = iq1s_grid[idx];
      const float4 f0 = dl * (float4(as_type<char4>(uint(g))) + delta);
      const float4 f1 = dl * (float4(as_type<char4>(uint(g >> 32))) + delta);
      *(threadgroup vec<T, 4>*)(dst + l * 8) = vec<T, 4>(f0);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) = vec<T, 4>(f1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// iq1_m: 1-bit grid (iq1s_grid) with reconstructed d, per-half scale + delta.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxIq1_mBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_IQ1_M_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ1_M_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "iq1_m NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "iq1_m NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxIq1_mBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const device uint8_t* scp = src + KQ_IQ1_M_SCALES_OFFSET;
    const ushort sc0 = ushort(scp[0]) | (ushort(scp[1]) << 8);
    const ushort sc1 = ushort(scp[2]) | (ushort(scp[3]) << 8);
    const ushort sc2 = ushort(scp[4]) | (ushort(scp[5]) << 8);
    const ushort sc3 = ushort(scp[6]) | (ushort(scp[7]) << 8);
    const ushort scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
        ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    const float d = float(as_type<half>(scale_u16));
    const device uint8_t* swp = scp + (sb / 2) * 2;
    const uint sc_word = uint(swp[0]) | (uint(swp[1]) << 8);
    const device uint8_t* qhp = src + KQ_IQ1_M_QH_OFFSET + sb * 2;
    const device uint8_t* qs = src + KQ_IQ1_M_QS_OFFSET + sb * 4;
#pragma unroll
    for (short l = 0; l < 4; l++) {
      const int shift = 6 * (sb & 1) + ((l < 2) ? 0 : 3);
      const float dl = d * float(2 * int((sc_word >> shift) & 7) + 1);
      const uint8_t qh = qhp[l / 2];
      const int hshift = (l & 1) ? 4 : 8;
      const uint idx = uint(qs[l]) | ((uint(qh) << hshift) & 0x700);
      const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
      const uint64_t g = iq1s_grid[idx];
      const float4 f0 = dl * (float4(as_type<char4>(uint(g))) + delta);
      const float4 f1 = dl * (float4(as_type<char4>(uint(g >> 32))) + delta);
      *(threadgroup vec<T, 4>*)(dst + l * 8) = vec<T, 4>(f0);
      *(threadgroup vec<T, 4>*)(dst + l * 8 + 4) = vec<T, 4>(f1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// stq1_0: a 32-weight k-tile is 2 planes of one chunk, so the 16 codebook
// gathers happen once per tile (0.5 gathers/weight).
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxStq1_0BlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = KQ_STQ1_0_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_STQ1_0_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "stq1_0 NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "stq1_0 NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxStq1_0BlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    static_assert(
        dst_ld % 4 == 0, "vec4 threadgroup stores need dst_ld % 4 == 0");
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
    const short chunk = sb >> 1;
    const short pb = (sb & 1) << 1;
    const float d = float(*(const device half*)(src + KQ_STQ1_0_D_OFFSET));
    const device ushort* qsw =
        reinterpret_cast<const device ushort*>(src) + 4 * chunk;
    const ushort sg =
        *(reinterpret_cast<const device ushort*>(src + KQ_STQ1_0_SIGN_OFFSET) +
          chunk);
    uint cbw[4];
#pragma unroll
    for (short k = 0; k < 4; ++k) {
      cbw[k] = kq_stq1_0_cbw(qsw[k], (sg >> (4 * k)) & 0xF);
    }
#pragma unroll
    for (short pp = 0; pp < 2; ++pp) {
      const short p = pb + pp;
#pragma unroll
      for (short k = 0; k < 4; ++k) {
        *(threadgroup vec<T, 4>*)(dst + 16 * pp + 4 * k) =
            vec<T, 4>(kq_stq1_0_peel(cbw[k], p) * d);
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

// Prism codecs (128-weight blocks), q2_0 and nvfp4 (64): a 32-weight k-tile is
// chunks 2s and 2s+1 of deq_chunk16; four or two k-tiles per block, two per
// 64-wide BCOLS step.
template <
    typename Ext,
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqNaxPrismBlockLoader {
  MLX_MTL_CONST bool db_safe = true;
  MLX_MTL_CONST int weights_per_block = Ext::superblock;
  MLX_MTL_CONST int bytes_per_block = Ext::block_bytes;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(BCOLS == 64, "Prism NAX loader requires BCOLS == 64.");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  static_assert(n_reads == k_tile_size, "Prism NAX expects n_reads == 32.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt_base;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt_base;

  KqNaxPrismBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt_base(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt_base(0) {}

  void load_unsafe() const thread {
    static_assert(
        dst_ld % 4 == 0, "vec4 threadgroup stores need dst_ld % 4 == 0");
    const short sb =
        (reduction_dim == 1 ? kt_base : fixed_kt_base) + bj / k_tile_size;
#pragma unroll
    for (short c = 0; c < 2; ++c) {
      float4x4 reg;
      Ext::deq_chunk16(src, 2 * sb + c, reg);
#pragma unroll
      for (short k = 0; k < 4; ++k) {
        *(threadgroup vec<T, 4>*)(dst + 16 * c + 4 * k) = vec<T, 4>(reg[k]);
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt_base += 2;
      if (kt_base == k_tiles_per_block) {
        kt_base = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
using KqNaxPq2_0BlockLoader = KqNaxPrismBlockLoader<
    KqPq2_0Ext,
    T,
    BROWS,
    BCOLS,
    dst_ld,
    reduction_dim,
    tgp_size>;

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
using KqNaxQ2_0BlockLoader = KqNaxPrismBlockLoader<
    KqQ2_0Ext,
    T,
    BROWS,
    BCOLS,
    dst_ld,
    reduction_dim,
    tgp_size>;

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
using KqNaxPtq1_0BlockLoader = KqNaxPrismBlockLoader<
    KqPtq1_0Ext,
    T,
    BROWS,
    BCOLS,
    dst_ld,
    reduction_dim,
    tgp_size>;

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
using KqNaxNvfp4BlockLoader = KqNaxPrismBlockLoader<
    KqNvfp4Ext,
    T,
    BROWS,
    BCOLS,
    dst_ld,
    reduction_dim,
    tgp_size>;

KQ_NAX_DEFINE_KERNELS(iq4_nl, 32, 4, KqNaxIq4_nlBlockLoader)
KQ_NAX_DEFINE_KERNELS(mxfp4, 32, 4, KqNaxMxfp4BlockLoader)
KQ_NAX_DEFINE_KERNELS(iq4_xs, 256, 4, KqNaxIq4_xsBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq3_xxs, 256, 3, KqNaxIq3_xxsBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq3_s, 256, 3, KqNaxIq3_sBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq2_xxs, 256, 2, KqNaxIq2_xxsBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq2_xs, 256, 2, KqNaxIq2_xsBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq2_s, 256, 2, KqNaxIq2_sBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq1_s, 256, 1, KqNaxIq1_sBlockLoader)
KQ_NAX_DEFINE_KERNELS(iq1_m, 256, 1, KqNaxIq1_mBlockLoader)
KQ_NAX_DEFINE_KERNELS(stq1_0, 256, 1, KqNaxStq1_0BlockLoader)
KQ_NAX_DEFINE_KERNELS(pq2_0, 128, 2, KqNaxPq2_0BlockLoader)
KQ_NAX_DEFINE_KERNELS(q2_0, 64, 2, KqNaxQ2_0BlockLoader)
KQ_NAX_DEFINE_KERNELS_OS(nvfp4, 64, 4, KqNaxNvfp4BlockLoader, 1)
KQ_NAX_DEFINE_KERNELS(ptq1_0, 128, 1, KqNaxPtq1_0BlockLoader)
KQ_NAX_DEFINE_KERNELS(q4_0, 32, 4, KqNaxQ4_0BlockLoader)
KQ_NAX_DEFINE_KERNELS(q4_1, 32, 4, KqNaxQ4_1BlockLoader)
KQ_NAX_DEFINE_KERNELS(q5_0, 32, 5, KqNaxQ5_0BlockLoader)
KQ_NAX_DEFINE_KERNELS(q4_k, 256, 4, KqNaxQ4_KBlockLoader)
KQ_NAX_DEFINE_KERNELS(q5_k, 256, 5, KqNaxQ5_KBlockLoader)
KQ_NAX_DEFINE_KERNELS(q6_k, 256, 6, KqNaxQ6_KBlockLoader)

KQ_NAX_DEFINE_KERNELS(q3_k, 256, 3, KqNaxQ3_KBlockLoader)
KQ_NAX_DEFINE_KERNELS(q2_k, 256, 2, KqNaxQ2_KBlockLoader)

// BK=128 tile from two BK=64 loaders of a db_safe codec: lo fills K columns
// 0-63 of the tile and hi columns 64-127, one BK=64 position apart, and
// next() moves both two positions. The tile holds the same weights as two
// BK=64 tiles, so the output is bit-identical. Half the barriers and loop
// steps of BK=64 per K.
template <typename T, short BCOLS, short reduction_dim, typename Half>
struct KqNaxPairLoader {
  static_assert(BCOLS == 128, "pair loader requires BCOLS == 128.");
  static_assert(reduction_dim == 1, "pair loader serves qmm_t only.");
  static_assert(Half::db_safe, "pair loader requires a db_safe loader.");
  MLX_MTL_CONST int weights_per_block = Half::weights_per_block;
  MLX_MTL_CONST int bytes_per_block = Half::bytes_per_block;
  MLX_MTL_CONST bool db_safe = true;
  using HalfLoader = Half;

  Half lo;
  Half hi;

  KqNaxPairLoader(
      const device uint8_t* src,
      const int src_ld,
      threadgroup T* dst,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : lo(src, src_ld, dst, simd_group_id, simd_lane_id),
        hi(src, src_ld, dst + 64, simd_group_id, simd_lane_id) {
    hi.next();
  }

  void load_unsafe() const thread {
    lo.load_unsafe();
    hi.load_unsafe();
  }

  template <typename LutT>
  void load_unsafe(const threadgroup LutT* lut) const thread {
    lo.load_unsafe(lut);
    hi.load_unsafe(lut);
  }

  void load_safe(short2 src_tile_dim) const thread {
    lo.load_safe(src_tile_dim);
    hi.load_safe(src_tile_dim);
  }

  template <typename LutT>
  void load_safe(short2 src_tile_dim, const threadgroup LutT* lut)
      const thread {
    lo.load_safe(src_tile_dim, lut);
    hi.load_safe(src_tile_dim, lut);
  }

  void next() thread {
    lo.next();
    lo.next();
    hi.next();
    hi.next();
  }
};

template <typename T, short BCOLS, short reduction_dim, typename Half>
struct KqNaxIsPairLoader<KqNaxPairLoader<T, BCOLS, reduction_dim, Half>> {
  MLX_MTL_CONST bool value = true;
};

template <typename T, short BCOLS, short reduction_dim, typename Half>
struct KqNaxLutTraits<KqNaxPairLoader<T, BCOLS, reduction_dim, Half>> {
  MLX_MTL_CONST int kEntries = KqNaxLutTraits<Half>::kEntries;
  MLX_MTL_CONST int kAlloc = KqNaxLutTraits<Half>::kAlloc;
  using EntryT = typename KqNaxLutTraits<Half>::EntryT;
  static METAL_FUNC void load(threadgroup EntryT* dst, uint tid, uint nt) {
    KqNaxLutTraits<Half>::load(dst, tid, nt);
  }
};

#define KQ_NAX_DEFINE_PAIR_LOADER(NAME, HALF) \
  template <                                  \
      typename T,                             \
      short BROWS,                            \
      short BCOLS,                            \
      short dst_ld,                           \
      short reduction_dim,                    \
      short tgp_size>                         \
  using NAME = KqNaxPairLoader<               \
      T,                                      \
      BCOLS,                                  \
      reduction_dim,                          \
      HALF<T, BROWS, BCOLS / 2, dst_ld, reduction_dim, tgp_size>>;

KQ_NAX_DEFINE_PAIR_LOADER(KqNaxQ4_0PairLoader, KqNaxQ4_0BlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxQ4_1PairLoader, KqNaxQ4_1BlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxQ5_0PairLoader, KqNaxQ5_0BlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq4_nlPairLoader, KqNaxIq4_nlBlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxMxfp4PairLoader, KqNaxMxfp4BlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq3_xxsPairLoader, KqNaxIq3_xxsBlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq3_sPairLoader, KqNaxIq3_sBlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq2_xxsPairLoader, KqNaxIq2_xxsBlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq2_xsPairLoader, KqNaxIq2_xsBlockLoader)
KQ_NAX_DEFINE_PAIR_LOADER(KqNaxIq2_sPairLoader, KqNaxIq2_sBlockLoader)
#undef KQ_NAX_DEFINE_PAIR_LOADER

// qmm_t on a K tile of 128 with a half-super-block or pair loader (one Ws
// buffer).
// The MMA walks K in the same 32-wide steps as on BK=64, so the output is
// bit-identical to the BK=64 kernel of the same tile.
#define KQ_NAX_DEFINE_BK128_KERNEL(codec, GROUP_CONST, bits_val, LOADER)      \
  template <                                                                  \
      typename T,                                                             \
      int group_size,                                                         \
      int bits,                                                               \
      bool aligned_N,                                                         \
      bool batched,                                                           \
      int BM,                                                                 \
      int BN,                                                                 \
      int WM,                                                                 \
      int WN>                                                                 \
  [[kernel]] void kq_##codec##_qmm_t_nax_bk128(                               \
      const device uint8_t* w,                                                \
      const device uint8_t* /* scales */,                                     \
      const device T* x,                                                      \
      device T* y,                                                            \
      const constant int& K,                                                  \
      const constant int& N,                                                  \
      const constant int& M,                                                  \
      const constant int& x_batch_ndims,                                      \
      const constant int* x_shape,                                            \
      const constant int64_t* x_strides,                                      \
      const constant int& w_batch_ndims,                                      \
      const constant int* w_shape,                                            \
      const constant int64_t* w_strides,                                      \
      const constant int64_t* /* s_strides */,                                \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint3 tgp_grid [[threadgroups_per_grid]],                               \
      uint lid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    static_assert(group_size == GROUP_CONST, #codec " group_size");           \
    static_assert(bits == bits_val, #codec " bits");                          \
    tid = kq_swizzle_tid(tid, tgp_grid, N, BN);                               \
    if (int(tid.y) * BM >= M) {                                               \
      return;                                                                 \
    }                                                                         \
    constexpr int BK = 128;                                                   \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                          \
    using LoaderW = LOADER<                                                   \
        T,                                                                    \
        BN,                                                                   \
        BK,                                                                   \
        BK_padded,                                                            \
        /*reduction_dim=*/1,                                                  \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                    \
    threadgroup T Ws[BN * BK_padded];                                         \
    using LutTraits = KqNaxLutTraits<LoaderW>;                                \
    constexpr bool kUseTgLut = (BM >= 128) && (LutTraits::kEntries > 0);      \
    threadgroup                                                               \
        typename LutTraits::EntryT tg_lut[kUseTgLut ? LutTraits::kAlloc : 1]; \
    if constexpr (batched) {                                                  \
      kq_adjust_matrix_offsets<T>(                                            \
          x,                                                                  \
          w,                                                                  \
          y,                                                                  \
          M * N,                                                              \
          x_batch_ndims,                                                      \
          x_shape,                                                            \
          x_strides,                                                          \
          w_batch_ndims,                                                      \
          w_shape,                                                            \
          w_strides,                                                          \
          tid);                                                               \
    }                                                                         \
    kq_qmm_t_nax_tgp_impl<                                                    \
        T,                                                                    \
        LoaderW,                                                              \
        aligned_N,                                                            \
        BM,                                                                   \
        BK,                                                                   \
        BN,                                                                   \
        WM,                                                                   \
        WN,                                                                   \
        false,                                                                \
        false,                                                                \
        T,                                                                    \
        false,                                                                \
        kUseTgLut>(                                                           \
        w,                                                                    \
        x,                                                                    \
        y,                                                                    \
        Ws,                                                                   \
        K,                                                                    \
        N,                                                                    \
        M,                                                                    \
        tid,                                                                  \
        lid,                                                                  \
        simd_gid,                                                             \
        simd_lid,                                                             \
        -1,                                                                   \
        nullptr,                                                              \
        kUseTgLut ? tg_lut : nullptr);                                        \
  }

KQ_NAX_DEFINE_BK128_KERNEL(q6_k, 256, 6, KqNaxQ6_KHalfLoader)

// quantized_matmul_multi at prefill rows: up to four weights that share x in
// one grid, the column tiles of weight i after those of the weights before
// it along grid.x. A tile runs the BK=128 tile above on its own weight and
// output, so each output holds the bits of quantized_matmul on its weight.
#define KQ_NAX_DEFINE_BK128_MULTI_KERNEL(codec, LOADER)                     \
  template <typename T, int BM>                                             \
  [[kernel]] void kq_##codec##_qmm_t_nax_bk128_multi(                       \
      const device uint8_t* w0 [[buffer(0)]],                               \
      const device uint8_t* w1 [[buffer(1)]],                               \
      const device uint8_t* w2 [[buffer(2)]],                               \
      const device uint8_t* w3 [[buffer(3)]],                               \
      const device T* x [[buffer(4)]],                                      \
      device T* y0 [[buffer(5)]],                                           \
      device T* y1 [[buffer(6)]],                                           \
      device T* y2 [[buffer(7)]],                                           \
      device T* y3 [[buffer(8)]],                                           \
      const constant int& K [[buffer(9)]],                                  \
      const constant int* Ns [[buffer(10)]],                                \
      const constant int& M [[buffer(11)]],                                 \
      uint3 tid [[threadgroup_position_in_grid]],                           \
      uint lid [[thread_index_in_threadgroup]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint simd_lid [[thread_index_in_simdgroup]]) {                        \
    constexpr int BN = 64;                                                  \
    constexpr int BK = 128;                                                 \
    constexpr int WM = 2;                                                   \
    constexpr int WN = 2;                                                   \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                        \
    using LoaderW = LOADER<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;   \
    threadgroup T Ws[BN * BK_padded];                                       \
    int tx = int(tid.x);                                                    \
    int i = 0;                                                              \
    while (i < 3 && tx >= Ns[i] / BN) {                                     \
      tx -= Ns[i] / BN;                                                     \
      i++;                                                                  \
    }                                                                       \
    const device uint8_t* w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3; \
    device T* y = i == 0 ? y0 : i == 1 ? y1 : i == 2 ? y2 : y3;             \
    kq_qmm_t_nax_tgp_impl<T, LoaderW, true, BM, BK, BN, WM, WN>(            \
        w,                                                                  \
        x,                                                                  \
        y,                                                                  \
        Ws,                                                                 \
        K,                                                                  \
        Ns[i],                                                              \
        M,                                                                  \
        uint3(tx, tid.y, 0),                                                \
        lid,                                                                \
        simd_gid,                                                           \
        simd_lid);                                                          \
  }

KQ_NAX_DEFINE_BK128_MULTI_KERNEL(q6_k, KqNaxQ6_KHalfLoader)

KQ_NAX_DEFINE_BK128_KERNEL(q5_k, 256, 5, KqNaxQ5_KHalfLoader)
KQ_NAX_DEFINE_BK128_KERNEL(q3_k, 256, 3, KqNaxQ3_KHalfLoader)
KQ_NAX_DEFINE_BK128_KERNEL(q4_k, 256, 4, KqNaxQ4_KHalfLoader)
KQ_NAX_DEFINE_BK128_KERNEL(q4_0, 32, 4, KqNaxQ4_0PairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(q4_1, 32, 4, KqNaxQ4_1PairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(q5_0, 32, 5, KqNaxQ5_0PairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq4_nl, 32, 4, KqNaxIq4_nlPairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(mxfp4, 32, 4, KqNaxMxfp4PairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq3_xxs, 256, 3, KqNaxIq3_xxsPairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq3_s, 256, 3, KqNaxIq3_sPairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq2_xxs, 256, 2, KqNaxIq2_xxsPairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq2_xs, 256, 2, KqNaxIq2_xsPairLoader)
KQ_NAX_DEFINE_BK128_KERNEL(iq2_s, 256, 2, KqNaxIq2_sPairLoader)
#undef KQ_NAX_DEFINE_BK128_KERNEL

// Split-K qmm_t on the NAX tile (KQ_QMM_SPLITK_NAX):
// grid.z indexes K-slices; each slice walks k_partition_size weights from a
// superblock-aligned start and stores a U partial tile (float on float16
// activations, T on bfloat16; KQ_SPLITK_F32 overrides both) at
// tid.z * split_k_partition_stride. The shared
// kquant_qmm_splitk_accum pass folds slices in f32. The host guarantees
// k_partition_size is a multiple of both the codec superblock and BK, so every
// slice starts the loader at kt_base 0. The last slice stops at K, so it may be
// shorter than the others. Non-batched transpose shapes only; no swizzle
// (grid.y is a single row tile in the target band).
#define KQ_NAX_DEFINE_SPLITK_KERNEL(codec, GROUP_CONST, bits_val, LOADER)    \
  template <                                                                 \
      typename T,                                                            \
      int group_size,                                                        \
      int bits,                                                              \
      bool aligned_N,                                                        \
      int BM,                                                                \
      int BN,                                                                \
      int WM,                                                                \
      int WN,                                                                \
      typename U = T>                                                        \
  [[kernel]] void kq_##codec##_qmm_t_nax_splitk(                             \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      device U* y,                                                           \
      const constant int& K,                                                 \
      const constant int& N,                                                 \
      const constant int& M,                                                 \
      const constant int& k_partition_size,                                  \
      const constant int& split_k_partition_stride,                          \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint lid [[thread_index_in_threadgroup]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    static_assert(                                                           \
        group_size == GROUP_CONST,                                           \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);             \
    static_assert(                                                           \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);    \
    if (int(tid.y) * BM >= M) {                                              \
      return;                                                                \
    }                                                                        \
    constexpr int BK = 64;                                                   \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                         \
    using LoaderW = LOADER<                                                  \
        T,                                                                   \
        BN,                                                                  \
        BK,                                                                  \
        BK_padded,                                                           \
        /*reduction_dim=*/1,                                                 \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                   \
    constexpr int kWsBufs = (LoaderW::db_safe && BM == 32) ? 2 : 1;          \
    threadgroup T Ws[kWsBufs * BN * BK_padded];                              \
    const int k_start = int(tid.z) * k_partition_size;                       \
    x += k_start;                                                            \
    auto wl = w;                                                             \
    wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block; \
    y += int(tid.z) * static_cast<int64_t>(split_k_partition_stride);        \
    const int k_len = min(k_partition_size, K - k_start);                    \
    kq_qmm_t_nax_tgp_impl<                                                   \
        T,                                                                   \
        LoaderW,                                                             \
        aligned_N,                                                           \
        BM,                                                                  \
        BK,                                                                  \
        BN,                                                                  \
        WM,                                                                  \
        WN,                                                                  \
        kWsBufs == 2,                                                        \
        true,                                                                \
        U>(wl, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid, k_len);      \
  }

KQ_NAX_DEFINE_SPLITK_KERNEL(q6_k, 256, 6, KqNaxQ6_KBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q8_0, 32, 8, KqNaxQ8_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q4_k, 256, 4, KqNaxQ4_KBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q5_k, 256, 5, KqNaxQ5_KBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q3_k, 256, 3, KqNaxQ3_KBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q2_k, 256, 2, KqNaxQ2_KBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q4_0, 32, 4, KqNaxQ4_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q4_1, 32, 4, KqNaxQ4_1BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q5_0, 32, 5, KqNaxQ5_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q5_1, 32, 5, KqNaxQ5_1BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq4_nl, 32, 4, KqNaxIq4_nlBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(mxfp4, 32, 4, KqNaxMxfp4BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq4_xs, 256, 4, KqNaxIq4_xsBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq3_xxs, 256, 3, KqNaxIq3_xxsBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq3_s, 256, 3, KqNaxIq3_sBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq2_xxs, 256, 2, KqNaxIq2_xxsBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq2_xs, 256, 2, KqNaxIq2_xsBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq2_s, 256, 2, KqNaxIq2_sBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq1_s, 256, 1, KqNaxIq1_sBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(iq1_m, 256, 1, KqNaxIq1_mBlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(stq1_0, 256, 1, KqNaxStq1_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(pq2_0, 128, 2, KqNaxPq2_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(q2_0, 64, 2, KqNaxQ2_0BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(nvfp4, 64, 4, KqNaxNvfp4BlockLoader)
KQ_NAX_DEFINE_SPLITK_KERNEL(ptq1_0, 128, 1, KqNaxPtq1_0BlockLoader)

template <
    typename T,
    typename LoaderW,
    bool transpose,
    int BM = 64,
    int BN = 64,
    int BK = 64,
    int WM = 2,
    int WN = 2,
    bool kOutScale = false>
METAL_FUNC void kq_gather_qmm_rhs_nax_tgp_impl(
    const device T* x,
    const device uint8_t* w,
    const device uint32_t* indices,
    device T* y,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    threadgroup T* Ws,
    uint3 tid,
    uint simd_group_id,
    uint simd_lane_id,
    const device float* out_scale = nullptr) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int N_w = (N / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? size_t(N) * K_w : size_t(K) * N_w;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  const short tgp_bm = align_M ? BM : short(min(BM, M - y_row));
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  auto wl = w;
  x += y_row_long * static_cast<size_t>(K);
  y += y_row_long * static_cast<size_t>(N) + y_col_long;
  if (transpose) {
    wl += y_col_long * K_w;
  } else {
    wl += (y_col_long / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  }

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  // Clamp to SM/SN (small) in int BEFORE narrowing to short. Casting the raw
  // (M - (y_row + tm)) term first overflows short once M > 32767, poisoning the
  // tail-tile row count for every tile whose remaining-row span exceeds
  // SHRT_MAX and silently corrupting their output (mirrors the min-then-cast
  // order used for tgp_bm/tgp_bn above).
  const short sgp_sm =
      align_M ? SM : short(min(int(SM), max(0, (M - (y_row + tm)))));
  const short sgp_sn =
      align_N ? SN : short(min(int(SN), max(0, (N - (y_col + tn)))));

  const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  constexpr short BR = transpose ? TN : TK;
  constexpr short BC = transpose ? TK : TN;

  using AccumType = float;

  uint32_t index;
  short offset;
  uint32_t index_next = indices[y_row];
  short offset_next = 0;
  int n = 0;
  while (n < tgp_bm) {
    n++;
    offset = offset_next;
    index = index_next;
    offset_next = tgp_bm;
    for (; n < tgp_bm; n++) {
      if (indices[y_row + n] != index) {
        offset_next = n;
        index_next = indices[y_row + n];
        break;
      }
    }
    threadgroup_barrier(mem_flags::mem_none);

    // Rows this simdgroup owns within the current expert segment. When the
    // segment misses the simdgroup's row band the store below is an empty
    // slice, so its A loads and matmads are dead work: skip them. The
    // threadgroup barriers and the cooperative Ws dequant stay TG-uniform
    // (every segment intersects at least one band, and loop trip counts are
    // identical across the TG).
    const short m_lo_lim = min(int(sgp_sm), max(0, offset - tm));
    const short m_hi_lim = min(int(sgp_sm), max(0, offset_next - tm));
    const bool sg_active = m_lo_lim < m_hi_lim;

    NAXTile<AccumType, TM, TN> Dtile;
    Dtile.clear();

    const device T* xn = x + tm * K;

    thread LoaderW loader_w(
        wl + index * stride_w,
        transpose ? K : N,
        Ws,
        simd_group_id,
        simd_lane_id,
        transpose ? 0 : int(y_col_long % LoaderW::weights_per_block));

    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
        for (int k = 0; k < K_it; k++) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if constexpr (kAlignedN.value) {
            loader_w.load_unsafe();
          } else {
            loader_w.load_safe(
                transpose ? short2(BK, tgp_bn) : short2(tgp_bn, BK));
          }

          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (sg_active) {
            STEEL_PRAGMA_NO_UNROLL
            for (int kk1 = 0; kk1 < BK; kk1 += SK) {
              NAXTile<T, TM, TK> Atile;
              NAXTile<T, BR, BC> Btile;

              // Prevents the Metal compiler from reordering loads across
              // iterations.
              volatile int compiler_barrier;

              if constexpr (kAlignedM.value) {
                Atile.load(xn + kk1, K);
              } else {
                Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
              }

              if constexpr (transpose) {
                Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);
              } else {
                Btile.template load<T, BN_padded, 1>(Ws + tn + kk1 * BN_padded);
              }

              tile_matmad_nax(
                  Dtile,
                  Atile,
                  metal::bool_constant<false>{},
                  Btile,
                  metal::bool_constant<transpose>{});

              (void)compiler_barrier;
            }
          }

          xn += BK;
          loader_w.next();
        }

        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          loader_w.load_safe(tile_w);
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (sg_active) {
            STEEL_PRAGMA_NO_UNROLL
            for (int kk1 = 0; kk1 < BK; kk1 += SK) {
              NAXTile<T, TM, TK> Atile;
              NAXTile<T, BR, BC> Btile;

              // Prevents the Metal compiler from reordering loads across
              // iterations.
              volatile int compiler_barrier;

              const short psk = min(int(SK), max(0, (BK - kk1)));
              Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));

              if constexpr (transpose) {
                Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);
              } else {
                Btile.template load<T, BN_padded, 1>(Ws + tn + kk1 * BN_padded);
              }

              tile_matmad_nax(
                  Dtile,
                  Atile,
                  metal::bool_constant<false>{},
                  Btile,
                  metal::bool_constant<transpose>{});

              (void)compiler_barrier;
            }
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (kOutScale) {
          if (kq_has_out_scale && sg_active) {
            kq_nax_out_scale(
                Dtile,
                kq_out_scale_at(out_scale, index, N),
                y_col + tn,
                sgp_sn);
          }
        }

        if (sg_active) {
          if constexpr (kAlignedN.value) {
            if (m_lo_lim == 0 && m_hi_lim == SM) {
              Dtile.store(y + tm * N + tn, N);
            } else {
              Dtile.store_slice(
                  y + tm * N + tn,
                  N,
                  short2(0, m_lo_lim),
                  short2(SN, m_hi_lim));
            }
          } else {
            Dtile.store_slice(
                y + tm * N + tn,
                N,
                short2(0, m_lo_lim),
                short2(sgp_sn, m_hi_lim));
          }
        }
      });
    });
  }
}

// OS 1 gives the kernel the output scale (kq_out_scale.h) of each
// segment's expert.
#define KQ_NAX_DEFINE_GATHER_RHS(codec, GROUP_CONST, bits_val, LOADER) \
  KQ_NAX_DEFINE_GATHER_RHS_OS(codec, GROUP_CONST, bits_val, LOADER, 0)

#define KQ_NAX_DEFINE_GATHER_RHS_OS(codec, GROUP_CONST, bits_val, LOADER, OS)  \
  template <                                                                   \
      typename T,                                                              \
      int group_size,                                                          \
      int bits,                                                                \
      int BM,                                                                  \
      int BN,                                                                  \
      int BK,                                                                  \
      int WM,                                                                  \
      int WN,                                                                  \
      bool transpose>                                                          \
  [[kernel]] void kq_##codec##_gather_qmm_rhs_nax(                             \
      const device T* x [[buffer(0)]],                                         \
      const device uint8_t* w [[buffer(1)]],                                   \
      const device uint8_t* scales [[buffer(2)]],                              \
      const device uint32_t* indices [[buffer(3)]],                            \
      device T* y [[buffer(4)]],                                               \
      const constant int& M [[buffer(5)]],                                     \
      const constant int& N [[buffer(6)]],                                     \
      const constant int& K [[buffer(7)]],                                     \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint simd_lane_id [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {        \
    (void)scales; /* wire-format blocks are self-scaled; no separate scales */ \
    static_assert(                                                             \
        group_size == GROUP_CONST,                                             \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);               \
    static_assert(                                                             \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);      \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                           \
    constexpr int BN_padded = (BN + 16 / sizeof(T));                           \
    threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];             \
    using LoaderW = LOADER<                                                    \
        T,                                                                     \
        transpose ? BN : BK,                                                   \
        transpose ? BK : BN,                                                   \
        transpose ? BK_padded : BN_padded,                                     \
        /*reduction_dim=*/(transpose ? 1 : 0),                                 \
        /*tgp_size=*/WM * WN * SIMD_SIZE>;                                     \
    kq_gather_qmm_rhs_nax_tgp_impl<                                            \
        T,                                                                     \
        LoaderW,                                                               \
        transpose,                                                             \
        BM,                                                                    \
        BN,                                                                    \
        BK,                                                                    \
        WM,                                                                    \
        WN,                                                                    \
        OS>(                                                                   \
        x,                                                                     \
        w,                                                                     \
        indices,                                                               \
        y,                                                                     \
        M,                                                                     \
        N,                                                                     \
        K,                                                                     \
        Ws,                                                                    \
        tid,                                                                   \
        simd_group_id,                                                         \
        simd_lane_id KQ_OS_PTR_##OS);                                          \
  }

KQ_NAX_DEFINE_GATHER_RHS(q8_0, 32, 8, KqNaxQ8_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q5_1, 32, 5, KqNaxQ5_1BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq4_nl, 32, 4, KqNaxIq4_nlBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(mxfp4, 32, 4, KqNaxMxfp4BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq4_xs, 256, 4, KqNaxIq4_xsBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq3_xxs, 256, 3, KqNaxIq3_xxsBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq3_s, 256, 3, KqNaxIq3_sBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq2_xxs, 256, 2, KqNaxIq2_xxsBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq2_xs, 256, 2, KqNaxIq2_xsBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq2_s, 256, 2, KqNaxIq2_sBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq1_s, 256, 1, KqNaxIq1_sBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(iq1_m, 256, 1, KqNaxIq1_mBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(stq1_0, 256, 1, KqNaxStq1_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(pq2_0, 128, 2, KqNaxPq2_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q2_0, 64, 2, KqNaxQ2_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS_OS(nvfp4, 64, 4, KqNaxNvfp4BlockLoader, 1)
KQ_NAX_DEFINE_GATHER_RHS(ptq1_0, 128, 1, KqNaxPtq1_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q4_0, 32, 4, KqNaxQ4_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q4_1, 32, 4, KqNaxQ4_1BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q5_0, 32, 5, KqNaxQ5_0BlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q4_k, 256, 4, KqNaxQ4_KBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q5_k, 256, 5, KqNaxQ5_KBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q6_k, 256, 6, KqNaxQ6_KBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q3_k, 256, 3, KqNaxQ3_KBlockLoader)
KQ_NAX_DEFINE_GATHER_RHS(q2_k, 256, 2, KqNaxQ2_KBlockLoader)

// Expert-major sorted gather GEMM on NAX: one threadgroup per (N tile, map
// tile), where seg_map rows are (expert, row_start, num_rows <= BM) built by
// expert_tile_map over the sorted routing. Unlike gather_qmm_rhs_nax, whose
// fixed 64-row tiles straddle expert boundaries and pay a full Ws dequant +
// MMA K-walk per segment they touch, every tile here holds rows of ONE
// expert, so the weight slab is dequantized once per tile and the MMA
// runs once. Each simdgroup owns a 32-row band and issues its MMA and
// store per 16-row sub-band, so a partial tile pays ceil(rows / 16)
// sub-band matmads instead of whole bands (real routing leaves most
// experts under 32 rows per tile). x rows and y rows are the sorted layout
// (row_start offsets), w is indexed by expert. Transpose-only, K % BK == 0
// or the align_K tail path, N tail via align_N. Only the first
// kSegLoadSimdgroups simdgroups dequantize the slab, so a 128-row tile
// (WM = 4) keeps the 128-thread loader geometry every codec loader
// asserts.
constexpr constant int kSegLoadSimdgroups = 4;

// The 16 x (16 * TK) A tile of one sub-band through the row map: lane
// fragment rows fm and fm + 8 come from r0 and r1 (BaseNAXFrag::get_coord),
// from column k0 on. Columns at or past cols read zero.
template <typename T, short TK>
METAL_FUNC void kq_seg_load_rows(
    thread NAXTile<T, 1, TK>& At,
    const device T* r0,
    const device T* r1,
    const int k0,
    const short cols) {
  const short fn = BaseNAXFrag::get_coord().x;
  if (cols == short(16 * TK)) {
#pragma unroll
    for (short j = 0; j < TK; j++) {
      thread auto& f = At.frag_at(0, j);
      const int off = k0 + j * 16 + fn;
      const vec<T, 4> v0 = *(const device vec<T, 4>*)(r0 + off);
      const vec<T, 4> v1 = *(const device vec<T, 4>*)(r1 + off);
      f[0] = v0[0];
      f[1] = v0[1];
      f[2] = v0[2];
      f[3] = v0[3];
      f[4] = v1[0];
      f[5] = v1[1];
      f[6] = v1[2];
      f[7] = v1[3];
    }
    return;
  }
#pragma unroll
  for (short j = 0; j < TK; j++) {
    thread auto& f = At.frag_at(0, j);
#pragma unroll
    for (short jj = 0; jj < 4; jj++) {
      const short c = j * 16 + fn + jj;
      f[jj] = c < cols ? r0[k0 + c] : T(0);
      f[4 + jj] = c < cols ? r1[k0 + c] : T(0);
    }
  }
}

template <
    typename T,
    typename LoaderW,
    int BM = 64,
    int BN = 64,
    int BK = 64,
    int WM = 2,
    int WN = 2,
    bool kOutScale = false,
    bool kUseTgLut = false>
METAL_FUNC void kq_gather_qmm_seg_nax_tgp_impl(
    const device T* x,
    const device uint32_t* x_rows,
    const device uint8_t* w,
    const device uint32_t* seg_map,
    device T* y,
    const constant int& N,
    const constant int& K,
    threadgroup T* Ws,
    uint3 tid,
    uint simd_group_id,
    uint simd_lane_id,
    const device float* out_scale = nullptr,
    threadgroup typename KqNaxLutTraits<LoaderW>::EntryT* tg_lut = nullptr,
    float relu2_limit = -1.0f) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  if constexpr (kUseTgLut && KqNaxLutTraits<LoaderW>::kEntries > 0) {
    KqNaxLutTraits<LoaderW>::load(
        tg_lut, simd_group_id * SIMD_SIZE + simd_lane_id, WM * WN * SIMD_SIZE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    (void)tg_lut;
  }

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  const device uint32_t* seg = seg_map + 3 * tid.y;
  const uint32_t expert = seg[0];
  const size_t row0 = size_t(seg[1]);
  const int num_rows = int(seg[2]);

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int K_it = K / BK;
  const size_t stride_w = size_t(N) * K_w;
  const int y_col = tid.x * BN;
  const size_t y_col_long = size_t(y_col);

  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_w = short2(k_remain, tgp_bn);

  if (!kq_seg_xmap) {
    x += row0 * static_cast<size_t>(K);
  }
  y += row0 * static_cast<size_t>(N) + y_col_long;
  const device uint8_t* wl = w + size_t(expert) * stride_w + y_col_long * K_w;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const bool split16 = (TM == 2) && (num_rows <= 16 * WM);
  const short band_m = split16 ? short(16) : SM;
  const short tm = band_m * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  // Rows this simdgroup's band owns; bands past num_rows do no MMA and no
  // store. When num_rows <= 16 * WM, split16 hands one 16-row sub-band to
  // each simdgroup row so all simdgroups stay active with identical K order.
  const short sgp_sm = short(min(int(band_m), max(0, num_rows - int(tm))));
  const short sgp_sn =
      align_N ? SN : short(min(int(SN), max(0, (N - (y_col + tn)))));
  const bool sg_active = sgp_sm > 0;
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  constexpr short BR = TN;
  constexpr short BC = TK;

  using AccumType = float;

  // One accumulator per 16-row sub-band of the simdgroup's SM rows. TN
  // stays even: tile_matmad_nax's TN == 1 branch (mlx 0.32.1) feeds both
  // M fragments into one 16 x 16 left operand and leaves the second
  // output fragment untouched, so rows 16..31 of each pair read zero.
  NAXTile<AccumType, 1, TN> Dsub[TM];
#pragma unroll
  for (short mi = 0; mi < TM; mi++) {
    Dsub[mi].clear();
  }

  const device T* xn = x + tm * K;
  // Row map: each lane's two fragment rows of each sub-band, read in place.
  // A row past num_rows reads the tile's first row; its output is not
  // stored.
  const device T* xr[TM][2];
  int xk = 0;
  if (kq_seg_xmap) {
    const short fm = BaseNAXFrag::get_coord().y;
#pragma unroll
    for (short mi = 0; mi < TM; mi++) {
#pragma unroll
      for (short i = 0; i < 2; i++) {
        const int r = int(tm) + mi * 16 + fm + i * 8;
        const int rr = r < num_rows ? r : 0;
        xr[mi][i] = x + size_t(x_rows[row0 + rr]) * size_t(K);
      }
    }
  }

  constexpr bool kSplitPairLoad =
      (WM * WN == 2 * kSegLoadSimdgroups) && KqNaxIsPairLoader<LoaderW>::value;

  // MMA of the live sub-bands against the slab in Ws; k_valid < BK only on
  // the align_K tail, where the slab past k_valid is zero-filled and the x
  // columns past it must not be read.
  auto mma_slab = [&](const short k_valid) {
    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<T, BR, BC> Btile;

      // Prevents the Metal compiler from reordering loads across
      // iterations.
      volatile int compiler_barrier;

      Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);
      const short cols = short(min(int(SK), max(0, int(k_valid) - kk1)));
#pragma unroll
      for (short mi = 0; mi < TM; mi++) {
        if (mi * 16 < sgp_sm) {
          NAXTile<T, 1, TK> At;
          const short rows = min(short(16), short(sgp_sm - mi * 16));
          if (kq_seg_xmap) {
            kq_seg_load_rows(At, xr[mi][0], xr[mi][1], xk + kk1, cols);
          } else if (rows == 16 && cols == SK) {
            At.load(xn + mi * 16 * K + kk1, K);
          } else {
            At.load_safe(xn + mi * 16 * K + kk1, K, short2(cols, rows));
          }
          tile_matmad_nax(
              Dsub[mi],
              At,
              metal::bool_constant<false>{},
              Btile,
              metal::bool_constant<true>{});
        }
      }

      (void)compiler_barrier;
    }
  };

  auto epilogue = [&](auto kAlignedN) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (kOutScale) {
      if (kq_has_out_scale && sg_active) {
        const device float* sp = kq_out_scale_at(out_scale, expert, N);
#pragma unroll
        for (short mi = 0; mi < TM; mi++) {
          if (mi * 16 < sgp_sm) {
            kq_nax_out_scale(Dsub[mi], sp, y_col + tn, sgp_sn);
          }
        }
      }
    }

    if (kq_seg_relu2 && sg_active) {
      using DTile = NAXTile<AccumType, 1, TN>;
      const float lim = relu2_limit;
      const float inv = lim > 0.0f ? (1.0f / lim) : 0.0f;
#pragma unroll
      for (short mi = 0; mi < TM; mi++) {
        if (mi * 16 < sgp_sm) {
          STEEL_PRAGMA_UNROLL
          for (short f = 0; f < DTile::kNumFrags; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < DTile::kElemsPerFrag; ++e) {
              float xf = Dsub[mi].val_frags[f][e];
              if (!metal::isnan(xf)) {
                if (xf <= 0.0f) {
                  xf = 0.0f;
                } else {
                  if (lim > 0.0f) {
                    const float t = metal::clamp(xf * inv, -20.0f, 20.0f);
                    xf = metal::precise::tanh(t) * lim;
                  }
                  xf = xf * xf;
                }
                Dsub[mi].val_frags[f][e] = xf;
              }
            }
          }
        }
      }
    }

    if (sg_active) {
#pragma unroll
      for (short mi = 0; mi < TM; mi++) {
        if (mi * 16 < sgp_sm) {
          const short rows = min(short(16), short(sgp_sm - mi * 16));
          device T* yp = y + (tm + mi * 16) * N + tn;
          if constexpr (kAlignedN.value) {
            if (rows == 16) {
              Dsub[mi].store(yp, N);
            } else {
              Dsub[mi].store_slice(yp, N, short2(0, 0), short2(SN, rows));
            }
          } else {
            Dsub[mi].store_slice(yp, N, short2(0, 0), short2(sgp_sn, rows));
          }
        }
      }
    }
  };

  if constexpr (kSplitPairLoad) {
    using Half = typename LoaderW::HalfLoader;
    const bool is_hi = int(simd_group_id) >= kSegLoadSimdgroups;
    const ushort lsg = is_hi ? ushort(simd_group_id - kSegLoadSimdgroups)
                             : ushort(simd_group_id);
    thread Half loader_half(
        wl, K, Ws + (is_hi ? BK / 2 : 0), lsg, simd_lane_id);
    if (is_hi) {
      loader_half.next();
    }
    dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          kq_nax_loader_unsafe<kUseTgLut>(loader_half, tg_lut);
        } else {
          kq_nax_loader_safe<kUseTgLut>(
              loader_half, short2(BK / 2, tgp_bn), tg_lut);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
          mma_slab(BK);
        }
        xn += BK;
        xk += BK;
        loader_half.next();
        loader_half.next();
      }
      // NAX pair loaders require K aligned to 64 (BK / 2), so any !align_K
      // remainder is a single BK / 2 half-slab (k_remain == BK / 2).
      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const short half_k = is_hi ? short(max(0, k_remain - BK / 2))
                                   : short(min(BK / 2, k_remain));
        if (half_k > 0) {
          kq_nax_loader_safe<kUseTgLut>(
              loader_half, short2(half_k, tgp_bn), tg_lut);
        } else {
          const short c_off = is_hi ? short(BK / 2) : short(0);
          for (int idx = int(lsg) * SIMD_SIZE + int(simd_lane_id);
               idx < BN * (BK / 2);
               idx += kSegLoadSimdgroups * SIMD_SIZE) {
            Ws[(idx / (BK / 2)) * BK_padded + c_off + (idx % (BK / 2))] = T(0);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
          mma_slab(short(k_remain));
        }
      }
      epilogue(kAlignedN);
    });
    return;
  }

  thread LoaderW loader_w(wl, K, Ws, simd_group_id, simd_lane_id);
  const bool sg_loads = int(simd_group_id) < kSegLoadSimdgroups;

  dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_loads) {
        if constexpr (kAlignedN.value) {
          kq_nax_loader_unsafe<kUseTgLut>(loader_w, tg_lut);
        } else {
          kq_nax_loader_safe<kUseTgLut>(loader_w, short2(BK, tgp_bn), tg_lut);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        mma_slab(BK);
      }

      xn += BK;
      xk += BK;
      loader_w.next();
    }

    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_loads) {
        kq_nax_loader_safe<kUseTgLut>(loader_w, tile_w, tg_lut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        mma_slab(short(k_remain));
      }
    }

    epilogue(kAlignedN);
  });
}

// OS 1 gives the kernel the output scale (kq_out_scale.h) of each tile's
// expert.
#define KQ_NAX_DEFINE_GATHER_SEG_AS(             \
    codec, kname, GROUP_CONST, bits_val, LOADER) \
  KQ_NAX_DEFINE_GATHER_SEG_AS_OS(codec, kname, GROUP_CONST, bits_val, LOADER, 0)

#define KQ_NAX_DEFINE_GATHER_SEG_AS_OS(                                        \
    codec, kname, GROUP_CONST, bits_val, LOADER, OS)                           \
  template <                                                                   \
      typename T,                                                              \
      int group_size,                                                          \
      int bits,                                                                \
      int BM,                                                                  \
      int BN,                                                                  \
      int BK,                                                                  \
      int WM,                                                                  \
      int WN>                                                                  \
  [[kernel]] void kq_##codec##_##kname(                                        \
      const device T* x [[buffer(0)]],                                         \
      const device uint8_t* w [[buffer(1)]],                                   \
      const device uint8_t* scales [[buffer(2)]],                              \
      const device uint32_t* seg_map [[buffer(3)]],                            \
      const device uint32_t* tile_count [[buffer(4)]],                         \
      device T* y [[buffer(5)]],                                               \
      const constant int& N [[buffer(6)]],                                     \
      const constant int& K [[buffer(7)]],                                     \
      const device uint32_t* x_rows                                            \
      [[buffer(8), function_constant(kq_seg_xmap)]],                           \
      const constant float& relu2_limit                                        \
      [[buffer(9), function_constant(kq_seg_relu2)]],                          \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint simd_lane_id [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {        \
    (void)scales; /* wire-format blocks are self-scaled; no separate scales */ \
    static_assert(                                                             \
        group_size == GROUP_CONST,                                             \
        #codec " NAX kernel requires group_size=" #GROUP_CONST);               \
    static_assert(                                                             \
        bits == bits_val, #codec " NAX kernel requires bits=" #bits_val);      \
    if (kq_seg_gx > 0) {                                                       \
      const uint n_cols = uint((N + BN - 1) / BN);                             \
      const uint t = (tid.y / n_cols) * uint(kq_seg_gx) + tid.x;               \
      tid.x = tid.y % n_cols;                                                  \
      tid.y = t;                                                               \
    }                                                                          \
    /* Shape-only upper bound on the map: tiles past the count exit as a       \
       whole threadgroup before any barrier. */                                \
    if (tid.y >= tile_count[0]) {                                              \
      return;                                                                  \
    }                                                                          \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                           \
    threadgroup T Ws[BN * BK_padded];                                          \
    using LoaderW = LOADER<                                                    \
        T,                                                                     \
        BN,                                                                    \
        BK,                                                                    \
        BK_padded,                                                             \
        /*reduction_dim=*/1,                                                   \
        /*tgp_size=*/kSegLoadSimdgroups * SIMD_SIZE>;                          \
    using LutTraits = KqNaxLutTraits<LoaderW>;                                 \
    constexpr bool kUseTgLut = (BM >= 128) && (LutTraits::kEntries > 0);       \
    threadgroup                                                                \
        typename LutTraits::EntryT tg_lut[kUseTgLut ? LutTraits::kAlloc : 1];  \
    static_assert(WM * WN >= kSegLoadSimdgroups, "seg loader needs 4 SGs");    \
    kq_gather_qmm_seg_nax_tgp_impl<                                            \
        T,                                                                     \
        LoaderW,                                                               \
        BM,                                                                    \
        BN,                                                                    \
        BK,                                                                    \
        WM,                                                                    \
        WN,                                                                    \
        OS,                                                                    \
        kUseTgLut>(                                                            \
        x,                                                                     \
        kq_seg_xmap ? x_rows : nullptr,                                        \
        w,                                                                     \
        seg_map,                                                               \
        y,                                                                     \
        N,                                                                     \
        K,                                                                     \
        Ws,                                                                    \
        tid,                                                                   \
        simd_group_id,                                                         \
        simd_lane_id,                                                          \
        KQ_OS_PTR_OR_NULL_##OS,                                                \
        kUseTgLut ? tg_lut : nullptr,                                          \
        kq_seg_relu2 ? relu2_limit : -1.0f);                                   \
  }

#define KQ_NAX_DEFINE_GATHER_SEG(codec, GROUP_CONST, bits_val, LOADER) \
  KQ_NAX_DEFINE_GATHER_SEG_AS(                                         \
      codec, gather_qmm_seg_nax, GROUP_CONST, bits_val, LOADER)
// BK=128 slab: the pair and half-super-block loaders of the BK=128 qmm.
#define KQ_NAX_DEFINE_GATHER_SEG_BK128(codec, GROUP_CONST, bits_val, LOADER) \
  KQ_NAX_DEFINE_GATHER_SEG_AS(                                               \
      codec, gather_qmm_seg_nax_bk128, GROUP_CONST, bits_val, LOADER)

KQ_NAX_DEFINE_GATHER_SEG(q8_0, 32, 8, KqNaxQ8_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q5_1, 32, 5, KqNaxQ5_1BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq4_nl, 32, 4, KqNaxIq4_nlBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(mxfp4, 32, 4, KqNaxMxfp4BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq4_xs, 256, 4, KqNaxIq4_xsBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq3_xxs, 256, 3, KqNaxIq3_xxsBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq3_s, 256, 3, KqNaxIq3_sBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq2_xxs, 256, 2, KqNaxIq2_xxsBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq2_xs, 256, 2, KqNaxIq2_xsBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq2_s, 256, 2, KqNaxIq2_sBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq1_s, 256, 1, KqNaxIq1_sBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(iq1_m, 256, 1, KqNaxIq1_mBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(stq1_0, 256, 1, KqNaxStq1_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(pq2_0, 128, 2, KqNaxPq2_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q2_0, 64, 2, KqNaxQ2_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG_AS_OS(
    nvfp4,
    gather_qmm_seg_nax,
    64,
    4,
    KqNaxNvfp4BlockLoader,
    1)
KQ_NAX_DEFINE_GATHER_SEG(ptq1_0, 128, 1, KqNaxPtq1_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q4_0, 32, 4, KqNaxQ4_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q4_1, 32, 4, KqNaxQ4_1BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q5_0, 32, 5, KqNaxQ5_0BlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q4_k, 256, 4, KqNaxQ4_KBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q5_k, 256, 5, KqNaxQ5_KBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q6_k, 256, 6, KqNaxQ6_KBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q3_k, 256, 3, KqNaxQ3_KBlockLoader)
KQ_NAX_DEFINE_GATHER_SEG(q2_k, 256, 2, KqNaxQ2_KBlockLoader)

KQ_NAX_DEFINE_GATHER_SEG_BK128(q6_k, 256, 6, KqNaxQ6_KHalfLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q5_k, 256, 5, KqNaxQ5_KHalfLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q3_k, 256, 3, KqNaxQ3_KHalfLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q4_k, 256, 4, KqNaxQ4_KHalfLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q4_0, 32, 4, KqNaxQ4_0PairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q4_1, 32, 4, KqNaxQ4_1PairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(q5_0, 32, 5, KqNaxQ5_0PairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq4_nl, 32, 4, KqNaxIq4_nlPairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(mxfp4, 32, 4, KqNaxMxfp4PairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq3_xxs, 256, 3, KqNaxIq3_xxsPairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq3_s, 256, 3, KqNaxIq3_sPairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq2_xxs, 256, 2, KqNaxIq2_xxsPairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq2_xs, 256, 2, KqNaxIq2_xsPairLoader)
KQ_NAX_DEFINE_GATHER_SEG_BK128(iq2_s, 256, 2, KqNaxIq2_sPairLoader)

#undef KQ_NAX_DEFINE_GATHER_SEG_BK128
#undef KQ_NAX_DEFINE_GATHER_SEG
#undef KQ_NAX_DEFINE_GATHER_SEG_AS
#undef KQ_NAX_DEFINE_GATHER_SEG_AS_OS

#undef KQ_NAX_DEFINE_KERNELS
#undef KQ_NAX_DEFINE_GATHER_RHS
#undef KQ_NAX_DEFINE_GATHER_RHS_OS

// K-quant superblock decode math derives from ggml (llama.cpp, MIT); the
// qmv / qmm kernel structure (tiling, simdgroup layout) is adapted from MLX's
// quantized kernels (MIT). See mlx_kquant/licenses/.
#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/kq_out_scale.h"
#include "mlx/backend/metal/kernels/kq_quantized_iq_tables.h"

// Byte -> packed float bit patterns of (low-nibble value, high-nibble
// value) from kvalues_iq4nl; read with as_type<float2>. One gather
// replaces two kvalues gathers plus two int->float converts; the floats
// are the exact codebook values, so results are bit-identical to the
// per-nibble form. Packed into scalar uint64 like the iq2/iq1 grids.
static const constant uint64_t kq_iq4nl_pairs[256] = {
    0xc2fe0000c2fe0000ull, 0xc2fe0000c2d00000ull, 0xc2fe0000c2a60000ull,
    0xc2fe0000c2820000ull, 0xc2fe0000c2440000ull, 0xc2fe0000c20c0000ull,
    0xc2fe0000c1b00000ull, 0xc2fe0000c1200000ull, 0xc2fe00003f800000ull,
    0xc2fe000041500000ull, 0xc2fe000041c80000ull, 0xc2fe000042180000ull,
    0xc2fe000042540000ull, 0xc2fe0000428a0000ull, 0xc2fe000042b20000ull,
    0xc2fe000042e20000ull, 0xc2d00000c2fe0000ull, 0xc2d00000c2d00000ull,
    0xc2d00000c2a60000ull, 0xc2d00000c2820000ull, 0xc2d00000c2440000ull,
    0xc2d00000c20c0000ull, 0xc2d00000c1b00000ull, 0xc2d00000c1200000ull,
    0xc2d000003f800000ull, 0xc2d0000041500000ull, 0xc2d0000041c80000ull,
    0xc2d0000042180000ull, 0xc2d0000042540000ull, 0xc2d00000428a0000ull,
    0xc2d0000042b20000ull, 0xc2d0000042e20000ull, 0xc2a60000c2fe0000ull,
    0xc2a60000c2d00000ull, 0xc2a60000c2a60000ull, 0xc2a60000c2820000ull,
    0xc2a60000c2440000ull, 0xc2a60000c20c0000ull, 0xc2a60000c1b00000ull,
    0xc2a60000c1200000ull, 0xc2a600003f800000ull, 0xc2a6000041500000ull,
    0xc2a6000041c80000ull, 0xc2a6000042180000ull, 0xc2a6000042540000ull,
    0xc2a60000428a0000ull, 0xc2a6000042b20000ull, 0xc2a6000042e20000ull,
    0xc2820000c2fe0000ull, 0xc2820000c2d00000ull, 0xc2820000c2a60000ull,
    0xc2820000c2820000ull, 0xc2820000c2440000ull, 0xc2820000c20c0000ull,
    0xc2820000c1b00000ull, 0xc2820000c1200000ull, 0xc28200003f800000ull,
    0xc282000041500000ull, 0xc282000041c80000ull, 0xc282000042180000ull,
    0xc282000042540000ull, 0xc2820000428a0000ull, 0xc282000042b20000ull,
    0xc282000042e20000ull, 0xc2440000c2fe0000ull, 0xc2440000c2d00000ull,
    0xc2440000c2a60000ull, 0xc2440000c2820000ull, 0xc2440000c2440000ull,
    0xc2440000c20c0000ull, 0xc2440000c1b00000ull, 0xc2440000c1200000ull,
    0xc24400003f800000ull, 0xc244000041500000ull, 0xc244000041c80000ull,
    0xc244000042180000ull, 0xc244000042540000ull, 0xc2440000428a0000ull,
    0xc244000042b20000ull, 0xc244000042e20000ull, 0xc20c0000c2fe0000ull,
    0xc20c0000c2d00000ull, 0xc20c0000c2a60000ull, 0xc20c0000c2820000ull,
    0xc20c0000c2440000ull, 0xc20c0000c20c0000ull, 0xc20c0000c1b00000ull,
    0xc20c0000c1200000ull, 0xc20c00003f800000ull, 0xc20c000041500000ull,
    0xc20c000041c80000ull, 0xc20c000042180000ull, 0xc20c000042540000ull,
    0xc20c0000428a0000ull, 0xc20c000042b20000ull, 0xc20c000042e20000ull,
    0xc1b00000c2fe0000ull, 0xc1b00000c2d00000ull, 0xc1b00000c2a60000ull,
    0xc1b00000c2820000ull, 0xc1b00000c2440000ull, 0xc1b00000c20c0000ull,
    0xc1b00000c1b00000ull, 0xc1b00000c1200000ull, 0xc1b000003f800000ull,
    0xc1b0000041500000ull, 0xc1b0000041c80000ull, 0xc1b0000042180000ull,
    0xc1b0000042540000ull, 0xc1b00000428a0000ull, 0xc1b0000042b20000ull,
    0xc1b0000042e20000ull, 0xc1200000c2fe0000ull, 0xc1200000c2d00000ull,
    0xc1200000c2a60000ull, 0xc1200000c2820000ull, 0xc1200000c2440000ull,
    0xc1200000c20c0000ull, 0xc1200000c1b00000ull, 0xc1200000c1200000ull,
    0xc12000003f800000ull, 0xc120000041500000ull, 0xc120000041c80000ull,
    0xc120000042180000ull, 0xc120000042540000ull, 0xc1200000428a0000ull,
    0xc120000042b20000ull, 0xc120000042e20000ull, 0x3f800000c2fe0000ull,
    0x3f800000c2d00000ull, 0x3f800000c2a60000ull, 0x3f800000c2820000ull,
    0x3f800000c2440000ull, 0x3f800000c20c0000ull, 0x3f800000c1b00000ull,
    0x3f800000c1200000ull, 0x3f8000003f800000ull, 0x3f80000041500000ull,
    0x3f80000041c80000ull, 0x3f80000042180000ull, 0x3f80000042540000ull,
    0x3f800000428a0000ull, 0x3f80000042b20000ull, 0x3f80000042e20000ull,
    0x41500000c2fe0000ull, 0x41500000c2d00000ull, 0x41500000c2a60000ull,
    0x41500000c2820000ull, 0x41500000c2440000ull, 0x41500000c20c0000ull,
    0x41500000c1b00000ull, 0x41500000c1200000ull, 0x415000003f800000ull,
    0x4150000041500000ull, 0x4150000041c80000ull, 0x4150000042180000ull,
    0x4150000042540000ull, 0x41500000428a0000ull, 0x4150000042b20000ull,
    0x4150000042e20000ull, 0x41c80000c2fe0000ull, 0x41c80000c2d00000ull,
    0x41c80000c2a60000ull, 0x41c80000c2820000ull, 0x41c80000c2440000ull,
    0x41c80000c20c0000ull, 0x41c80000c1b00000ull, 0x41c80000c1200000ull,
    0x41c800003f800000ull, 0x41c8000041500000ull, 0x41c8000041c80000ull,
    0x41c8000042180000ull, 0x41c8000042540000ull, 0x41c80000428a0000ull,
    0x41c8000042b20000ull, 0x41c8000042e20000ull, 0x42180000c2fe0000ull,
    0x42180000c2d00000ull, 0x42180000c2a60000ull, 0x42180000c2820000ull,
    0x42180000c2440000ull, 0x42180000c20c0000ull, 0x42180000c1b00000ull,
    0x42180000c1200000ull, 0x421800003f800000ull, 0x4218000041500000ull,
    0x4218000041c80000ull, 0x4218000042180000ull, 0x4218000042540000ull,
    0x42180000428a0000ull, 0x4218000042b20000ull, 0x4218000042e20000ull,
    0x42540000c2fe0000ull, 0x42540000c2d00000ull, 0x42540000c2a60000ull,
    0x42540000c2820000ull, 0x42540000c2440000ull, 0x42540000c20c0000ull,
    0x42540000c1b00000ull, 0x42540000c1200000ull, 0x425400003f800000ull,
    0x4254000041500000ull, 0x4254000041c80000ull, 0x4254000042180000ull,
    0x4254000042540000ull, 0x42540000428a0000ull, 0x4254000042b20000ull,
    0x4254000042e20000ull, 0x428a0000c2fe0000ull, 0x428a0000c2d00000ull,
    0x428a0000c2a60000ull, 0x428a0000c2820000ull, 0x428a0000c2440000ull,
    0x428a0000c20c0000ull, 0x428a0000c1b00000ull, 0x428a0000c1200000ull,
    0x428a00003f800000ull, 0x428a000041500000ull, 0x428a000041c80000ull,
    0x428a000042180000ull, 0x428a000042540000ull, 0x428a0000428a0000ull,
    0x428a000042b20000ull, 0x428a000042e20000ull, 0x42b20000c2fe0000ull,
    0x42b20000c2d00000ull, 0x42b20000c2a60000ull, 0x42b20000c2820000ull,
    0x42b20000c2440000ull, 0x42b20000c20c0000ull, 0x42b20000c1b00000ull,
    0x42b20000c1200000ull, 0x42b200003f800000ull, 0x42b2000041500000ull,
    0x42b2000041c80000ull, 0x42b2000042180000ull, 0x42b2000042540000ull,
    0x42b20000428a0000ull, 0x42b2000042b20000ull, 0x42b2000042e20000ull,
    0x42e20000c2fe0000ull, 0x42e20000c2d00000ull, 0x42e20000c2a60000ull,
    0x42e20000c2820000ull, 0x42e20000c2440000ull, 0x42e20000c20c0000ull,
    0x42e20000c1b00000ull, 0x42e20000c1200000ull, 0x42e200003f800000ull,
    0x42e2000041500000ull, 0x42e2000041c80000ull, 0x42e2000042180000ull,
    0x42e2000042540000ull, 0x42e20000428a0000ull, 0x42e2000042b20000ull,
    0x42e2000042e20000ull};

using namespace metal;

#define MLX_MTL_CONST static constant constexpr const

MLX_MTL_CONST int SIMD_SIZE = 32;

struct kq_empty {};

// Multiplies the accumulators of a steel MMA tile by the output scale
// (kq_out_scale.h) before the store. col0 is the output column of the
// tile's first column, and n_valid columns from it are valid.
template <typename MMA>
METAL_FUNC void kq_mma_out_scale(
    thread MMA& op,
    const device float* s,
    int col0,
    short n_valid) {
  constexpr short NE = decltype(op.Ctile)::kElemsPerFrag;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < MMA::TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < MMA::TN; j++) {
      thread auto& acc = op.Ctile.frag_at(i, j);
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < NE; k++) {
        const int n = op.sn + j * MMA::TN_stride + k;
        acc[k] *= n < n_valid ? kq_out_scale_col(s, col0 + n) : 1.0f;
      }
    }
  }
}

// U is the type of y: T for a whole matmul and for the split-K partials
// of the plain kernels, float for the _pf32 kernels (float16 by default,
// bfloat16 under KQ_SPLITK_F32=1). kOutScale entries take the output scale
// (kq_out_scale.h).
template <
    typename T,
    typename LoaderW,
    const bool aligned_N,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32,
    const int WM = 2,
    const int WN = 2,
    typename U = T,
    const bool kOutScale = false>
METAL_FUNC void kq_qmm_t_impl(
    const device uint8_t* w,
    const device T* x,
    device U* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const int M,
    const int K_eff,
    uint3 tid,
    uint lid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  static_assert(BK >= SIMD_SIZE, "BK should be >= SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be a multiple of SIMD_SIZE");

  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      U,
      BM,
      BN,
      BK,
      WM,
      WN,
      /*transpose_a=*/false,
      /*transpose_b=*/true,
      BK_padded,
      BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = w;

  x += y_row * static_cast<int64_t>(K);
  wl += static_cast<int64_t>(y_col) * K_w;
  y += y_row * static_cast<int64_t>(N) + y_col;

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  LoaderW loader_w(wl, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  if constexpr (kOutScale) {
    if (kq_has_out_scale) {
      kq_mma_out_scale(mma_op, out_scale, y_col, num_outs);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

// Row-fragment-clamped BlockMMA for the segment-walking gather GEMM. Same
// fragment layout and numerics as mlx::steel::BlockMMA in the qmm_t
// configuration (transpose_a=false, transpose_b=true, float accumulation),
// but mma() takes a per-simdgroup active row-fragment count so a partially
// filled tile only pays MMA for ~ceil(valid_rows / 8) row fragments instead
// of all BM rows. Fragment i of the simdgroup with base row tm covers tile
// rows [tm + i * TM_stride, tm + i * TM_stride + 8).
template <
    typename T,
    const int BM,
    const int BN,
    const int BK,
    const int WM,
    const int WN,
    const short lda_tgp,
    const short ldb_tgp>
struct KqSegBlockMMA {
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = mlx::steel::BaseMMAFrag<float, kFragSize, kFragSize>;

  STEEL_CONST short TM_stride = kFragSize * WM;
  STEEL_CONST short TN_stride = kFragSize * WN;
  STEEL_CONST short TM = BM / (kFragSize * WM);
  STEEL_CONST short TN = BN / (kFragSize * WN);

  STEEL_CONST short A_str_m = lda_tgp;
  STEEL_CONST short A_str_k = 1;
  STEEL_CONST short B_str_k = 1;
  STEEL_CONST short B_str_n = ldb_tgp;
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;

  mlx::steel::MMATile<float, TM, 1, MMAFrag_acc_t> Atile;
  mlx::steel::MMATile<float, 1, TN, MMAFrag_acc_t> Btile;
  mlx::steel::MMATile<float, TM, TN, MMAFrag_acc_t> Ctile;

  short sm;
  short sn;
  short tm;
  short As_offset;
  short Bs_offset;

  METAL_FUNC KqSegBlockMMA(ushort simd_group_id, ushort simd_lane_id) thread {
    tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);
    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;
    As_offset = (tm + sm) * A_str_m + sn * A_str_k;
    Bs_offset = sm * B_str_k + (tn + sn) * B_str_n;
    sm += tm;
    sn += tn;
  }

  METAL_FUNC short active_tm_rows(const short valid_rows) const thread {
    short avail = valid_rows - tm;
    return avail <= 0 ? short(0)
                      : min(TM, short((avail + TM_stride - 1) / TM_stride));
  }

  // AT-specialized k-sweep: all fragment indices and loop bounds are
  // compile-time so the tiles stay in registers (runtime bounds force the
  // frag arrays into thread memory and roughly halve throughput).
  template <short AT>
  METAL_FUNC void mma_arm(const threadgroup T* As, const threadgroup T* Bs)
      thread {
    As += As_offset;
    Bs += Bs_offset;
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < AT; ++i) {
        MMAFrag_acc_t::load(
            Atile.frag_at(i, 0),
            &As[(i * kFragSize) * WM * A_str_m],
            mlx::steel::Int<A_str_m>{},
            mlx::steel::Int<A_str_k>{});
      }
      simdgroup_barrier(mem_flags::mem_none);
      Btile.template load<T, 1, WN, B_str_k, B_str_n>(Bs);
      simdgroup_barrier(mem_flags::mem_none);
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < AT; ++m) {
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < TN; ++n) {
          short n_serp = (m % 2) ? (TN - 1 - n) : n;
          MMAFrag_acc_t::mma(
              Ctile.frag_at(m, n_serp),
              Atile.frag_at(m, 0),
              Btile.frag_at(0, n_serp),
              Ctile.frag_at(m, n_serp));
        }
      }
      As += tile_stride_a;
      Bs += tile_stride_b;
    }
  }

  METAL_FUNC void mma(
      const threadgroup T* As,
      const threadgroup T* Bs,
      const short active_tm) thread {
    // active_tm is uniform per simdgroup and constant across k-steps; only
    // simdgroup_barriers live inside the arms, so per-simdgroup divergence
    // here is safe. A fully dead simdgroup skips its loads and matmads.
    static_assert(TM == 4, "seg MMA arms assume BM = 64, WM = 2");
    switch (active_tm) {
      case 4:
        mma_arm<4>(As, Bs);
        break;
      case 3:
        mma_arm<3>(As, Bs);
        break;
      case 2:
        mma_arm<2>(As, Bs);
        break;
      case 1:
        mma_arm<1>(As, Bs);
        break;
      default:
        break;
    }
  }

  METAL_FUNC void store_result(device T* D, const int ldd) thread {
    D += sm * ldd + sn;
    Ctile.template store<T, WM, WN>(D, ldd);
  }

  METAL_FUNC void
  store_result_safe(device T* D, const int ldd, short2 dst_tile_dims) thread {
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0) {
      return;
    }
    Ctile.template store_safe<T, WM, WN>(D, ldd, dst_tile_dims);
  }
};

// kq_qmm_t_impl specialization for one gather_qmm_seg tile: single M-tile at
// x (grid.y indexes the tile map instead of rows), valid rows M <= BM, dead
// row fragments skipped in the MMA. kOutScale entries take the output scale
// of the tile's expert.
template <
    typename T,
    typename LoaderW,
    const bool aligned_N,
    const int BM,
    const int BK,
    const int BN,
    const bool kOutScale = false>
METAL_FUNC void kq_qmm_t_seg_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const int M,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  static_assert(BK >= SIMD_SIZE, "BK should be >= SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be a multiple of SIMD_SIZE");

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = KqSegBlockMMA<T, BM, BN, BK, WM, WN, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const int y_col = tid.x * BN;

  auto wl = w + static_cast<int64_t>(y_col) * K_w;
  y += y_col;

  const short num_els = min(BM, M);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  LoaderW loader_w(wl, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);
  const short active_tm = mma_op.active_tm_rows(num_els);

  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws, active_tm);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws, active_tm);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws, active_tm);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws, active_tm);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  if constexpr (kOutScale) {
    if (kq_has_out_scale) {
      kq_mma_out_scale(mma_op, out_scale, y_col, num_outs);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <
    typename T,
    typename LoaderW,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32>
METAL_FUNC void kq_qmm_n_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid,
    uint lid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(BK >= SIMD_SIZE, "BK should be >= SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be a multiple of SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      /*transpose_a=*/false,
      /*transpose_b=*/false,
      BK_padded,
      BN_padded>;
  using loader_x_t = mlx::steel::
      BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE, 1, 4>;

  auto wl = w;

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  wl += (y_col / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += y_row * static_cast<int64_t>(N) + y_col;

  const short num_els = min(BM, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  LoaderW loader_w(
      wl, N, Ws, simd_gid, simd_lid, y_col % LoaderW::weights_per_block);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, num_els));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, BM));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM) {
    mma_op.store_result_safe(y, N, short2(BN, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <typename T>
METAL_FUNC void kq_adjust_matrix_offsets(
    const device T*& x,
    const device uint8_t*& w,
    device T*& y,
    int output_stride,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  uint32_t x_idx = tid.z;
  uint32_t w_idx = tid.z;
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
  } else {
    w += elem_to_loc(w_idx, w_shape, w_strides, w_batch_ndims);
  }
  y += tid.z * output_stride;
}

// Returns the weight matrix index (the expert).
template <typename T>
METAL_FUNC uint32_t kq_adjust_matrix_offsets(
    const device T*& x,
    const device uint8_t*& w,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
  } else {
    w += elem_to_loc(w_idx, w_shape, w_strides, w_batch_ndims);
  }
  y += tid.z * output_stride;
  return w_idx;
}

// Function constant 392, set by the host for a gather whose indices are the
// per-matrix identity: lhs an arange over x's batch, rhs an arange over the
// w_mats weight matrices broadcast over the leading batch dims. Entry tid.z
// then reads x entry tid.z and weight matrix tid.z % w_mats, and the index
// buffers go unread. A pipeline fetched without the constant gathers.
constant bool kq_gather_id_fc [[function_constant(392)]];
constant bool kq_gather_id =
    is_function_constant_defined(kq_gather_id_fc) && kq_gather_id_fc;

// kq_adjust_matrix_offsets with the indices, or without them under
// kq_gather_id. Returns the weight matrix index.
template <typename T>
METAL_FUNC uint32_t kq_gather_offsets(
    const device T*& x,
    const device uint8_t*& w,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int& w_mats,
    uint3 tid) {
  if (!kq_gather_id) {
    return kq_adjust_matrix_offsets<T>(
        x,
        w,
        lhs_indices,
        rhs_indices,
        y,
        output_stride,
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
  }
  const uint32_t w_idx = tid.z % static_cast<uint32_t>(w_mats);
  if (x_batch_ndims == 1) {
    x += tid.z * x_strides[0];
  } else {
    x += elem_to_loc(tid.z, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
  } else {
    w += elem_to_loc(w_idx, w_shape, w_strides, w_batch_ndims);
  }
  y += tid.z * output_stride;
  return w_idx;
}

// Scaled chunk dequant for the ext mat-vec loops, reading constant-space
// tables. Same contract as KqTgLuts::deq_chunk16s without staging. Codecs
// with no hoistable scale pass scale = 1 and unchanged weights.
template <typename Codec>
struct KqExtDeq {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    Codec::deq_chunk16(block, il, reg);
    scale = 1.0f;
  }
};

// ---------------------------------------------------------------------------
// Flat-with-M verify mat-vec (port of ggml-metal kernel_mul_mv_ext_q4x4),
// codec-agnostic. The per-row qmv puts M on grid_dims.x, so each of the M rows
// runs its own threadgroup that re-reads the weight tile - M-x the weight
// traffic for the same answer, and under GPU saturation (the verify forward's
// real condition) the M dots stay exposed. This decomposition stays flat with
// M: the 32 simdgroup lanes are nxpsg along K x nypsg output rows, so nypsg
// output rows compute in parallel per simdgroup, EACH thread owns ONE row and
// holds only r1ptg(=M) float accumulators, and the K-reduction is an
// nxpsg-lane simd_shuffle_down. The weight row streams once and is dotted
// against all M activation columns - same weight DRAM traffic as M=1. r1ptg is
// the compile-time draft width (== runtime vm); dispatched for M in [2,12].
// Bit-exact (fp-noise) vs verify_qmv and per-row qmv.
//
// Codec is a traits struct giving super-block geometry (superblock,
// block_bytes) and deq_chunk16(block, il, reg): dequantize the 16 contiguous
// weights of chunk il into a float4x4 in natural order [il*16, il*16+16). The
// ggml dequantize_* permutation of il yields exactly that natural order, so the
// contiguous activation read below pairs each weight with its activation.
// Non-batched (B == 1) only; x is row-contiguous [vm, K], y is [vm, N].
// Derived from llama.cpp ggml-metal.metal (MIT); attribution in licenses/.
template <
    typename T,
    typename Codec,
    short r1ptg,
    short nsg,
    short nxpsg,
    bool kOutScale = false>
METAL_FUNC void kq_mv_ext_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    uint3 tgpig,
    ushort tiisg,
    ushort sgitg,
    const device float* out_scale = nullptr) {
  constexpr short nypsg = 32 / nxpsg; // output rows per simdgroup
  constexpr short chpb = Codec::superblock / 16; // 16-weight chunks per block
  const short tx = tiisg % nxpsg; // K position within the row group
  const short ty = tiisg / nxpsg; // which of nypsg rows this thread owns

  const int i01 = tgpig.x * (nypsg * nsg) + nypsg * sgitg + ty; // output row
  const int i11 = tgpig.y * r1ptg; // first activation column (grid.y==1 -> 0)

  const int nb = in_vec_size / Codec::superblock;
  const int row_bytes = nb * Codec::block_bytes;
  // Clamp OOB rows to row 0 for a valid read; the store is masked below.
  const device uint8_t* w_row =
      (i01 < out_vec_size) ? w + static_cast<int64_t>(i01) * row_bytes : w;

  const device T* y_col[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    y_col[ir1] = x + static_cast<int64_t>(i11 + ir1) * in_vec_size + tx * 16;
  }

  float sumf[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    sumf[ir1] = 0.0f;
  }

  for (int ich = tx; 16 * ich < in_vec_size; ich += nxpsg) {
    const int ib = ich / chpb; // super-block index
    const short cch = ich % chpb; // chunk within super-block
    const device uint8_t* block =
        w_row + static_cast<int64_t>(ib) * Codec::block_bytes;
    float4x4 lx;
    float sc;
    KqExtDeq<Codec>::deq_chunk16s(block, cch, lx, sc);
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      const device T* yp = y_col[ir1];
      const float4 a0 = float4(*(const device vec<T, 4>*)(yp + 0));
      const float4 a1 = float4(*(const device vec<T, 4>*)(yp + 4));
      const float4 a2 = float4(*(const device vec<T, 4>*)(yp + 8));
      const float4 a3 = float4(*(const device vec<T, 4>*)(yp + 12));
      sumf[ir1] += sc *
          (dot(lx[0], a0) + dot(lx[1], a1) + dot(lx[2], a2) + dot(lx[3], a3));
      y_col[ir1] += nxpsg * 16;
    }
  }

#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    if (nxpsg >= 32) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
    }
    if (nxpsg >= 16) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 8);
    }
    if (nxpsg >= 8) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 4);
    }
    if (nxpsg >= 4) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 2);
    }
    if (nxpsg >= 2) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 1);
    }
  }

  if (tx == 0 && i01 < out_vec_size) {
    if constexpr (kOutScale) {
      if (kq_has_out_scale) {
        const float sc = kq_out_scale_col(out_scale, i01);
#pragma unroll
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
          sumf[ir1] *= sc;
        }
      }
    }
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      y[static_cast<int64_t>(i11 + ir1) * out_vec_size + i01] =
          static_cast<T>(sumf[ir1]);
    }
  }
}

// T-precision-dot variant of kq_mv_ext_impl (suffix _hd). Past M~4 the base
// kernel is FMA-issue-bound, and its inner loop runs entirely at float rate:
// 16 activation T->float converts plus 4 float4 dots per chunk per row. Here
// the dequanted chunk converts float->T ONCE (amortized over r1ptg rows),
// activations load at native T width with no convert, and the 16-term chunk
// dot runs in vec<T,4> arithmetic (2x issue rate for half/bfloat on M5)
// before folding into the f32 accumulator. Numerics: products and the
// 3-deep in-chunk adds round at T precision; cross-chunk accumulation stays
// f32, so error does not grow with K beyond the base kernel's.
template <typename T, typename Codec, short r1ptg, short nsg, short nxpsg>
METAL_FUNC void kq_mv_ext_hd_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    uint3 tgpig,
    ushort tiisg,
    ushort sgitg) {
  constexpr short nypsg = 32 / nxpsg; // output rows per simdgroup
  constexpr short chpb = Codec::superblock / 16; // 16-weight chunks per block
  const short tx = tiisg % nxpsg; // K position within the row group
  const short ty = tiisg / nxpsg; // which of nypsg rows this thread owns

  const int i01 = tgpig.x * (nypsg * nsg) + nypsg * sgitg + ty; // output row
  const int i11 = tgpig.y * r1ptg; // first activation column (grid.y==1 -> 0)

  const int nb = in_vec_size / Codec::superblock;
  const int row_bytes = nb * Codec::block_bytes;
  // Clamp OOB rows to row 0 for a valid read; the store is masked below.
  const device uint8_t* w_row =
      (i01 < out_vec_size) ? w + static_cast<int64_t>(i01) * row_bytes : w;

  const device T* y_col[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    y_col[ir1] = x + static_cast<int64_t>(i11 + ir1) * in_vec_size + tx * 16;
  }

  float sumf[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    sumf[ir1] = 0.0f;
  }

  for (int ich = tx; 16 * ich < in_vec_size; ich += nxpsg) {
    const int ib = ich / chpb; // super-block index
    const short cch = ich % chpb; // chunk within super-block
    const device uint8_t* block =
        w_row + static_cast<int64_t>(ib) * Codec::block_bytes;
    float4x4 lx;
    Codec::deq_chunk16(block, cch, lx);
    const vec<T, 4> lt0 = vec<T, 4>(lx[0]);
    const vec<T, 4> lt1 = vec<T, 4>(lx[1]);
    const vec<T, 4> lt2 = vec<T, 4>(lx[2]);
    const vec<T, 4> lt3 = vec<T, 4>(lx[3]);
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      const device T* yp = y_col[ir1];
      const vec<T, 4> a0 = *(const device vec<T, 4>*)(yp + 0);
      const vec<T, 4> a1 = *(const device vec<T, 4>*)(yp + 4);
      const vec<T, 4> a2 = *(const device vec<T, 4>*)(yp + 8);
      const vec<T, 4> a3 = *(const device vec<T, 4>*)(yp + 12);
      vec<T, 4> pa = lt0 * a0;
      pa += lt1 * a1;
      pa += lt2 * a2;
      pa += lt3 * a3;
      const vec<T, 2> p2 = pa.xy + pa.zw;
      sumf[ir1] += float(p2.x) + float(p2.y);
      y_col[ir1] += nxpsg * 16;
    }
  }

#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    if (nxpsg >= 32) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
    }
    if (nxpsg >= 16) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 8);
    }
    if (nxpsg >= 8) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 4);
    }
    if (nxpsg >= 4) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 2);
    }
    if (nxpsg >= 2) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 1);
    }
  }

  if (tx == 0 && i01 < out_vec_size) {
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      y[static_cast<int64_t>(i11 + ir1) * out_vec_size + i01] =
          static_cast<T>(sumf[ir1]);
    }
  }
}

// Wide-M variant of kq_mv_ext_impl: each thread owns nr0 CONSECUTIVE output
// rows instead of one. The nr0=1 kernel re-loads all r1ptg activation columns
// per 16-weight chunk per row, so activation cache traffic scales as
// M * N * K and dominates past M~5 (q6_k [17408x5120]: 542 GB/s at M=2,
// 313 at M=8 against a flat ~540 weight-bound). Sharing one activation load
// across nr0 dequantized rows divides that traffic by nr0 at the cost of
// nr0 * r1ptg accumulators + nr0 float4x4 dequant registers per thread.
// Same weight DRAM traffic; grid.x shrinks by nr0.
template <
    typename T,
    typename Codec,
    short r1ptg,
    short nsg,
    short nxpsg,
    short nr0>
METAL_FUNC void kq_mv_ext_nr_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    uint3 tgpig,
    ushort tiisg,
    ushort sgitg) {
  constexpr short nypsg = 32 / nxpsg; // row-groups per simdgroup
  constexpr short chpb = Codec::superblock / 16; // 16-weight chunks per block
  const short tx = tiisg % nxpsg; // K position within the row group
  const short ty = tiisg / nxpsg; // which of nypsg row-groups

  const int i01 =
      (tgpig.x * (nypsg * nsg) + nypsg * sgitg + ty) * nr0; // first row
  const int i11 = tgpig.y * r1ptg; // first activation column

  const int nb = in_vec_size / Codec::superblock;
  const int row_bytes = nb * Codec::block_bytes;
  // Clamp OOB rows to row 0 for a valid read; stores are masked below.
  const device uint8_t* w_rows[nr0];
#pragma unroll
  for (short ir0 = 0; ir0 < nr0; ++ir0) {
    const int row = i01 + ir0;
    w_rows[ir0] =
        (row < out_vec_size) ? w + static_cast<int64_t>(row) * row_bytes : w;
  }

  const device T* y_col[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    y_col[ir1] = x + static_cast<int64_t>(i11 + ir1) * in_vec_size + tx * 16;
  }

  float sumf[nr0][r1ptg];
#pragma unroll
  for (short ir0 = 0; ir0 < nr0; ++ir0) {
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      sumf[ir0][ir1] = 0.0f;
    }
  }

  for (int ich = tx; 16 * ich < in_vec_size; ich += nxpsg) {
    const int ib = ich / chpb; // super-block index
    const short cch = ich % chpb; // chunk within super-block
    float4x4 lx[nr0];
#pragma unroll
    for (short ir0 = 0; ir0 < nr0; ++ir0) {
      Codec::deq_chunk16(
          w_rows[ir0] + static_cast<int64_t>(ib) * Codec::block_bytes,
          cch,
          lx[ir0]);
    }
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      const device T* yp = y_col[ir1];
      const float4 a0 = float4(*(const device vec<T, 4>*)(yp + 0));
      const float4 a1 = float4(*(const device vec<T, 4>*)(yp + 4));
      const float4 a2 = float4(*(const device vec<T, 4>*)(yp + 8));
      const float4 a3 = float4(*(const device vec<T, 4>*)(yp + 12));
#pragma unroll
      for (short ir0 = 0; ir0 < nr0; ++ir0) {
        sumf[ir0][ir1] += dot(lx[ir0][0], a0) + dot(lx[ir0][1], a1) +
            dot(lx[ir0][2], a2) + dot(lx[ir0][3], a3);
      }
      y_col[ir1] += nxpsg * 16;
    }
  }

#pragma unroll
  for (short ir0 = 0; ir0 < nr0; ++ir0) {
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      if (nxpsg >= 32) {
        sumf[ir0][ir1] += simd_shuffle_down(sumf[ir0][ir1], 16);
      }
      if (nxpsg >= 16) {
        sumf[ir0][ir1] += simd_shuffle_down(sumf[ir0][ir1], 8);
      }
      if (nxpsg >= 8) {
        sumf[ir0][ir1] += simd_shuffle_down(sumf[ir0][ir1], 4);
      }
      if (nxpsg >= 4) {
        sumf[ir0][ir1] += simd_shuffle_down(sumf[ir0][ir1], 2);
      }
      if (nxpsg >= 2) {
        sumf[ir0][ir1] += simd_shuffle_down(sumf[ir0][ir1], 1);
      }
    }
  }

  if (tx == 0) {
#pragma unroll
    for (short ir0 = 0; ir0 < nr0; ++ir0) {
      if (i01 + ir0 < out_vec_size) {
#pragma unroll
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
          y[static_cast<int64_t>(i11 + ir1) * out_vec_size + i01 + ir0] =
              static_cast<T>(sumf[ir0][ir1]);
        }
      }
    }
  }
}

// Shuffle-broadcast variant of kq_mv_ext_impl. The chunk index depends only
// on tx, so the nypsg ty-lanes sharing a tx column process identical
// activation windows and the nr0=1 kernel reads every activation element
// nypsg times per simdgroup (the M * N * K traffic that dominates past
// M~5). Here each ty-lane loads ONE float4 quarter of the 16-element window
// and the four lanes exchange quarters over simd_shuffle: activation cache
// traffic / 4 with no barriers, no threadgroup memory, and no extra
// accumulators (the register cost that sank the nr0=2 variant). Divergence
// safety: the K loop exits on a tx-uniform condition, so the four shuffle
// partners (same tx, ty 0-3) are always uniformly active, including OOB
// output rows, which run the loop on a clamped w row and mask the store.
// Requires nxpsg == 8 so ty spans exactly the four quarters.
template <typename T, typename Codec, short r1ptg, short nsg, short nxpsg>
METAL_FUNC void kq_mv_ext_sb_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    uint3 tgpig,
    ushort tiisg,
    ushort sgitg) {
  static_assert(nxpsg == 8, "shuffle-broadcast needs ty to span 4 quarters");
  constexpr short nypsg = 32 / nxpsg; // output rows per simdgroup
  constexpr short chpb = Codec::superblock / 16; // 16-weight chunks per block
  const short tx = tiisg % nxpsg; // K position within the row group
  const short ty = tiisg / nxpsg; // which of nypsg rows this thread owns

  const int i01 = tgpig.x * (nypsg * nsg) + nypsg * sgitg + ty; // output row
  const int i11 = tgpig.y * r1ptg; // first activation column

  const int nb = in_vec_size / Codec::superblock;
  const int row_bytes = nb * Codec::block_bytes;
  // Clamp OOB rows to row 0 for a valid read; the store is masked below.
  const device uint8_t* w_row =
      (i01 < out_vec_size) ? w + static_cast<int64_t>(i01) * row_bytes : w;

  const device T* y_col[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    y_col[ir1] = x + static_cast<int64_t>(i11 + ir1) * in_vec_size + tx * 16;
  }

  float sumf[r1ptg];
#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    sumf[ir1] = 0.0f;
  }

  const ushort lane0 = tx;
  for (int ich = tx; 16 * ich < in_vec_size; ich += nxpsg) {
    const int ib = ich / chpb; // super-block index
    const short cch = ich % chpb; // chunk within super-block
    const device uint8_t* block =
        w_row + static_cast<int64_t>(ib) * Codec::block_bytes;
    float4x4 lx;
    Codec::deq_chunk16(block, cch, lx);
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      const device T* yp = y_col[ir1];
      const float4 mine = float4(*(const device vec<T, 4>*)(yp + 4 * ty));
      const float4 a0 = simd_shuffle(mine, lane0);
      const float4 a1 = simd_shuffle(mine, static_cast<ushort>(lane0 + 8));
      const float4 a2 = simd_shuffle(mine, static_cast<ushort>(lane0 + 16));
      const float4 a3 = simd_shuffle(mine, static_cast<ushort>(lane0 + 24));
      sumf[ir1] +=
          dot(lx[0], a0) + dot(lx[1], a1) + dot(lx[2], a2) + dot(lx[3], a3);
      y_col[ir1] += nxpsg * 16;
    }
  }

#pragma unroll
  for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
    if (nxpsg >= 8) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 4);
    }
    if (nxpsg >= 4) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 2);
    }
    if (nxpsg >= 2) {
      sumf[ir1] += simd_shuffle_down(sumf[ir1], 1);
    }
  }

  if (tx == 0 && i01 < out_vec_size) {
#pragma unroll
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
      y[static_cast<int64_t>(i11 + ir1) * out_vec_size + i01] =
          static_cast<T>(sumf[ir1]);
    }
  }
}

// Q8_0: 34 bytes/32 weights. [fp16 d][int8 q[32]]. w[i] = d * q[i].

MLX_MTL_CONST int KQ_Q8_0_GROUP = 32;
MLX_MTL_CONST int KQ_Q8_0_BLOCK_BYTES = 34;
MLX_MTL_CONST int KQ_Q8_0_D_OFFSET = 0;
MLX_MTL_CONST int KQ_Q8_0_Q_OFFSET = 2;

inline float kq_q8_0_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q8_0_D_OFFSET));
}

inline const device int8_t* kq_q8_0_q_ptr(const device uint8_t* block_addr) {
  return (const device int8_t*)(block_addr + KQ_Q8_0_Q_OFFSET);
}

template <typename T>
METAL_FUNC void kq_q8_0_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int block_id = gid / KQ_Q8_0_GROUP;
  const int within = gid % KQ_Q8_0_GROUP;
  const device uint8_t* block_addr =
      w + static_cast<int64_t>(block_id) * KQ_Q8_0_BLOCK_BYTES;
  const float d = kq_q8_0_d(block_addr);
  const int8_t q = kq_q8_0_q_ptr(block_addr)[within];
  out[gid] = T(d * float(q));
}

template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 4,
    bool kRows = false>
METAL_FUNC void kq_q8_0_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device T* bias = nullptr,
    thread float* kq_rows = nullptr) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");

  constexpr int num_simdgroups = 2;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * SIMD_SIZE;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int lane_k_offset = simd_lid * values_per_thread;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int k = 0; k < in_vec_size; k += block_size) {
    load_vector<T, U, values_per_thread>(x + k + lane_k_offset, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* row_base =
          w + static_cast<int64_t>(row_idx) * row_bytes;

      const int k_global = k + lane_k_offset;
      const int block_id = k_global / KQ_Q8_0_GROUP;
      const int within = k_global - block_id * KQ_Q8_0_GROUP;
      const device uint8_t* block_addr =
          row_base + block_id * KQ_Q8_0_BLOCK_BYTES;

      const U d = U(kq_q8_0_d(block_addr));
      const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;

      U partial = 0;
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        partial += x_thread[i] * U(q_ptr[i]);
      }
      result[row] += d * partial;
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if constexpr (kRows) {
      kq_rows[row] = result[row];
    } else if (simd_lid == 0) {
      U out_val = result[row];
      if (bias != nullptr) {
        out_val += U(bias[out_row + row]);
      }
      y[out_row + row] = static_cast<T>(out_val);
    }
  }
}

// Verify-shaped qmv (see kq_q6_k_verify_qmv_impl). Reads each weight block once
// per output row and dots it against all `vm` activation rows. Non-batched
// only. results_per_simdgroup is templated: the default (4) packs 8 output rows
// per threadgroup; a finer value (1 -> 2 rows/tg) multiplies the threadgroup
// count for the same N, restoring GPU occupancy when each row's weight is small
// enough to stay L2-resident (so amortizing the weight read saves little DRAM
// traffic and the lost occupancy isn't repaid). Bit-exact across values: each
// output row's per-lane sequential K-fold + simd_sum is identical regardless of
// how rows are partitioned across threadgroups.
template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void kq_q8_0_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");

  constexpr int num_simdgroups = 2;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int MAX_VM = 8;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U wq[values_per_thread];
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int lane_k_offset = simd_lid * values_per_thread;

  for (int k = 0; k < in_vec_size; k += block_size) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* row_base =
          w + static_cast<int64_t>(row_idx) * row_bytes;
      const int k_global = k + lane_k_offset;
      const int block_id = k_global / KQ_Q8_0_GROUP;
      const int within = k_global - block_id * KQ_Q8_0_GROUP;
      const device uint8_t* block_addr =
          row_base + block_id * KQ_Q8_0_BLOCK_BYTES;
      const U d = U(kq_q8_0_d(block_addr));
      const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        wq[i] = U(q_ptr[i]); // dequantize weights once per output row
      }

      for (int m = 0; m < vm; m++) {
        load_vector<T, U, values_per_thread>(
            x + m * in_vec_size + k + lane_k_offset, x_thread);
        U partial = 0;
#pragma unroll
        for (int i = 0; i < values_per_thread; i++) {
          partial += x_thread[i] * wq[i];
        }
        result[m][row] += d * partial;
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void kq_q8_0_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device T* bias = nullptr) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");

  constexpr int num_simdgroups = 2;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * SIMD_SIZE;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int lane_k_offset = simd_lid * values_per_thread;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int k = 0; k < in_vec_size; k += block_size) {
    const int k_remaining = in_vec_size - k - lane_k_offset;
    if (k_remaining >= values_per_thread) {
      load_vector<T, U, values_per_thread>(x + k + lane_k_offset, x_thread);
    } else if (k_remaining > 0) {
      load_vector_safe<T, U, values_per_thread>(
          x + k + lane_k_offset, x_thread, k_remaining);
    } else {
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        x_thread[i] = 0;
      }
    }

    const int n_inner = k_remaining >= values_per_thread
        ? values_per_thread
        : (k_remaining > 0 ? k_remaining : 0);

    if (n_inner == 0) {
      continue;
    }

    const int k_global = k + lane_k_offset;
    const int block_id = k_global / KQ_Q8_0_GROUP;
    const int within = k_global - block_id * KQ_Q8_0_GROUP;

    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = min(out_row + row, out_vec_size - 1);
      const device uint8_t* row_base =
          w + static_cast<int64_t>(row_idx) * row_bytes;
      const device uint8_t* block_addr =
          row_base + block_id * KQ_Q8_0_BLOCK_BYTES;

      const U d = U(kq_q8_0_d(block_addr));
      const device int8_t* q_ptr = kq_q8_0_q_ptr(block_addr) + within;

      U partial = 0;
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        if (i < n_inner) {
          partial += x_thread[i] * U(q_ptr[i]);
        }
      }
      result[row] += d * partial;
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      U out_val = result[row];
      if (bias != nullptr) {
        out_val += U(bias[out_row + row]);
      }
      y[out_row + row] = static_cast<T>(out_val);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ8_0BlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q8_0_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_Q8_0_BLOCK_BYTES;

  static_assert(
      BCOLS == weights_per_block,
      "Q8_0 loader requires BCOLS == 32 (one block per K-tile).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;

  KqQ8_0BlockLoader(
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
                ? bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const float d = float(*(const device half*)src);
    const device int8_t* q =
        (const device int8_t*)(src + KQ_Q8_0_Q_OFFSET + bj);
#pragma unroll
    for (short i = 0; i < n_reads; i++) {
      dst[i] = T(d * float(q[i]));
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
    const float d = float(*(const device half*)src);
    const device int8_t* q =
        (const device int8_t*)(src + KQ_Q8_0_Q_OFFSET + bj);
#pragma unroll
    for (short i = 0; i < n_reads; i++) {
      dst[i] = T(d * float(q[i]));
    }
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
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q8_0_qmm_t(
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
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ8_0BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q8_0_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ8_0BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmm_n(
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
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ8_0BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q8_0_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 8 in the default), quadrupling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Split-K M=1 mat-vec. The nsg simdgroups of a threadgroup share rps rows
// and stride the 256-weight steps by nsg, so the grid keeps N / rps
// threadgroups while each simdgroup walks only K / nsg of a row. Lane l
// owns 8 weights (block l / 4, quarter l % 4) of every 8-block step, the
// lane mapping of kq_q8_0_qmv_fast_impl. The quarter sits 2 bytes past a
// 2-byte boundary, so it loads as four ushorts. Partial sums reduce through
// `red` (nsg * rps floats). Below nsg steps the simdgroups past the last
// step hold no work: the host dispatches only K / 256 of them. The sum reads
// the partials of the simdgroups that launched and hold a step, so it never
// reads an unwritten slot and the output does not depend on the count
// dispatched. Needs N % rps == 0 and K % 256 == 0.
template <typename T, int rps, int nsg>
METAL_FUNC void kq_q8_0_qmv_splitk_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const int in_vec_size,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    uint sgs) {
  typedef float U;
  constexpr int step = 8 * KQ_Q8_0_GROUP;
  thread U result[rps] = {0};

  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int out_row = tid.y * rps;
  const int lane_k = simd_lid * 8;
  const int quarter = simd_lid % 4;
  const device uint8_t* w0 = w + static_cast<int64_t>(out_row) * row_bytes +
      (simd_lid / 4) * KQ_Q8_0_BLOCK_BYTES;

  for (int k = int(simd_gid) * step; k < in_vec_size; k += nsg * step) {
    const vec<T, 4> xa = *(const device vec<T, 4>*)(x + k + lane_k);
    const vec<T, 4> xb = *(const device vec<T, 4>*)(x + k + lane_k + 4);
    const U x0 = U(xa[0]), x1 = U(xa[1]), x2 = U(xa[2]), x3 = U(xa[3]);
    const U x4 = U(xb[0]), x5 = U(xb[1]), x6 = U(xb[2]), x7 = U(xb[3]);
    const int boff = (k / KQ_Q8_0_GROUP) * KQ_Q8_0_BLOCK_BYTES;
#pragma unroll
    for (int row = 0; row < rps; row++) {
      const device uint8_t* b = w0 + row * row_bytes + boff;
      const U d = U(*(const device half*)b);
      const device ushort* q =
          (const device ushort*)(b + KQ_Q8_0_Q_OFFSET + quarter * 8);
      const float2 q0 = float2(as_type<char2>(q[0]));
      const float2 q1 = float2(as_type<char2>(q[1]));
      const float2 q2 = float2(as_type<char2>(q[2]));
      const float2 q3 = float2(as_type<char2>(q[3]));
      const U p = q0.x * x0 + q0.y * x1 + q1.x * x2 + q1.y * x3 + q2.x * x4 +
          q2.y * x5 + q3.x * x6 + q3.y * x7;
      result[row] += d * p;
    }
  }

#pragma unroll
  for (int row = 0; row < rps; row++) {
    const U s = simd_sum(result[row]);
    if (simd_lid == 0) {
      red[simd_gid * rps + row] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid < uint(rps)) {
    const int used = min(min(int(sgs), nsg), in_vec_size / step);
    U t = U(0);
    for (int g = 0; g < used; g++) {
      t += red[g * rps + simd_lid];
    }
    y[out_row + simd_lid] = static_cast<T>(t);
  }
}

#define KQ_Q8_0_DEFINE_QMV_SPLITK(name, RPS, NSG)                           \
  template <typename T, int group_size, int bits, bool batched>             \
  [[kernel, max_total_threads_per_threadgroup(32 * NSG)]] void name(        \
      const device uint8_t* w,                                              \
      const device uint8_t* /* scales */,                                   \
      const device T* x,                                                    \
      device T* y,                                                          \
      const constant int& in_vec_size,                                      \
      const constant int& /* out_vec_size */,                               \
      const constant int& /* x_batch_ndims */,                              \
      const constant int* /* x_shape */,                                    \
      const constant int64_t* /* x_strides */,                              \
      const constant int& /* w_batch_ndims */,                              \
      const constant int* /* w_shape */,                                    \
      const constant int64_t* /* w_strides */,                              \
      const constant int64_t* /* s_strides */,                              \
      uint3 tid [[threadgroup_position_in_grid]],                           \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint simd_lid [[thread_index_in_simdgroup]],                          \
      uint sgs [[simdgroups_per_threadgroup]]) {                            \
    static_assert(                                                          \
        group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32"); \
    static_assert(bits == 8, "Q8_0 kernel requires bits=8");                \
    threadgroup float red[NSG * RPS];                                       \
    kq_q8_0_qmv_splitk_impl<T, RPS, NSG>(                                   \
        w, x, y, in_vec_size, red, tid, simd_gid, simd_lid, sgs);           \
  }

// Split-K M=1 q8_0 mat-vec. The host copy of the tile is
// kq_q8_0_splitk_rps/nsg in src/kquant_metal_internal.h.
KQ_Q8_0_DEFINE_QMV_SPLITK(kq_q8_0_qmv_splitk, 2, 8)

#define KQ_Q8_0_SPLITK_ROWS_MAX_M 8

// Split-K mat-vec over M of at most KQ_Q8_0_SPLITK_ROWS_MAX_M rows of x: the
// launch and lane mapping of kq_q8_0_qmv_splitk_impl, with each step's
// weights dequantized once into registers and applied to every row of x.
// The grid stays N / rps threadgroups at any M, where the row-class kernel
// takes N / 32. A row's sums run in the same order at every M, so its
// output does not depend on M. Partials reduce through `red` (nsg * rps *
// KQ_Q8_0_SPLITK_ROWS_MAX_M floats). Needs N % rps == 0, K % 256 == 0 and M
// from 1 to KQ_Q8_0_SPLITK_ROWS_MAX_M.
template <typename T, int rps, int nsg>
METAL_FUNC void kq_q8_0_qmv_splitk_rows_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const int in_vec_size,
    const int out_vec_size,
    const int M,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    uint sgs) {
  typedef float U;
  constexpr int MM = KQ_Q8_0_SPLITK_ROWS_MAX_M;
  constexpr int step = 8 * KQ_Q8_0_GROUP;
  thread U result[MM][rps];
#pragma unroll
  for (int m = 0; m < MM; m++) {
#pragma unroll
    for (int row = 0; row < rps; row++) {
      result[m][row] = U(0);
    }
  }

  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const int out_row = tid.y * rps;
  const int lane_k = simd_lid * 8;
  const int quarter = simd_lid % 4;
  const device uint8_t* w0 = w + static_cast<int64_t>(out_row) * row_bytes +
      (simd_lid / 4) * KQ_Q8_0_BLOCK_BYTES;

  for (int k = int(simd_gid) * step; k < in_vec_size; k += nsg * step) {
    const int boff = (k / KQ_Q8_0_GROUP) * KQ_Q8_0_BLOCK_BYTES;
    thread U d[rps];
    thread float2 q[rps][4];
#pragma unroll
    for (int row = 0; row < rps; row++) {
      const device uint8_t* b = w0 + row * row_bytes + boff;
      d[row] = U(*(const device half*)b);
      const device ushort* qs =
          (const device ushort*)(b + KQ_Q8_0_Q_OFFSET + quarter * 8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        q[row][i] = float2(as_type<char2>(qs[i]));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; m++) {
      if (m >= M) {
        break;
      }
      const device T* xm = x + static_cast<int64_t>(m) * in_vec_size;
      const vec<T, 4> xa = *(const device vec<T, 4>*)(xm + k + lane_k);
      const vec<T, 4> xb = *(const device vec<T, 4>*)(xm + k + lane_k + 4);
      const U x0 = U(xa[0]), x1 = U(xa[1]), x2 = U(xa[2]), x3 = U(xa[3]);
      const U x4 = U(xb[0]), x5 = U(xb[1]), x6 = U(xb[2]), x7 = U(xb[3]);
#pragma unroll
      for (int row = 0; row < rps; row++) {
        const U p = q[row][0].x * x0 + q[row][0].y * x1 + q[row][1].x * x2 +
            q[row][1].y * x3 + q[row][2].x * x4 + q[row][2].y * x5 +
            q[row][3].x * x6 + q[row][3].y * x7;
        result[m][row] += d[row] * p;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MM; m++) {
    if (m >= M) {
      break;
    }
#pragma unroll
    for (int row = 0; row < rps; row++) {
      const U s = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        red[(simd_gid * MM + m) * rps + row] = s;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid < uint(rps * M)) {
    const int m = simd_lid / rps;
    const int row = simd_lid % rps;
    const int used = min(min(int(sgs), nsg), in_vec_size / step);
    U t = U(0);
    for (int g = 0; g < used; g++) {
      t += red[(g * MM + m) * rps + row];
    }
    y[static_cast<int64_t>(m) * out_vec_size + out_row + row] =
        static_cast<T>(t);
  }
}

// Split-K q8_0 mat-vec over 1 to KQ_Q8_0_SPLITK_ROWS_MAX_M rows of x on the
// tile of kq_q8_0_qmv_splitk. M is the row count of x.
template <typename T, int group_size, int bits, bool batched>
[[kernel, max_total_threads_per_threadgroup(32 * 8)]] void
kq_q8_0_qmv_splitk_rows(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint sgs [[simdgroups_per_threadgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  threadgroup float red[8 * 2 * KQ_Q8_0_SPLITK_ROWS_MAX_M];
  kq_q8_0_qmv_splitk_rows_impl<T, 2, 8>(
      w, x, y, in_vec_size, out_vec_size, M, red, tid, simd_gid, simd_lid, sgs);
}

// Bias-fused variant of kq_q8_0_qmv_fast: decode-only (B=1) fast path for a
// KQuantLinear whose GGUF weight carries a real linear bias (e.g. gpt-oss
// attention QKVO). Fuses the post-matmul add into this kernel's own output
// write instead of a separate elementwise dispatch. Non-batched only -- the
// batched (MoE-style) axis isn't wired for this variant; KQuantLinear never
// batches, so it isn't needed here.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_fast_bias(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const device T* bias,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q8_0_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid, bias);
}

// Finer-tiled bias variant (see kq_q8_0_qmv_fast_fine): 2 output rows per
// threadgroup. Non-batched only, like the coarse bias kernel.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_fast_bias_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const device T* bias,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid, bias);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_verify_qmv_impl<T, group_size, bits, 4>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

// Finer-tiled variant: 1 result per simdgroup -> 2 output rows per threadgroup
// (vs 8 in the default), quadrupling the threadgroup count for the same N. Used
// when occupancy is the bottleneck (small per-row weight that stays
// L2-resident). Bit-exact vs the default variant and vs per-row qmv.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_verify_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_verify_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q8_0_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q8_0_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Bias-fused variant of kq_q8_0_qmv -- see kq_q8_0_qmv_fast_bias above.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_bias(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const device T* bias,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q8_0_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid, bias);
}

// Finer-tiled bias variant of kq_q8_0_qmv (see kq_q8_0_qmv_fast_bias_fine).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q8_0_qmv_bias_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const device T* bias,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q8_0_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid, bias);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q8_0_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  kq_q8_0_dequantize_impl<T>(w, out, num_weights, gid);
}

// q8_0 flat-with-M verify mat-vec: kq_mv_ext_impl (see above) + chunk dequant.
// Direct port of ggml-metal dequantize_q8_0: the 16 contiguous int8 weights of
// chunk il, natural order [il*16, il*16+16). A q8_0 block is 32 weights, so a
// 16-weight chunk is half a block (il in [0,1]).
inline void kq_q8_0_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const float d = kq_q8_0_d(block);
  const device int8_t* qs = kq_q8_0_q_ptr(block) + 16 * il;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    reg[i / 4][i % 4] = float(qs[i]) * d;
  }
}

struct KqQ8_0Ext {
  MLX_MTL_CONST int superblock = KQ_Q8_0_GROUP;
  MLX_MTL_CONST int block_bytes = KQ_Q8_0_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q8_0_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q8_0_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ8_0Ext, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// Register-resident MMA verify kernels, used here and by the legacy and
// Prism headers.
#include "mlx/backend/metal/kernels/kq_verify_mma.h"

// Register-resident MMA verify (kq_verify_mma.h). Lane L owns qs bytes
// 8L..8L+7: fragments (b0, b2), (b1, b3), (b4, b6), (b5, b7). Each pair
// has its sign bits flipped and is masked into the mantissas of a half2
// (1024 + 128 + q), which one fma maps to q / 256, exact in half, and
// d_scale restores the factor. In the half kernels the 1/256 keeps every
// product within half its activation, so one channel near the top of the
// half range stays finite in the block sum.
struct KqQ8_0Mma {
  static constant constexpr int block_k = KQ_Q8_0_GROUP;
  static constant constexpr int block_bytes = KQ_Q8_0_BLOCK_BYTES;
  static constant constexpr int d_offset = KQ_Q8_0_D_OFFSET;
  static constant constexpr float d_scale = 256.0f;
  static METAL_FUNC int perm(int f, int col) {
    return 8 * (col / 2) + 4 * (f >> 1) + (f & 1) + 2 * (col & 1);
  }
  template <int NT, typename X, typename A>
  static METAL_FUNC void block(
      thread const KqVmmaRows<NT>& rows,
      int boff,
      short L,
      short fm,
      const threadgroup X* xb,
      thread simdgroup_matrix<A, 8, 8> (&acc)[NT]) {
    uint wv[NT][2];
    for (short t = 0; t < NT; ++t) {
      const packed_ushort4 v =
          *(const device packed_ushort4*)(rows.p[t] + boff + KQ_Q8_0_Q_OFFSET +
                                          8 * L);
      wv[t][0] = uint(v.x) | (uint(v.y) << 16);
      wv[t][1] = uint(v.z) | (uint(v.w) << 16);
    }
    for (short f = 0; f < 4; ++f) {
      half2 a[NT];
      for (short t = 0; t < NT; ++t) {
        const uint src = (wv[t][f >> 1] >> (8 * (f & 1))) & 0x00FF00FFu;
        a[t] =
            fma(as_type<half2>((src ^ 0x00800080u) | 0x64006400u),
                half2(1.0h / 256.0h),
                half2(-4.5h));
      }
      kq_vmma_step<NT>(xb + 8 * perm(f, fm), a, acc);
    }
  }
};

KQ_DEFINE_VERIFY_MMA_KERNEL(q8_0, KqQ8_0Mma, 2)

#include "mlx/backend/metal/kernels/kq_quantized_legacy.h"

// Q5_1: 24 bytes/32 weights. [fp16 d][fp16 m][uint32 qh][uint8 qs[16]].
// q5 = (low4 | high_bit<<4); w[i] = d * q5[i] + m.

MLX_MTL_CONST int KQ_Q5_1_GROUP = 32;
MLX_MTL_CONST int KQ_Q5_1_BLOCK_BYTES = 24;
MLX_MTL_CONST int KQ_Q5_1_D_OFFSET = 0;
MLX_MTL_CONST int KQ_Q5_1_M_OFFSET = 2;
MLX_MTL_CONST int KQ_Q5_1_QH_OFFSET = 4;
MLX_MTL_CONST int KQ_Q5_1_QS_OFFSET = 8;

inline float kq_q5_1_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q5_1_D_OFFSET));
}
inline float kq_q5_1_m(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q5_1_M_OFFSET));
}
inline uint32_t kq_q5_1_qh(const device uint8_t* block_addr) {
  return *(const device uint32_t*)(block_addr + KQ_Q5_1_QH_OFFSET);
}
inline const device uint8_t* kq_q5_1_qs_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q5_1_QS_OFFSET;
}

template <typename T>
METAL_FUNC void kq_q5_1_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int block_id = gid / KQ_Q5_1_GROUP;
  const int within = gid % KQ_Q5_1_GROUP;
  const device uint8_t* block_addr =
      w + static_cast<int64_t>(block_id) * KQ_Q5_1_BLOCK_BYTES;
  const float d = kq_q5_1_d(block_addr);
  const float m = kq_q5_1_m(block_addr);
  const uint32_t qh = kq_q5_1_qh(block_addr);
  const device uint8_t* qs = kq_q5_1_qs_ptr(block_addr);
  const uint32_t hi = ((qh >> within) << 4) & 0x10u;
  const uint8_t lo =
      (within < 16) ? (qs[within] & 0x0Fu) : (qs[within - 16] >> 4);
  const float q5 = float(uint32_t(lo) | hi);
  out[gid] = T(d * q5 + m);
}

// kVM of 2 to 4 (kRows only) dots the activation rows kq_x1 to kq_x3
// against the same weights, decoding each weight once; each row's sums are
// the one-row form's.
template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 4,
    bool kRows = false,
    int kVM = 1>
METAL_FUNC void kq_q5_1_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr,
    const device T* kq_x1 = nullptr,
    const device T* kq_x2 = nullptr,
    const device T* kq_x3 = nullptr) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");
  static_assert(
      kVM == 1 || (kVM >= 2 && kVM <= 4 && kRows), "more rows need kRows");

  constexpr int num_simdgroups = 2;
  constexpr int block_stride = 16;

  typedef float U;
  thread U yl[kVM][16];
  thread U result[kVM][results_per_simdgroup];
#pragma unroll
  for (int v = 0; v < kVM; v++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[v][row] = U(0);
    }
  }

  const int ix = simd_lid / 2;
  const int il = (simd_lid % 2) * 8;

  const int row_bytes = in_vec_size * KQ_Q5_1_BLOCK_BYTES / KQ_Q5_1_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q5_1_GROUP;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += block_stride) {
    const int x_base = ib * KQ_Q5_1_GROUP + il;
    U sumy[kVM];
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      const device T* xv =
          (v == 0       ? x
               : v == 1 ? kq_x1
               : v == 2 ? kq_x2
                        : kq_x3);
      sumy[v] = U(0);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const U a0 = U(xv[x_base + i + 0]);
        const U a1 = U(xv[x_base + i + 1]);
        const U b0 = U(xv[x_base + i + 16]);
        const U b1 = U(xv[x_base + i + 17]);
        sumy[v] += a0 + a1 + b0 + b1;
        yl[v][i + 0] = a0;
        yl[v][i + 1] = a1 * (U(1) / U(256));
        yl[v][i + 8] = b0 * (U(1) / U(16));
        yl[v][i + 9] = b1 * (U(1) / U(4096));
      }
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* block_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_1_BLOCK_BYTES;
      const U d = U(kq_q5_1_d(block_addr));
      const U m = U(kq_q5_1_m(block_addr));
      const uint32_t qh = kq_q5_1_qh(block_addr);
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q5_1_qs_ptr(block_addr)) +
          il / 2;

      U acc[kVM][4];
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        acc[v][0] = acc[v][1] = acc[v][2] = acc[v][3] = U(0);
      }
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qi = qs[i / 2];
        const U w0 = U((qi & 0x000F) | (((qh >> (i + 0 + il)) << 4) & 0x00010));
        const U w1 =
            U((qi & 0x0F00) | (((qh >> (i + 1 + il)) << 12) & 0x01000));
        const U w2 =
            U((qi & 0x00F0) | (((qh >> (i + 0 + il + 16)) << 8) & 0x00100));
        const U w3 =
            U((qi & 0xF000) | (((qh >> (i + 1 + il + 16)) << 16) & 0x10000));
#pragma unroll
        for (int v = 0; v < kVM; v++) {
          acc[v][0] += yl[v][i + 0] * w0;
          acc[v][1] += yl[v][i + 1] * w1;
          acc[v][2] += yl[v][i + 8] * w2;
          acc[v][3] += yl[v][i + 9] * w3;
        }
      }
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        result[v][row] +=
            d * (acc[v][0] + acc[v][1] + acc[v][2] + acc[v][3]) + sumy[v] * m;
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      result[v][row] = simd_sum(result[v][row]);
      if constexpr (kRows) {
        kq_rows[v * results_per_simdgroup + row] = result[v][row];
      } else if (simd_lid == 0) {
        y[out_row + row] = static_cast<T>(result[v][row]);
      }
    }
  }
}

// Verify-shaped qmv (see kq_q6_k_verify_qmv_impl). The masked weight values
// (incl. the 5th bit from qh) are cached once per output row; the m-loop
// rebuilds the cheap per-position activation scaling and dots, so the dominant
// per-row weight read is amortized while the math stays bit-for-bit the
// qmv_fast path.
template <typename T, int group_size, int bits>
METAL_FUNC void kq_q5_1_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");

  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int block_stride = 16;
  constexpr int MAX_VM = 8;

  typedef float U;
  thread U wm[16]; // masked weight value per yl position, cached per output row
  thread U yl[16];
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int ix = simd_lid / 2;
  const int il = (simd_lid % 2) * 8;

  const int row_bytes = in_vec_size * KQ_Q5_1_BLOCK_BYTES / KQ_Q5_1_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q5_1_GROUP;

  for (int ib = ix; ib < nb; ib += block_stride) {
    const int x_base = ib * KQ_Q5_1_GROUP + il;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* block_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_1_BLOCK_BYTES;
      const U d = U(kq_q5_1_d(block_addr));
      const U mm = U(kq_q5_1_m(block_addr));
      const uint32_t qh = kq_q5_1_qh(block_addr);
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q5_1_qs_ptr(block_addr)) +
          il / 2;

      // --- unpack this output row's masked weights once ---
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qi = qs[i / 2];
        wm[i + 0] = U((qi & 0x000F) | (((qh >> (i + 0 + il)) << 4) & 0x00010));
        wm[i + 1] = U((qi & 0x0F00) | (((qh >> (i + 1 + il)) << 12) & 0x01000));
        wm[i + 8] =
            U((qi & 0x00F0) | (((qh >> (i + 0 + il + 16)) << 8) & 0x00100));
        wm[i + 9] =
            U((qi & 0xF000) | (((qh >> (i + 1 + il + 16)) << 16) & 0x10000));
      }

      // --- per activation row: rebuild scaled yl + dot ---
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
        U sumy = U(0);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const U a0 = U(xm[i + 0]);
          const U a1 = U(xm[i + 1]);
          const U b0 = U(xm[i + 16]);
          const U b1 = U(xm[i + 17]);
          sumy += a0 + a1 + b0 + b1;
          yl[i + 0] = a0;
          yl[i + 1] = a1 * (U(1) / U(256));
          yl[i + 8] = b0 * (U(1) / U(16));
          yl[i + 9] = b1 * (U(1) / U(4096));
        }
        U acc[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          acc[0] += yl[i + 0] * wm[i + 0];
          acc[1] += yl[i + 1] * wm[i + 1];
          acc[2] += yl[i + 8] * wm[i + 8];
          acc[3] += yl[i + 9] * wm[i + 9];
        }
        result[m][row] += d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * mm;
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void kq_q5_1_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");

  constexpr int num_simdgroups = 2;
  constexpr int block_stride = 16;

  typedef float U;
  thread U yl[16];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q5_1_BLOCK_BYTES / KQ_Q5_1_GROUP;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int ix = simd_lid / 2;
  const int il = (simd_lid % 2) * 8;

  const int nb = in_vec_size / KQ_Q5_1_GROUP;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += block_stride) {
    const int x_base = ib * KQ_Q5_1_GROUP + il;
    U sumy = U(0);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const U a0 = U(x[x_base + i + 0]);
      const U a1 = U(x[x_base + i + 1]);
      const U b0 = U(x[x_base + i + 16]);
      const U b1 = U(x[x_base + i + 17]);
      sumy += a0 + a1 + b0 + b1;
      yl[i + 0] = a0;
      yl[i + 1] = a1 * (U(1) / U(256));
      yl[i + 8] = b0 * (U(1) / U(16));
      yl[i + 9] = b1 * (U(1) / U(4096));
    }

    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = min(out_row + row, out_vec_size - 1);
      const device uint8_t* block_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_1_BLOCK_BYTES;
      const U d = U(kq_q5_1_d(block_addr));
      const U m = U(kq_q5_1_m(block_addr));
      const uint32_t qh = kq_q5_1_qh(block_addr);
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q5_1_qs_ptr(block_addr)) +
          il / 2;

      U acc[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qi = qs[i / 2];
        acc[0] += yl[i + 0] *
            U((qi & 0x000F) | (((qh >> (i + 0 + il)) << 4) & 0x00010));
        acc[1] += yl[i + 1] *
            U((qi & 0x0F00) | (((qh >> (i + 1 + il)) << 12) & 0x01000));
        acc[2] += yl[i + 8] *
            U((qi & 0x00F0) | (((qh >> (i + 0 + il + 16)) << 8) & 0x00100));
        acc[3] += yl[i + 9] *
            U((qi & 0xF000) | (((qh >> (i + 1 + il + 16)) << 16) & 0x10000));
      }
      result[row] += d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ5_1BlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q5_1_GROUP;
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_1_BLOCK_BYTES;

  static_assert(
      BCOLS == weights_per_block,
      "Q5_1 loader requires BCOLS == 32 (one block per K-tile).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;
  MLX_MTL_CONST short bytes_per_thread = n_reads / 2;
  MLX_MTL_CONST short half_block = weights_per_block / 2;
  static_assert(n_reads >= 2 && n_reads % 2 == 0, "Q5_1 needs even n_reads.");

  const int src_ld;
  const int row_bytes;
  const int tile_stride;

  const short thread_idx;
  const short bi;
  const short bj_byte;

  threadgroup T* dst;
  const device uint8_t* src;

  KqQ5_1BlockLoader(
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
                ? bytes_per_block
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj_byte((thread_idx % TCOLS) * bytes_per_thread),
        dst(dst_ + bi * dst_ld + bj_byte),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)) {}

  void load_unsafe() const thread {
    const float d = float(*(const device half*)(src + KQ_Q5_1_D_OFFSET));
    const float m = float(*(const device half*)(src + KQ_Q5_1_M_OFFSET));
    const uint32_t qh = *(const device uint32_t*)(src + KQ_Q5_1_QH_OFFSET);
    const device uint8_t* qs = src + KQ_Q5_1_QS_OFFSET + bj_byte;
    static_assert(
        bytes_per_thread == 4 || bytes_per_thread == 8,
        "Q5_1 ALU vector load supports bytes_per_thread=4 or 8 (uint).");
    uint8_t qs_b[bytes_per_thread];
#pragma unroll
    for (short v = 0; v < bytes_per_thread / 4; v++) {
      const uint qs_v = *reinterpret_cast<const device uint*>(qs + v * 4);
      *reinterpret_cast<thread uint*>(&qs_b[v * 4]) = qs_v;
    }
#pragma unroll
    for (short i = 0; i < bytes_per_thread; i++) {
      const uint8_t b = qs_b[i];
      const int j_lo = bj_byte + i;
      const int j_hi = bj_byte + half_block + i;
      const uint32_t hi_lo = ((qh >> j_lo) << 4) & 0x10u;
      const uint32_t hi_hi = ((qh >> j_hi) << 4) & 0x10u;
      const float q5_lo = float(uint32_t(b & 0x0F) | hi_lo);
      const float q5_hi = float(uint32_t(b >> 4) | hi_hi);
      dst[i] = T(d * q5_lo + m);
      dst[half_block + i] = T(d * q5_hi + m);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < bytes_per_thread; i++) {
        dst[i] = T(0);
        dst[half_block + i] = T(0);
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
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q5_1_qmm_t(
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
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ5_1BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q5_1_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ5_1BlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmm_n(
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
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ5_1BlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q5_1_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 8 in the default), quadrupling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_1_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_1_verify_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q5_1_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q5_1_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_1_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_1_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q5_1_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q5_1_GROUP, "Q5_1 kernel requires group_size=32");
  static_assert(bits == 5, "Q5_1 kernel requires bits=5");
  kq_q5_1_dequantize_impl<T>(w, out, num_weights, gid);
}

// q5_1 flat-with-M verify mat-vec: kq_mv_ext_impl (see above) + chunk dequant.
// Mirrors kq_q5_1_dequantize_impl (natural order [il*16, il*16+16)); il in
// [0,1]
// -> within base 0 then 16. 5th bit from qh bit `within`. w[i] = d * q5 + m,
// q5 = lo4 | (qh_bit << 4).
inline void kq_q5_1_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const float d = kq_q5_1_d(block);
  const float m = kq_q5_1_m(block);
  const uint32_t qh = kq_q5_1_qh(block);
  const device uint8_t* qs = kq_q5_1_qs_ptr(block);
  const int base = (il & 1) * 16;
  const int shift = (il & 1) ? 4 : 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int within = base + i;
    const uint32_t hi = ((qh >> within) << 4) & 0x10u;
    const int lo = (int(qs[i]) >> shift) & 0x0F;
    const float q5 = float(lo | int(hi));
    reg[i / 4][i % 4] = d * q5 + m;
  }
}

struct KqQ5_1Ext {
  MLX_MTL_CONST int superblock = KQ_Q5_1_GROUP;
  MLX_MTL_CONST int block_bytes = KQ_Q5_1_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q5_1_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q5_1_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ5_1Ext, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

inline void kq_get_scale_min_k4(
    int j,
    const device uint8_t* q,
    thread uint8_t& d_out,
    thread uint8_t& m_out) {
  const int j_lo = j & 3;
  const bool j_high = (j & 4) != 0;
  const uint8_t a = q[j_lo];
  const uint8_t b = q[j_lo + 4];
  const uint8_t c = q[j_lo + 8];
  const uint8_t d_low = a & 0x3F;
  const uint8_t m_low = b & 0x3F;
  const uint8_t d_high = (c & 0x0F) | ((a >> 6) << 4);
  const uint8_t m_high = (c >> 4) | ((b >> 6) << 4);
  d_out = j_high ? d_high : d_low;
  m_out = j_high ? m_high : m_low;
}

// ggml get_scale_min_k4_just2: returns {scale, min} (6-bit each) for sub-block
// pair (j, k) of a q4_k/q5_k 12-byte scales array. Used by the mv_ext chunk
// dequant; direct port of ggml-metal.
inline uchar2 kq_get_scale_min_k4_just2(int j, int k, const device uint8_t* q) {
  return j < 4 ? uchar2(q[j + 0 + k] & 63, q[j + 4 + k] & 63)
               : uchar2(
                     (q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2),
                     (q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2));
}

#include "mlx/backend/metal/kernels/kq_quantized_kquants.h"

#include "mlx/backend/metal/kernels/kq_quantized_iq.h"

#include "mlx/backend/metal/kernels/kq_quantized_fp.h"

#include "mlx/backend/metal/kernels/kq_quantized_stq.h"

#include "mlx/backend/metal/kernels/kq_quantized_prism.h"

// OS 1 gives gather_qmv, gather_qmm_t and gather_qmm_seg_t the output scale
// (kq_out_scale.h) of each entry's expert.
#define KQ_GATHER_QMV_TPL_0
#define KQ_GATHER_QMV_TPL_1 , 4, true
#define KQ_GATHER_QMM_TPL_0
#define KQ_GATHER_QMM_TPL_1 , 2, 2, T, true
#define KQ_GATHER_SEG_TPL_0
#define KQ_GATHER_SEG_TPL_1 , true
#define KQUANT_DEFINE_GATHER_KERNELS(CODEC, LOADER) \
  KQUANT_DEFINE_GATHER_KERNELS_OS(CODEC, LOADER, 0)

#define KQUANT_DEFINE_GATHER_KERNELS_OS(CODEC, LOADER, OS)                   \
  template <typename T, int group_size, int bits>                            \
  [[kernel]] void kq_##CODEC##_gather_qmv_fast(                              \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      const device uint32_t* lhs_indices,                                    \
      const device uint32_t* rhs_indices,                                    \
      device T* y,                                                           \
      const constant int& in_vec_size,                                       \
      const constant int& out_vec_size,                                      \
      const constant int& x_batch_ndims,                                     \
      const constant int* x_shape,                                           \
      const constant int64_t* x_strides,                                     \
      const constant int& w_batch_ndims,                                     \
      const constant int* w_shape,                                           \
      const constant int64_t* w_strides,                                     \
      const constant int64_t* /* s_strides */,                               \
      const constant int& batch_ndims,                                       \
      const constant int* batch_shape,                                       \
      const constant int64_t* lhs_strides,                                   \
      const constant int64_t* rhs_strides,                                   \
      const constant int& M,                                                 \
      const constant int& w_mats,                                            \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {          \
    const uint32_t kq_e = kq_gather_offsets<T>(                              \
        x,                                                                   \
        w,                                                                   \
        lhs_indices,                                                         \
        rhs_indices,                                                         \
        y,                                                                   \
        out_vec_size * M,                                                    \
        batch_ndims,                                                         \
        batch_shape,                                                         \
        lhs_strides,                                                         \
        rhs_strides,                                                         \
        x_batch_ndims,                                                       \
        x_shape,                                                             \
        x_strides,                                                           \
        w_batch_ndims,                                                       \
        w_shape,                                                             \
        w_strides,                                                           \
        w_mats,                                                              \
        tid);                                                                \
    (void)kq_e;                                                              \
    kq_##CODEC##_qmv_fast_impl<T, group_size, bits KQ_GATHER_QMV_TPL_##OS>(  \
        w,                                                                   \
        x,                                                                   \
        y,                                                                   \
        in_vec_size,                                                         \
        out_vec_size,                                                        \
        tid,                                                                 \
        simd_gid,                                                            \
        simd_lid KQ_OS_AT_##OS(kq_e, out_vec_size));                         \
  }                                                                          \
                                                                             \
  template <typename T, int group_size, int bits>                            \
  [[kernel]] void kq_##CODEC##_gather_qmv(                                   \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      const device uint32_t* lhs_indices,                                    \
      const device uint32_t* rhs_indices,                                    \
      device T* y,                                                           \
      const constant int& in_vec_size,                                       \
      const constant int& out_vec_size,                                      \
      const constant int& x_batch_ndims,                                     \
      const constant int* x_shape,                                           \
      const constant int64_t* x_strides,                                     \
      const constant int& w_batch_ndims,                                     \
      const constant int* w_shape,                                           \
      const constant int64_t* w_strides,                                     \
      const constant int64_t* /* s_strides */,                               \
      const constant int& batch_ndims,                                       \
      const constant int* batch_shape,                                       \
      const constant int64_t* lhs_strides,                                   \
      const constant int64_t* rhs_strides,                                   \
      const constant int& M,                                                 \
      const constant int& w_mats,                                            \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {          \
    const uint32_t kq_e = kq_gather_offsets<T>(                              \
        x,                                                                   \
        w,                                                                   \
        lhs_indices,                                                         \
        rhs_indices,                                                         \
        y,                                                                   \
        out_vec_size * M,                                                    \
        batch_ndims,                                                         \
        batch_shape,                                                         \
        lhs_strides,                                                         \
        rhs_strides,                                                         \
        x_batch_ndims,                                                       \
        x_shape,                                                             \
        x_strides,                                                           \
        w_batch_ndims,                                                       \
        w_shape,                                                             \
        w_strides,                                                           \
        w_mats,                                                              \
        tid);                                                                \
    (void)kq_e;                                                              \
    kq_##CODEC##_qmv_impl<T, group_size, bits KQ_GATHER_QMV_TPL_##OS>(       \
        w,                                                                   \
        x,                                                                   \
        y,                                                                   \
        in_vec_size,                                                         \
        out_vec_size,                                                        \
        tid,                                                                 \
        simd_gid,                                                            \
        simd_lid KQ_OS_AT_##OS(kq_e, out_vec_size));                         \
  }                                                                          \
                                                                             \
  template <typename T, int group_size, int bits, bool aligned_N>            \
  [[kernel]] void kq_##CODEC##_gather_qmm_t(                                 \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      const device uint32_t* lhs_indices,                                    \
      const device uint32_t* rhs_indices,                                    \
      device T* y,                                                           \
      const constant int& K,                                                 \
      const constant int& N,                                                 \
      const constant int& M,                                                 \
      const constant int& x_batch_ndims,                                     \
      const constant int* x_shape,                                           \
      const constant int64_t* x_strides,                                     \
      const constant int& w_batch_ndims,                                     \
      const constant int* w_shape,                                           \
      const constant int64_t* w_strides,                                     \
      const constant int64_t* /* s_strides */,                               \
      const constant int& batch_ndims,                                       \
      const constant int* batch_shape,                                       \
      const constant int64_t* lhs_strides,                                   \
      const constant int64_t* rhs_strides,                                   \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint lid [[thread_index_in_threadgroup]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {          \
    const uint32_t kq_e = kq_adjust_matrix_offsets<T>(                       \
        x,                                                                   \
        w,                                                                   \
        lhs_indices,                                                         \
        rhs_indices,                                                         \
        y,                                                                   \
        M * N,                                                               \
        batch_ndims,                                                         \
        batch_shape,                                                         \
        lhs_strides,                                                         \
        rhs_strides,                                                         \
        x_batch_ndims,                                                       \
        x_shape,                                                             \
        x_strides,                                                           \
        w_batch_ndims,                                                       \
        w_shape,                                                             \
        w_strides,                                                           \
        tid);                                                                \
    (void)kq_e;                                                              \
    constexpr int BM = 32, BK = 32, BN = 32;                                 \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                         \
    threadgroup T Xs[BM * BK_padded];                                        \
    threadgroup T Ws[BN * BK_padded];                                        \
    using LoaderW = LOADER<                                                  \
        T,                                                                   \
        BN,                                                                  \
        BK,                                                                  \
        BK_padded,                                                           \
        /*reduction_dim=*/1,                                                 \
        /*tgp_size=*/2 * 2 * SIMD_SIZE>;                                     \
    kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN KQ_GATHER_QMM_TPL_##OS>( \
        w,                                                                   \
        x,                                                                   \
        y,                                                                   \
        Xs,                                                                  \
        Ws,                                                                  \
        K,                                                                   \
        N,                                                                   \
        M,                                                                   \
        K,                                                                   \
        tid,                                                                 \
        lid,                                                                 \
        simd_gid,                                                            \
        simd_lid KQ_OS_AT_##OS(kq_e, N));                                    \
  }                                                                          \
                                                                             \
  /* Segment-walking gather GEMM: x holds rows pre-sorted by expert;         \
     seg_map is [n_tiles, 3] uint32 rows of (expert, row_start,              \
     num_rows) with num_rows <= 64 * grid.z; only the last tile of a         \
     segment may be partial and its dead row fragments are skipped in        \
     the MMA. One threadgroup per (N-tile, map tile, 64-row half);           \
     grid.y indexes seg_map, clamped by tile_count[0] so a shape-only        \
     upper bound can be dispatched. Rows not covered by the map are          \
     left unwritten. */                                                      \
  template <typename T, int group_size, int bits, bool aligned_N>            \
  [[kernel]] void kq_##CODEC##_gather_qmm_seg_t(                             \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      const device uint32_t* seg_map,                                        \
      const device uint32_t* tile_count,                                     \
      device T* y,                                                           \
      const constant int& K,                                                 \
      const constant int& N,                                                 \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {          \
    if (tid.y >= tile_count[0]) {                                            \
      return;                                                                \
    }                                                                        \
    constexpr int BM = 64, BK = 32, BN = 64;                                 \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                         \
    threadgroup T Xs[BM * BK_padded];                                        \
    threadgroup T Ws[BN * BK_padded];                                        \
    using LoaderW = LOADER<                                                  \
        T,                                                                   \
        BN,                                                                  \
        BK,                                                                  \
        BK_padded,                                                           \
        /*reduction_dim=*/1,                                                 \
        /*tgp_size=*/2 * 2 * SIMD_SIZE>;                                     \
    const device uint32_t* seg = seg_map + 3 * tid.y;                        \
    const int num_rows = static_cast<int>(seg[2]) - BM * int(tid.z);         \
    if (num_rows <= 0) {                                                     \
      return;                                                                \
    }                                                                        \
    const int K_w =                                                          \
        (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;         \
    const int64_t row0 = int64_t(seg[1]) + BM * int64_t(tid.z);              \
    w += static_cast<int64_t>(seg[0]) * N * K_w;                             \
    x += row0 * K;                                                           \
    y += row0 * N;                                                           \
    kq_qmm_t_seg_impl<                                                       \
        T,                                                                   \
        LoaderW,                                                             \
        aligned_N,                                                           \
        BM,                                                                  \
        BK,                                                                  \
        BN KQ_GATHER_SEG_TPL_##OS>(                                          \
        w,                                                                   \
        x,                                                                   \
        y,                                                                   \
        Xs,                                                                  \
        Ws,                                                                  \
        K,                                                                   \
        N,                                                                   \
        num_rows,                                                            \
        tid,                                                                 \
        simd_gid,                                                            \
        simd_lid KQ_OS_AT_##OS(seg[0], N));                                  \
  }                                                                          \
                                                                             \
  template <typename T, int group_size, int bits>                            \
  [[kernel]] void kq_##CODEC##_gather_qmm_n(                                 \
      const device uint8_t* w,                                               \
      const device uint8_t* /* scales */,                                    \
      const device T* x,                                                     \
      const device uint32_t* lhs_indices,                                    \
      const device uint32_t* rhs_indices,                                    \
      device T* y,                                                           \
      const constant int& K,                                                 \
      const constant int& N,                                                 \
      const constant int& M,                                                 \
      const constant int& x_batch_ndims,                                     \
      const constant int* x_shape,                                           \
      const constant int64_t* x_strides,                                     \
      const constant int& w_batch_ndims,                                     \
      const constant int* w_shape,                                           \
      const constant int64_t* w_strides,                                     \
      const constant int64_t* /* s_strides */,                               \
      const constant int& batch_ndims,                                       \
      const constant int* batch_shape,                                       \
      const constant int64_t* lhs_strides,                                   \
      const constant int64_t* rhs_strides,                                   \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint lid [[thread_index_in_threadgroup]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    kq_adjust_matrix_offsets<T>(                                             \
        x,                                                                   \
        w,                                                                   \
        lhs_indices,                                                         \
        rhs_indices,                                                         \
        y,                                                                   \
        M * N,                                                               \
        batch_ndims,                                                         \
        batch_shape,                                                         \
        lhs_strides,                                                         \
        rhs_strides,                                                         \
        x_batch_ndims,                                                       \
        x_shape,                                                             \
        x_strides,                                                           \
        w_batch_ndims,                                                       \
        w_shape,                                                             \
        w_strides,                                                           \
        tid);                                                                \
    constexpr int BM = 32, BK = 32, BN = 32;                                 \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                         \
    constexpr int BN_padded = (BN + 16 / sizeof(T));                         \
    threadgroup T Xs[BM * BK_padded];                                        \
    threadgroup T Ws[BK * BN_padded];                                        \
    using LoaderW = LOADER<                                                  \
        T,                                                                   \
        BK,                                                                  \
        BN,                                                                  \
        BN_padded,                                                           \
        /*reduction_dim=*/0,                                                 \
        /*tgp_size=*/2 * 2 * SIMD_SIZE>;                                     \
    kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(                                   \
        w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);             \
  }

KQUANT_DEFINE_GATHER_KERNELS(q8_0, KqQ8_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q4_0, KqQ4_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q4_1, KqQ4_1BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q5_0, KqQ5_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q5_1, KqQ5_1BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q4_k, KqQ4_KBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q5_k, KqQ5_KBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q6_k, KqQ6_KBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q3_k, KqQ3_KBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q2_k, KqQ2_KBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq4_nl, KqIq4_nlBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq4_xs, KqIq4_xsBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq3_xxs, KqIq3_xxsBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq3_s, KqIq3_sBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq2_xxs, KqIq2_xxsBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq2_xs, KqIq2_xsBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq2_s, KqIq2_sBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq1_s, KqIq1_sBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(iq1_m, KqIq1_mBlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(stq1_0, KqStq1_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(pq2_0, KqPq2_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(q2_0, KqQ2_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(ptq1_0, KqPtq1_0BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS(mxfp4, KqMxfp4BlockLoader)
KQUANT_DEFINE_GATHER_KERNELS_OS(nvfp4, KqNvfp4BlockLoader, 1)

#undef KQUANT_DEFINE_GATHER_KERNELS
#undef KQUANT_DEFINE_GATHER_KERNELS_OS
#undef KQ_GATHER_QMV_TPL_0
#undef KQ_GATHER_QMV_TPL_1
#undef KQ_GATHER_QMM_TPL_0
#undef KQ_GATHER_QMM_TPL_1
#undef KQ_GATHER_SEG_TPL_0
#undef KQ_GATHER_SEG_TPL_1

// Split-K gathered M=1 mat-vec: the dense split-K mat-vec of the codec run
// on batch entry tid.z after the gather offsets. KARG is the row width the
// impl reads (q6_k folds it as function constant 340). The host copies of
// the tiles are kq_<codec>_splitk_rps/nsg in src/kquant_metal_internal.h,
// and the host dispatches M == 1 only.
#define KQUANT_DEFINE_GATHER_QMV_SPLITK(CODEC, RPS, NSG, KARG) \
  template <typename T, int group_size, int bits>              \
  [[kernel, max_total_threads_per_threadgroup(32 * NSG)]] void \
      kq_##CODEC##_gather_qmv_splitk(                          \
          const device uint8_t* w,                             \
          const device uint8_t* /* scales */,                  \
          const device T* x,                                   \
          const device uint32_t* lhs_indices,                  \
          const device uint32_t* rhs_indices,                  \
          device T* y,                                         \
          const constant int& in_vec_size,                     \
          const constant int& out_vec_size,                    \
          const constant int& x_batch_ndims,                   \
          const constant int* x_shape,                         \
          const constant int64_t* x_strides,                   \
          const constant int& w_batch_ndims,                   \
          const constant int* w_shape,                         \
          const constant int64_t* w_strides,                   \
          const constant int64_t* /* s_strides */,             \
          const constant int& batch_ndims,                     \
          const constant int* batch_shape,                     \
          const constant int64_t* lhs_strides,                 \
          const constant int64_t* rhs_strides,                 \
          uint3 tid [[threadgroup_position_in_grid]],          \
          uint simd_gid [[simdgroup_index_in_threadgroup]],    \
          uint simd_lid [[thread_index_in_simdgroup]],         \
          uint sgs [[simdgroups_per_threadgroup]]) {           \
    (void)in_vec_size;                                         \
    kq_adjust_matrix_offsets<T>(                               \
        x,                                                     \
        w,                                                     \
        lhs_indices,                                           \
        rhs_indices,                                           \
        y,                                                     \
        out_vec_size,                                          \
        batch_ndims,                                           \
        batch_shape,                                           \
        lhs_strides,                                           \
        rhs_strides,                                           \
        x_batch_ndims,                                         \
        x_shape,                                               \
        x_strides,                                             \
        w_batch_ndims,                                         \
        w_shape,                                               \
        w_strides,                                             \
        tid);                                                  \
    threadgroup float red[NSG * RPS];                          \
    kq_##CODEC##_qmv_splitk_impl<T, RPS, NSG>(                 \
        w, x, y, KARG, red, tid, simd_gid, simd_lid, sgs);     \
  }

KQUANT_DEFINE_GATHER_QMV_SPLITK(q8_0, 2, 8, in_vec_size)
KQUANT_DEFINE_GATHER_QMV_SPLITK(
    q6_k,
    KQ_Q6_K_SPLITK_RPS,
    KQ_Q6_K_SPLITK_NSG,
    kq_q6_k_splitk_k)

#undef KQUANT_DEFINE_GATHER_QMV_SPLITK

// Row-per-thread gathered mat-vec for q8_0: lane simd_lid of simdgroup
// simd_gid in threadgroup tid.y folds output row tid.y * 64 + simd_gid * 32 +
// simd_lid of batch entry tid.z, whole, for each of the entry's M activation
// rows (at most KQ_GATHER_ROWS_MAX_M). The tiled kernels spread a row's K
// over the 32 lanes, eight weights a lane, so a row under 256 weights leaves
// lanes idle and still pays the sum across them; here every lane has a row.
// A weight block is read once for all M rows, and each row's sum runs in the
// same order at every M. The host takes it for a K under 256 that 32
// divides (gather_qmv_rows in src/kquant_gather.cpp).
#define KQ_GATHER_ROWS_MAX_M 8
template <typename T, int group_size, int bits>
[[kernel]] void kq_q8_0_gather_qmv_rows(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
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
    const constant int& M,
    const constant int& w_mats,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q8_0_GROUP, "Q8_0 kernel requires group_size=32");
  static_assert(bits == 8, "Q8_0 kernel requires bits=8");
  kq_gather_offsets<T>(
      x,
      w,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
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
      w_mats,
      tid);
  const int row = tid.y * 64 + simd_gid * 32 + simd_lid;
  if (row >= out_vec_size) {
    return;
  }
  const int row_bytes = in_vec_size * KQ_Q8_0_BLOCK_BYTES / KQ_Q8_0_GROUP;
  const device uint8_t* block = w + static_cast<int64_t>(row) * row_bytes;
  float acc[KQ_GATHER_ROWS_MAX_M] = {0};
  for (int k = 0; k < in_vec_size; k += KQ_Q8_0_GROUP) {
    const float d = kq_q8_0_d(block);
    const device int8_t* q = kq_q8_0_q_ptr(block);
    float qf[KQ_Q8_0_GROUP];
#pragma unroll
    for (int i = 0; i < KQ_Q8_0_GROUP; i++) {
      qf[i] = float(q[i]);
    }
#pragma unroll
    for (int m = 0; m < KQ_GATHER_ROWS_MAX_M; m++) {
      if (m < M) {
        const device T* xm = x + m * in_vec_size + k;
        float part = 0;
#pragma unroll
        for (int i = 0; i < KQ_Q8_0_GROUP; i++) {
          part += float(xm[i]) * qf[i];
        }
        acc[m] += d * part;
      }
    }
    block += KQ_Q8_0_BLOCK_BYTES;
  }
#pragma unroll
  for (int m = 0; m < KQ_GATHER_ROWS_MAX_M; m++) {
    if (m < M) {
      y[m * out_vec_size + row] = static_cast<T>(acc[m]);
    }
  }
}

// Sorted-rhs gather GEMM (ALU/steel path), the non-NAX counterpart of
// kq_gather_qmm_rhs_nax_tgp_impl. x rows arrive sorted by expert (the
// SwitchGLU prefill layout): each BM output tile walks its row segments of
// equal expert index and runs one steel-mma GEMM per segment against that
// expert's transposed weight matrix, storing only the segment's row slice.
// Without this kernel the sorted-prefill batch decomposes into per-row
// gather tiles that fill 1/BM of every simdgroup matmul. Transpose (nt)
// form only; K must be a multiple of BK (every kquant block size is).
template <
    typename T,
    typename LoaderW,
    const bool aligned_N,
    const int BM = 64,
    const int BK = 32,
    const int BN = 64,
    const bool kOutScale = false>
METAL_FUNC void kq_gather_qmm_rhs_impl(
    const device T* x,
    const device uint8_t* w,
    const device uint32_t* indices,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const device float* out_scale = nullptr) {
  static_assert(BK >= SIMD_SIZE, "BK should be >= SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be a multiple of SIMD_SIZE");

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      /*transpose_a=*/false,
      /*transpose_b=*/true,
      BK_padded,
      BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;

  const int K_w = (K / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  const size_t stride_w = size_t(N) * K_w;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  x += size_t(y_row) * K;
  y += size_t(y_row) * N + y_col;
  auto wl = w + size_t(y_col) * K_w;

  const short num_els = short(min(BM, M - y_row));
  const short num_outs = aligned_N ? short(BN) : short(min(BN, N - y_col));

  uint32_t index_next = indices[y_row];
  short offset_next = 0;
  short n = 0;
  while (n < num_els) {
    n++;
    const short offset = offset_next;
    const uint32_t index = index_next;
    offset_next = num_els;
    for (; n < num_els; n++) {
      if (indices[y_row + n] != index) {
        offset_next = n;
        index_next = indices[y_row + n];
        break;
      }
    }
    threadgroup_barrier(mem_flags::mem_none);

    mma_t mma_op(simd_gid, simd_lid);
    loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
    LoaderW loader_w(wl + index * stride_w, K, Ws, simd_gid, simd_lid);

    if (num_els == BM) {
      if (aligned_N || num_outs == BN) {
        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          loader_x.load_unsafe();
          loader_w.load_unsafe();
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_op.mma(Xs, Ws);
          loader_x.next();
          loader_w.next();
        }
      } else {
        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          loader_x.load_unsafe();
          loader_w.load_safe(short2(BK, num_outs));
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_op.mma(Xs, Ws);
          loader_x.next();
          loader_w.next();
        }
      }
    } else {
      if (aligned_N || num_outs == BN) {
        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          loader_x.load_safe(short2(BK, num_els));
          loader_w.load_unsafe();
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_op.mma(Xs, Ws);
          loader_x.next();
          loader_w.next();
        }
      } else {
        for (int k = 0; k < K; k += BK) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          loader_x.load_safe(short2(BK, num_els));
          loader_w.load_safe(short2(BK, num_outs));
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_op.mma(Xs, Ws);
          loader_x.next();
          loader_w.next();
        }
      }
    }

    if constexpr (kOutScale) {
      if (kq_has_out_scale) {
        kq_mma_out_scale(
            mma_op, kq_out_scale_at(out_scale, index, N), y_col, num_outs);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (offset == 0 && offset_next == BM && (aligned_N || num_outs == BN)) {
      mma_op.store_result(y, N);
    } else {
      mma_op.store_result_slice(
          y, N, short2(0, offset), short2(num_outs, offset_next));
    }
  }
}

// BM is a template parameter (64/32/16): sorted prefill batches with few
// rows per expert fragment each row tile into per-expert segments that each
// pay a full-tile mma K-loop, so utilization is ~1/segments-per-tile. The
// dispatch picks the largest BM not much above the batch's rows-per-expert.
// OS 1 gives the kernel the output scale (kq_out_scale.h) of each
// segment's expert.
#define KQ_GATHER_RHS_TPL_0
#define KQ_GATHER_RHS_TPL_1 , true
#define KQ_DEFINE_GATHER_QMM_RHS(CODEC, LOADER) \
  KQ_DEFINE_GATHER_QMM_RHS_OS(CODEC, LOADER, 0)

#define KQ_DEFINE_GATHER_QMM_RHS_OS(CODEC, LOADER, OS)                         \
  template <typename T, int group_size, int bits, bool aligned_N, int BM>      \
  [[kernel]] void kq_##CODEC##_gather_qmm_rhs(                                 \
      const device T* x [[buffer(0)]],                                         \
      const device uint8_t* w [[buffer(1)]],                                   \
      const device uint8_t* scales [[buffer(2)]],                              \
      const device uint32_t* indices [[buffer(3)]],                            \
      device T* y [[buffer(4)]],                                               \
      const constant int& M [[buffer(5)]],                                     \
      const constant int& N [[buffer(6)]],                                     \
      const constant int& K [[buffer(7)]],                                     \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]] KQ_OS_ARG_##OS) {            \
    (void)scales; /* wire-format blocks are self-scaled; no separate scales */ \
    constexpr int BK = 32, BN = 64;                                            \
    constexpr int BK_padded = (BK + 16 / sizeof(T));                           \
    using LoaderW = LOADER<                                                    \
        T,                                                                     \
        BN,                                                                    \
        BK,                                                                    \
        BK_padded,                                                             \
        /*reduction_dim=*/1,                                                   \
        /*tgp_size=*/2 * 2 * SIMD_SIZE>;                                       \
    static_assert(                                                             \
        group_size == LoaderW::weights_per_block,                              \
        #CODEC " gather_qmm_rhs requires group_size == block size");           \
    threadgroup T Xs[BM * BK_padded];                                          \
    threadgroup T Ws[BN * BK_padded];                                          \
    kq_gather_qmm_rhs_impl<                                                    \
        T,                                                                     \
        LoaderW,                                                               \
        aligned_N,                                                             \
        BM,                                                                    \
        BK,                                                                    \
        BN KQ_GATHER_RHS_TPL_##OS>(                                            \
        x,                                                                     \
        w,                                                                     \
        indices,                                                               \
        y,                                                                     \
        Xs,                                                                    \
        Ws,                                                                    \
        M,                                                                     \
        N,                                                                     \
        K,                                                                     \
        tid,                                                                   \
        simd_gid,                                                              \
        simd_lid KQ_OS_PTR_##OS);                                              \
  }

KQ_DEFINE_GATHER_QMM_RHS(q8_0, KqQ8_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q4_0, KqQ4_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q4_1, KqQ4_1BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q5_0, KqQ5_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q5_1, KqQ5_1BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q4_k, KqQ4_KBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q5_k, KqQ5_KBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q6_k, KqQ6_KBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q3_k, KqQ3_KBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q2_k, KqQ2_KBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq4_nl, KqIq4_nlBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq4_xs, KqIq4_xsBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq3_xxs, KqIq3_xxsBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq3_s, KqIq3_sBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq2_xxs, KqIq2_xxsBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq2_xs, KqIq2_xsBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq2_s, KqIq2_sBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq1_s, KqIq1_sBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(iq1_m, KqIq1_mBlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(stq1_0, KqStq1_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(pq2_0, KqPq2_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(q2_0, KqQ2_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(ptq1_0, KqPtq1_0BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS(mxfp4, KqMxfp4BlockLoader)
KQ_DEFINE_GATHER_QMM_RHS_OS(nvfp4, KqNvfp4BlockLoader, 1)

#undef KQ_DEFINE_GATHER_QMM_RHS
#undef KQ_DEFINE_GATHER_QMM_RHS_OS
#undef KQ_GATHER_RHS_TPL_0
#undef KQ_GATHER_RHS_TPL_1

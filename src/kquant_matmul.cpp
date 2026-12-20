// KQuantMatmul primitive: x @ dequant(w). The GPU path dispatches the leaf
// kernels (qmm / qmm_nax / qvm / qmv) from the bundled metallib via
// d.get_kernel(name, lib); the op guarantees row-contiguity before dispatch and
// kernel-name type tokens come from kq_type_string. NAX (tensor-core)
// availability is probed via kq_is_nax_available. qmm_splitk / qmm_nax_splitk
// (KQ_QMM_SPLITK / KQ_QMM_SPLITK_NAX) partition K for the small-M band on
// the steel and NAX tiles respectively; qvm_split_k stays
// omitted - plain qvm is identical with less parallelism. KQuantMatmul itself
// never carries a bias (a separate elementwise add is fine off the
// decode-latency-critical path); the decode-only bias-fused fast path lives in
// the KQuantQmvBias primitive below (qmv_bias), which reuses this file's qmv
// dispatch helpers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "kquant.h"
#include "kquant_codec.h"
#include "kquant_cpu_decode.h"
#include "kquant_internal.h"
#include "kquant_lora_epilogue.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/utils.h" // elem_to_loc
#include "mlx/backend/cpu/encoder.h"
#include "mlx/types/half_types.h"
#include "mlx/utils.h" // env::enable_tf32

#ifdef _METAL_
#include "kquant_metal_internal.h" // shared dispatch helpers
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h" // concatenate
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

#ifdef _METAL_

namespace {

using mx::Stream;
// array / Device / CommandEncoder and the shared dispatch helpers
// (kq_is_nax_available, kquant_qmv_bn, qmv_fast_k_align, codec_has_matmul,
// get_qmv_batch_limit, add_strides_and_shapes, kq_get_kernel) come from
// kquant_metal_internal.h.

// Measured small-BM policy per codec (cold-stream [17408x5120], M5 Max).
// bm32: the BM=32 double-buffered tile wins M13-32 over BM=64 (wins range
// +3% to +45%; excluded codecs measured neutral or worse -- iq2_s -24%,
// the DB loader duplication hurts register-heavy grid dequant).
// route_min: lowest M routed from the mv paths to qmm (0 = mv keeps all
// M <= 12; the flat codecs' and iq1_s's qmm is dequant-ALU-bound at
// 105-150 GB/s, below their mv paths through M12).
// db64_min_n: minimum N for which the M33-64 band dispatches the
// name-suffixed _db (double-buffered Ws) BM=64 qmm_t variant (0 = never).
// Measured per codec and per shape: only q6_k and q8_0 win the band at
// all, and both wins are N-gated (K is not the driver: q6_k at
// [17408x4096] wins +8-12% while [14336x5120] is a wash; the decode
// projection shapes N<=4096 lose -3 to -11%).
// bm128_min_m: lowest M at which the M>=193 band takes the BM=128 tile
// (still inside the even-ceil(M/64) window; never 0, every codec wins
// somewhere). Measured per codec at [17408x5120] and [4096x14336],
// M 224/256/512/1024, paired-process ABBA on M5 Max
// (benchmarks/bench_qmm_bm128_ab.py; re-measure on new silicon):
// - 193: wins from the band start. The dequant-ALU-heavy grid codecs
//   are the strongest (iq2_s/iq2_xs/iq4_xs +4 to +27% everywhere
//   measured; the taller tile amortizes dequant over twice the rows);
//   q6_k is the originally booked +9-25%.
// - 449: M224 (the pad-heaviest measured cell, 32 dead rows) loses
//   -3 to -13% and M256 is small-or-wash, while M512/M1024 win up to
//   +13% (q5_k, q3_k) -- the k-quants, q8_0, and the cheap-loader IQs.
// - 961: the flat quartet only wins the deepest bands (+1-7% at M1024)
//   and loses or washes below.
// Large-M row: the tile, the row-tile fold (swizzle_log, 0 = none), the
// shape floor (M >= min_m at either ceil(M/64) parity, N >= min_n; min_m 0 =
// never) and the K ceiling (max_k: above it the row runs BM=64; 0 = none)
// of the image-generation band. A codec whose tile and floor are not
// measured takes those of its loader class and is marked inherited; max_k
// is measured for every codec with NAX kernels.
struct KqLargeM {
  int bm;
  int bn;
  int wm;
  int wn;
  int swizzle_log;
  int min_m;
  int min_n;
  int max_k;
  bool inherited;
};
struct KqSmallBmPolicy {
  bool bm32;
  int route_min;
  int db64_min_n;
  int bm128_min_m;
  KqLargeM large;
};
static KqLargeM kq_largem_row(const std::string& t);
static KqSmallBmPolicy kq_smallbm_base(const std::string& t);
static KqSmallBmPolicy kq_smallbm_policy(const std::string& t) {
  KqSmallBmPolicy p = kq_smallbm_base(t);
  p.large = kq_largem_row(t);
  return p;
}
static KqSmallBmPolicy kq_smallbm_base(const std::string& t) {
  if (t == "q4_k" || t == "q3_k") {
    return {true, 7, 0, 449};
  }
  if (t == "q2_k" || t == "iq3_xxs") {
    return {true, 8, 0, 449};
  }
  if (t == "q6_k") {
    // +8-17% at N=17408 (any K), wash at 14336, -3/-11% at 4096/1024.
    return {true, 9, 16384, 193};
  }
  if (t == "q8_0") {
    // db64: +2-9% at 17408, +2-4% at 14336, ~0 at 4096, -3/-8% at 1024.
    // route_min 8 post-ushort-loader (forced M8 391 vs mv 378 at 17408).
    return {true, 8, 8192, 449};
  }
  if (t == "q5_k") {
    return {true, 9, 0, 449};
  }
  if (t == "iq3_s") {
    return {true, 9, 0, 193};
  }
  if (t == "iq2_xxs") {
    // No sub-13 route. The tile runs slower than mv_ext and split-K
    // through M 12 (17408x5120 M 10 715 us against 408 and 567).
    return {true, 0, 0, 193};
  }
  if (t == "iq4_xs") {
    return {true, 11, 0, 193};
  }
  // Flat-family entries are post-ushort-loader (the 32-single-byte-load
  // dequant chain was the 105-150 GB/s wall; with it gone these codecs
  // earn sub-13 routes, iq4_nl rejoins bm32 at +27-52% over bm64, and
  // db64 splits: q4_1/q5_0/q5_1 win +9-20% at N=17408 and +2-7% at 8192
  // but lose -5-13% at 1024, while q4_0/iq4_nl stay neutral-to-negative
  // (their loaders are cheap enough that the duplicated Ws buffers cost
  // more occupancy than the latency hiding returns).
  if (t == "q4_0") {
    return {true, 6, 0, 961};
  }
  if (t == "iq4_nl") {
    return {true, 6, 0, 449};
  }
  if (t == "q4_1" || t == "q5_1") {
    return {true, 6, 8192, 961};
  }
  if (t == "q5_0") {
    return {true, 7, 8192, 961};
  }
  if (t == "iq1_s" || t == "stq1_0" || t == "pq2_0" || t == "q2_0" ||
      t == "ptq1_0") {
    // stq1_0 and the Prism codecs start on the iq1_s policy; re-tune with
    // bench_qmm_bm128_ab.
    return {true, 0, 0, 449};
  }
  if (t == "mxfp4") {
    // The iq4_nl tiles without its sub-13 route, whose crossovers were
    // measured against iq4_nl's mat-vec kernels; not measured.
    return {true, 0, 0, 449};
  }
  if (t == "nvfp4") {
    // Measured (median of three ABBA runs): BM=128 takes 1.13-1.16x the
    // BM=64 time at M224, 0.95-0.98x at M256, 0.90-1.01x at M512 and
    // 0.86-0.90x at M1024. bm32 keeps the vocab head at M 13-32 on the
    // un-split BM=32 tile, 1.12-1.19x faster than NAX split-K there. The
    // other routes beat the un-split tile through M 12, so no route_min.
    return {true, 0, 0, 449};
  }
  return {false, 0, 0, 193}; // iq2_xs, iq2_s, iq1_m
}

// Loader classes of the large-M rows: the 256-weight k-quant loaders, the
// 32-weight flat block loaders, and the rest (the IQ grid and ternary
// loaders).
enum class KqLoaderClass { kquant, flat, grid };
static KqLoaderClass kq_loader_class(const std::string& t) {
  if (t == "q2_k" || t == "q3_k" || t == "q4_k" || t == "q5_k" || t == "q6_k") {
    return KqLoaderClass::kquant;
  }
  if (t == "q4_0" || t == "q4_1" || t == "q5_0" || t == "q5_1" || t == "q8_0" ||
      t == "iq4_nl" || t == "mxfp4") {
    return KqLoaderClass::flat;
  }
  return KqLoaderClass::grid;
}

// K above which BM=128 runs slower than BM=64 from M 4096, the largest K
// before the first measured loss of more than 1% (geometric mean over M
// 4128, 8256 and 16384 at N 4096, K 10240, 12288 and 16384; K 3840 and
// 4096 win for every codec). 0: no loss up to K 16384. On the BK=128 tiles
// q3_k, q5_k, q6_k, iq2_s, iq2_xs, iq3_s and iq3_xxs win at every K, and so
// do iq1_s, iq1_m, iq2_xxs, iq4_xs, ptq1_0 and nvfp4 on BK=64 (nvfp4
// 0.89-0.96x at every K from 4096 to 16384, median of three runs, with
// benchmarks/bench_qmm_bm128_ab.py --tile-ab). A ceiling holds for the
// codec's default K tile. q2_0 takes the pq2_0 ceiling and mxfp4 the
// iq4_nl one; they are not measured.
static int kq_largem_max_k(const std::string& t) {
  if (t == "q2_k" || t == "pq2_0" || t == "q2_0") {
    return 4096;
  }
  if (t == "q4_k" || t == "q8_0" || t == "q4_0" || t == "q4_1" || t == "q5_0" ||
      t == "q5_1") {
    return 10240;
  }
  if (t == "iq4_nl" || t == "mxfp4" || t == "stq1_0") {
    return 12288;
  }
  return 0;
}

// Measured on M5 Max with benchmarks/bench_dit_shapes.py at the DiT rows
// (4096 to 33792). A row with inherited = true takes its loader class's
// tile and floor. Measured rows: BM=128 is faster than BM=64 at every
// odd-tile row from 4096 up to the K ceiling, and every row-tile fold is
// slower than none.
static KqLargeM kq_largem_row(const std::string& t) {
  const int max_k = kq_largem_max_k(t);
  if (t == "q4_k" || t == "q5_k" || t == "q6_k" || t == "q8_0") {
    return {128, 64, 2, 2, 0, 4096, 0, max_k, false};
  }
  switch (kq_loader_class(t)) {
    case KqLoaderClass::kquant:
      return {128, 64, 2, 2, 0, 4096, 0, max_k, true};
    case KqLoaderClass::flat:
      return {128, 64, 2, 2, 0, 4096, 0, max_k, true};
    case KqLoaderClass::grid:
      return {128, 64, 2, 2, 0, 4096, 0, max_k, true};
  }
  return {128, 64, 2, 2, 0, 4096, 0, max_k, true};
}

// Shape-adjusted sub-13 route threshold. The table crossovers were tuned
// at [17408x5120]; they hold for N >= 8192 but sit too low for strong-mv
// codecs at decode projection shapes, where the qmm grid is only
// ceil(N/64) threadgroups and the in-tile K walk serializes (measured at
// [4096x14336] down, [4096x4096] q/o, [1024x4096] GQA k/v). Weak-mv
// codecs (q4_k, q2_k, q5_k) measured clean at all three shapes
// and keep the table value; iq4_xs loses its whole M11-12 window at
// small N and drops the route there.
static int kq_smallm_route_min(const std::string& t, int N, int K) {
  int m = kq_smallbm_policy(t).route_min;
  if (m == 0) {
    return 0;
  }
  if (t == "q6_k" && N >= 100000) {
    // Vocab-head N shifts the q6_k crossover down one: the mv paths decay
    // faster with N (M8 at N=248320 reads 237 GB/s vs 307 at N=17408)
    // while qmm holds 289-299. 100k separates vocab heads (128k-262k)
    // from the largest dense FFN rows (~53k).
    return 8;
  }
  if (N >= 8192) {
    return m;
  }
  if (t == "q6_k") {
    return (K >= 8192 || N <= 2048) ? 12 : 11;
  }
  if (t == "q8_0") {
    // q8_0's mv is the strongest in the fleet (500 GB/s at M5); even with
    // the ushort loader the qmm never beats it below M13 at decode
    // projection shapes (down M8 246 vs 374 mv, kv M12 324 vs 332). The
    // M13+ BM=32 tile is separate and keeps its win.
    return 0;
  }
  if (t == "q4_0" || t == "q4_1" || t == "iq4_nl") {
    // Down-projection K walk pushes the crossover to 8 (q4_0 M8 251 vs
    // 227 mv at [4096x14336], iq4_nl 232 vs 221); kv shapes cross at 7.
    // iq4_nl crossovers are measured on its bm32 tile.
    return K >= 8192 ? 8 : 7;
  }
  if (t == "q5_0" || t == "q5_1") {
    return 8;
  }
  if (t == "q3_k") {
    return N <= 2048 ? 8 : m;
  }
  if (t == "iq3_xxs") {
    return N <= 2048 ? 10 : m;
  }
  if (t == "iq3_s") {
    return 12;
  }
  if (t == "iq4_xs") {
    return 0;
  }
  return m;
}

// Codecs with a split-K kernel and its bm8/bm16 tile arms. Gates both the
// route and the tile pick, so the two cannot drift apart.
static bool kq_splitk_codec(const std::string& t) {
  return t == "q4_k" || t == "q5_k" || t == "q6_k" || t == "q3_k" ||
      t == "q2_k" || t == "q8_0" || t == "iq4_xs" || t == "iq4_nl" ||
      t == "iq3_xxs" || t == "iq3_s" || t == "iq2_xxs" || t == "iq2_xs" ||
      t == "iq2_s" || t == "iq1_s" || t == "iq1_m" || t == "stq1_0" ||
      t == "pq2_0" || t == "q2_0" || t == "ptq1_0" || t == "q4_0" ||
      t == "q4_1" || t == "q5_0" || t == "q5_1" || t == "nvfp4" || t == "mxfp4";
}

// Non-NAX default split-K entry M per codec (0 = env lever only).
// Below the entry, the mv paths win. From the entry through M32,
// qmm_splitk is flat at the measured shapes (the bm8 tile carries
// M <= 8, bm16 M 9-16, BM=32 M 17-32). The default route decays past
// M~4 and falls into the plain qmm_t hole at M13.
//
// Two device tables, picked at dispatch. On NAX silicon this route only
// runs with NAX off (KQ_DISABLE_NAX, or a codec with no NAX kernels);
// the band is otherwise served by kq_splitk_nax_min_m. That ALU path
// crosses later than pre-NAX silicon does. Measured 2026-08-13 on M5
// Max under KQ_DISABLE_NAX=1, three shapes; wins from the entry are
// 2.0-2.3x.
static int kq_splitk_min_m_nax_alu(const std::string& t) {
  if (t == "q4_k" || t == "q3_k" || t == "iq3_xxs" || t == "iq4_nl") {
    return 8;
  }
  if (t == "q4_0" || t == "q4_1") {
    // Inherited from q4_k; not measured on NAX silicon.
    return 8;
  }
  if (t == "q5_k" || t == "q5_0" || t == "q5_1") {
    // q5_0 and q5_1 inherit q5_k; not measured on NAX silicon.
    return 10;
  }
  if (t == "q6_k" || t == "iq3_s") {
    return 12;
  }
  if (t == "q2_k" || t == "q8_0" || t == "iq4_xs" || t == "iq2_s") {
    return 16;
  }
  return 0;
}

// Pre-NAX silicon, bm8 tile. Measured 2026-08-21 on M3 Max at
// [17408x5120], [5120x17408] and [10240x5120] (the Qwen3.8-27B
// projections), synthetic wire, KQ_QMM_SPLITK=16 against the default
// route, two process-paired runs per arm. Entry is the lowest M with
// no regression on any shape; the tile below the entry:
// - q4_k, q6_k, q2_k, iq2_xxs: 0.81-0.95x at M4, 0.69-0.81x at M5.
//   Entry 4. q2_k entered at the M13 hole before the bm8 tile.
// - q5_k, q8_0, iq4_nl, iq3_xxs, iq3_s: 0.93-1.00x at M4, 0.72-0.97x
//   at M5 (q8_0 is a tie at M5, 0.97-1.00, and wins 0.74-0.81x at
//   M6). Entry 5.
// - q3_k: 1.03-1.08x at M5, ties at M6. Entry 6.
// - iq4_xs: 1.29-1.32x at M6, 0.90-0.96x at M8. Entry 8 (was 10 on
//   the bm16 tile).
// - iq2_s: 1.37-1.43x at M6, 1.01-1.03x at M8; the bm16 tile wins
//   from M10. Entry 8, unchanged.
// - iq2_xs: 1.02-1.06x at M8, 0.79-1.05x at M12, 0.72-0.74x at M16.
//   Entry 12.
// - iq1_s and iq1_m: their tiles cost 3-4x iq2_xxs's per weight, so
//   the mv paths win through M12 (0.68-1.87x); the default falls to
//   plain qmm_t at M13 and the tile wins 0.72-0.84x at M16. Entry 13.
// - stq1_0: 1.02-1.05x at M5, 0.94-0.97x at M4, 1.15-1.49x through
//   M12. Entry 5.
// - q4_0, q4_1, q5_0, q5_1 (measured 2026-09-22 at the first two
//   shapes, M 2-32; before this their only band kernel was mv_ext,
//   which decays to 0.22x of the tile by M16): q4_0 0.90x at M5,
//   1.03x at M4; q5_0 0.94-1.03x at M4, 0.88-0.92x at M5; q4_1 and
//   q5_1 0.89-0.97x at M4, 1.14x at M3. Entries 5, 4, 5, 4; from M6
//   the tile wins 1.3-2.8x on every shape.
// The bm16 tile that preceded bm8 entered q4_k/q3_k/q5_k/q6_k/iq3_s/
// iq3_xxs/iq4_nl at 6, iq2_s and q8_0 at 8, iq4_xs at 10.
// Widest M the Prism verify_qmv kernels serve by default.
static int kq_prism_verify_max_m() {
  return 4;
}

// Entry M of the register-resident MMA verify route (verify_mma), which
// runs through M8. Measured on M3 Max at gate (17408x5120) and down
// (5120x17408) against the route it displaces (verify_qmv or mv_ext
// through M4, the bm8 tile from M5). bf16 activations: pq2_0 0.89-0.93x
// at M2, 1.15-1.16x at M3, 1.64-1.72x at M8; ptq1_0 1.00-1.02x at M2,
// 1.20-1.23x at M3, 1.96-2.02x at M8; q4_0 1.20-1.25x at M2, 1.38x at
// M3, 1.46-1.51x at M8. verify_qmv runs faster on f16 activations (pq2_0
// M3 141 vs 179 us at gate), which moves the pq2_0 entry to M4 there
// (0.93-1.02x at M3, 1.17-1.21x at M4); ptq1_0 holds M3 on f16
// (1.05-1.12x) and q4_0 M2 (1.09-1.23x). Below the entry the mat-vec
// kernels hold. q4_1 was measured on M3 Max over the Flint projection and
// head shapes (N 512 to 150144, K 1024 to 6144) and the Qwen3.8-27B ones,
// against its old route, process-paired, on both activation types. At M2
// and M3 verify_qmv runs faster at K 2048 and below (0.57-0.99x at M2,
// 0.61-0.91x at M3). From M4, where the old route is the bm8 split-K tile,
// the kernel runs 1.00-1.4x faster (geometric mean 1.10-1.25x per M).
// nvfp4 has no entry until it is measured on a GPU without NAX.
static int kq_verify_mma_min_m(const std::string& t, bool f16) {
  if (t == "pq2_0" || t == "q2_0") {
    return f16 ? 4 : 3;
  }
  if (t == "ptq1_0") {
    return 3;
  }
  if (t == "q4_0") {
    return 2;
  }
  if (t == "q4_1") {
    return 4;
  }
  return 0;
}

// NAX GPUs: entry M of verify_mma against the default route it displaces
// (verify_qmv, mv_ext or the BM=32 tile below the NAX split-K entry, NAX
// split-K from it). Measured on M5 Max over the eight Bonsai / Qwen3.8-27B
// projection and head shapes with the weights streamed from DRAM
// (benchmarks/bench_verify_routes.py); the entry is the lowest M with no
// regression on any shape, and bf16 and f16 activations agree. bf16:
// pq2_0 0.93-1.13x at M4, 1.09-1.31x at M5, 1.55-2.09x at M8; ptq1_0
// 1.00-1.17x at M3, 2.5-3.1x at M8; q4_0 0.94-1.07x at M4, 1.03-1.41x at
// M5, 1.10-1.39x at M8. f16: pq2_0 0.91-1.01x at M4, 1.16-1.33x at M5;
// ptq1_0 1.05-1.18x at M3; q4_0 0.86-1.39x at M4, 1.10-1.46x at M5.
// q4_1 takes the q4_0 entry, not measured.
static int kq_verify_mma_min_m_nax(const std::string& t) {
  if (t == "pq2_0" || t == "q2_0" || t == "q4_0" || t == "q4_1") {
    return 5;
  }
  if (t == "ptq1_0") {
    return 3;
  }
  return 0;
}

// verify_nax entry on NAX GPUs; 0 = no kernel for the codec. The entry is
// the lowest M from which the kernel is within 1.03x of the route it
// displaces at every larger M on every Qwen3.8-27B projection and head
// shape (M5 Max, bf16). q8_0 at M 5 is faster over a forward but 1.05x
// slower at N 6144, K 5120. q4_0 holds M 3 on both of its kernels, and
// q4_1 takes that entry, not measured. q6_k enters at M 5 (at M 4 it ran
// up to 1.04x slower than mv_ext on bfloat16 and up to 1.08x on float16),
// and at M 3 on a vocab head (N >= 100000, as in kq_smallm_route_min),
// where mv_ext decays with N and the kernel ran 1.09-1.16x faster at M 3.
//
// q3_k and q2_k enter at M 4. At M 3, N 6144, K 5120 ran 1.04x and 1.12x
// slower than the fastest other route on bf16, and q2_k up to 1.17x on
// f16. On a vocab head they enter at M 3, where the kernel ran 1.04-1.21x
// faster. Their entries were also checked at N 1024 to 4096 on K 4096 to
// 8960 and both activation types. There q2_k runs up to 1.14x slower than
// mv_ext at M 4, so it enters at M 5 up to N 4096. q3_k keeps M 4 there
// and runs within 1.03x of the fastest other route, except at N 2048, K
// 4096 on f16, where it runs 1.04-1.06x behind mv_ext, about 1 us.
//
// iq4_xs and iq4_nl run the kernel at the rate of q4_k, flat in M, and
// their mat-vec routes run faster than q4_k's at M 2 to 4, so the entry
// moves with the shape. It was fitted on bf16 over 32 shapes of N 1024 to
// 248320 and K 2048 to 17408. K 6144 and wider enters at M 3 (0.79-1.01x
// of the default route), K 4096 to 5120 at M 4 (0.79-1.00x), a narrower K
// at M 4 from N 10240 (0.91-1.03x) and at M 5 below it (0.88-1.00x, and
// 1.04-1.08x at N 4096, K 2560, about 1 us). Under N 2048 the kernel ran
// up to 1.19x slower through M 5 and has no entry. On float16 the mat-vec
// routes run faster and the kernel the same, so an entry under M 5 moves
// up one row: at the bf16 entries the kernel ran up to 1.10x slower on K
// 4096 and 1.21x at N 12288, K 2560. A vocab head keeps M 3 on both types
// (0.97x).
//
// nvfp4 was fitted the same way on bf16 and f16 over 24 shapes of N 256 to
// 248320 and K 2048 to 17408, against the routes of its kq_nax_small_m row
// with per-row qmv off. Times below are of the kernel against the route it
// displaces at the entry. Per-row qmv runs ahead of the entry, through M 2
// above N 1024 (M 1 on a vocab head) and M 3 at N 513 to 1024. A vocab
// head enters at M 3 (0.91x
// on bf16, 0.96x on f16). N 512 and below has no entry: past its qmv limit
// the kernel ran 0.92x the time of NAX split-K at K 2048 but 1.01-1.06x from
// K 4096. N 513 to 1024 enters at M 2 (0.75-0.86x). N 1025 to 2048 enters
// at M 3 from K 4096 (0.68-0.85x) and at M 4 below it (0.95-1.00x). Wider N
// enters at M 2 from K 6144 (0.91-1.01x). Under K 6144 it enters at M 3 on
// bf16 (0.94-1.02x, but 1.09x at N 18560, K 4096, where mv_ext holds M 3)
// and at M 4 on f16 (0.77-0.95x). At M 8 the kernel takes 0.64-0.91x the
// time of NAX split-K from N 2048, and 0.66-0.70x on a vocab head.
static int kq_verify_nax_min_m(const std::string& t, int N, int K, bool f16) {
  if (t == "iq4_xs" || t == "iq4_nl") {
    if (N >= 100000) {
      return 3;
    }
    if (N < 2048) {
      return 0;
    }
    const int m = K >= 6144 ? 3 : (K >= 4096 || N >= 10240) ? 4 : 5;
    return f16 ? std::min(5, m + 1) : m;
  }
  if (t == "pq2_0" || t == "q2_0" || t == "q4_0" || t == "q4_1" ||
      t == "q4_k" || t == "q5_k") {
    return 3;
  }
  if (t == "nvfp4") {
    if (N >= 100000) {
      return 3;
    }
    if (N <= 512) {
      return 0;
    }
    if (N <= 1024) {
      return 2;
    }
    if (N <= 2048) {
      return K >= 4096 ? 3 : 4;
    }
    if (K >= 6144) {
      return 2;
    }
    return f16 ? 4 : 3;
  }
  if (t == "q8_0") {
    return 6;
  }
  if (t == "q6_k") {
    return N >= 100000 ? 3 : 5;
  }
  if (t == "q3_k") {
    return N >= 100000 ? 3 : 4;
  }
  if (t == "q2_k") {
    return N >= 100000 ? 3 : N > 4096 ? 4 : 5;
  }
  return 0;
}

static int kq_splitk_min_m(const std::string& t) {
  if (kq_is_nax_available()) {
    return kq_splitk_min_m_nax_alu(t);
  }
  if (t == "q4_k" || t == "q6_k" || t == "q2_k" || t == "iq2_xxs" ||
      t == "q4_1" || t == "q5_1" || t == "nvfp4") {
    return 4;
  }
  if (t == "q5_k" || t == "q8_0" || t == "iq4_nl" || t == "iq3_xxs" ||
      t == "iq3_s" || t == "stq1_0" || t == "pq2_0" || t == "q2_0" ||
      t == "ptq1_0" || t == "q4_0" || t == "q5_0") {
    return 5;
  }
  if (t == "q3_k") {
    return 6;
  }
  if (t == "iq4_xs" || t == "iq2_s") {
    return 8;
  }
  if (t == "iq2_xs") {
    return 12;
  }
  if (t == "iq1_s" || t == "iq1_m") {
    return 13;
  }
  return 0;
}

// NAX GPUs: small-M route limits per codec. qmv_m[b] is the widest M
// that per-row qmv serves in N bucket b (N <= 512, N <= 1024, N <= 2048,
// larger), and 1 leaves it at M 1. Each row reads the weight again, the
// later rows from the cache, and the qmv grid grows with M where the
// mat-vec kernels' grid is bound by N, so qmv holds widest at small N
// and on the codecs whose M=1 kernel runs near the bandwidth floor. NAX
// split-K enters at splitk_small for N <= 1024 and at splitk above (0 =
// env lever only). The un-split BM=32 grid is ceil(N/64) threadgroups
// with a serial in-tile K walk, and split-K multiplies the threadgroup
// count. Between qmv and split-K, the verify routes (verify_nax for
// pq2_0, q4_0, q4_1, q8_0, q2_k to q6_k and nvfp4, verify_mma for
// ptq1_0) keep their own entries through M 8, so those codecs' split-K
// entries take only the widths above M 8 and the calls verify_nax
// declines. Other codecs run the mat-vec kernels (mv_ext, verify_qmv)
// there, or the BM=32 tile from kq_smallm_route_min where that sits below
// the split-K entry (q6_k at vocab-head N, M 8, on the calls verify_nax
// declines).
//
// Fitted on M5 Max to the fastest route per cell over 22 codecs and 14
// shapes (N 256-17408, K 2048-17408), M 2-12 on the projection shapes
// and M 2-8 on the smaller ones, with every route forced through
// KQ_QMM_ROUTE in one process (benchmarks/bench_verify_routes.py).
// Over those 2640 cells the table's route runs at 1.008x the fastest
// (geometric mean) against 1.24x for the entries it replaces, and 112
// cells run more than 5% slow against 1376. On 10 held-out shapes it
// runs at 1.02x. The widest gains are q4_k and q4_1 at M 7 (1.7-1.9x on
// the projection shapes, up to 9x at N 256, where the BM=32 tile ran),
// iq2_xs and iq2_s at M 8-12 (2.1-2.2x), and qmv at M 2 on N <= 1024
// (1.1-3x). Above N 1024, iq2_xxs keeps the mat-vec kernels through
// M 12, where its split-K tile runs 1.2-3.6x slower. These figures cover
// the table's own routes. verify_nax takes its band from them where it
// measured faster. The nvfp4 row was fitted the same way on bf16 and f16
// over 16 shapes (N 256 to 248320, K 2048 to 17408) and held out on 8 (N
// 512 to 14336, K 2048 to 14336), with its verify_nax entries. It
// runs at 1.012-1.014x the fastest route on the fitted cells and
// 1.009-1.013x on the held-out ones, against 1.051-1.061x and 1.020-1.027x
// for its previous row, fitted before the mat-vec decode got faster.
// q4_1 was fitted without its verify routes; it now takes the q4_0 row,
// which was fitted with them, and is not measured on it.
struct KqNaxSmallM {
  int qmv_m[4];
  int splitk_small;
  int splitk;
};
static KqNaxSmallM kq_nax_small_m(const std::string& t) {
  if (t == "q6_k") {
    return {{7, 2, 1, 1}, 8, 9};
  }
  if (t == "q8_0") {
    // qmv stops at M 5 for N <= 1024, where verify_nax is faster from M 6.
    return {{7, 5, 2, 1}, 2, 7};
  }
  if (t == "q4_k") {
    return {{8, 5, 4, 2}, 2, 5};
  }
  if (t == "q5_k") {
    return {{7, 3, 2, 1}, 2, 5};
  }
  if (t == "q3_k") {
    return {{7, 3, 1, 1}, 5, 5};
  }
  if (t == "q2_k") {
    return {{8, 5, 3, 2}, 2, 5};
  }
  if (t == "q4_0" || t == "q4_1") {
    return {{8, 6, 3, 2}, 8, 8};
  }
  if (t == "q5_0") {
    return {{3, 3, 2, 1}, 2, 4};
  }
  if (t == "q5_1") {
    return {{4, 3, 2, 1}, 2, 4};
  }
  if (t == "iq4_nl") {
    return {{4, 3, 2, 1}, 2, 5};
  }
  if (t == "iq4_xs" || t == "iq3_xxs") {
    return {{5, 3, 2, 1}, 2, 5};
  }
  if (t == "iq3_s") {
    return {{2, 2, 1, 1}, 2, 5};
  }
  if (t == "iq2_xxs") {
    return {{8, 5, 2, 1}, 9, 13};
  }
  if (t == "iq2_xs") {
    return {{1, 1, 1, 1}, 2, 4};
  }
  if (t == "iq2_s") {
    return {{5, 2, 1, 1}, 2, 5};
  }
  if (t == "iq1_s") {
    return {{8, 3, 1, 1}, 2, 6};
  }
  if (t == "iq1_m") {
    return {{8, 3, 1, 1}, 6, 8};
  }
  if (t == "stq1_0") {
    return {{3, 1, 1, 1}, 2, 3};
  }
  if (t == "pq2_0" || t == "q2_0" || t == "ptq1_0") {
    return {{8, 5, 3, 2}, 9, 9};
  }
  if (t == "nvfp4") {
    // At N 512 and below the qmv limit moves with K: per-row qmv ran fastest
    // through M 8 at K 2048 to 4096 and through M 4 at K 8192, so the row
    // takes M 6, 1.00-1.07x the fastest route per shape over M 2 to 12. At
    // N 1024 it takes M 3, where qmv ran 1.08-1.5x faster than verify_nax
    // at K 2048 to 5120 and 1.05x slower at K 8192. Above N 1024 it takes M
    // 2 (1.00-1.10x the fastest route), except on a vocab head, where
    // mv_ext ran 1.17-1.29x faster (kq_nax_qmv_max_m).
    return {{6, 3, 2, 2}, 2, 6};
  }
  if (t == "mxfp4") {
    // Fitted across N 256 to 128000, K 2048 to 8192, bf16 and f16: per-row
    // qmv beats mv_ext through M 8 at N <= 512, M 6 at N <= 1024, M 5 at
    // N <= 2048 and M 2 above (except vocab heads, kq_nax_qmv_max_m), while
    // NAX split-K takes M >= 7 at N <= 1024 and M >= 6 above.
    return {{8, 6, 5, 2}, 7, 6};
  }
  return {{1, 1, 1, 1}, 0, 0};
}

// Widest M per-row qmv serves by default on NAX GPUs.
static int kq_nax_qmv_max_m(const std::string& t, int N) {
  if ((t == "nvfp4" || t == "mxfp4") && N >= 100000) {
    return 1;
  }
  const int b = N <= 512 ? 0 : N <= 1024 ? 1 : N <= 2048 ? 2 : 3;
  return kq_nax_small_m(t).qmv_m[b];
}

// Default NAX split-K entry M (0 = env lever only).
static int kq_splitk_nax_min_m(const std::string& t, int N) {
  const KqNaxSmallM p = kq_nax_small_m(t);
  return N <= 1024 ? p.splitk_small : p.splitk;
}

// Integer value of an environment lever (kq_env_lever): `unset` when the
// variable is absent, empty or not a value the lever takes.
static int kq_env_int(const char* name, int unset) {
  return kq_env_lever(name, unset);
}

// KQ_TUNE_LIVE=1, read once per process, makes the tile levers below read
// their variables on every dispatch, so one process can switch tiles
// between calls on one resident copy of the weights. Without it each tile
// lever keeps its first read for the life of the process.
static bool kq_tune_live() {
  static const bool live = kq_env_int("KQ_TUNE_LIVE", 0) != 0;
  return live;
}

// KQ_NAX_SMALL_BM: 0 = off, 2 = force bm32 for policy-excluded codecs,
// unset or 1 = per-codec policy. Read by the BM=32 tile pick in qmm_nax
// and by the small-M qmm route in eval_gpu_base.
static int kq_nax_small_bm_mode() {
  static const int cached = kq_env_int("KQ_NAX_SMALL_BM", 1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_SMALL_BM", 1) : cached;
}

// KQ_NAX_BM128: 0 = off, 1 = floor 193 for all codecs, 2 = no floor,
// unset (-1) = per-codec floor.
static int kq_nax_bm128_mode() {
  static const int cached = kq_env_int("KQ_NAX_BM128", -1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_BM128", -1) : cached;
}

// KQ_NAX_BM128_ODD_M: lowest M at which the BM=128 tile also runs when
// ceil(M/64) is odd, 0 = never (the parity rule at every M), unset (-1) =
// min_m of the codec's large-M row. The row-live guard in the tile skips
// the A loads and MMA of the dead simdgroup row of the last row tile, so
// there the half-live tile does the loads and MMA of one BM=64 tile.
// KQ_NAX_BM128_MIN_TPC: the fewest threadgroups a GPU core the BM=128 grid
// needs (default 3, 0 = no floor); below it the tile stays BM=64.
static int kq_nax_bm128_min_tpc() {
  static const int cached = kq_env_int("KQ_NAX_BM128_MIN_TPC", 3);
  return kq_tune_live() ? kq_env_int("KQ_NAX_BM128_MIN_TPC", 3) : cached;
}

static bool kq_nax_bm128_underfilled(int M, int N) {
  const int tpc = kq_nax_bm128_min_tpc();
  const long grid = static_cast<long>((M + 127) / 128) * ((N + 63) / 64);
  return tpc > 0 && grid < static_cast<long>(tpc) * gpu_core_count();
}

static int kq_nax_bm128_odd_m() {
  static const int cached = kq_env_int("KQ_NAX_BM128_ODD_M", -1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_BM128_ODD_M", -1) : cached;
}

// KQ_NAX_BM32_FILL: the widest BM=64 grid, in threadgroups, that the BM=32
// tile takes over from M 129 on any codec with that tile; 0 = never, as is
// KQ_NAX_SMALL_BM=0. Unset:
// q8_0 past the tuned core count, up to half a threadgroup a GPU core.
// There each threadgroup walks K alone while most of the GPU idles, and
// the BM=32 tile does half the matrix work a K step. Same bits.
//
// On an 80-core M5 Ultra, q8_0 on bfloat16, BM=32 over BM=64 time of one
// call an eval: 0.74-0.94 on grids of 3 to 192 threadgroups (N 64 to 4096,
// K 2048 to 8192, M 129 to 8192) and 1.30-1.56 from 256. With sibling
// calls in one eval the crossing follows the sum of their grids: 4 calls
// 0.87-0.97 through 48 a call and 1.25-1.34 at 64, 8 calls 0.87-0.96
// through 16 and 1.14-1.22 at 32. q4_k, q5_k, q3_k and q6_k ran 0.92-1.13
// on the same grids (their BM=64 tile walks K 128 a step), q4_0, q5_1 and
// iq4_xs 0.84-0.99.
static int kq_nax_bm32_fill_env() {
  static const int cached = kq_env_int("KQ_NAX_BM32_FILL", -1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_BM32_FILL", -1) : cached;
}

static bool kq_nax_bm32_fill(int M, int N, const std::string& t) {
  if (M <= 128 || kq_nax_small_bm_mode() == 0) {
    return false;
  }
  const int64_t grid = static_cast<int64_t>((M + 63) / 64) * ((N + 63) / 64);
  const int lever = kq_nax_bm32_fill_env();
  if (lever >= 0) {
    return grid <= lever && kq_smallbm_policy(t).bm32;
  }
  const int cores = gpu_core_count();
  return t == "q8_0" && cores > kq_tuned_cores && 2 * grid <= cores;
}

// KQ_NAX_<codec>_BK128 (KQ_NAX_Q6K_BK128, KQ_NAX_Q4_0_BK128,
// KQ_NAX_IQ3_S_BK128, ...): K tile of the codec on the BM=64 and BM=128
// tiles, 1 = 128, 0 = 64, unset = the codec's default. Codecs not listed
// keep BK=64: q8_0, q5_1, iq4_xs, iq1_s and iq1_m measured slower on
// BK=128 at diffusion model rows.
struct KqBk128Lever {
  const char* type;
  const char* env;
  int dflt;
};
static constexpr KqBk128Lever kq_nax_bk128_levers[] = {
    {"q6_k", "KQ_NAX_Q6K_BK128", 1},
    {"q5_k", "KQ_NAX_Q5K_BK128", 1},
    {"q3_k", "KQ_NAX_Q3K_BK128", 1},
    {"q4_k", "KQ_NAX_Q4K_BK128", 1},
    {"q4_0", "KQ_NAX_Q4_0_BK128", 1},
    {"q4_1", "KQ_NAX_Q4_1_BK128", 1},
    {"q5_0", "KQ_NAX_Q5_0_BK128", 1},
    {"iq4_nl", "KQ_NAX_IQ4_NL_BK128", 1},
    {"mxfp4", "KQ_NAX_MXFP4_BK128", 1},
    {"iq3_xxs", "KQ_NAX_IQ3_XXS_BK128", 1},
    {"iq3_s", "KQ_NAX_IQ3_S_BK128", 1},
    {"iq2_xxs", "KQ_NAX_IQ2_XXS_BK128", 1},
    {"iq2_xs", "KQ_NAX_IQ2_XS_BK128", 1},
    {"iq2_s", "KQ_NAX_IQ2_S_BK128", 1},
};
static constexpr int kq_nax_bk128_codecs =
    sizeof(kq_nax_bk128_levers) / sizeof(kq_nax_bk128_levers[0]);
static int kq_nax_bk128_slot(const std::string& t) {
  for (int j = 0; j < kq_nax_bk128_codecs; j++) {
    if (t == kq_nax_bk128_levers[j].type) {
      return j;
    }
  }
  return -1;
}
static bool kq_nax_bk128_on(const std::string& t) {
  const int i = kq_nax_bk128_slot(t);
  if (i < 0) {
    return false;
  }
  static const std::array<bool, kq_nax_bk128_codecs> cached = [] {
    std::array<bool, kq_nax_bk128_codecs> a{};
    for (int j = 0; j < kq_nax_bk128_codecs; j++) {
      a[j] = kq_env_flag(
                 kq_nax_bk128_levers[j].env, kq_nax_bk128_levers[j].dflt) != 0;
    }
    return a;
  }();
  const KqBk128Lever& l = kq_nax_bk128_levers[i];
  return kq_tune_live() ? kq_env_flag(l.env, l.dflt) != 0 : cached[i];
}

// KQ_NAX_DB64: 0 = off, 1 = no N floor, unset (-1) = per-codec N floor.
static int kq_nax_db64_mode() {
  static const int cached = kq_env_int("KQ_NAX_DB64", -1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_DB64", -1) : cached;
}

// KQ_NAX_SWIZZLE: row-tile fold log on the BM=64 and BM=128 tiles, 0 =
// off, unset (-1) = swizzle_log of the codec's large-M row where that row
// applies and off elsewhere.
static int kq_nax_swizzle_log() {
  static const int cached = kq_env_int("KQ_NAX_SWIZZLE", -1);
  return kq_tune_live() ? kq_env_int("KQ_NAX_SWIZZLE", -1) : cached;
}

// KQ_SPLITK_F32 picks the dtype of the K-slice partials of the split-K
// routes (qmm_splitk, verify_mma, verify_nax, qmm_nax_splitk). Unset
// (default): float16 activations store float partials, since a float16
// partial can pass 65504 where the sum does not, and bfloat16 activations
// store bfloat16 partials, which round every slice once more before the
// fold. 1 = float partials for both, so the fold rounds the result once;
// 0 = partials in the activation dtype for both. Read once per process
// unless KQ_TUNE_LIVE=1.
static int kq_splitk_f32_mode() {
  static const int cached = kq_env_flag("KQ_SPLITK_F32", -1);
  return kq_tune_live() ? kq_env_flag("KQ_SPLITK_F32", -1) : cached;
}

// Partial dtype and kernel name suffix of a split-K call. The ops cast
// float32 activations to bfloat16, so dt is bfloat16 or float16, the
// only types with split kernels.
struct KqSplitkPartials {
  mx::Dtype dtype;
  std::string suffix;
};

static KqSplitkPartials kq_splitk_partials(mx::Dtype dt, bool f32) {
  if (f32) {
    return {mx::float32, "_pf32"};
  }
  return {dt, ""};
}

static KqSplitkPartials kq_splitk_partials(mx::Dtype dt) {
  const int mode = kq_splitk_f32_mode();
  return kq_splitk_partials(dt, mode < 0 ? dt == mx::float16 : mode != 0);
}

// The partials of a split-K call with an output scale are float for
// float16 activations whatever KQ_SPLITK_F32 says, since an unscaled
// float16 partial can pass 65504.
static KqSplitkPartials kq_splitk_partials(mx::Dtype dt, const KqOutScale& os) {
  if (os && dt == mx::float16) {
    return kq_splitk_partials(dt, true);
  }
  return kq_splitk_partials(dt);
}

// KQ_QMM_LOG set (any value): the quantized matmul and mat-vec kernels log
// the kernel name and shape of each dispatch to stderr.
static bool kq_qmm_log() {
  static const bool cached = kq_getenv("KQ_QMM_LOG") != nullptr;
  return kq_tune_live() ? kq_getenv("KQ_QMM_LOG") != nullptr : cached;
}

// A qmm tile: rows and columns per threadgroup, and the grid of
// simdgroups over them.
struct KqTile {
  int bm;
  int bn;
  int wm;
  int wn;
};

static std::string kq_tile_string(const KqTile& t) {
  return std::to_string(t.bm) + "," + std::to_string(t.bn) + "," +
      std::to_string(t.wm) + "," + std::to_string(t.wn);
}

// Reads a tile override "bm,bn,wm,wn". Unset or empty gives none, and a
// malformed value raises with the lever name.
static std::optional<KqTile> kq_read_tile(const char* lever) {
  const char* e = kq_getenv(lever);
  if (e == nullptr || e[0] == '\0') {
    return std::nullopt;
  }
  KqTile t{};
  char tail = 0;
  const int n =
      std::sscanf(e, "%d,%d,%d,%d%c", &t.bm, &t.bn, &t.wm, &t.wn, &tail);
  if (n != 4 || t.bm <= 0 || t.bn <= 0 || t.wm <= 0 || t.wn <= 0) {
    throw std::invalid_argument(
        std::string("[mlx_kquant] ") + lever + "=" + e +
        " is not bm,bn,wm,wn (four positive integers).");
  }
  return t;
}

// KQ_NAX_TILE pins the NAX qmm_t tile of transpose calls in place of the
// BM=32, BM=64 and BM=128 policy. Read once per process unless
// KQ_TUNE_LIVE=1.
static std::optional<KqTile> kq_nax_tile() {
  static const std::optional<KqTile> cached = kq_read_tile("KQ_NAX_TILE");
  return kq_tune_live() ? kq_read_tile("KQ_NAX_TILE") : cached;
}

// KQ_QMM_TILE pins the qmm_t tile of transpose calls on the path without
// NAX. Read once per process unless KQ_TUNE_LIVE=1.
static std::optional<KqTile> kq_qmm_tile() {
  static const std::optional<KqTile> cached = kq_read_tile("KQ_QMM_TILE");
  return kq_tune_live() ? kq_read_tile("KQ_QMM_TILE") : cached;
}

// Raises when a tile override selects a kernel the metallib does not
// carry, naming the kernel.
static void kq_require_tile_kernel(
    Device& d,
    const char* lever,
    const KqTile& t,
    const std::string& kname) {
  kq_require_kernel(d, std::string(lever) + "=" + kq_tile_string(t), kname);
}

// One KQ_QMM_LOG line: kernel name, shape, grid and threadgroup size of a
// dispatch, and xa, the byte offset of x's start modulo 16.
static void kq_log_qmm(
    const std::string& kname,
    int M,
    int N,
    int K,
    const MTL::Size& grid,
    const MTL::Size& group,
    const array& x) {
  if (kq_qmm_log()) {
    std::fprintf(
        stderr,
        "[kq qmm] %s M=%d N=%d K=%d grid=%lu,%lu,%lu tg=%lu,%lu,%lu xa=%d\n",
        kname.c_str(),
        M,
        N,
        K,
        static_cast<unsigned long>(grid.width),
        static_cast<unsigned long>(grid.height),
        static_cast<unsigned long>(grid.depth),
        static_cast<unsigned long>(group.width),
        static_cast<unsigned long>(group.height),
        static_cast<unsigned long>(group.depth),
        kq_x_align(x));
  }
}

// KQ_VERIFY_EXT, read once per process. 0 forces verify_qmv and 1 forces
// mv_ext on the mat-vec band (M 2-12), -1 leaves the per-codec default.
static int kq_verify_ext_env() {
  static const int v = kq_env_int("KQ_VERIFY_EXT", -1);
  return v;
}

// KQ_QMM_SPLITK, read once per process. A target above 1 forces the ALU
// split-K route for M <= 32, 0 disables it, -1 leaves the default.
static int kq_qmm_splitk_env() {
  static const int v = kq_env_int("KQ_QMM_SPLITK", -1);
  return v;
}

// Default split target. kq_nax_split resolves it against the slice count
// K / max(gs, BK), so the realised count is coarser (K=6656 and K=19968
// both give 13).
// One target for all codecs: over routed cells only, 16 is best for 15
// of 19 and within 1% for the rest.
static constexpr int kq_splitk_nax_target = 16;

// NAX (tensor-core) GEMM dispatch for the quantized matmul (no biases).
void qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  int B = out.size() / M / N;
  int wm = 2, wn = 2, bm = 64, bn = 64, bk = 64;
  // Small-BM tile for small M: BM=64 wastes up to 75% of MMA issues on row
  // padding at M<=32 (MMA is ~48% of kernel time). BM=32 is the smallest
  // tile the NAX fragment pairing allows (TM=1, TN=2). Codecs whose loaders
  // are db_safe and have smallbm instantiations only. KQ_NAX_SMALL_BM:
  // 0 = off, 2 = force bm32 for policy-excluded codecs (crossover
  // finding), unset or 1 = per-codec policy.
  const int small_bm_mode = kq_nax_small_bm_mode();
  // Window ends at 32: above it grid.y goes to 2 and every weight column
  // tile streams once per M-tile, which halves per-weight bandwidth at
  // DRAM-bound (measured: q6_k M48 146 GB/s on bm32 vs 184 on bm64).
  if (small_bm_mode != 0 && transpose && M <= 32 &&
      (small_bm_mode == 2 || kq_smallbm_policy(kquant_type).bm32)) {
    bm = 32;
  }
  // BM=128 tile for the M>=193 band: halves the row-tile count and with
  // it weight re-streams per unique weight (q6_k booked +9-25% M224-512;
  // prefill M512-2048 +8-10% hot, +31-40% cold). Padding decides the
  // rest of the band: with M = 128q + r the tile carries 64 extra
  // padding rows exactly when r is in (1,64], and every measured loss
  // cell (M144/160/192 -12-19%, M320 -6%) is in that zone while r == 0
  // or r > 64 is neutral-or-win -> dispatch only when ceil(M/64) is
  // even. The entry floor is per-codec (bm128_min_m: the 19-codec ABBA
  // showed the shallow band flipping sign by loader weight, see the
  // policy table). KQ_NAX_BM128: 0 = off, 1 = force floor 193 for all
  // codecs (crossover finding), 2 = drop the floor entirely (probes the
  // M65-128 wash band, symmetric with KQ_NAX_SMALL_BM=2), unset =
  // per-codec policy. The loss cells predate the row-live guard. From the
  // codec's large-M row (min_m, min_n) the row's tile runs at either
  // parity, and above the row's K ceiling the BM=64 tile runs instead;
  // KQ_NAX_BM128_ODD_M replaces min_m, and 0 keeps the parity rule at
  // every M.
  const int bm128_mode = kq_nax_bm128_mode();
  const KqSmallBmPolicy policy = kq_smallbm_policy(kquant_type);
  const KqLargeM& large = policy.large;
  const int odd_m_env = kq_nax_bm128_odd_m();
  const int bm128_odd_m = odd_m_env >= 0 ? odd_m_env : large.min_m;
  const bool large_rows = transpose && bm128_mode != 0 && bm128_odd_m > 0 &&
      M >= bm128_odd_m && N >= large.min_n;
  const bool bm128_rows = ((M + 63) / 64) % 2 == 0 || large_rows;
  if (bm128_mode != 0 && transpose && bm128_rows &&
      (bm128_mode == 1       ? M >= 193
           : bm128_mode == 2 ? true
                             : M >= policy.bm128_min_m)) {
    bm = 128;
  }
  // Grid floor: below kq_nax_bm128_min_tpc threadgroups a core the BM=128
  // grid underfills the GPU and BM=64's doubled grid runs faster (q8_0
  // N 320 K 10240 -21 to -27% at M 871-1898, q6_k N 512-640 -10 to -25% at
  // M 871-1345; even or worse from 3 a core up).
  if (bm == 128 && !large_rows && kq_nax_bm128_underfilled(M, N)) {
    bm = 64;
  }
  if (large_rows) {
    bm = large.max_k > 0 && K > large.max_k ? 64 : large.bm;
    bn = large.bn;
    wm = large.wm;
    wn = large.wn;
  }
  // A BM=64 grid of a few threadgroups from M 129: the BM=32 tile
  // (kq_nax_bm32_fill).
  if (transpose && bm == 64 && bn == 64 && wm == 2 && wn == 2 &&
      kq_nax_bm32_fill(M, N, kquant_type)) {
    bm = 32;
  }
  // KQ_NAX_TILE replaces the tile the policy above picked.
  const std::optional<KqTile> tile =
      transpose ? kq_nax_tile() : std::optional<KqTile>();
  if (tile) {
    bm = tile->bm;
    bn = tile->bn;
    wm = tile->wm;
    wn = tile->wn;
  }
  // M33-64 band: the name-suffixed _db BM=64 variant double-buffers Ws
  // (bm32 here would stream weights twice via grid.y=2; blanket DB@64
  // regressed M96+ -3-15% and prefill -3-7%, so it is band-gated).
  // KQ_NAX_DB64: 0 = off, 1 = drop the N floor (crossover finding),
  // unset = per-codec policy. Only policy-enabled codecs
  // (db64_min_n > 0) carry _db instantiations, so 1 is bounded by
  // availability; probing another codec needs its instantiation
  // restored and a metallib rebuild.
  const int db64_mode = kq_nax_db64_mode();
  int db64_min_n = kq_smallbm_policy(kquant_type).db64_min_n;
  bool use_db64 = transpose && bm == 64 && bn == 64 && wm == 2 && wn == 2 &&
      M >= 33 && M <= 64 && db64_min_n > 0 &&
      (db64_mode == 1 || (db64_mode == -1 && N >= db64_min_n));
  // Codecs with a BK=128 lever on the BM=64 and BM=128 tiles walk K 128
  // weights per step: the k-quant half loaders take one half super-block per
  // tile, where a code byte that spans 128 weights is read once instead of on
  // two or four tiles, and the pair loaders run two BK=64 loaders per tile.
  // Bit-identical output. A 32-weight block codec needs K % 128 == 0.
  if (transpose && !use_db64 && bn == 64 && wm == 2 && wn == 2 &&
      (bm == 64 || bm == 128) && K % 128 == 0 && kq_nax_bk128_on(kquant_type)) {
    bk = 128;
  }
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);
  // Row-tile traversal swizzle (M > 64): fold row-tiles into grid.x so
  // consecutive launches cover the same BN-column weight band, letting
  // row-tiles 2..2^log read it from SLC instead of re-streaming DRAM
  // (weight-normalized bandwidth otherwise divides by the row-tile
  // count). kq_swizzle_tid in the kernel derives the fold factor from
  // threadgroups_per_grid; padded row-tiles early-return. The fold is
  // capped at the row-tile count. KQ_NAX_SWIZZLE sets the log; unset, the
  // large-M row's swizzle_log applies on the row's own tile (not under
  // KQ_NAX_TILE).
  const int swizzle_env = kq_nax_swizzle_log();
  int swizzle_log = swizzle_env >= 0 ? swizzle_env
      : (large_rows && !tile)        ? large.swizzle_log
                                     : 0;
  if (swizzle_log > 0 && transpose && (bm == 64 || bm == 128)) {
    const int y_tiles = (M + bm - 1) / bm;
    while (swizzle_log > 0 && (1 << swizzle_log) > y_tiles) {
      swizzle_log--;
    }
    if (swizzle_log > 0) {
      grid_dims = MTL::Size(
          static_cast<size_t>((N + bn - 1) / bn) << swizzle_log,
          (y_tiles + (1 << swizzle_log) - 1) >> swizzle_log,
          B);
    }
  }

  bool aligned = N % bn == 0;
  bool batched = B > 1;
  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + (transpose ? "qmm_t_nax_" : "qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm",
      bm,
      "_bn",
      bn,
      "_bk",
      bk,
      "_wm",
      wm,
      "_wn",
      wn,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "",
      batched ? "_batch_1" : "_batch_0",
      use_db64 ? "_db" : "");

  if (tile) {
    kq_require_tile_kernel(d, "KQ_NAX_TILE", *tile, kname);
  }
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  add_strides_and_shapes(ce, B <= 1, x, w, scales, c);
  kq_bind_out_scale(ce, os);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Tiled quantized GEMM (no biases). The split-k variant (qmm_splitk below)
// covers the small-M occupancy hole; plain qmm is the general path.
void qmm(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  // The op promotes float32 x to bfloat16 before constructing this primitive,
  // so x.dtype() is never float32 here and the NAX path stays eligible on the
  // dtype axis with no tf32 gate.
  if (kq_is_nax_available() && transpose && (K % 64 == 0) &&
      (x.dtype() != mx::float32) && codec_has_nax(kquant_type)) {
    return qmm_nax(
        x,
        w,
        scales,
        out,
        transpose,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        kquant_type,
        os);
  }

  int B = out.size() / M / N;
  int wm = 2, wn = 2;
  int bm = 64;
  int bn = transpose ? 64 : 32;
  // KQ_QMM_TILE replaces the tile. The shipped bm64 bn64 wm2 wn2 tile keeps
  // its plain kernel name, and any other tile carries its geometry in the
  // name.
  const std::optional<KqTile> tile =
      transpose ? kq_qmm_tile() : std::optional<KqTile>();
  std::string tile_tag;
  if (tile) {
    bm = tile->bm;
    bn = tile->bn;
    wm = tile->wm;
    wn = tile->wn;
    if (bm != 64 || bn != 64 || wm != 2 || wn != 2) {
      tile_tag = "_bm" + std::to_string(bm) + "_bn" + std::to_string(bn) +
          "_wm" + std::to_string(wm) + "_wn" + std::to_string(wn);
    }
  }
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  bool aligned = N % bn == 0;
  bool batched = B > 1;
  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + (transpose ? "qmm_t_" : "qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      tile_tag,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "",
      batched ? "_batch_1" : "_batch_0");

  if (tile) {
    kq_require_tile_kernel(d, "KQ_QMM_TILE", *tile, kname);
  }
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  add_strides_and_shapes(ce, B <= 1, x, w, scales, c);
  kq_bind_out_scale(ce, os);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// qmm_splitk tile. The bm16 tile halves the MMA row-padding waste at
// small M and widens BN to 64 so each K-step does more MMA work per
// barrier; the bm8 tile halves it again for M <= 8 (one simdgroup along M,
// four along N). On M3 Max the bm16 tile is bound per weight, not per byte
// (q8_0 ~240 GB/s and q6_k ~180 GB/s both ~220 G weights/s), and the BM32
// tile costs 1.45x per weight for 2x the MMA, so MMA issue is ~45% of the
// tile. KQ_QMM_SPLITK_BM8=0 keeps M <= 8 on the bm16 tile.
struct KqSplitkTile {
  int bm;
  int bn;
};
static KqSplitkTile kq_splitk_tile(int M, const std::string& t) {
  static const bool bm8_enabled = kq_env_int("KQ_QMM_SPLITK_BM8", 1) != 0;
  const bool small = M <= 16 && kq_splitk_codec(t);
  const bool bm8 = small && bm8_enabled && M <= 8;
  return {bm8 ? 8 : (small ? 16 : 32), small ? 64 : 32};
}

// NAX split-K tile rows: BM=32 through M 48, where the last row tile of
// the mid-M band holds at most 16 rows, and BM=64 above.
static int kq_nax_splitk_bm(int M) {
  return M <= 48 ? 32 : 64;
}

// Kernel names of the split-K routes and their fold. The dispatchers and
// split_kernel_names build the names here, so a test of the names that
// split_kernel_names lists covers every name a dispatch can ask for.
static std::string kq_qmm_splitk_kname(
    const std::string& t,
    const std::string& ts,
    int gs,
    int bits,
    KqSplitkTile tile,
    bool aligned,
    const std::string& suffix) {
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(t) +
          (tile.bm == 8
               ? "qmm_t_splitk_bm8_"
               : (tile.bn == 64 ? "qmm_t_splitk_bm16_" : "qmm_t_splitk_")),
      ts,
      "_gs_",
      gs,
      "_b_",
      bits,
      aligned ? "_alN_true" : "_alN_false",
      suffix);
  return kname;
}

static std::string kq_qmm_nax_splitk_kname(
    const std::string& t,
    const std::string& ts,
    int gs,
    int bits,
    int bm,
    bool aligned,
    const std::string& suffix) {
  std::string kname;
  kname.reserve(80);
  mx::concatenate(
      kname,
      kq_kname_prefix(t) + "qmm_t_nax_splitk_",
      ts,
      "_gs_",
      gs,
      "_b_",
      bits,
      "_bm",
      bm,
      "_bn64_bk64_wm2_wn2",
      aligned ? "_alN_true" : "_alN_false",
      suffix);
  return kname;
}

// verify_mma codecs with half kernels; ptq1_0 runs as fast in float and
// has none. q2_0 has them as pq2_0 does.
static bool kq_verify_mma_has_half(const std::string& t) {
  return t == "pq2_0" || t == "q2_0" || t == "q4_0" || t == "q8_0";
}

// verify_mma codecs whose kernel takes the output scale.
static bool kq_verify_mma_has_os(const std::string& t) {
  return t == "nvfp4";
}

// KQ_VERIFY_MMA_HALF=1 (probe lever, read live) runs the half kernels on
// the codecs that have them, for timing against the float kernels. They
// stage the activations as half and sum each block in half, so their range
// stops at 65504, which a pq2_0 block sum of unscaled codes reaches at
// activations of 256.
static bool kq_verify_mma_half(const std::string& t) {
  return kq_verify_mma_has_half(t) && kq_env_int("KQ_VERIFY_MMA_HALF", 0) == 1;
}

// half selects the KQ_VERIFY_MMA_HALF kernels.
static std::string kq_verify_mma_kname(
    const std::string& t,
    const std::string& ts,
    int gs,
    int bits,
    bool half,
    const std::string& suffix) {
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(t) + "verify_mma_",
      ts,
      "_gs_",
      gs,
      "_b_",
      bits,
      half ? "_h" : "",
      suffix);
  return kname;
}

// Kernel-name prefix of a verify_nax call: kstep 256 on q4_0, q4_1 or
// nvfp4 selects the codec's eight- or four-block kernel (q4_0_sb, q4_1_sb,
// nvfp4_sb).
static std::string kq_verify_nax_prefix(const std::string& t, int kstep) {
  if ((t == "q4_0" || t == "q4_1" || t == "nvfp4") && kstep == 256) {
    return "kquant_" + t + "_sb_";
  }
  return kq_kname_prefix(t);
}

static std::string kq_verify_nax_kname(
    const std::string& t,
    const std::string& ts,
    int gs,
    int bits,
    int kstep,
    const std::string& suffix) {
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_verify_nax_prefix(t, kstep) + "verify_nax_",
      ts,
      "_gs_",
      gs,
      "_b_",
      bits,
      suffix);
  return kname;
}

static std::string kq_splitk_accum_kname(
    const std::string& ts,
    const std::string& suffix) {
  return "kquant_qmm_splitk_accum_" + ts + suffix;
}

// Folds the [splits, M, N] partials into out in float32 with one rounding.
// With an output scale the fold multiplies each sum by it first.
static void kq_splitk_fold(
    CommandEncoder& ce,
    Device& d,
    const array& partials,
    array& out,
    const std::string& ts,
    const KqSplitkPartials& pp,
    int splits,
    int M,
    int N,
    const KqOutScale& os) {
  ce.set_compute_pipeline_state(
      kq_get_kernel_os(d, kq_splitk_accum_kname(ts, pp.suffix), os));
  const int n_elems = M * N;
  int c = 0;
  ce.set_input_array(partials, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(n_elems, c++);
  ce.set_bytes(splits, c++);
  ce.set_bytes(n_elems, c++); // partial stride
  if (os) {
    ce.set_bytes(N, c++);
    kq_bind_out_scale(ce, os);
  }
  MTL::Size agrid(static_cast<size_t>(n_elems), 1, 1);
  MTL::Size agroup(256, 1, 1);
  ce.dispatch_threads(agrid, agroup);
}

// Split-K qmm_t for the small-M decode band and the mid-M band on non-NAX
// GPUs (see kq_midm_splitk). The plain tile grid is only
// ceil(N/64) x 1 threadgroups at decode shapes with M <= 32 (84 at
// [5376 x 21504]) and the in-tile K walk serializes, capping qmm/NAX at
// 160-257 GB/s while mv_ext decays past M~4 on L2 activation re-reads.
// Partitioning K across grid.z multiplies threadgroup count by `splits`;
// each slice writes a partial tile, float or T by kq_splitk_partials, and
// a second tiny pass folds them in f32. Slice starts must land on wire-block
// boundaries, so the partition is a multiple of group_size (the caller
// guarantees splits divides K / group_size). Non-batched transpose shapes only.
void qmm_splitk(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int splits,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  constexpr int wm = 2, wn = 2;
  const KqSplitkTile tile = kq_splitk_tile(M, kquant_type);
  const int bm = tile.bm;
  const int bn = tile.bn;
  const int k_partition = (K / group_size / splits) * group_size;
  const int part_stride = M * N;
  const KqSplitkPartials pp = kq_splitk_partials(x.dtype(), os);

  array partials({splits, M, N}, pp.dtype, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);

  std::string type_string = kq_type_string(x.dtype());
  const std::string kname = kq_qmm_splitk_kname(
      kquant_type, type_string, group_size, bits, tile, N % bn == 0, pp.suffix);

  auto kernel = kq_get_kernel(d, kname);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(partials, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(k_partition, c++);
  ce.set_bytes(part_stride, c++);
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, splits);
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  kq_splitk_fold(ce, d, partials, out, type_string, pp, splits, M, N, os);
}

// Register-resident MMA verify for M <= 8 (kq_verify_mma.h): each
// simdgroup decodes its rows' blocks straight into 8x8 fragments and
// runs one simdgroup MMA per fragment against the activations staged
// once per K chunk, so the weight read is amortized over all M rows
// without the tile's threadgroup staging of the weights. Split-K over
// grid z with qmm_splitk's partial/fold shape; slices are whole wire
// blocks. Non-batched transpose shapes, bf16 or f16 activations, which
// stay in their dtype while each block sums in float. kq_verify_mma_half
// selects the half kernels. os needs kq_verify_mma_has_os.
void verify_mma(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int splits,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  const int rows = codec_verify_mma_rows(kquant_type);
  const int k_partition = (K / group_size / splits) * group_size;
  const int part_stride = M * N;

  auto& ce = mx::metal::get_command_encoder(s);
  // One split writes out directly; the partials and the fold exist only
  // for splits > 1.
  const KqSplitkPartials pp = splits > 1 ? kq_splitk_partials(x.dtype(), os)
                                         : KqSplitkPartials{x.dtype(), ""};
  // One split scales in the kernel, more in the fold.
  const KqOutScale kos = splits > 1 ? KqOutScale{} : os;
  array partials({splits, M, N}, pp.dtype, nullptr, {});
  if (splits > 1) {
    partials.set_data(mx::allocator::malloc(partials.nbytes()));
    ce.add_temporary(partials);
  }

  std::string type_string = kq_type_string(x.dtype());
  const std::string kname = kq_verify_mma_kname(
      kquant_type,
      type_string,
      group_size,
      bits,
      kq_verify_mma_half(kquant_type),
      pp.suffix);

  auto kernel = kq_get_kernel_os(d, kname, kos);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(splits > 1 ? partials : out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(k_partition, c++);
  ce.set_bytes(part_stride, c++);
  kq_bind_out_scale(ce, kos);
  MTL::Size group_dims(256, 1, 1);
  MTL::Size grid_dims((N + rows - 1) / rows, 1, splits);
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  if (splits == 1) {
    return;
  }

  kq_splitk_fold(ce, d, partials, out, type_string, pp, splits, M, N, os);
}

// The several-weight form of kq_verify_nax_kname.
static std::string kq_verify_nax_multi_kname(
    const std::string& t,
    const std::string& ts,
    int gs,
    int bits,
    int kstep,
    const std::string& suffix) {
  std::string kname;
  kname.reserve(72);
  mx::concatenate(
      kname,
      kq_verify_nax_prefix(t, kstep) + "verify_nax_multi_",
      ts,
      "_gs_",
      gs,
      "_b_",
      bits,
      suffix);
  return kname;
}

static int kq_verify_nax_splits(int N, int K, int kstep, const std::string& t);

// nvfp4's four-block kernel reads 144 bytes of a row per iteration where
// the two-block kernel reads 72, and runs faster where a grid of about a
// wave of simdgroups (7/8 of 640) walks 2048 or more of K: 1.12-1.17x on
// the vocab heads (N 151936 and 248320), 1.07-1.12x at N 5120, K 17408 and
// 1.03-1.06x at N 18560, K 4096. With shorter walks or a smaller grid the
// two-block kernel, which loads its activations ahead, runs up to 1.28x
// faster. Over 18 shapes of N 512 to 248320 and K 2048 to 17408 at M 1, 4
// and 8 (M5 Max, two sessions), the choice runs at 1.003-1.008x the time of
// the faster kernel per cell on bf16 and 1.004-1.012x on f16, and at most
// 1.08x.
static bool kq_verify_nax_nvfp4_sb(int N, int K) {
  const int sp = kq_verify_nax_splits(N, K, 256, "nvfp4");
  return (N + 31) / 32 * sp >= 560 && K / sp >= 2048;
}

// K per verify_nax iteration for this call, N the rows of its grid. q4_0
// and q4_1 run their eight-block kernels (q4_0_sb, q4_1_sb, 256 weights
// per step) where K is a multiple of 256, and their two-block kernels (64)
// elsewhere. KQ_VERIFY_NAX_Q4_0_SB=0 and KQ_VERIFY_NAX_Q4_1_SB=0 keep the
// two-block kernel. nvfp4 runs its four-block kernel (nvfp4_sb, 256) where
// K is a multiple of 256 and kq_verify_nax_nvfp4_sb picks it, and its
// two-block kernel (128) elsewhere. KQ_VERIFY_NAX_NVFP4_SB=0 or 1 runs the
// two-block or the four-block kernel at every K that is a multiple of 256.
// Probe levers, read live per call.
static int kq_verify_nax_call_kstep(int N, int K, const std::string& t) {
  if (K % 256 == 0) {
    if (t == "q4_0" && kq_env_int("KQ_VERIFY_NAX_Q4_0_SB", 1) != 0) {
      return 256;
    }
    if (t == "q4_1" && kq_env_int("KQ_VERIFY_NAX_Q4_1_SB", 1) != 0) {
      return 256;
    }
    if (t == "nvfp4") {
      const int sb = kq_env_flag("KQ_VERIFY_NAX_NVFP4_SB", -1);
      if (sb < 0 ? kq_verify_nax_nvfp4_sb(N, K) : sb != 0) {
        return 256;
      }
    }
  }
  return codec_verify_nax_kstep(t);
}

// verify_nax serves a K of whole steps from an aligned weight base. The
// q4_k and q5_k kernels read 16-byte words. The q6_k and q3_k kernels read
// 2-byte words, since every other 210- or 110-byte superblock starts 2 mod
// 4. The iq4_xs kernel reads 8-byte words. The other codecs take a 4-byte
// check, which the q8_0, q4_1, eight-block q4_0, iq4_nl and q2_k kernels
// need for their 4-byte words. kq_check_weight_base raises first on every
// K-quant and iq4_xs base this check would decline, so the decline
// reaches only q8_0, q4_0, iq4_nl and pq2_0 bases 2 mod 4, which the
// other routes serve. The K-quant kernels also need K in whole superblocks,
// since the q2_k, q3_k, q5_k and q6_k steps are half of one. Rows of such a K
// stay aligned with the base.
static bool
kq_verify_nax_fits(const array& w, int K, int kstep, const std::string& t) {
  const bool kq = t == "q4_k" || t == "q5_k";
  const bool half_word = t == "q6_k" || t == "q3_k";
  const bool sb = kq || half_word || t == "q2_k";
  const uintptr_t align = kq ? 15 : half_word ? 1 : t == "iq4_xs" ? 7 : 3;
  return kstep > 0 && K % (sb ? 256 : kstep) == 0 &&
      (reinterpret_cast<uintptr_t>(w.data<uint8_t>()) & align) == 0;
}

// Register-fed NAX verify for M <= 8 (kq_verify_nax.h): each simdgroup
// decodes 32 weight rows straight into the right operand of a matmul2d
// against activation rows padded to 16, with the activations loaded from
// device memory per block and nothing staged. Same partial/fold shape as
// verify_mma. Non-batched transpose shapes, bf16 or f16 activations, NAX
// GPUs.
// KQ_VNAX_X16=0 keeps verify_nax on one 8-byte activation load per step.
// Read once per process unless KQ_TUNE_LIVE=1.
static bool kq_vnax_x16_enabled() {
  static const bool cached = kq_env_flag("KQ_VNAX_X16", 1) != 0;
  return kq_tune_live() ? kq_env_flag("KQ_VNAX_X16", 1) != 0 : cached;
}

// verify_nax pipeline: the kernels that load one activation step at a
// time load two in one 16-byte load where x starts on a 16-byte boundary
// (function constant 40, kq_vnax_x16). vname, kname with the variant
// (_x16 or _x8) ahead of its partials suffix, names the pipeline and the
// KQ_QMM_LOG line.
static MTL::ComputePipelineState* kq_verify_nax_pipeline(
    Device& d,
    const std::string& kname,
    const std::string& suffix,
    const array& x,
    std::string& vname,
    const KqOutScale& os = {}) {
  bool x16 = reinterpret_cast<uintptr_t>(x.data<char>()) % 16 == 0 &&
      kq_vnax_x16_enabled();
  mx::metal::MTLFCList fc = {{&x16, MTL::DataType::DataTypeBool, 40}};
  vname = kname.substr(0, kname.size() - suffix.size()) +
      (x16 ? "_x16" : "_x8") + suffix;
  if (os) {
    fc.emplace_back(&os.mode, MTL::DataType::DataTypeInt, kq_fc_out_scale);
    vname += "_os" + std::to_string(os.mode);
  }
  return kq_get_kernel(d, kname, vname, fc);
}

void verify_nax(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int kstep,
    int splits,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  const int k_partition = (K / kstep / splits) * kstep;
  const int part_stride = M * N;

  auto& ce = mx::metal::get_command_encoder(s);
  const KqSplitkPartials pp = splits > 1 ? kq_splitk_partials(x.dtype(), os)
                                         : KqSplitkPartials{x.dtype(), ""};
  // One split scales in the kernel, more in the fold.
  const KqOutScale kos = splits > 1 ? KqOutScale{} : os;
  array partials({splits, M, N}, pp.dtype, nullptr, {});
  if (splits > 1) {
    partials.set_data(mx::allocator::malloc(partials.nbytes()));
    ce.add_temporary(partials);
  }

  std::string type_string = kq_type_string(x.dtype());
  const std::string kname = kq_verify_nax_kname(
      kquant_type, type_string, group_size, bits, kstep, pp.suffix);

  std::string vname;
  auto kernel = kq_verify_nax_pipeline(d, kname, pp.suffix, x, vname, kos);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(splits > 1 ? partials : out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(k_partition, c++);
  ce.set_bytes(part_stride, c++);
  kq_bind_out_scale(ce, kos);
  MTL::Size group_dims(128, 1, 1);
  MTL::Size grid_dims((N + 127) / 128, 1, splits);
  kq_log_qmm(vname, M, N, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  if (splits == 1) {
    return;
  }

  kq_splitk_fold(ce, d, partials, out, type_string, pp, splits, M, N, os);
}

// Dense row-class route (kq_dense_rows.h) on NAX GPUs: 2 to 16 rows of x
// in one dispatch that decodes each weight once and applies it to every
// row, with split-K inside the threadgroup. A row's bits do not depend on
// M: the kernel, the split and the sum order depend on the codec, N and K
// only, and the row class only adds the loads and stores of rows 8 to 15.
//
// KQ_DENSE_ROWS, read live: 0 runs the routes below (the routing before
// this kernel), 1 or unset runs the row-class kernel where it serves.
static bool kq_dense_rows_on() {
  return kq_env_int("KQ_DENSE_ROWS", 1) != 0;
}

// The rows the kernel serves by default, per codec: from lo in the class of
// 2 to 8 rows and from hi in the class of 9 to 16, 0 where it serves none
// of the class. Each entry is the fewest rows from which the kernel ran at
// or under the time of the route it displaces at every row count of the
// class, on M5 Max over chains of dependent calls on the Qwen3.8-Flash-Next
// projection shapes (K 2560 and 6144, N 2560 to 12288; time of the kernel
// over the displaced route at the entry and at the top of the class):
//   q8_0 0.93-0.91 and 0.79-0.76, q5_k 0.91-0.87 and 0.71, q3_k 0.95-0.80
//   and 0.66-0.63, iq4_xs 0.89-0.92 and 0.79-0.75, iq4_nl 0.92-0.93 and
//   0.92-0.86 from 2 rows;
//   q6_k 0.985-0.84 and 0.60-0.57 (1.02 at 2 rows), q4_k 0.96 and 0.77,
//   q2_k 0.96-0.80 and 0.76-0.71, q4_0 and q4_1 0.95-0.93 and 0.80-0.75,
//   q2_0 0.87-0.84 and 0.71-0.68, nvfp4 0.88-0.86 and 0.77-0.73 (0.98 at 2
//   rows), iq1_s 0.98-0.72 and 0.73-0.70 from 3 rows;
//   q5_0 and q5_1 0.95-0.93 and 0.93-0.90, iq1_m 0.91-0.63 and 0.65-0.63
//   from 4 rows; iq2_xxs 0.92-0.64 and 0.59-0.41 from 5; iq2_s 0.99-0.98
//   from 6; iq3_s 0.99 from 8;
//   pq2_0 0.87-0.86 from 3 to 8 rows and none above (1.05-1.01 at 9 to 12);
//   iq3_xxs from 12 rows (0.99-0.97, 1.00-1.01 from 5 to 10);
//   iq2_xs (1.03-1.05 from 4 rows), stq1_0 (1.07-1.15) and ptq1_0
//   (1.33-1.83) none. mxfp4 none: its weights are held in the activation
//   type (see kq_dense_rows.h), a form these timings do not cover.
// One row stays on the mat-vec routes for every codec (1.1-3.5x there).
struct KqRowsEntry {
  int lo;
  int hi;
};
static KqRowsEntry kq_dense_rows_entry(const std::string& t) {
  static const std::unordered_map<std::string, KqRowsEntry> entries = {
      {"q8_0", {2, 9}},   {"q5_k", {2, 9}},    {"q3_k", {2, 9}},
      {"iq4_xs", {2, 9}}, {"iq4_nl", {2, 9}},  {"q6_k", {3, 9}},
      {"q4_k", {3, 9}},   {"q2_k", {3, 9}},    {"q4_0", {3, 9}},
      {"q4_1", {3, 9}},   {"q2_0", {3, 9}},    {"nvfp4", {3, 9}},
      {"iq1_s", {3, 9}},  {"q5_0", {4, 9}},    {"q5_1", {4, 9}},
      {"iq1_m", {4, 9}},  {"iq2_xxs", {5, 9}}, {"iq2_s", {6, 9}},
      {"iq3_s", {8, 9}},  {"pq2_0", {3, 0}},   {"iq3_xxs", {0, 12}}};
  const auto it = entries.find(t);
  return it == entries.end() ? KqRowsEntry{0, 0} : it->second;
}

// Whether the kernel serves M rows of a codec: the codec's entry of M's
// class, or under KQ_DENSE_ROWS_MIN_M (read live) every M from its value to
// 16 on every codec. 2 runs two rows through the kernel, and 1 one row as
// well, so a row gives the same bits at every M from that width to 16.
static bool kq_dense_rows_m_served(const std::string& t, int M) {
  if (M < 1 || M > 16) {
    return false;
  }
  const int forced = kq_env_int("KQ_DENSE_ROWS_MIN_M", 0);
  if (forced >= 1) {
    return M >= forced;
  }
  const KqRowsEntry e = kq_dense_rows_entry(t);
  const int from = M <= 8 ? e.lo : e.hi;
  return from > 0 && M >= from;
}

// The row-class kernel of a call: the kq_verify_nax.h decode form where
// the codec has one and it fits the weight (kq_verify_nax_fits), else the
// mat-vec chunk decode form (_gen) where K is whole blocks. unit is the
// K step a simdgroup takes; name is empty where neither serves.
// KQ_DENSE_ROWS_FORM (probe lever, read live): 1 takes only the first
// form, 2 only the second.
static bool kq_codec_has_mv_ext(const std::string& t);
struct KqRowsKernel {
  std::string name;
  int unit = 0;
};
static KqRowsKernel
kq_rows_kernel(const array& w, const std::string& t, int N, int K) {
  const int form = kq_env_int("KQ_DENSE_ROWS_FORM", 0);
  int kstep = kq_verify_nax_call_kstep(N, K, t);
  if (t == "nvfp4" && kq_env_flag("KQ_VERIFY_NAX_NVFP4_SB", -1) < 0) {
    // In dense_rows, the 2-block (128-weight) nvfp4 loader keeps register
    // pressure low and doubles K units vs 4-block sb across both trunk
    // projections and vocab heads.
    kstep = codec_verify_nax_kstep(t);
  }
  if (form != 2 && kstep > 0 && kq_verify_nax_fits(w, K, kstep, t)) {
    return {kq_verify_nax_prefix(t, kstep) + "rows_", kstep};
  }
  const KQuantCodec* codec = codec_by_name(t);
  if (form != 1 && codec != nullptr && kq_codec_has_mv_ext(t)) {
    // A unit of whole blocks, at least 128 weights, else one block.
    const int bk = codec->weights_per_block;
    const int uk = std::max(bk, 128);
    if (K % uk == 0) {
      return {"kquant_" + t + "_gen_rows_", uk};
    }
    if (K % bk == 0) {
      return {"kquant_" + t + "_gen1_rows_", bk};
    }
  }
  return {};
}

// A lever that forces another route at the call's M takes precedence over
// the row-class kernel, so its arms time the route it names: KQ_NAX_QMV at
// 2 or more through its value, a forced KQ_VERIFY_NAX or KQ_VERIFY_MMA on a
// codec they serve, a forced KQ_QMM_SPLITK_NAX or KQ_QMM_SPLITK, and a set
// KQ_VERIFY_EXT through M 12. KQ_QMM_ROUTE and KQ_FORCE_QMM_MIN_M are
// decided before it.
static bool kq_dense_rows_yields(const std::string& t, int M) {
  const int qmv = kq_env_int("KQ_NAX_QMV", -1);
  const int vnax = kq_env_int("KQ_VERIFY_NAX", -1);
  const int vmma = kq_env_int("KQ_VERIFY_MMA", -1);
  const int ext = kq_verify_ext_env();
  return (qmv >= 2 && M <= qmv) ||
      (vnax >= 1 && M >= vnax && M <= 8 && codec_verify_nax_kstep(t) > 0) ||
      (vmma >= 2 && M >= vmma && M <= 8 && codec_verify_mma_rows(t) > 0) ||
      kq_env_int("KQ_QMM_SPLITK_NAX", -1) >= 1 || kq_qmm_splitk_env() > 1 ||
      ((ext == 0 || ext == 1) && M <= 12);
}

// Most rows of x kq_q8_0_qmv_splitk_rows takes (KQ_Q8_0_SPLITK_ROWS_MAX_M).
constexpr int kq_q8_0_splitk_rows_max_m = 8;

// The bands, past the tuned core count, where q8_0 at 3 to 6 rows and N
// 1024 or under takes the row-class kernel in place of the split-K rows
// kernel: rows, N from and to, K from and to (inclusive). Each band holds
// only aligned N and K that lie on, or between, cells where the row-class
// kernel ran faster at both 80 and 40-core launches on an 80-core M5 Ultra,
// in a chain of one weight, and whose steps of K a simdgroup (the units of
// K over the simdgroups of kq_rows_nsg) are at most twice the most of the
// cells around them. An untimed value between a faster and a slower cell
// keeps the split-K rows kernel, as 0.5.17 did. On N 1024 past K 8192 the
// timed K 8192, 10752 and 16384 take 2 to 4 steps, and K 9472, 10496, 11008
// and more 37 to 61 (2 simdgroups, where the units of K are twice a prime
// above 32), so every untimed K there keeps split-K too (K 8960 and 12544
// among them, 5 and 7 steps on 14 simdgroups). The cells inside
// the bands timed only across counts (the 40-core row-class launch against
// the 80-core split-K one) ran 0.68-0.98. Row-class kernel time over split-K
// rows time, inside each band (outside, the nearest timed cells):
// - 3 rows, N 992 to 1024 at K 2048 to 2560: 0.90-0.96; N 1024 at K 1536
//   to 3328: 0.90-0.98 (K 1024 0.999-1.011, K 3584 and 3840 0.98-1.01,
//   K 4096 to 16384 and K 256 1.01-1.05; N 960 and under 1.12-1.64); N 992
//   at K 2816 to 3840: 0.93-0.99 (K 4096 and 6144 1.01-1.02; N 994 to 1022
//   there keep split-K: N 1008 ran 0.93-0.96 at K 2048 and 2560 and
//   1.01-1.03 at 4096).
// - 4 rows, N 992 to 1024 at K 2048 to 6144: 0.82-0.92; N 1024 at K 256 to
//   8192, 10752 and 16384: 0.82-0.97 (N 960 and under 1.02-1.47); N 384 and
//   576 at K 2304: 0.97-0.99 and 0.993-0.996 (N 640 and 704 at K 2048 and
//   2304 1.13-1.47).
// - 5 rows, N 512 to 576 at K 2048 to 2560 and N 576 at K 1536: 0.91-0.98
//   (K 4096 to 8192 1.01-1.09); N 832 to 1024 at K 2048 to 2304: 0.74-0.996
//   (K 2560 and up at N 832 to 960 1.02-1.24; N 768 and 800 1.04-1.31); N
//   992 to 1024 at K 2048 to 6144 and N 1024 at K 256 to 8192, 10752 and
//   16384: 0.72-0.88.
// - 6 rows, N 512 to 576 at K 1536 to 6144 and N 576 to K 7168: 0.80-0.98
//   (K 8192 0.98-1.01); N 704 to 1024 at K 2048 to 2304: 0.67-0.99 (N 640
//   1.15-1.30; N 768 and 800 at K 2560 and up 1.03-1.19); N 832 to 1024 at
//   K 2048 to 2816: 0.66-0.996 (K 3072 and up at N 832 to 960 1.00-1.10); N
//   992 to 1024 at K 2048 to 6144 and N 1024 at K 256 to 8192, 10752 and
//   16384: 0.66-0.81; under N 512, N 128 at K 2560 to 3072, N 256 at K 768
//   to 1024 and 2304 to 3072, N 384 at K 2304 and N 768 at K 768: 0.79-0.98
//   (N 128 at K 4096 and 6144 1.10-1.16 and K 7168 0.999-1.002, N 256 at K
//   1536 0.99-1.03, K 2048 1.08-1.09 and K 5120 1.00-1.01).
// Elsewhere under N 512 the split-K rows kernel ran as fast or faster at 4
// and 6 rows (N 128 K 6144 below), and 3 and 5 rows were not timed there.
struct KqRowsBand {
  int m;
  int n_lo;
  int n_hi;
  int k_lo;
  int k_hi;
};
constexpr KqRowsBand kq_q8_0_rows_bands[] = {
    {3, 992, 1024, 2048, 2560},    {3, 992, 992, 2816, 3840},
    {3, 1024, 1024, 1536, 3328},   {4, 384, 384, 2304, 2304},
    {4, 576, 576, 2304, 2304},     {4, 992, 1024, 2048, 6144},
    {4, 1024, 1024, 256, 8192},    {4, 1024, 1024, 10752, 10752},
    {4, 1024, 1024, 16384, 16384}, {5, 512, 576, 2048, 2560},
    {5, 576, 576, 1536, 2560},     {5, 832, 1024, 2048, 2304},
    {5, 992, 1024, 2048, 6144},    {5, 1024, 1024, 256, 8192},
    {5, 1024, 1024, 10752, 10752}, {5, 1024, 1024, 16384, 16384},
    {6, 128, 128, 2560, 3072},     {6, 256, 256, 768, 1024},
    {6, 256, 256, 2304, 3072},     {6, 384, 384, 2304, 2304},
    {6, 512, 576, 1536, 6144},     {6, 576, 576, 1536, 7168},
    {6, 704, 1024, 2048, 2304},    {6, 768, 768, 768, 768},
    {6, 832, 1024, 2048, 2816},    {6, 992, 1024, 2048, 6144},
    {6, 1024, 1024, 256, 8192},    {6, 1024, 1024, 10752, 10752},
    {6, 1024, 1024, 16384, 16384},
};

// Whether the split-K q8_0 mat-vec over rows (kq_q8_0_qmv_splitk_rows) takes
// a non-batched transpose call (the caller checks) of M rows: q8_0, bf16 or
// f16 x, M from 2 to 8, N % 2 == 0, K % 256 == 0, and no lever forcing
// another route (kq_dense_rows_yields). KQ_QMV_SPLITK_ROWS, read live: 0
// keeps the other routes, 1 takes it on any GPU at M 2 to 8, unset takes it
// in place of the row-class kernel (a NAX GPU, KQ_DENSE_ROWS not 0) past the
// tuned core count: at M 2 where N is 1024 or under or K is at least 3072,
// and at exactly 80 cores (kq_timed_cores) also on bfloat16 x where N is
// 1056 to 2048 and K is 1024 to 2560; and at M 3 to 6 where N is 1024 or
// under, outside the bands of kq_q8_0_rows_bands.
//
// On an 80-core M5 Ultra against the row-class kernel, per forward of the 78
// layers of a model: N 576 K 6144 0.72, 0.77, 0.82 and 0.97 at 2, 3, 4 and
// 6 rows, 1.10 at 8; N 128 K 6144 0.59, 0.66, 0.76 and 0.91 at 2, 3, 4 and
// 6 rows, 1.07 at 8. In a chain of one weight at 2 rows, N 3072 to 24576
// and K 4096 to 28672: 0.78-0.97 over 24 shapes; N 2048 to 24576 at K 3072
// and 3584: 0.76-0.98 over 14 shapes, and faster than the row kernel at
// nsg 4 on each; lm heads at N 128256 K 3072, N 152064 K 3584 and N 262144
// K 3840: 0.91-0.97. Past N 1024 at 3 rows or more the row-class kernel
// stays. At 2 rows on bfloat16 x, N 1056,
// 1280, 1536 and 2048 (33 to 64 row-class threadgroups, under one a core at
// 80 cores) and K 1024 to 2560 it ran 0.77-0.94 (9 rounds, ranges apart but
// at N 2048 K 1024, 0.94 here and 0.95 apart in a second run); N 1026 to
// 1054, untimed, keep the row-class kernel. Past N 2048 at 2 rows it ran
// 0.92-1.08 at N 2560 to 3584 and K 1024 to 2560 and 1.02-1.15 at N 4096 to
// 8192 and K 1024 and 1536, and stays off. Under K 1024, on float16 x and on
// other core counts past 40, untimed, the row-class kernel stays.
static bool kq_qmv_splitk_rows_takes(
    const std::string& t,
    int M,
    int N,
    int K,
    mx::Dtype xt) {
  if (t != "q8_0" || M < 2 || M > kq_q8_0_splitk_rows_max_m ||
      xt == mx::float32 || N % kq_q8_0_splitk_rps != 0 ||
      K % qmv_fast_k_align() != 0 || kq_dense_rows_yields(t, M)) {
    return false;
  }
  const int lever = kq_env_int("KQ_QMV_SPLITK_ROWS", -1);
  if (lever != -1) {
    return lever == 1;
  }
  if (!kq_is_nax_available() || !kq_dense_rows_on() ||
      gpu_core_count() <= kq_tuned_cores) {
    return false;
  }
  if (M == 2) {
    return N <= 1024 || K >= 3072 ||
        (gpu_core_count() == kq_timed_cores && xt == mx::bfloat16 &&
         N >= 1056 && N <= 2048 && K >= 1024 && K <= 2560);
  }
  if (M > 6 || N > 1024) {
    return false;
  }
  for (const KqRowsBand& b : kq_q8_0_rows_bands) {
    if (b.m == M && N >= b.n_lo && N <= b.n_hi && K >= b.k_lo && K <= b.k_hi) {
      return false;
    }
  }
  return true;
}

// Whether the row-class kernel serves a call: a NAX GPU, bf16 or f16 x,
// non-batched transpose shapes (the caller checks), a row count the codec's
// entry takes (kq_dense_rows_m_served), no lever forcing another route
// (kq_dense_rows_yields), and a kernel for the codec and weight.
static bool kq_dense_rows_serves(
    const array& w,
    const std::string& t,
    int M,
    int N,
    int K,
    mx::Dtype xt) {
  // mxfp4 holds its weights in x's type: bfloat16 keeps every block
  // exponent, float16 does not, so float16 x stays on the other routes.
  if (xt == mx::float32 || !kq_is_nax_available() ||
      !kq_dense_rows_m_served(t, M) || (t == "mxfp4" && xt != mx::bfloat16) ||
      !kq_dense_rows_on() || !codec_has_nax(t) || kq_dense_rows_yields(t, M)) {
    return false;
  }
  return !kq_rows_kernel(w, t, N, K).name.empty();
}

// K split of a row-class call (function constant 45): threadgroup row j
// of the grid takes the j-th share of the units of K, and the split-K fold
// adds the shares' float32 partials. Past kq_tuned_cores cores, a call with
// K of 8192 or more and at least 48 threadgroups (ceil(N / 32)) takes 2
// shares on the timed codecs, over these counts of threadgroups (c cores):
// - q4_k and q6_k: to c, and to 1.2 c where K has 64 units or more.
// - q8_0: to 0.8 c, and from 1.1 c to 1.2 c.
// - q5_k: to c. q4_0: from 0.8 c to c. iq4_nl: from c to 1.2 c.
// Every other codec keeps 1. On an 80-core M5 Ultra at 2 to 8 rows, the
// split against the unsplit call, and in brackets with KQ_GPU_CORES=40
// where timed (whose launches keep the rule's simdgroups where 80 cores
// take 4 on a split grid from 176, kq_rows_nsg):
// - 48 threadgroups (N 1536): q4_k 0.78-0.87 at K 8192 to 16384, q8_0
//   0.83-0.88, q6_k 0.79-0.80 [0.80], q5_k 0.79-0.80 [0.81].
// - 64: q4_k 0.69-0.80, q8_0 0.80-0.81 [0.80-0.81], q6_k 0.77 [0.76-0.77],
//   q5_k 0.75-0.76 [0.73-0.76], q4_0 0.76-0.78 [0.77-0.79].
// - 72: q8_0 0.99-1.01 [1.00-1.01], whole.
// - 80: q4_k 0.88-0.97, q6_k 0.93-0.94 [0.93-0.94], q5_k 0.92-0.93
//   [0.92-0.93], q4_0 0.92-0.94 [0.92-0.93], iq4_nl 0.87-0.93; q8_0
//   1.01-1.04 at K 8192, 12288 and 12800, whole.
// - 88: q8_0 0.94-0.95 [0.98-1.01] at K 8192, on 4 simdgroups at 80
//   cores; q4_k 0.93 at 64 units and 1.00-1.03 at 32 and 48, whole.
// - 96: q4_k 0.94 at 64 units and 1.05-1.12 at 32 and 48, whole; q8_0
//   0.92-0.96, q6_k 0.97-0.98 [0.96-0.98], iq4_nl 0.975-0.997; q5_k
//   1.00-1.03 [1.03-1.06], whole.
// - 112 and 128: 0.99-1.23 (q4_k, q8_0, iq4_nl). 32 and under (N 1024
//   and 320, where nsg runs to 32): 1.04-1.26 (q4_k, q8_0).
// Untimed counts between a split end and a whole end keep 1: 33 to 47,
// and on q8_0 65 to 71 and 81 to 87, on q5_k 81 to 95. Timed on 80 cores
// only; on another count past kq_tuned_cores the bounds scale with it,
// untimed there.
// K under 8192 ran 1.01-1.15 (q8_0 at N 1536, 3072 and 16384). Chips of
// kq_tuned_cores or fewer keep 1. KQ_DENSE_ROWS_SPLIT=<n> pins it, at most
// the unit count, 1 for none (probe lever, read live).
static int kq_rows_split(const std::string& t, int N, int K, int units) {
  const int pinned = kq_env_int("KQ_DENSE_ROWS_SPLIT", 0);
  if (pinned > 0) {
    return std::min(pinned, units);
  }
  const int c = gpu_core_count();
  const int tgs = (N + 31) / 32;
  if (c <= kq_tuned_cores || K < 8192 || units < 2 || tgs < 48) {
    return 1;
  }
  // Fifths and tenths of the core count, in integers: 5 tgs <= 4 c is at
  // most 0.8 c, and 5 tgs <= 6 c at most 1.2 c.
  const bool to_c = tgs <= c;
  const bool to_6c5 = 5 * tgs <= 6 * c;
  bool two = false;
  if (t == "q4_k" || t == "q6_k") {
    two = to_c || (to_6c5 && units >= 64);
  } else if (t == "q8_0") {
    two = 5 * tgs <= 4 * c || (10 * tgs >= 11 * c && to_6c5);
  } else if (t == "q5_k") {
    two = to_c;
  } else if (t == "q4_0") {
    two = 5 * tgs >= 4 * c && to_c;
  } else if (t == "iq4_nl") {
    two = tgs >= c && to_6c5;
  }
  return two ? 2 : 1;
}

// Simdgroups per threadgroup: a divisor of the units of K, so every
// simdgroup walks as many, nearest by ratio to the count that puts about
// 1280 simdgroups over the grid of ceil(N / 32) threadgroups (the smaller
// on a tie). At most 8 above N 1024, where 16 ran 1.07x slower than 8 at N
// 2560, and at most 32 at N 1024 and under, where 16 and 32 ran 0.73-0.88x
// the time of 8 at N 320 to 640. On M5 Max a divisor ran 0.95-0.97x the
// time of a power of two that does not divide (20 units: 5 against 8 at N
// 6144), and 0.88-0.95x where the units are few (5 or 10 units: 5 against 8
// at N 2560, 10 against 4 at N 10240). KQ_DENSE_ROWS_NSG pins it (probe
// lever, read live).
//
// Past the tuned core count, a weight of units that 4 divides takes 4 from 32
// units at 176 threadgroups and more (N from 5601), and from 12 units at 256
// and more, except where the rule above takes 3 over at most 384 threadgroups
// (under 512 below 32 units), or, under 32 units, 2 over at most 512 (under
// 768 on units of 256 weights). At 80 cores the table of timed picks comes
// first (below). On an 80-core M5 Ultra at 2 to 8 rows, time against the
// rule above (its nsg in parentheses), for q5_k, q8_0, q6_k and q4_k: N
// 16384 K 6144 (3) 0.79-0.81, 0.89-0.91, 0.88 and 0.87-0.89; N
// 6144 K 16384 (8) 0.93-0.95, 0.89-0.91, 0.93-0.95 and 0.91-0.92. For q5_k and
// q8_0: N 6144 K 6144 and 12288 (6) 0.81-0.86 and 0.80-0.90; N 8192 K 6144 (6)
// 0.86-0.90 and 0.89-0.94; N 6656 to 8192 K 12288 (6) 0.77-0.84 and 0.80-0.96;
// N 5632 K 12288 (8) 0.95-0.99 and 0.85-0.88; N 14336 to 24576 K 6144 (3 or 2)
// 0.76-0.84 and 0.83-0.93; N 17408 K 5120 (2) 0.96-0.97 and 0.97-0.98. q6_k at
// N 6144 K 12288 (6) 0.95-0.97, at N 6144 K 6144 (6) 0.995 at 4 rows and 1.11
// at 8. N 12288 K 6144 keeps 3, where 4 ran 1.05-1.19x; N 5120 and under keep
// 8, where 4 ran 1.18-1.61x on q5_k and q6_k.
//
// A call that splits K (split > 1, N and units of the split grid) keeps the
// 32-unit floor: under it, only unsplit calls were timed.
//
// Under 32 units (12 to 28; q8_0, q4_k, q5_k, q6_k and iq4_nl; 2 to 12
// rows): 0.88-1.01 against 5 and 6 at 256 threadgroups, 0.89-0.97 against
// 3 at 512, 0.90-0.96 against 2 at 768, and 0.78-1.01 against 1 on lm heads
// (N 151936). It keeps the rule above where 4 lost, and up to the next
// win where untimed: 1.02-1.11x against 5 and 8 at 176 to 224
// threadgroups (q5_k, q6_k and iq4_nl; q8_0 and q4_k tied) and 1.02-1.03x
// against 6 at 192 on 12 units, so under 256; 1.00-1.03x against 3 at 384
// (q8_0 at K 1536 and 3072), so a pick of 3 under 512; 1.02-1.03x against 2
// at 512 on 20 units (iq4_nl and q4_k, where the other cells ran
// 0.89-1.03); and on units of 256 weights (step) 1.02-1.03x at 544 and 576
// on 20 and 24 units (q4_0 and q4_k at 4 and 8 rows, N 17408 and 18432), so
// a pick of 2 there under 768 (0.90-0.95 at 768 and 800 on q4_k and
// q4_0). On units of 128 at 513 to 576 (K 2560 and 3072), 2 ran
// 1.10-1.13x against 4 on q3_k and 0.98-1.02x on q5_k, q6_k and q8_0.
// Under 256 threadgroups two shapes won and keep the rule too: q4_k at 28
// units and 176 threadgroups (0.89-0.91 against 7) and q8_0 at 24 units
// and 192 (0.93 against 6).
//
// The timed picks of an 80-core GPU (kq_rows_picks_80, below): on an unsplit
// call at exactly 80 cores in the timed form (kq_rows_timed_form: the
// verify_nax row kernel at the codec's own K step, on bfloat16 x with the
// 16-byte x loads on), a weight whose codec, unit count and threadgroup count
// the table lists takes the listed nsg before any rule here. The _gen and _gen1
// row kernels (q8_0 takes _gen1, a step of 32, where K is not whole 128-weight
// steps), float16 x and the 8-byte loads were not timed and keep the rule. This
// route binds x from a 16-byte boundary (it copies an x that starts off one),
// so the loads are x16 wherever KQ_VNAX_X16 enables them, and the pick, and
// with it a row's bits, never depends on where x starts. An entry spans only
// threadgroup counts on or between cells where its nsg ran faster than the
// rule's pick on an 80-core M5 Ultra at 4 and 8 rows (and 2 where timed), with
// ranges apart at one row count at least, and at 12 and 16 rows at its first
// and last count. Codecs, unit counts and threadgroup counts the table does not
// list keep the rule, as does every other core count past the tuned one, where
// none of it was timed. The nsg serves every row count of the weight and its
// multi dispatch, so a row's bits do not change with the row count.
//
// Starved grids, on every GPU: above N 1024 and at most 256 threadgroups, where
// the pick puts fewer than 960 simdgroups over the grid, the simdgroups go to
// lim = min(8, units, 2048 / threadgroups) and the units to the fewest steps
// that lim allows, spread evenly: ceil(units / lim) steps of ceil(units /
// steps) simdgroups, where that is more than the pick. On an 80-core M5 Ultra
// at 4 and 8 rows, against the pick (in parentheses), and within 0.03 of it
// with the 40-core launches on the same grids: q4_k at K 2816, 11 units, N 2048
// to 8192 (1) 0.29-0.58 at 6, and at K 9728 split, 19 units a share (1)
// 0.36-0.37 at 7; q6_k and q8_0 at K 2816, 22 units (2) 0.43-0.67 at 8 and
// 0.96-0.99 at 256 threadgroups, q4_k at 26 units (2) 0.49-0.50 at 7; 9 units
// of q4_0, q4_k and q5_0 (3) 0.80-0.88 at 5, q4_k at 27 units (3) 0.52-0.53 at
// 7; 20 to 100 units at K 2112 to 25600 over 36 to 160 threadgroups (4 to 6)
// 0.82-0.98 at 7 and 8, and 0.98-1.01 on q8_0 with K split; with one K share at
// 40 cores, q4_k, q6_k and q8_0 at K 12800 ran 0.77-0.85 at 8. At 218 to
// 256 threadgroups (q4_0 at K 2304, q4_k, q6_k and q8_0 at K 2816)
// 0.50-0.99 at both core counts. At K 2304 (9 units), 4 to 8 rows and
// both core counts, q4_0 and q4_k ran 0.87-0.89 at 5 against 3 at 232
// threadgroups and 1.03-1.08 at 256, and q4_k 1.07-1.08 at 288, so 9 units
// take 5 at most at 232 threadgroups.
struct KqRowsPick {
  const char* codec;
  int units;
  int tg_lo;
  int tg_hi;
  int nsg;
};
// Codec, units of K, threadgroups from and to (inclusive), nsg; after each,
// the rule's pick and the time against it over the entry's cells and row
// counts.
constexpr KqRowsPick kq_rows_picks_80[] = {
    {"q3_k", 12, 400, 480, 4}, // 3: 0.89-0.96
    {"q3_k", 24, 400, 480, 4}, // 3: 0.92-0.99
    {"q3_k", 30, 416, 496, 4}, // 3: 0.92-0.98
    {"q4_k", 6, 416, 496, 2}, // 3: 0.92-0.97
    {"q4_k", 10, 256, 320, 4}, // 5: 0.92-0.94
    {"q4_k", 12, 416, 496, 2}, // 3: 0.86-0.95
    {"q4_k", 18, 416, 496, 2}, // 3: 0.83-0.92
    {"q4_k", 24, 416, 496, 2}, // 3: 0.83-0.92
    {"q4_k", 30, 416, 496, 2}, // 3: 0.81-0.91
    {"q5_k", 12, 416, 480, 4}, // 3: 0.87-0.96
    {"q5_k", 24, 416, 480, 4}, // 3: 0.83-0.87
    {"q5_k", 30, 416, 496, 2}, // 3: 0.83-0.91
    {"q6_k", 12, 384, 496, 4}, // 3: 0.92-0.97
    {"q6_k", 24, 416, 496, 2}, // 3: 0.85-0.92
    {"q6_k", 30, 416, 496, 2}, // 3: 0.83-0.91
    {"q6_k", 36, 400, 400, 8}, // 4: 0.96-0.98
    {"q6_k", 48, 352, 352, 8}, // 4: 0.96-0.99
    {"q6_k", 48, 400, 464, 8}, // 4: 0.94-0.98
    {"q8_0", 6, 496, 496, 2}, // 3: 0.97-0.99
    {"q8_0", 12, 416, 496, 4}, // 3: 0.90-0.96
    {"q8_0", 18, 416, 496, 2}, // 3: 0.88-0.96
    {"q8_0", 24, 416, 496, 4}, // 3: 0.87-0.95
    {"q8_0", 30, 416, 496, 2}, // 3: 0.84-0.95
};

// Whether a row-class call runs the form the 80-core table was timed on
// (above).
static bool kq_rows_timed_form(
    const KqRowsKernel& rk,
    const std::string& t,
    const array& x) {
  return x.dtype() == mx::bfloat16 && kq_vnax_x16_enabled() &&
      rk.unit == codec_verify_nax_kstep(t) &&
      rk.name == kq_verify_nax_prefix(t, rk.unit) + "rows_";
}

static int kq_rows_nsg(
    const std::string& t,
    int N,
    int units,
    int step,
    bool timed,
    int split = 1) {
  const int pinned = kq_env_int("KQ_DENSE_ROWS_NSG", 0);
  if (pinned > 0) {
    return std::max(1, std::min({pinned, units, 32}));
  }
  const int tgs = (N + 31) / 32;
  // The timed picks of an 80-core GPU (above).
  if (timed && split == 1 && gpu_core_count() == kq_timed_cores) {
    for (const KqRowsPick& p : kq_rows_picks_80) {
      if (t == p.codec && units == p.units && tgs >= p.tg_lo &&
          tgs <= p.tg_hi) {
        return p.nsg;
      }
    }
  }
  const double want = 1280.0 / tgs;
  const int cap = tgs <= 32 ? 32 : 8;
  int best = 1;
  double best_d = 1e30;
  for (int d = 1; d <= std::min(cap, units); ++d) {
    if (units % d != 0) {
      continue;
    }
    const double dist = std::abs(std::log(d / want));
    if (dist < best_d - 1e-9) {
      best = d;
      best_d = dist;
    }
  }
  const bool past = gpu_core_count() > kq_tuned_cores;
  // On >40-core GPUs, 2-block nvfp4 keeps low register pressure under the
  // 4-step preload and 1-barrier store, so 8 simdgroups per threadgroup
  // saturates DRAM latency hiding across trunk shapes (32 < tgs <= 1024,
  // units >= 16) while narrower grids keep up to 32 and vocab heads keep 4.
  if (past && split == 1 && t == "nvfp4" && tgs > 32 && tgs <= 1024 &&
      units >= 16) {
    return 8;
  }
  const bool takes = units >= 32 ? tgs >= 176
                                 : split == 1 && units >= 12 && tgs >= 256 &&
          !(best == 2 && (tgs <= 512 || (tgs < 768 && step == 256))) &&
          !(best == 3 && tgs < 512);
  if (past && takes && !(best == 3 && tgs <= 384) && units % 4 == 0) {
    return 4;
  }
  // Wide grids with small unit counts (N >= 16384, e.g. K = 1024..2560):
  // 1280 / tgs falls to 1 simdgroup per threadgroup, starving memory-level
  // parallelism on >40-core GPUs. Two simdgroups saturate occupancy without
  // the threadgroup reduction cost of 4 to 8.
  if (past && split == 1 && best == 1 && tgs >= 512 && units >= 4) {
    return 2;
  }
  // Starved grids (above), on every GPU.
  if (cap == 8 && tgs <= (units == 9 ? 232 : 256) && best * tgs < 960) {
    const int lim = std::min({cap, units, std::max(1, 2048 / tgs)});
    if (lim > best) {
      const int steps = (units + lim - 1) / lim;
      return (units + steps - 1) / steps;
    }
  }
  return best;
}

// The pipelines of a row-class call: kname specialized by the x load, the
// row class, nsg (0 in a multi dispatch whose weights differ), the weight
// count of a multi dispatch, and the output scale.
struct KqRowsPipes {
  Device& d;
  std::string kname;
  bool x16;
  KqOutScale os;

  std::pair<MTL::ComputePipelineState*, std::string> get(
      bool rows16,
      int nsg,
      int multi = 1,
      int split = 1,
      bool rms = false,
      bool batch = false) const {
    bool r = rows16;
    bool x = x16;
    bool e = rms;
    bool b = batch;
    mx::metal::MTLFCList fc = {
        {&x, MTL::DataType::DataTypeBool, 40},
        {&r, MTL::DataType::DataTypeBool, 41},
        {&nsg, MTL::DataType::DataTypeInt, 43},
        {&multi, MTL::DataType::DataTypeInt, 44}};
    std::string name = kname + (x ? "_x16" : "_x8") + (r ? "_r16" : "_r8") +
        "_nsg" + std::to_string(nsg);
    if (multi > 1) {
      name += "_multi" + std::to_string(multi);
    }
    if (split > 1) {
      fc.emplace_back(&split, MTL::DataType::DataTypeInt, 45);
      name += "_ks" + std::to_string(split);
    }
    if (os) {
      fc.emplace_back(&os.mode, MTL::DataType::DataTypeInt, kq_fc_out_scale);
      name += "_os" + std::to_string(os.mode);
    }
    if (rms) {
      fc.emplace_back(&e, MTL::DataType::DataTypeBool, kq_fc_rms_epi);
      name += "_rms";
    }
    if (batch) {
      fc.emplace_back(&b, MTL::DataType::DataTypeBool, kq_fc_rows_batch);
      name += "_bat";
    }
    return std::make_pair(kq_get_kernel(d, kname, name, fc), name);
  }

  // The device's thread limit bounds nsg. Both row classes take the nsg
  // that fits both of their pipelines at the call's K split, so the sum
  // order, and with it a row's bits, stays the same on either side of 8
  // rows. Cached per kernel, requested nsg, split and batch mode.
  int fit(int nsg, int split = 1, bool batch = false) const {
    static std::mutex fit_mu;
    static std::unordered_map<std::string, int> fits;
    const std::string key = kname + (x16 ? "_x16_" : "_x8_") +
        std::to_string(nsg) + "_" + std::to_string(os ? os.mode : -1) + "_ks" +
        std::to_string(split) + (batch ? "_bat" : "");
    std::lock_guard<std::mutex> lk(fit_mu);
    auto it = fits.find(key);
    if (it != fits.end()) {
      return it->second;
    }
    while (nsg > 1) {
      const int lim = std::min(
          static_cast<int>(get(false, nsg, 1, split, false, batch)
                               .first->maxTotalThreadsPerThreadgroup()),
          static_cast<int>(get(true, nsg, 1, split, false, batch)
                               .first->maxTotalThreadsPerThreadgroup()));
      if (lim >= 32 * nsg) {
        break;
      }
      nsg /= 2;
    }
    fits.emplace(key, nsg);
    return nsg;
  }
};

static KqRowsPipes kq_rows_pipes(
    Device& d,
    const KqRowsKernel& rk,
    const array& x,
    const KqOutScale& os) {
  return {
      d,
      rk.name + kq_type_string(x.dtype()),
      reinterpret_cast<uintptr_t>(x.data<char>()) % 16 == 0 &&
          kq_vnax_x16_enabled(),
      os};
}

// The RMSNorm epilogue of a q8_0 call over 2 to 8 rows (kq_rms_rows.h):
// the norm weight, eps and a zeroed arrival counter.
struct KqRmsEpi {
  const array& nw;
  array& arrive;
  float eps;
};

// The row-class call, or with epi its RMSNorm epilogue in the same
// dispatch. With epi, returns false and dispatches nothing where the call
// takes a kernel other than the verify_nax rows kernel (only that form
// carries the epilogue; the _gen forms would store the product un-normed),
// a K split, more than 8 rows, or a pipeline that does not fit its nsg.
static bool dense_rows_run(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os,
    const KqRmsEpi* epi) {
  const KqRowsKernel rk = kq_rows_kernel(w, kquant_type, N, K);
  if (epi != nullptr &&
      (rk.unit <= 0 ||
       rk.name != kq_verify_nax_prefix(kquant_type, rk.unit) + "rows_")) {
    return false;
  }
  const KqRowsPipes pipes = kq_rows_pipes(d, rk, x, os);
  const int units = K / rk.unit;
  const int split = kq_rows_split(kquant_type, N, K, units);
  if (epi != nullptr && (split > 1 || M > 8)) {
    return false;
  }
  const int nsg = pipes.fit(
      kq_rows_nsg(
          kquant_type,
          N * split,
          units / split,
          rk.unit,
          kq_rows_timed_form(rk, kquant_type, x),
          split),
      split);
  auto [kernel, vname] = pipes.get(M > 8, nsg, 1, split, epi != nullptr);
  if (epi != nullptr &&
      int(kernel->maxTotalThreadsPerThreadgroup()) < 32 * nsg) {
    return false;
  }
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  // Under a K split the kernel stores float32 partials [split, M, N] in
  // place of out, and the split-K fold adds them.
  const KqSplitkPartials pp = kq_splitk_partials(x.dtype(), true);
  array part({split, M, N}, pp.dtype, nullptr, {});
  if (split > 1) {
    part.set_data(mx::allocator::malloc(part.nbytes()));
  }
  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(split > 1 ? part : out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  kq_bind_out_scale(ce, os);
  if (epi != nullptr) {
    ce.set_output_array(out, 16);
    ce.set_input_array(epi->nw, 17);
    ce.set_output_array(epi->arrive, 18);
    ce.set_bytes(epi->eps, 19);
  }
  const size_t red_floats = (M > 8 && nsg > 1 && nsg <= 8) ? 512 : 256;
  ce.set_threadgroup_memory_length(
      static_cast<size_t>(nsg) * red_floats * sizeof(float), 0);
  MTL::Size group_dims(32 * nsg, 1, 1);
  MTL::Size grid_dims((N + 31) / 32, split, 1);
  kq_log_qmm(vname, M, N, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  if (split > 1) {
    kq_splitk_fold(
        ce, d, part, out, kq_type_string(out.dtype()), pp, split, M, N, os);
    ce.add_temporary(part);
  }
  return true;
}

void dense_rows(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  dense_rows_run(x, w, scales, out, M, N, K, d, s, kquant_type, os, nullptr);
}

bool gather_rows_nax_impl(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int M,
    int N,
    int K,
    int B,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  if (!transpose || !kq_is_nax_available() || !kq_dense_rows_on() ||
      !codec_has_nax(kquant_type) ||
      kq_env_flag("KQ_GATHER_DENSE_ROWS", 1) == 0 ||
      kq_env_flag("KQ_GATHER_SPLITK", -1) >= 0 ||
      kq_env_flag("KQ_GATHER_ROWS", -1) >= 0) {
    return false;
  }
  if (M < 2 || M > 16 || B < 1 || N < 1 || x.dtype() == mx::float32 ||
      kquant_type == "nvfp4" ||
      (kquant_type == "mxfp4" && x.dtype() != mx::bfloat16)) {
    return false;
  }
  // Keep gather_qmv_rows for tiny-K q8_0 shapes (e.g. MLA absorbed K=128).
  if (kquant_type == "q8_0" && K < qmv_fast_k_align() && M <= 8) {
    return false;
  }
  if (lhs_indices.dtype() != mx::uint32 || rhs_indices.dtype() != mx::uint32) {
    return false;
  }
  // Require flat batch stride for x and w (row-contiguous, or matrix-dense
  // with at most one non-unit batch axis, e.g. sliced gate_up weights).
  int64_t x_bstride = 0;
  if (x.flags().row_contiguous) {
    x_bstride = static_cast<int64_t>(M) * K;
  } else {
    if (x.strides(-1) != 1 || (M > 1 && x.strides(-2) != K)) {
      return false;
    }
    int non_unit = 0;
    for (int i = 0; i < x.ndim() - 2; ++i) {
      if (x.shape(i) > 1) {
        if (++non_unit > 1) {
          return false;
        }
        x_bstride = x.strides(i);
      }
    }
  }
  if (x_bstride < 0) {
    return false;
  }
  const uintptr_t x_base = reinterpret_cast<uintptr_t>(x.data<char>());
  const int64_t x_bbytes = x_bstride * static_cast<int64_t>(x.itemsize());
  if ((x_base % 8) != 0 || (x_bbytes % 8) != 0) {
    return false;
  }
  const int64_t w_row_bytes = w.shape(-1);
  int64_t w_bstride = 0;
  if (w.flags().row_contiguous) {
    w_bstride = static_cast<int64_t>(N) * w_row_bytes;
  } else {
    if (w.strides(-1) != 1 || (N > 1 && w.strides(-2) != w_row_bytes)) {
      return false;
    }
    int non_unit = 0;
    for (int i = 0; i < w.ndim() - 2; ++i) {
      if (w.shape(i) > 1) {
        if (++non_unit > 1) {
          return false;
        }
        w_bstride = w.strides(i);
      }
    }
  }
  if (w_bstride < 0) {
    return false;
  }
  // Single-axis collapsed index strides handle contiguous, broadcast, and
  // 1-D strided indices without an N-D index walk.
  auto [idx_shape, idx_strides] = kq_collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  if (idx_shape.size() > 1) {
    return false;
  }
  const int64_t lhs_istride = idx_shape.empty() ? 0 : idx_strides[0][0];
  const int64_t rhs_istride = idx_shape.empty() ? 0 : idx_strides[1][0];

  const KqRowsKernel rk = kq_rows_kernel(w, kquant_type, N, K);
  if (rk.name.empty() || rk.unit <= 0) {
    return false;
  }
  const uintptr_t base_align =
      static_cast<uintptr_t>(kq_weight_base_align(kquant_type));
  if (base_align > 1 && (static_cast<uintptr_t>(w_bstride) % base_align) != 0) {
    return false;
  }
  // Verify that every batched weight slice preserves the alignment required
  // by the verify_nax rows form (when that form was selected over _gen).
  if (rk.name == kq_verify_nax_prefix(kquant_type, rk.unit) + "rows_") {
    const bool kq = kquant_type == "q4_k" || kquant_type == "q5_k";
    const bool half_word = kquant_type == "q6_k" || kquant_type == "q3_k";
    const uintptr_t w_align = kq  ? 15
        : half_word               ? 1
        : kquant_type == "iq4_xs" ? 7
                                  : 3;
    if ((static_cast<uintptr_t>(w_bstride) & w_align) != 0) {
      return false;
    }
  }

  const bool x16 =
      (x_base % 16) == 0 && (x_bbytes % 16) == 0 && kq_vnax_x16_enabled();
  const KqRowsPipes pipes{d, rk.name + kq_type_string(x.dtype()), x16, {}};
  const int units = K / rk.unit;
  const int64_t grid_tgs = static_cast<int64_t>((N + 31) / 32) * B;
  const int eff_n =
      static_cast<int>(std::min<int64_t>(grid_tgs * 32, 1LL << 28));
  const int nsg = pipes.fit(
      kq_rows_nsg(kquant_type, eff_n, units, rk.unit, false, 1), 1, true);
  auto [kernel, vname] = pipes.get(M > 8, nsg, 1, 1, false, true);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(w, 0);
  ce.set_input_array(scales, 1);
  ce.set_input_array(x, 2);
  ce.set_output_array(out, 3);
  ce.set_bytes(K, 4);
  ce.set_bytes(N, 5);
  ce.set_bytes(M, 6);
  ce.set_input_array(lhs_indices, 20);
  ce.set_input_array(rhs_indices, 21);
  ce.set_bytes(x_bstride, 22);
  ce.set_bytes(w_bstride, 23);
  ce.set_bytes(lhs_istride, 24);
  ce.set_bytes(rhs_istride, 25);
  const size_t red_floats = (M > 8 && nsg > 1 && nsg <= 8) ? 512 : 256;
  ce.set_threadgroup_memory_length(
      static_cast<size_t>(nsg) * red_floats * sizeof(float), 0);
  MTL::Size group_dims(32 * nsg, 1, 1);
  MTL::Size grid_dims((N + 31) / 32, 1, B);
  kq_log_dispatch(vname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// KQ_DENSE_ROWS_MULTI, read live: 1 forces one dispatch per four weights
// (dense_rows_multi), 0 forces one dispatch per weight, unset (-1) runs one
// dispatch automatically only when all weights share the same nsg and each
// single weight underfills the GPU (tgs < cores, e.g. paired shexp gate/up).
static int kq_dense_rows_multi_mode() {
  return kq_env_flag("KQ_DENSE_ROWS_MULTI", -1);
}

// The row-class kernel over two to four weights that share x, in one
// dispatch: weight i takes ceil(N_i / 32) threadgroups after those of the
// weights before it, with its own N and the nsg of its single call, so
// each output holds the bits of quantized_matmul on that weight. A
// threadgroup launches the largest nsg of the dispatch. Returns false,
// dispatching nothing, where the weights take different kernels, a
// weight's single call splits K (kq_rows_split), auto_starved is set and
// weights differ in nsg or already fill the GPU, or the pipeline does not
// hold the threadgroup.
bool dense_rows_multi(
    const array& x,
    const array& scales,
    const std::vector<array>& ws,
    std::vector<array>& outs,
    int M,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    bool auto_starved = false,
    const std::vector<KqOutScale>& oss = {}) {
  const int n = static_cast<int>(ws.size());
  if (n < 2 || n > 4) {
    return false;
  }
  const KqOutScale os0 = oss.empty() ? KqOutScale{} : oss[0];
  const KqRowsKernel rk = kq_rows_kernel(ws[0], kquant_type, ws[0].shape(0), K);
  const KqRowsPipes pipes = kq_rows_pipes(d, rk, x, os0);
  const int cores = gpu_core_count();
  std::array<int, 4> n_rows{0, 0, 0, 0};
  std::array<int, 4> tg_end{0, 0, 0, 0};
  std::array<int, 4> nsgs{1, 1, 1, 1};
  int tgs = 0;
  int nsg_max = 1;
  bool same = true;
  bool all_starved = true;
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      const int N = ws[i].shape(0);
      if (kq_rows_kernel(ws[i], kquant_type, N, K).name != rk.name ||
          kq_rows_split(kquant_type, N, K, K / rk.unit) > 1) {
        return false;
      }
      n_rows[i] = N;
      nsgs[i] = pipes.fit(kq_rows_nsg(
          kquant_type,
          N,
          K / rk.unit,
          rk.unit,
          kq_rows_timed_form(rk, kquant_type, x)));
      nsg_max = std::max(nsg_max, nsgs[i]);
      same = same && nsgs[i] == nsgs[0];
      const int w_tgs = (N + 31) / 32;
      all_starved = all_starved && (w_tgs < cores);
      tgs += w_tgs;
    }
    tg_end[i] = tgs;
  }
  if (auto_starved && (!same || !all_starved)) {
    return false;
  }
  const int fc_nsg = same ? nsgs[0] : 0;
  auto [kernel, vname] = pipes.get(M > 8, fc_nsg, n);
  if (static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()) <
      32 * nsg_max) {
    return false;
  }
  for (auto& o : outs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  int c = 0;
  ce.set_input_array(ws[0], c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(outs[0], c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(n_rows[0], c++);
  ce.set_bytes(M, c++);
  for (int i = 1; i < 4; ++i) {
    ce.set_input_array(ws[i < n ? i : 0], 6 + i);
    ce.set_output_array(outs[i < n ? i : 0], 9 + i);
  }
  if (os0) {
    for (int i = 0; i < 4; ++i) {
      ce.set_input_array(*oss[i < n ? i : 0].buf, kq_out_scale_slot - i);
    }
  }
  ce.set_bytes(n_rows.data(), 4, 13);
  ce.set_bytes(tg_end.data(), 4, 14);
  ce.set_bytes(nsgs.data(), 4, 15);
  const size_t red_floats = (M > 8 && fc_nsg > 1 && fc_nsg <= 8) ? 512 : 256;
  ce.set_threadgroup_memory_length(
      static_cast<size_t>(nsg_max) * red_floats * sizeof(float), 0);
  MTL::Size group_dims(32 * nsg_max, 1, 1);
  MTL::Size grid_dims(tgs, 1, 1);
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    rows += n_rows[i];
  }
  kq_log_qmm(vname, M, rows, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// verify_nax over up to four weights that share x, in one dispatch
// (kq_verify_nax_multi): weight i takes ceil(N_i / 128) threadgroups of
// grid x after those of the weights before it, and reads its own buffer.
// The kstep (and with it the nvfp4 kernel) and the split count are the
// ones verify_nax takes for the joint grid of the dispatch. Split
// partials of weight i sit in one temporary at splits * M * (rows of the
// weights before it), and one fold per weight writes its output. oss is
// empty or holds each weight's output scale, all in one mode.
void verify_nax_multi(
    const array& x,
    const std::vector<array>& ws,
    std::vector<array>& outs,
    int group_size,
    int bits,
    int M,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const std::vector<KqOutScale>& oss) {
  const int n = static_cast<int>(ws.size());
  std::array<int, 4> n_rows{0, 0, 0, 0};
  std::array<int, 4> tg_end{0, 0, 0, 0};
  std::array<int, 4> part_stride{0, 0, 0, 0};
  std::array<int64_t, 4> row_off{0, 0, 0, 0};
  int tgs = 0;
  int64_t rows = 0;
  for (int i = 0; i < 4; ++i) {
    const int N = i < n ? ws[i].shape(0) : 0;
    n_rows[i] = N;
    row_off[i] = rows;
    rows += N;
    tgs += (N + 127) / 128;
    tg_end[i] = tgs;
    part_stride[i] = M * N;
  }
  const int kstep = kq_verify_nax_call_kstep(tgs * 128, K, kquant_type);
  const int splits = kq_verify_nax_splits(tgs * 128, K, kstep, kquant_type);
  const int k_partition = (K / kstep / splits) * kstep;

  auto& ce = mx::metal::get_command_encoder(s);
  const KqOutScale os0 = oss.empty() ? KqOutScale{} : oss[0];
  const KqSplitkPartials pp = splits > 1 ? kq_splitk_partials(x.dtype(), os0)
                                         : KqSplitkPartials{x.dtype(), ""};
  // One split scales in the kernel, more in the folds.
  const KqOutScale kos = splits > 1 ? KqOutScale{} : os0;
  array partials({splits, M, static_cast<int>(rows)}, pp.dtype, nullptr, {});
  if (splits > 1) {
    partials.set_data(mx::allocator::malloc(partials.nbytes()));
    ce.add_temporary(partials);
  }

  const std::string type_string = kq_type_string(x.dtype());
  const std::string kname = kq_verify_nax_multi_kname(
      kquant_type, type_string, group_size, bits, kstep, pp.suffix);
  std::string vname;
  auto kernel = kq_verify_nax_pipeline(d, kname, pp.suffix, x, vname, kos);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  for (int i = 0; i < 4; ++i) {
    ce.set_input_array(ws[i < n ? i : 0], c++);
    if (kos) {
      ce.set_input_array(*oss[i < n ? i : 0].buf, kq_out_scale_slot - i);
    }
  }
  ce.set_input_array(x, c++);
  for (int i = 0; i < 4; ++i) {
    const int j = i < n ? i : 0;
    if (splits > 1) {
      ce.set_output_array(
          partials, c++, splits * M * row_off[j] * partials.itemsize());
    } else {
      ce.set_output_array(outs[j], c++);
    }
  }
  ce.set_bytes(K, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(k_partition, c++);
  ce.set_bytes(n_rows.data(), 4, c++);
  ce.set_bytes(tg_end.data(), 4, c++);
  ce.set_bytes(part_stride.data(), 4, c++);
  MTL::Size group_dims(128, 1, 1);
  MTL::Size grid_dims(tgs, 1, splits);
  kq_log_qmm(vname, M, static_cast<int>(rows), K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  if (splits == 1) {
    return;
  }

  const std::string aname = kq_splitk_accum_kname(type_string, pp.suffix);
  for (int i = 0; i < n; ++i) {
    const KqOutScale os = oss.empty() ? KqOutScale{} : oss[i];
    ce.set_compute_pipeline_state(kq_get_kernel_os(d, aname, os));
    const int n_elems = M * n_rows[i];
    c = 0;
    ce.set_input_array(
        partials, c++, splits * M * row_off[i] * partials.itemsize());
    ce.set_output_array(outs[i], c++);
    ce.set_bytes(n_elems, c++);
    ce.set_bytes(splits, c++);
    ce.set_bytes(part_stride[i], c++);
    if (os) {
      ce.set_bytes(n_rows[i], c++);
      kq_bind_out_scale(ce, os);
    }
    MTL::Size agrid(static_cast<size_t>(n_elems), 1, 1);
    MTL::Size agroup(256, 1, 1);
    ce.dispatch_threads(agrid, agroup);
  }
}

// Split-K qmm_t on the NAX BM=32 or BM=64 tile (KQ_QMM_SPLITK_NAX). Same
// partial/fold shape as qmm_splitk, but slices run the tensor-core tile:
// the steel splitk probe measured per-TG pipeline bound (~140-160 GB/s flat
// in splits), while the NAX small-M cap is TG-count starvation -- the lever
// splitk actually multiplies. Slice starts must be superblock-aligned so
// every loader instance begins at kt_base 0. k_part is the slice length, a
// multiple of max(superblock, BK), and the kernel cuts the last slice at K.
// Non-batched transpose shapes only.
void qmm_nax_splitk(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int splits,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    int k_partition,
    const KqOutScale& os = {}) {
  const int bm = kq_nax_splitk_bm(M);
  constexpr int bn = 64;
  constexpr int wm = 2, wn = 2;
  const int part_stride = M * N;
  const KqSplitkPartials pp = kq_splitk_partials(x.dtype(), os);

  array partials({splits, M, N}, pp.dtype, nullptr, {});
  partials.set_data(mx::allocator::malloc(partials.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(partials);

  std::string type_string = kq_type_string(x.dtype());
  const std::string kname = kq_qmm_nax_splitk_kname(
      kquant_type, type_string, group_size, bits, bm, N % bn == 0, pp.suffix);

  auto kernel = kq_get_kernel(d, kname);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(partials, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(k_partition, c++);
  ce.set_bytes(part_stride, c++);
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, splits);
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  ce.dispatch_threadgroups(grid_dims, group_dims);

  kq_splitk_fold(ce, d, partials, out, type_string, pp, splits, M, N, os);
}

// Vector-times-matrix quantized kernel dispatch (no biases).
void qvm(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  int B = out.size() / M / N;
  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      B > 1 ? "_batch_1" : "_batch_0");

  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  add_strides_and_shapes(ce, B <= 1, x, w, scales, c++);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Dispatches the split-K M=1 mat-vec of q6_k (kq_q6_k_qmv_splitk) or q8_0
// (kq_q8_0_qmv_splitk). The simdgroups of a threadgroup split each row along
// K. For q6_k this keeps the kernel on memory bandwidth at the lower GPU
// clocks of sustained decode, where the per-row kernels turn ALU-bound. For
// q8_0 it puts more simdgroups in flight on layer-size N, where the per-row
// grid leaves the GPU short of loads in flight. Returns false, dispatching
// nothing, when the shape or pipeline does not fit.
static bool qmv_splitk(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  const bool q6 = kquant_type == "q6_k";
  if (!q6 && kquant_type != "q8_0") {
    return false;
  }
  const int rps = q6 ? kq_q6_k_splitk_rps : kq_q8_0_splitk_rps;
  const int nsg = q6 ? kq_q6_k_splitk_nsg : kq_q8_0_splitk_nsg;
  if (N % rps != 0 || K % qmv_fast_k_align() != 0) {
    return false;
  }
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "qmv_splitk_",
      kq_type_string(x.dtype()),
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_batch_0");
  MTL::ComputePipelineState* kernel = nullptr;
  if (q6) {
    // K is function constant 340, so the pipeline is keyed by row width too.
    int k_const = K;
    mx::metal::MTLFCList func_consts = {
        {&k_const, MTL::DataType::DataTypeInt, 340}};
    kernel =
        kq_get_kernel(d, kname, kname + "_k" + std::to_string(K), func_consts);
  } else {
    kernel = kq_get_kernel(d, kname);
  }
  if (int(kernel->maxTotalThreadsPerThreadgroup()) < 32 * nsg) {
    return false;
  }
  const MTL::Size grid_dims(1, N / rps, 1);
  const MTL::Size group_dims(32, kq_qmv_splitk_sgs(q6, K), 1);
  kq_log_qmm(kname, 1, N, K, grid_dims, group_dims, x);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  add_strides_and_shapes(ce, true, x, w, scales, c);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// Dispatches the split-K q8_0 mat-vec over the M rows of a row-contiguous x
// (kq_q8_0_qmv_splitk_rows) on the launch of qmv_splitk, where the caller
// checked kq_qmv_splitk_rows_takes. Returns false, dispatching nothing, when
// the pipeline does not fit.
static bool qmv_splitk_rows(
    const array& x,
    const array& w,
    array& out,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s) {
  const std::string kname = "kquant_q8_0_qmv_splitk_rows_" +
      kq_type_string(x.dtype()) + "_gs_32_b_8_batch_0";
  MTL::ComputePipelineState* kernel = kq_get_kernel(d, kname);
  if (int(kernel->maxTotalThreadsPerThreadgroup()) < 32 * kq_q8_0_splitk_nsg) {
    return false;
  }
  const MTL::Size grid_dims(1, N / kq_q8_0_splitk_rps, 1);
  const MTL::Size group_dims(32, kq_qmv_splitk_sgs(false, K), 1);
  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(w, 0);
  ce.set_input_array(x, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(K, 3);
  ce.set_bytes(N, 4);
  ce.set_bytes(M, 5);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// Dispatches the M = 1 mat-vec of a grid codec or stq1_0 through the row
// step of the MoE gathers (kq_<codec>_qmv_c32). KQ_QMV_C32, read per call: 0
// keeps the qmv kernels, 1 takes c32 at this GPU's width (8 for stq1_0, its
// fastest), 8 or 16 at that width; unset follows qmv_c32_on. Returns false,
// dispatching nothing, when the codec, shape or pipeline does not fit.
static bool qmv_c32(
    const array& x,
    const array& w,
    array& out,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  const int env = kq_env_int("KQ_QMV_C32", -1);
  static const std::string arch = d.get_architecture();
  if (env == 0 || (env == -1 && !qmv_c32_on(arch, kquant_type)) ||
      !codec_has_qmv_c32(kquant_type)) {
    return false;
  }
  const int nx = env == 8 || env == 16 ? env
      : kquant_type == "stq1_0"        ? 8
                                       : moe_c32_nx(arch);
  const int rps = 32 / nx;
  int sg = kquant_type == "iq2_xs" ? 8 : 2;
  while (sg > 1 && N % (sg * rps) != 0) {
    sg /= 2;
  }
  if (N % (sg * rps) != 0 || K % 256 != 0) {
    return false;
  }
  const std::string kname = "kq_" + kquant_type + "_qmv_c32" +
      (nx == 16 ? "_nx16_" : "_") + kq_type_string(x.dtype());
  auto kernel = kq_get_kernel(d, kname);
  if (int(kernel->maxTotalThreadsPerThreadgroup()) < 32 * sg) {
    return false;
  }
  const MTL::Size grid_dims(N / (sg * rps), 1, 1);
  const MTL::Size group_dims(32, sg, 1);
  kq_log_qmm(kname, 1, N, K, grid_dims, group_dims, x);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(w, 0);
  ce.set_input_array(x, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(K, 3);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// Matrix-times-vector quantized kernel dispatch (no biases).
void qmv(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  int B = out.size() / M / N;
  int bn = kquant_qmv_bn(kquant_type);
  int bk = 32;

  // Finer tiling: 2 output rows per threadgroup (vs bn), multiplying the
  // threadgroup count for the same N. Recovers occupancy for mid-size decode
  // dispatches where N/bn threadgroups underfill the GPU; loses at
  // embedding-size N (already saturated). Bit-exact vs the default tiling.
  // Default per codec via kquant_qmv_fine_default; KQ_QMV_FINE=1
  // forces fine, =0 forces coarse (A/B lever). Read live (KQ_DISABLE_NAX
  // precedent) so one process can interleave coarse/fine for
  // thermally-paired A/Bs; getenv cost is noise per dispatch.
  const int qmv_fine_env = kq_env_int("KQ_QMV_FINE", -1);

  // The split-K kernel takes M == 1, B == 1 unless KQ_QMV_SPLITK=0 or
  // KQ_QMV_FINE names a per-row tiling. Read live like KQ_QMV_FINE.
  const bool splitk_on = kq_env_int("KQ_QMV_SPLITK", 1) != 0;
  if (!os && M == 1 && B == 1 && splitk_on && qmv_fine_env == -1 &&
      qmv_splitk(
          x, w, scales, out, group_size, bits, N, K, d, s, kquant_type)) {
    return;
  }
  if (!os && M == 1 && B == 1 && qmv_fine_env == -1 &&
      qmv_c32(x, w, out, N, K, d, s, kquant_type)) {
    return;
  }
  const bool fine_ok = B == 1 && codec_has_qmv_fine(kquant_type);
  const bool use_fine = fine_ok &&
      (qmv_fine_env == 1 ||
       (qmv_fine_env != 0 && M == 1 &&
        kquant_qmv_fine_default(kquant_type, N, K)));
  const int fast_bn = kquant_qmv_fast_bn(kquant_type);
  bool fast = (N % fast_bn == 0) && (K % qmv_fast_k_align() == 0);
  const int rows_per_tg = use_fine ? 2 : (fast ? fast_bn : bn);
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + rows_per_tg - 1) / rows_per_tg, B);

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (fast ? (use_fine ? "qmv_fast_fine_" : "qmv_fast_")
                : (use_fine ? "qmv_fine_" : "qmv_")),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      B > 1 ? "_batch_1" : "_batch_0");

  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  add_strides_and_shapes(ce, B <= 1, x, w, scales, c);
  kq_bind_out_scale(ce, os);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Bias-fused qmv/qmv_fast dispatch: decode-only (M=1, non-batched) fast path
// for a KQuantLinear whose GGUF weight carries a real linear bias. The caller
// (KQuantQmvBias::eval_gpu, gated by the M=1 shape contract
// quantized_matmul_qmv_bias() enforces at the op level) guarantees M=1 --
// unlike qmv() above, there is no batched-B or M>1 fallback here because the
// only caller (KQuantLinear) never batches and only takes this path at
// decode.
void qmv_bias(
    const array& x,
    const array& w,
    const array& scales,
    const array& bias,
    array& out,
    int group_size,
    int bits,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  int bn = kquant_qmv_bn(kquant_type);
  int bk = 32;

  // Same fine-tiling policy as qmv() above; M == 1 is the shape contract
  // here, so only the codec's default rule gates it.
  const int qmv_fine_env = kq_env_int("KQ_QMV_FINE", -1);
  const bool use_fine = codec_has_qmv_fine(kquant_type) &&
      (qmv_fine_env == 1 ||
       (qmv_fine_env != 0 && kquant_qmv_fine_default(kquant_type, N, K)));
  const int rows_per_tg = use_fine ? 2 : bn;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(1, (N + rows_per_tg - 1) / rows_per_tg, 1);

  std::string type_string = kq_type_string(x.dtype());
  bool fast = (N % bn == 0) && (K % qmv_fast_k_align() == 0);
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (fast ? (use_fine ? "qmv_fast_bias_fine_" : "qmv_fast_bias_")
                : (use_fine ? "qmv_bias_fine_" : "qmv_bias_")),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_batch_0");

  kq_log_qmm(kname, 1, N, K, grid_dims, group_dims, x);
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_input_array(bias, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  add_strides_and_shapes(ce, /*non_batched=*/true, x, w, scales, c);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Verify-shaped small-M matmul. One threadgroup per
// N-tile (grid_dims.x = 1) reads each weight tile once and dots it against all
// M activation rows, amortizing the dominant weight read; the per-row qmv would
// re-read it M times (M on grid_dims.x). Non-batched only; M (= vm) in
// [2, verify_qmv_max_rows()], codec in codec_has_verify_qmv. Bit-for-bit
// identical to running the per-row qmv kernels on each row. The q6_k split-K
// kernel that serves M == 1 sums in another order, so a q6_k row can differ
// from it in the last bit.
void verify_qmv(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  int bn = kquant_qmv_bn(kquant_type);
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);

  // Weight rows small enough at modest K stay L2-resident, so the default
  // verify tiling (8 output rows / threadgroup => few threadgroups) can starve
  // the GPU of occupancy vs the per-row qmv (M x more threadgroups) without
  // repaying it in saved DRAM traffic. The finer variant emits 2 output rows /
  // threadgroup (4x the threadgroups). Bit-exact vs the default. q8_0 measured
  // a win at idle so it is fine by default; q6_k measured NEUTRAL under
  // saturation (the verify forward's real condition), so it stays coarse by
  // default. Only q8_0 and q6_k have the fine kernel instantiated.
  // KQ_VERIFY_FINE=1 forces fine for both, KQ_VERIFY_FINE=0 forces coarse for
  // both (A/B lever).
  // -1 = per-codec default.
  static const int verify_fine = kq_env_int("KQ_VERIFY_FINE", -1);
  bool codec_has_fine = (kquant_type == "q8_0" || kquant_type == "q6_k");
  bool default_fine = (kquant_type == "q8_0"); // q6_k neutral -> coarse default
  bool use_fine = codec_has_fine &&
      (verify_fine == 1 || (verify_fine != 0 && default_fine));
  std::string verify_kname = "verify_qmv_";
  int rows_per_tg =
      bn; // default kernel emits bn (= num_simdgroups*RPS) rows/tg
  if (use_fine) {
    verify_kname = "verify_qmv_fine_";
    rows_per_tg = 2; // num_simdgroups(2) * results_per_simdgroup(1)
  }
  MTL::Size grid_dims(1, (N + rows_per_tg - 1) / rows_per_tg, 1);

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + verify_kname,
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_batch_0");

  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++); // in_vec_size
  ce.set_bytes(N, c++); // out_vec_size
  ce.set_bytes(M, c++); // vm (activation-row count)
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Flat-with-M verify mat-vec (kq_<codec>_mv_ext): port of ggml mul_mv_ext_q4x4.
// One output row per thread, M (= vm) register accumulators, nypsg=4 output
// rows in parallel per simdgroup, nxpsg=8-lane K-reduction; the weight row
// streams once and is dotted against all M activation columns. M in [2, 12]
// selects the kernel (r1ptg is compile-time). All wired codecs (the kname
// prefix carries the codec); same call args as verify_qmv.
void verify_mv_ext(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  constexpr int nsg = 2;
  constexpr int nxpsg = 8;
  // Wide-M rows-per-thread experiment (KQ_MV_EXT_NR=2): each thread owns two
  // consecutive output rows and shares one activation load across them,
  // halving the M*N*K activation cache traffic that dominates past M~5.
  // q6_k-only instantiations for now; default 1 = shipped behavior.
  static const int mv_ext_nr = []() {
    const char* e = kq_getenv("KQ_MV_EXT_NR");
    return e != nullptr ? std::atoi(e) : 1;
  }();
  const bool use_nr2 =
      mv_ext_nr == 2 && M >= 5 && M <= 12 && kquant_type == "q6_k";
  // Shuffle-broadcast experiment (KQ_MV_EXT_SB=1): ty-lanes exchange
  // activation quarters over simd_shuffle instead of each loading the full
  // window -- activation cache traffic / 4, same grid. q6_k M 4-12 only.
  static const bool mv_ext_sb = []() {
    const char* e = kq_getenv("KQ_MV_EXT_SB");
    return e != nullptr && std::atoi(e) == 1;
  }();
  const bool use_sb =
      !use_nr2 && mv_ext_sb && M >= 4 && M <= 12 && kquant_type == "q6_k";
  // Wide-nxpsg experiment (KQ_MV_EXT_NX=16|32): fewer redundant activation
  // readers per element (nypsg*nsg drops 8 -> 4 -> 2) + more threadgroups.
  // q6_k M 4-12 only; wins here would generalize per codec.
  static const int mv_ext_nx = []() {
    const char* e = kq_getenv("KQ_MV_EXT_NX");
    const int v = e != nullptr ? std::atoi(e) : 0;
    return (v == 16 || v == 32) ? v : 0;
  }();
  const bool use_nx = !use_nr2 && !use_sb && mv_ext_nx != 0 && M >= 4 &&
      M <= 12 && kquant_type == "q6_k";
  // T-precision-dot experiment (KQ_MV_EXT_HD=1): chunk dots in half/bfloat
  // at 2x issue rate + no per-row activation converts, f32 fold per chunk.
  // q6_k M 4-12, half/bfloat x only.
  static const bool mv_ext_hd = []() {
    const char* e = kq_getenv("KQ_MV_EXT_HD");
    return e != nullptr && std::atoi(e) == 1;
  }();
  const bool use_hd = !use_nr2 && !use_sb && !use_nx && mv_ext_hd && M >= 4 &&
      M <= 12 && kquant_type == "q6_k" && x.dtype() != mx::float32;
  const int nsg_eff = nsg;
  const int nxpsg_eff = use_nx ? mv_ext_nx : nxpsg;
  const int rows_per_tg = (32 / nxpsg_eff) * nsg_eff * (use_nr2 ? 2 : 1);
  MTL::Size group_dims(32, nsg_eff, 1);
  MTL::Size grid_dims((N + rows_per_tg - 1) / rows_per_tg, 1, 1);

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "mv_ext_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_m",
      M,
      use_nr2 ? "_nr2"
              : (use_sb ? "_sb"
                        : (use_nx ? (mv_ext_nx == 16 ? "_x16" : "_x32")
                                  : (use_hd ? "_hd" : ""))));

  kq_log_qmm(kname, M, N, K, grid_dims, group_dims, x);
  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++); // in_vec_size
  ce.set_bytes(N, c++); // out_vec_size
  ce.set_bytes(M, c++); // vm (== r1ptg)
  kq_bind_out_scale(ce, os);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// The qmv_quad branch (K==64/128) is unreachable for kquant - eval_gpu throws
// for that case first - so this always routes to qmv.
void dispatch_qmv(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os = {}) {
  qmv(x, w, scales, out, group_size, bits, M, N, K, d, s, kquant_type, os);
}

// Every wired codec has an mv_ext kernel: q8_0, the five K-quants, the
// four legacy non-K (q4_0/q4_1/q5_0/q5_1), all nine IQ, stq1_0, the Prism
// codecs, and the native-fp wire codecs (mxfp4/nvfp4). Validated
// bit-exact, so default-on == has-kernel.
static bool kq_codec_has_mv_ext(const std::string& t) {
  return t == "q8_0" || t == "q2_k" || t == "q3_k" || t == "q4_k" ||
      t == "q5_k" || t == "q6_k" || t == "q4_0" || t == "q4_1" || t == "q5_0" ||
      t == "q5_1" || t == "iq4_nl" || t == "iq4_xs" || t == "iq3_s" ||
      t == "iq3_xxs" || t == "iq2_xxs" || t == "iq2_xs" || t == "iq2_s" ||
      t == "iq1_s" || t == "iq1_m" || t == "stq1_0" || t == "pq2_0" ||
      t == "q2_0" || t == "ptq1_0" || t == "mxfp4" || t == "nvfp4";
}

// Mid-M split-K entry on non-NAX GPUs. From M 33 through 128 the BM64 qmm
// grid is ceil(N/64) x ceil(M/64) threadgroups, and under three per GPU
// core the in-tile K walk leaves cores idle. Split-K on the BM32 tile then
// wins: on an M3 Max at M 56 on the Qwen3.8-27B projections, 1.5x at N 5120
// and 6144, 3x at N 1024 and 7x at N 48; at N 10240 and up qmm stays
// ahead.
static bool kq_midm_splitk(int M, int N) {
  const int cores = gpu_core_count();
  const int grid = ((N + 63) / 64) * ((M + 63) / 64);
  return grid < 3 * (cores > 0 ? cores : 40);
}

// Mid-M split-K target on NAX GPUs, 0 for the BM64 qmm. Under three
// threadgroups per core (kq_midm_splitk) the target is 16. From M 65 to 96
// the last BM64 row tile holds at most 32 rows, which the split-K kernel
// runs K-split at half the padding MMA, and the target is 8 up to 16
// threadgroups per core (the widest grid measured is 13.6). On an M5 Max
// over 22 codecs, M 33-128 and eight projection shapes, the rule runs 1.29x
// the NAX tile weighted by calls per forward, and no cell loses more than
// 2%. At four or five per core, N 10240 at M 33-64 (one full wave) loses
// up to 1.6x, and M 97-128 wins or loses by codec.
// q4_0 and q8_0 cut K in units of 64 weights, so at K 5120 these targets
// write 16 or 8 partials where the 256-weight codecs write 10 or 5. With
// float partials (f32) that traffic costs more than the added threadgroups
// gain, and the two codecs target 10 from M 33 to 64 and 5 from M 65 to 96.
// On an M5 Max over the Qwen3.8-27B projections on float16 activations,
// per cell against 16 and 8: 0.79-1.01x the time at M 33-64, and
// 0.67-1.11x at M 65-96, where every cell above 1.03x has K 6144 or 17408.
// There a target of 5 leaves 4 slices (96 and 272 units), so above K 5120
// the target from M 65 to 96 stays 8: 0.88-0.97x the time of 4 slices, and
// 0.99-1.02x at K 6144 M 96, where the CI spans 1. Measured at K 5120, 6144
// and 17408 only. bfloat16 with KQ_SPLITK_F32=1 takes the same targets, not
// measured there. q4_1 also cuts K in units of 64 and takes the q4_0
// targets, not measured.
static int
kq_midm_nax_target(int M, int N, int K, const std::string& t, bool f32) {
  const int cores = gpu_core_count();
  const int grid = ((N + 63) / 64) * ((M + 63) / 64);
  int target = 0;
  if (kq_midm_splitk(M, N)) {
    target = kq_splitk_nax_target;
  } else if (M >= 65 && M <= 96 && grid < 16 * (cores > 0 ? cores : 40)) {
    target = 8;
  }
  if (target > 0 && f32 && M <= 96 &&
      (t == "q4_0" || t == "q4_1" || t == "q8_0")) {
    return M <= 64 ? 10 : (K > 5120 ? 8 : 5);
  }
  return target;
}

// KQ_SPLITK_CAP=<n> (probe lever, read live) caps the default slice target
// of the small-M split-K routes (NAX split-K and the ALU split route, M <=
// 32) so the split grid holds at most n threadgroups per GPU core
// (KQ_GPU_CORES sets the count). A grid that already holds n per core
// takes one slice, and the call runs what it runs with the split route
// off: from M 13 usually the qmm tile (BM=32 on NAX GPUs), or per-row qmv
// below get_qmv_batch_limit, and at M 9 to 12 the small-M qmm route,
// mv_ext or per-row qmv. verify_mma and verify_nax are not capped. 0 keeps
// the fixed target of 16 at every N on both routes. Unset keeps it on the
// ALU route and takes kq_splitk_nax_default on the NAX route. A target
// forced through KQ_QMM_SPLITK_NAX or KQ_QMM_SPLITK is not capped.
static int kq_splitk_cap_env() {
  return kq_env_int("KQ_SPLITK_CAP", -1);
}

static int kq_splitk_capped(int target, int grid, int cap) {
  if (cap <= 0) {
    return target;
  }
  const int cores = gpu_core_count();
  const int64_t room =
      int64_t(cap) * (cores > 0 ? cores : 40) / std::max(grid, 1);
  return static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>(target, room)));
}

// True when a call of M <= 32 rows with the split route off runs the
// BM=32 NAX tile: the codec takes that tile, and below M 13 it also takes
// the small-M qmm route at this M. Otherwise the call runs an mv route or
// the BM=64 tile.
static bool kq_unsplit_takes_bm32(int M, int N, int K, const std::string& t) {
  const int mode = kq_nax_small_bm_mode();
  if (mode == 0 || (mode != 2 && !kq_smallbm_policy(t).bm32)) {
    return false;
  }
  if (M > 12) {
    return true;
  }
  const int m = kq_smallm_route_min(t, N, K);
  return m > 0 && M >= m;
}

// Default slice target of the NAX split-K route at M <= 32. A grid that
// already holds 16 threadgroups per core, such as a vocab head, takes one
// slice where the call without the split runs the same BM=32 tile, except
// q6_k and iq2_xxs below M 32, where the split still wins. Where that call
// would leave the tile for an mv route or the BM=64 tile, the split stays.
// Below a full grid, q4_0, q4_1 and q8_0 on float partials hold the split
// grid to 16 threadgroups per core, and the rest keep the target of 16
// (q4_1 takes the q4_0 rule, not measured). q8_0
// below M 13 keeps the target on every grid, where both the single slice
// and the float-partial cap measured slower.
static int kq_splitk_nax_default(
    int M,
    int N,
    int K,
    int grid,
    const std::string& t,
    bool f32) {
  if (t == "q8_0" && M <= 12) {
    return kq_splitk_nax_target;
  }
  const int cores = gpu_core_count();
  const int64_t full = int64_t(16) * (cores > 0 ? cores : 40);
  if (grid >= full) {
    const bool keep = (M < 32 && (t == "q6_k" || t == "iq2_xxs")) ||
        !kq_unsplit_takes_bm32(M, N, K, t);
    return keep ? kq_splitk_nax_target : 1;
  }
  if (f32 && (t == "q4_0" || t == "q4_1" || t == "q8_0")) {
    return kq_splitk_capped(kq_splitk_nax_target, grid, 16);
  }
  return kq_splitk_nax_target;
}

// Largest divisor of nblk at or under target (1 = no split).
static int kq_split_count(int target, int nblk) {
  int sp = std::min(target, nblk);
  while (sp > 1 && nblk % sp != 0) {
    --sp;
  }
  return sp;
}

// NAX split-K slicing over nblk units of max(block, BK) weights. Returns
// the split count and sets per to the units in each slice. The divisor
// count cuts equal slices. Slices of ceil(nblk / target) units with a
// shorter last one take over when they more than double that count. A
// unit count with no divisor near the target (68 at K 17408 and 43 at
// K 11008 on the 256-weight codecs) otherwise leaves the grid short of
// threadgroups, and within 2x the extra partials cost more than the added
// threadgroups gain. KQ_SPLITK_RAGGED (read live) is a probe lever. 0
// keeps the divisor count and 2 takes the ragged count whenever it is
// larger.
static int kq_nax_split(int target, int nblk, int& per) {
  if (nblk < 2) {
    per = nblk;
    return 1;
  }
  const int sp = kq_split_count(target, nblk);
  per = nblk / sp;
  const int mode = kq_env_int("KQ_SPLITK_RAGGED", 1);
  if (mode == 0) {
    return sp;
  }
  const int t = std::min(target, nblk);
  const int per_r = (nblk + t - 1) / t;
  const int sp_r = (nblk + per_r - 1) / per_r;
  if (sp_r > (mode == 2 ? sp : 2 * sp)) {
    per = per_r;
    return sp_r;
  }
  return sp;
}

// verify_mma split count. Split-K fills the grid for the projection
// shapes; a head-sized N already has more threadgroups than the GPU holds,
// and there the partials only cost traffic. KQ_VERIFY_MMA_SPLITS=<n> sets
// the target instead (probe lever, read live; 1 runs unsplit).
static int kq_verify_mma_splits(int N, int K, int group_size, int rows) {
  const int env = kq_env_int("KQ_VERIFY_MMA_SPLITS", 0);
  if (env > 0) {
    return kq_split_count(env, K / group_size);
  }
  return (N + rows - 1) / rows >= 1024 ? 1 : kq_split_count(16, K / group_size);
}

// verify_nax split count from GPU waves of 640 simdgroups, the M5 Max
// figure. Count sp costs ceil(simdgroups * sp / 640) waves of steps / sp
// K steps each, plus simdgroups * sp / partial_c for its partials. The
// count is the cheapest power of two that divides the K steps. Another
// divisor replaces it only when it costs at most 3/4 as much, since on
// q3_k and q2_k counts 5 and 10 ran up to 1.07x slower than the powers of
// two the model ranked below them at N 12288 and 6144, K 5120. The count
// has no cap, so the 70 steps of K 8960 still split finely, and N 1024,
// K 5120 takes 20 splits, which ran 1.13-1.23x faster than 8 on q3_k and
// q2_k.
static int kq_verify_nax_wave_splits(int sgs, int steps, double partial_c) {
  const auto cost = [&](int sp) {
    return double((sgs * sp + 639) / 640) * (steps / sp) + sgs * sp / partial_c;
  };
  int best = 1;
  int other = 0;
  for (int sp = 2; sp <= steps; ++sp) {
    if (steps % sp != 0) {
      continue;
    }
    if ((sp & (sp - 1)) == 0) {
      best = cost(sp) < cost(best) ? sp : best;
    } else if (other == 0 || cost(sp) < cost(other)) {
      other = sp;
    }
  }
  return other > 0 && cost(other) <= 0.75 * cost(best) ? other : best;
}

// Partial charge of kq_verify_nax_wave_splits per codec, or 0 for the
// codecs on a simdgroup target. q4_k and the eight-block q4_0 kernel fit
// best at 640 (the eight-block q4_1 kernel takes it, not measured), and q2_k,
// q3_k and q5_k at 2560. The fit ran on M5 Max in bfloat16 at M 3 for q4_0,
// q4_k and q5_k, M 4 for q2_k and q3_k, and M 8, over the eight Qwen3.8-27B
// projection and head shapes and 12 shapes of N 1024 to 14336 at K 2048 to
// 14336. On q4_0, q4_k and q5_k the count ran within 1.03x of the best measured
// count on 101 of 120 cells and 1.12x slower at worst, where a grid of at most
// 640 simdgroups managed 92 cells and 1.65x. It cut the verify_nax matmul time
// of one Qwen3.8-27B forward by 2.4-2.8% on q5_k and 0.05-0.4% on q4_0 and
// q4_k. q6_k and q8_0 keep their simdgroup targets, which beat the wave count
// on that matmul time by 0.3-0.9%, the largest share at N 17408, K 5120. nvfp4
// fits best at 1280 (M5 Max, bfloat16, M 3, 5 and 8 over 14 shapes of N 512 to
// 248320 and K 2048 to 17408): 1.01x the best measured count on average
// and 1.07x at worst, against 1.04x and 1.20x for the simdgroup target, which
// left the vocab head unsplit at 1.14-1.17x the time of 5 to 10 splits. 640
// takes N 17408, K 5120 unsplit (1.08x) and 2560 takes N 4096, K 8192 at
// 32 splits (1.08-1.10x). nvfp4's two-block and four-block kernels keep
// 1280: on the seven Qwen3.8-27B shapes, the count of the kernel each one
// runs ran within 1.03x of the best forced count (2 to 5 per shape).
static double kq_verify_nax_partial_c(const std::string& t, int kstep) {
  if (t == "q4_k" || ((t == "q4_0" || t == "q4_1") && kstep == 256) ||
      t == "iq4_xs" || t == "iq4_nl") {
    return 640.0;
  }
  if (t == "nvfp4") {
    return 1280.0;
  }
  if (t == "q2_k" || t == "q3_k" || t == "q5_k") {
    return 2560.0;
  }
  return 0.0;
}

// verify_nax split count. The wave codecs take kq_verify_nax_wave_splits.
// The others target about 600 simdgroups of 32 rows, since device loads
// and NAX ops of one simdgroup do not overlap and the kernel runs at the
// rate its resident simdgroups hide the loads. The two-block q4_0 kernel
// (and q4_1's, not measured) also targets a K walk of 640 per simdgroup, 8
// splits at K 5120, which measured faster at every Ternary Bonsai 2 27B shape
// on M5 Max, the vocab head included, where the grid is full without splits.
// Their count is the largest divisor of the K steps at or under the target, at
// most 16. q6_k instead targets about 1280 simdgroups and a K walk of at most
// 2560, and takes the smallest divisor at or above that, or the largest under
// it when no divisor up to 16 reaches it. Its grids of about 768 simdgroups, N
// 12288 at 2 splits and N 6144 at 4, ran 1.10-1.15x slower than grids of 1280
// to 1536 on M5 Max, and the vocab head at 1 split 1.06-1.07x slower than at 2.
// KQ_VERIFY_NAX_SPLITS=<n> replaces the target on every codec (probe lever).
static int kq_verify_nax_splits(int N, int K, int kstep, const std::string& t) {
  const char* e = kq_getenv("KQ_VERIFY_NAX_SPLITS");
  const int env = e != nullptr ? std::atoi(e) : 0;
  const int sgs = (N + 31) / 32;
  const double partial_c = kq_verify_nax_partial_c(t, kstep);
  if (partial_c > 0.0 && env <= 0) {
    return kq_verify_nax_wave_splits(sgs, K / kstep, partial_c);
  }
  if (t == "q6_k" && env <= 0) {
    const int steps = K / kstep;
    const int want =
        std::min(16, std::max((1280 + sgs - 1) / sgs, (K + 2559) / 2560));
    for (int sp = want; sp <= std::min(16, steps); ++sp) {
      if (steps % sp == 0) {
        return sp;
      }
    }
    return kq_split_count(want, steps);
  }
  int target = (600 + sgs - 1) / sgs;
  if ((t == "q4_0" || t == "q4_1") && kstep == 64) {
    target = std::max(target, (K + 639) / 640);
  }
  target = env > 0 ? env : std::min(16, std::max(1, target));
  return kq_split_count(target, K / kstep);
}

// KQ_QMM_ROUTE dispatch: runs the named route when it serves the codec and
// shape and returns true, otherwise returns false. Transpose, non-batched,
// non-f32 shapes with M <= 32 only (the caller checks).
bool kq_forced_route(
    const char* route,
    const array& x_in,
    const array& w,
    const array& scales,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& t,
    const KqOutScale& os = {}) {
  const std::string r(route);
  // x is bound once the route serves the call, as in eval_gpu_base.
  auto x16 = [&] { return kq_x_aligned_gpu(x_in, s, "quantized_matmul x"); };
  const KQuantCodec* codec = codec_by_name(t);
  const int wpb = codec ? codec->weights_per_block : 256;
  if (r == "qmv") {
    dispatch_qmv(x16(), w, scales, out, group_size, bits, M, N, K, d, s, t, os);
    return true;
  }
  if (r == "verify_qmv") {
    // verify_qmv has no output scale epilogue.
    if (!os && M >= 2 && M <= verify_qmv_max_rows() &&
        N % kquant_qmv_bn(t) == 0 && K % qmv_fast_k_align() == 0 &&
        codec_has_verify_qmv(t)) {
      verify_qmv(x16(), w, scales, out, group_size, bits, M, N, K, d, s, t);
      return true;
    }
    return false;
  }
  if (r == "mv_ext") {
    if (kq_codec_has_mv_ext(t) && M >= 2 && M <= 12 && K % wpb == 0) {
      verify_mv_ext(
          x16(), w, scales, out, group_size, bits, M, N, K, d, s, t, os);
      return true;
    }
    return false;
  }
  if (r == "verify_mma") {
    const int rows = codec_verify_mma_rows(t);
    if ((!os || kq_verify_mma_has_os(t)) && rows > 0 && M <= 8) {
      const int sp = kq_verify_mma_splits(N, K, group_size, rows);
      verify_mma(
          x16(), w, scales, out, group_size, bits, M, N, K, sp, d, s, t, os);
      return true;
    }
    return false;
  }
  if (r == "verify_nax") {
    const int kstep = kq_verify_nax_call_kstep(N, K, t);
    if (kq_is_nax_available() && codec_has_nax(t) && M <= 8 &&
        kq_verify_nax_fits(w, K, kstep, t)) {
      const int sp = kq_verify_nax_splits(N, K, kstep, t);
      verify_nax(
          kq_x_aligned_gpu(x_in, s, "quantized_matmul x", 8),
          w,
          scales,
          out,
          group_size,
          bits,
          M,
          N,
          K,
          kstep,
          sp,
          d,
          s,
          t,
          os);
      return true;
    }
    return false;
  }
  if (r == "splitk") {
    const char* e = kq_getenv("KQ_QMM_SPLITK");
    const int target = (e != nullptr && std::atoi(e) > 1) ? std::atoi(e) : 16;
    const int sp = kq_split_count(target, K / group_size);
    if (kq_splitk_codec(t) && sp > 1) {
      qmm_splitk(
          x16(), w, scales, out, group_size, bits, M, N, K, sp, d, s, t, os);
      return true;
    }
    return false;
  }
  const bool nax_ok =
      kq_is_nax_available() && codec_has_nax(t) && (K % 64 == 0);
  if (r == "nax") {
    if (nax_ok) {
      qmm(x16(), w, scales, out, true, group_size, bits, M, N, K, d, s, t, os);
      return true;
    }
    return false;
  }
  if (r == "nax_splitk") {
    const char* e = kq_getenv("KQ_QMM_SPLITK_NAX");
    const int target = (e != nullptr && std::atoi(e) > 1)
        ? std::atoi(e)
        : kq_splitk_nax_target;
    const int q = std::max(group_size, 64);
    int per = 0;
    const int sp = kq_nax_split(target, K / q, per);
    if (nax_ok && sp > 1) {
      qmm_nax_splitk(
          x16(),
          w,
          scales,
          out,
          group_size,
          bits,
          M,
          N,
          K,
          sp,
          d,
          s,
          t,
          per * q,
          os);
      return true;
    }
    return false;
  }
  return false;
}

} // namespace

bool kq_nax_has_bk128(const std::string& t) {
  return kq_nax_bk128_slot(t) >= 0;
}

int kq_nax_large_max_k(const std::string& kquant_type) {
  return kq_largem_max_k(kquant_type);
}

bool kq_qmm_tile_pinned() {
  return kq_qmm_tile().has_value();
}

static int kq_read_dequant_route() {
  return kq_env_choice("KQ_DEQUANT_ROUTE", {"auto", "off", "force"}, 0);
}

int kq_dequant_route_mode() {
  static const int cached = kq_read_dequant_route();
  return kq_tune_live() ? kq_read_dequant_route() : cached;
}

bool kq_qmm_log_on() {
  return kq_qmm_log();
}

bool kq_kquant_word_on() {
  static const bool cached = kq_env_flag("KQ_KQUANT_WORD", 1) != 0;
  return kq_tune_live() ? kq_env_flag("KQ_KQUANT_WORD", 1) != 0 : cached;
}

bool kq_shape_fc_on() {
  static const bool cached = kq_env_flag("KQ_SHAPE_FC", 1) != 0;
  return kq_tune_live() ? kq_env_flag("KQ_SHAPE_FC", 1) != 0 : cached;
}

int kq_qmv_splitk_sgs(bool q6, int K) {
  const int nsg = q6 ? kq_q6_k_splitk_nsg : kq_q8_0_splitk_nsg;
  if (kq_env_flag("KQ_QMV_SPLITK_TRIM", 1) == 0) {
    return nsg;
  }
  const int steps = K / qmv_fast_k_align();
  return std::max(1, std::min(nsg, q6 ? (steps + 1) / 2 : steps));
}

void kq_log_dispatch(
    const std::string& kname,
    const array& x,
    const array& out,
    const MTL::Size& grid,
    const MTL::Size& group) {
  if (kq_qmm_log()) {
    const int N = out.ndim() > 0 ? out.shape(-1) : 1;
    const int M = N > 0 ? static_cast<int>(out.size() / N) : 0;
    kq_log_qmm(kname, M, N, x.ndim() > 0 ? x.shape(-1) : 1, grid, group, x);
  }
}

#endif // _METAL_

std::vector<mx::Shape> KQuantMatmul::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const KQuantCodec* codec = codec_by_name(kquant_type_);
  int weights_per_row =
      (w.shape(-1) / codec->bytes_per_block) * codec->weights_per_block;
  int N = transpose_ ? w.shape(-2) : weights_per_row;
  auto shape = x.shape();
  shape.back() = N;
  return {shape};
}

bool KQuantMatmul::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantMatmul&>(other);
  return kquant_type_ == o.kquant_type_ && group_size_ == o.group_size_ &&
      bits_ == o.bits_ && transpose_ == o.transpose_ &&
      lora_flags_ == o.lora_flags_ && out_scale_mode_ == o.out_scale_mode_;
}

void KQuantMatmul::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  // inputs: x, w (uint8), scales placeholder (ignored). Matrix-contiguous by
  // the op, so the M x K / weight rows are dense; leading (batch) dims are
  // walked via elem_to_loc.
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  // An empty output has nothing to compute. The op returns zeros for an
  // inner dim of 0, so the row size below is not 0.
  if (out.size() == 0) {
    return;
  }
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_output_array(out);
  std::vector<mx::array> lora =
      kq_lora_capture_cpu(inputs, 3, lora_flags_, encoder, stream());
  // The output scale, when the call has one, is the last input.
  std::optional<mx::array> os;
  if (out_scale_mode_ != 0) {
    os = mx::array::unsafe_weak_copy(inputs.back());
    encoder.set_input_array(*os);
  }
  encoder.dispatch([out = mx::array::unsafe_weak_copy(out),
                    x = mx::array::unsafe_weak_copy(x),
                    w = mx::array::unsafe_weak_copy(w),
                    lora = std::move(lora),
                    lora_flags = lora_flags_,
                    os = std::move(os),
                    os_mode = out_scale_mode_,
                    transpose_ = transpose_,
                    kquant_type = kquant_type_]() mutable {
    int K = x.shape(-1);
    int M = x.ndim() > 1 ? x.shape(-2) : 1;
    int N = out.shape(-1);
    int batch_size =
        static_cast<int>(x.size() / (static_cast<std::size_t>(K) * M));
    std::size_t w_batch_els =
        w.ndim() > 2 ? static_cast<std::size_t>(w.shape(-1)) * w.shape(-2) : 0;
    auto run = [&](auto* tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      for (int i = 0; i < batch_size; i++) {
        kquant_qmm_cpu<T>(
            out.data<T>() + static_cast<std::size_t>(i) * M * N,
            x.data<T>() +
                elem_to_loc64(
                    static_cast<int64_t>(i) * M * K, x.shape(), x.strides()),
            w.data<uint8_t>() +
                elem_to_loc64(
                    static_cast<int64_t>(i) * static_cast<int64_t>(w_batch_els),
                    w.shape(),
                    w.strides()),
            M,
            N,
            K,
            transpose_,
            kquant_type,
            os ? os->data<float>() : nullptr,
            os_mode);
      }
      if (lora_flags & KQ_LORA_PRESENT) {
        kq_lora_epilogue_rows_cpu<T>(
            out.data<T>(),
            x.data<T>(),
            kq_lora_view(lora, 0, lora_flags),
            batch_size * M,
            K,
            N);
      }
    };
    auto dt = x.dtype();
    if (dt == mx::float32) {
      run(static_cast<float*>(nullptr));
    } else if (dt == mx::float16) {
      run(static_cast<mx::float16_t*>(nullptr));
    } else if (dt == mx::bfloat16) {
      run(static_cast<mx::bfloat16_t*>(nullptr));
    } else {
      throw std::runtime_error(
          "[mlx_kquant] quantized_matmul: only float32/float16/bfloat16 inputs "
          "are supported.");
    }
  });
}

std::vector<mx::array> KQuantMatmul::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  // primals = {x, w (wire bytes), scales placeholder[, out_scale]}. Only the
  // gradient wrt x is defined: dL/dx = cotan @ dequant(w) with the transpose
  // flipped, i.e. the same quantized matmul run the other way, on the
  // cotangent times the output scale. The quantized base is frozen (the LoRA
  // use case), so the weight/scale branches throw.
  if (lora_flags_ & KQ_LORA_PRESENT) {
    throw std::invalid_argument(
        "[mlx_kquant] quantized_matmul vjp: the LoRA epilogue is "
        "inference-only.");
  }
  const int os_arg =
      out_scale_mode_ != 0 ? static_cast<int>(primals.size()) - 1 : -1;
  std::vector<mx::array> vjps;
  for (auto arg : argnums) {
    if (arg == 0) {
      mx::array cot = cotangents[0];
      if (os_arg >= 0) {
        cot = kq_out_scaled_cotangent(cot, primals[os_arg], stream());
      }
      auto dx = quantized_matmul(
          cot,
          primals[1],
          primals[2],
          kquant_type_,
          !transpose_,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          stream());
      vjps.push_back(mx::astype(dx, primals[0].dtype(), stream()));
    } else if (arg == os_arg) {
      throw std::invalid_argument(
          "[mlx_kquant] quantized_matmul vjp: no gradient wrt out_scale.");
    } else if (arg == 1) {
      throw std::invalid_argument(
          "[mlx_kquant] quantized_matmul vjp: no gradient wrt the quantized "
          "weights (the kquant base is frozen).");
    } else {
      throw std::invalid_argument(
          "[mlx_kquant] quantized_matmul vjp: no gradient wrt scales.");
    }
  }
  return vjps;
}

#ifdef _METAL_

// Probe lever: KQ_FORCE_QMM_MIN_M=<m> routes transpose shapes with M >= m
// straight to qmm (-> NAX), bypassing the mv_ext/verify_qmv claims, for
// qmm-vs-mv_ext crossover measurement below M=13. Read once per process.
static int kq_force_qmm_min_m() {
  static const int m = []() {
    const char* e = kq_getenv("KQ_FORCE_QMM_MIN_M");
    return e != nullptr ? std::atoi(e) : 0;
  }();
  return m;
}

// KQ_QMM_ROUTE=<route> is set (see eval_gpu_base).
static bool kq_qmm_route_forced() {
  const char* e = kq_getenv("KQ_QMM_ROUTE");
  return e != nullptr && e[0] != '\0';
}

enum class KqSmallMRoute { other, qmv, verify_nax };

// The NAX small-M route quantized_matmul takes for a transposed,
// non-batched call on a float16 or bfloat16 x of M rows, once the forced
// KQ_FORCE_QMM_MIN_M and KQ_QMM_ROUTE routes are out of the way: per-row
// qmv, verify_nax (still subject to kq_verify_nax_fits), or a later route.
// quantized_matmul_multi joins weights into one verify_nax dispatch only
// where this returns verify_nax for the widest weight.
//
// Per-row qmv on NAX GPUs, M 2 through kq_nax_qmv_max_m for the call's
// N. KQ_NAX_QMV=<m> sets the limit to m at every N, and 0 disables the
// route. The default yields to a forced KQ_VERIFY_NAX or KQ_VERIFY_MMA
// on a codec they serve, a forced KQ_QMM_SPLITK_NAX or KQ_QMM_SPLITK,
// and a set KQ_VERIFY_EXT, so their arms time the route they name.
// KQ_DISABLE_NAX turns it off, since the limits are measured against
// the NAX routes. KQ_NAX_QMV is read live so an A/B can flip arms on
// one generator.
//
// Register-fed NAX verify, from kq_verify_nax_min_m through M8; see
// verify_nax. KQ_VERIFY_NAX=<m> forces the entry at M >= m, and 0
// disables it. Read live so an A/B can flip arms on one generator.
// KQ_DISABLE_NAX turns it off with the other NAX routes. Decided ahead
// of verify_mma and NAX split-K, but the default entry yields to a
// forced KQ_VERIFY_MMA on a codec verify_mma serves, or a forced
// KQ_QMM_SPLITK_NAX, so their arms time the route they name.
static KqSmallMRoute
kq_nax_small_m_route(const std::string& t, int M, int N, int K, bool f16) {
  if (M < 1 || M > 32 || !kq_is_nax_available() || !codec_has_nax(t)) {
    return KqSmallMRoute::other;
  }
  const int vnax_env = kq_env_int("KQ_VERIFY_NAX", -1);
  const int vmma_force = kq_env_int("KQ_VERIFY_MMA", -1);
  const int sk_force = kq_env_int("KQ_QMM_SPLITK_NAX", -1);
  if (M >= 2) {
    int qmv_max_m = kq_env_int("KQ_NAX_QMV", -1);
    if (qmv_max_m == -1) {
      const int ext = kq_verify_ext_env();
      const bool forced =
          (vnax_env >= 1 && M >= vnax_env && codec_verify_nax_kstep(t) > 0) ||
          (vmma_force >= 2 && M >= vmma_force &&
           codec_verify_mma_rows(t) > 0) ||
          sk_force >= 1 || kq_qmm_splitk_env() > 1 || ext == 0 || ext == 1;
      qmv_max_m = forced ? 0 : kq_nax_qmv_max_m(t, N);
    }
    if (M <= qmv_max_m) {
      return KqSmallMRoute::qmv;
    }
  }
  if (M <= 8) {
    const bool other_forced =
        (vmma_force >= 2 && M >= vmma_force && codec_verify_mma_rows(t) > 0) ||
        sk_force >= 1;
    int vnax_min_m = vnax_env;
    if (vnax_env == -1) {
      vnax_min_m = other_forced ? 0 : kq_verify_nax_min_m(t, N, K, f16);
    }
    if (vnax_min_m > 0 && M >= vnax_min_m) {
      return KqSmallMRoute::verify_nax;
    }
  }
  return KqSmallMRoute::other;
}

// KQ_QMM_MULTI_ROWS: quantized_matmul_multi runs its weights in one grid at
// prefill rows (default 1; 0 = a dispatch per weight).
static bool kq_qmm_multi_rows_on() {
  static const bool cached = kq_env_int("KQ_QMM_MULTI_ROWS", 1) != 0;
  return kq_tune_live() ? kq_env_int("KQ_QMM_MULTI_ROWS", 1) != 0 : cached;
}

// The prefill-row form of quantized_matmul_multi: two to four weights in one
// grid on the BK=128 NAX tile, at M past the split-K and small-M routes
// (M > 128) where quantized_matmul runs that tile on each weight. The row
// tile follows qmm_nax's rule on the joined width; 64- and 128-row tiles
// give the same bits. False where the form does not apply.
static bool qmm_nax_multi(
    const array& x,
    const std::vector<array>& ws,
    std::vector<array>& outs,
    int M,
    int K,
    Device& d,
    const Stream& s,
    const std::string& t) {
  const int n = static_cast<int>(ws.size());
  if (n < 2 || n > 4 || M <= 128 || t != "q6_k" || !kq_qmm_multi_rows_on() ||
      !kq_is_nax_available() || !codec_has_nax(t) ||
      !x.flags().row_contiguous ||
      (x.dtype() != mx::bfloat16 && x.dtype() != mx::float16) || K % 128 != 0 ||
      !kq_nax_bk128_on(t) || kq_qmm_route_forced() ||
      kq_force_qmm_min_m() > 0 || kq_nax_tile() || kq_nax_swizzle_log() > 0) {
    return false;
  }
  std::vector<int> ns(4, 0);
  int ntot = 0;
  for (int i = 0; i < n; ++i) {
    const int N = ws[i].shape(0);
    if (ws[i].ndim() != 2 || N <= 0 || N % 64 != 0) {
      return false;
    }
    ns[i] = N;
    ntot += N;
  }
  const int bm128_mode = kq_nax_bm128_mode();
  const KqSmallBmPolicy policy = kq_smallbm_policy(t);
  const KqLargeM& large = policy.large;
  const int odd_m_env = kq_nax_bm128_odd_m();
  const int odd_m = odd_m_env >= 0 ? odd_m_env : large.min_m;
  const bool large_rows =
      bm128_mode != 0 && odd_m > 0 && M >= odd_m && ntot >= large.min_n;
  int bm = 64;
  if (large_rows) {
    if (large.bn != 64 || large.wm != 2 || large.wn != 2 ||
        large.swizzle_log != 0) {
      return false;
    }
    bm = large.max_k > 0 && K > large.max_k ? 64 : large.bm;
  } else if (
      bm128_mode != 0 && ((M + 63) / 64) % 2 == 0 &&
      (bm128_mode == 1       ? M >= 193
           : bm128_mode == 2 ? true
                             : M >= policy.bm128_min_m) &&
      !kq_nax_bm128_underfilled(M, ntot)) {
    bm = 128;
  }
  if (bm != 64 && bm != 128) {
    return false;
  }
  const array xb = kq_x_aligned_gpu(x, s, "quantized_matmul_multi x");
  for (auto& o : outs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  const std::string kname = "kquant_q6_k_qmm_t_nax_bk128_multi_" +
      kq_type_string(x.dtype()) + "_bm" + std::to_string(bm);
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims(ntot / 64, (M + bm - 1) / bm, 1);
  kq_log_qmm(kname, M, ntot, K, grid_dims, group_dims, xb);
  auto kernel = kq_get_kernel_os(d, kname, KqOutScale{});
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  for (int i = 0; i < 4; ++i) {
    ce.set_input_array(ws[std::min(i, n - 1)], i);
  }
  ce.set_input_array(xb, 4);
  for (int i = 0; i < 4; ++i) {
    if (i < n) {
      ce.set_output_array(outs[i], 5 + i);
    } else {
      ce.set_input_array(outs[n - 1], 5 + i);
    }
  }
  ce.set_bytes(K, 9);
  ce.set_vector_bytes(ns, 10);
  ce.set_bytes(M, 11);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// One verify_nax dispatch per four weights where quantized_matmul would
// take the verify_nax route on the widest weight at this M, and
// quantized_matmul per weight otherwise. The narrower weights ride along on
// that route. Every route lever of quantized_matmul applies, through
// kq_nax_small_m_route, and a forced KQ_QMM_ROUTE or KQ_FORCE_QMM_MIN_M
// runs quantized_matmul per weight. At prefill rows, q6_k weights on the
// BK=128 NAX tile run in one grid (qmm_nax_multi).
void KQuantMatmulMulti::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  const auto& x = inputs[0];
  const auto& scales = inputs[1];
  const int n = static_cast<int>(outputs.size());
  std::vector<array> ws;
  std::vector<KqOutScale> oss;
  ws.reserve(n);
  for (int i = 0; i < n; ++i) {
    ws.push_back(kq_matrix_dense_gpu(inputs[2 + i], s));
    kq_check_weight_base(ws.back(), kquant_type_, "quantized_matmul_multi");
    if (out_scale_mode_ != 0) {
      oss.push_back({&inputs[2 + n + i], out_scale_mode_});
    }
  }
  const int K = x.shape(-1);
  const int M = K > 0 ? static_cast<int>(x.size() / K) : 0;
  int n_max = 0;
  int grid_rows = 0;
  for (const auto& w : ws) {
    n_max = std::max(n_max, w.shape(0));
    grid_rows += (w.shape(0) + 127) / 128 * 128;
  }
  // verify_nax_multi picks each dispatch's kstep from its own grid. Where
  // that can differ from this one (K a multiple of 256) both fit alike.
  const int kstep = kq_verify_nax_call_kstep(grid_rows, K, kquant_type_);
  const int force_min_m = kq_force_qmm_min_m();
  bool multi = n_max > 0 && kstep > 0 && x.flags().row_contiguous &&
      x.dtype() != mx::float32 && !kq_qmm_route_forced() &&
      !(force_min_m > 0 && M >= force_min_m) &&
      kq_nax_small_m_route(
          kquant_type_, M, n_max, K, x.dtype() == mx::float16) ==
          KqSmallMRoute::verify_nax;
  if (multi) {
    for (const auto& w : ws) {
      multi = multi && kq_verify_nax_fits(w, K, kstep, kquant_type_);
    }
  }
  // Where the row-class kernel serves a weight, the weights run through
  // it: up to four a dispatch where it serves them all with one kernel
  // (dense_rows_multi), else each through quantized_matmul. Either way an
  // output holds the bits of quantized_matmul on its weight.
  // A weight the split-K q8_0 mat-vec over rows takes runs through
  // quantized_matmul too.
  bool rows_any = false;
  bool rows_all = n_max > 0 && x.flags().row_contiguous &&
      !kq_qmm_route_forced() && !(force_min_m > 0 && M >= force_min_m);
  for (const auto& w : ws) {
    const bool r = w.size() > 0 &&
        kq_dense_rows_serves(w, kquant_type_, M, w.shape(0), K, x.dtype());
    const bool sk = w.size() > 0 && out_scale_mode_ == 0 &&
        kq_qmv_splitk_rows_takes(kquant_type_, M, w.shape(0), K, x.dtype());
    rows_any = rows_any || r || sk;
    rows_all = rows_all && r && !sk;
  }
  multi = multi && !rows_any;
  const int multi_mode = kq_dense_rows_multi_mode();
  if (rows_all && n > 1 && multi_mode != 0) {
    const array x16 = kq_x_aligned_gpu(x, s, "quantized_matmul_multi x");
    const bool auto_starved = multi_mode < 0;
    // A group the multi form does not take runs a dispatch per weight. The
    // first group falls through to the per-weight calls below.
    bool done = true;
    for (int i = 0; i < n && done; i += 4) {
      const int e = std::min(n, i + 4);
      std::vector<array> gw(ws.begin() + i, ws.begin() + e);
      std::vector<array> go(outputs.begin() + i, outputs.begin() + e);
      std::vector<KqOutScale> gs;
      if (!oss.empty()) {
        gs.assign(oss.begin() + i, oss.begin() + e);
      }
      if (e - i > 1 &&
          dense_rows_multi(
              x16,
              scales,
              gw,
              go,
              M,
              K,
              d,
              s,
              kquant_type_,
              auto_starved,
              gs)) {
        continue;
      }
      if (i == 0 && e - i > 1) {
        done = false;
        break;
      }
      for (size_t j = 0; j < gw.size(); ++j) {
        go[j].set_data(mx::allocator::malloc(go[j].nbytes()));
        dense_rows(
            x16,
            gw[j],
            scales,
            go[j],
            M,
            gw[j].shape(0),
            K,
            d,
            s,
            kquant_type_,
            gs.empty() ? KqOutScale{} : gs[j]);
      }
    }
    if (done) {
      return;
    }
  }
  if (!multi && out_scale_mode_ == 0 &&
      qmm_nax_multi(x, ws, outputs, M, K, d, s, kquant_type_)) {
    return;
  }
  if (!multi) {
    // x is bound once, so that each per-weight call reads it in place.
    const array x16 = kq_x_aligned_gpu(x, s, "quantized_matmul_multi x");
    KQuantMatmul one(
        s, kquant_type_, group_size_, bits_, true, 0, out_scale_mode_);
    for (int i = 0; i < n; ++i) {
      std::vector<array> o{outputs[i]};
      std::vector<array> in{x16, ws[i], scales};
      if (out_scale_mode_ != 0) {
        in.push_back(inputs[2 + n + i]);
      }
      one.eval_gpu(in, o);
    }
    return;
  }
  // verify_nax reads x where it lands on an 8-byte boundary and from the
  // aligned copy otherwise, as in KQuantMatmul::eval_gpu_base.
  const array xv = kq_x_aligned_gpu(x, s, "quantized_matmul_multi x", 8);
  std::vector<array> gw;
  std::vector<array> go;
  std::vector<KqOutScale> gs;
  auto run = [&]() {
    verify_nax_multi(
        xv, gw, go, group_size_, bits_, M, K, d, s, kquant_type_, gs);
    gw.clear();
    go.clear();
    gs.clear();
  };
  for (int i = 0; i < n; ++i) {
    outputs[i].set_data(mx::allocator::malloc(outputs[i].nbytes()));
    if (outputs[i].size() == 0) {
      continue;
    }
    gw.push_back(ws[i]);
    go.push_back(outputs[i]);
    if (!oss.empty()) {
      gs.push_back(oss[i]);
    }
    if (gw.size() == 4 || i == n - 1) {
      run();
    }
  }
  if (!gw.empty()) {
    run();
  }
}

// Whether quantized_matmul on one row of a float16 or bfloat16 x, a q8_0
// weight w [N, K bytes] and no output scale or LoRA, takes the split-K
// mat-vec (kq_q8_0_qmv_splitk). The branches eval_gpu_base walks before
// qmv, in its order, at M 1; a branch that could take another route
// answers false.
bool kq_one_row_q8_0_splitk(
    const array& w,
    int N,
    int K,
    mx::Dtype xt,
    Device& d) {
  const std::string t = "q8_0";
  if (xt == mx::float32 || w.ndim() != 2 || N % kq_q8_0_splitk_rps != 0 ||
      K % qmv_fast_k_align() != 0 || kq_force_qmm_min_m() == 1 ||
      kq_qmm_route_forced() || kq_dense_rows_serves(w, t, 1, N, K, xt)) {
    return false;
  }
  const KqSmallMRoute route =
      kq_nax_small_m_route(t, 1, N, K, xt == mx::float16);
  if (route == KqSmallMRoute::verify_nax) {
    return false;
  }
  if (route == KqSmallMRoute::other) {
    const bool nax = kq_is_nax_available();
    const int vmma_env = kq_env_int("KQ_VERIFY_MMA", -1);
    const int vmma_min_m = vmma_env >= 2 ? vmma_env
        : vmma_env == -1                 ? (nax ? kq_verify_mma_min_m_nax(t)
                                                : kq_verify_mma_min_m(t, xt == mx::float16))
                                         : 0;
    const bool vmma_route = codec_verify_mma_rows(t) > 0 && vmma_min_m == 1;
    const int sk_nax_env = kq_env_int("KQ_QMM_SPLITK_NAX", -1);
    const int sk_nax_min_m = kq_splitk_nax_min_m(t, N);
    const int ext_env = kq_verify_ext_env();
    const bool sk_nax_yields =
        vmma_route || kq_qmm_splitk_env() > 1 || ext_env == 0 || ext_env == 1;
    const bool sk_nax_route = sk_nax_env >= 1 ||
        (sk_nax_env == -1 && sk_nax_min_m == 1 && !sk_nax_yields);
    const int qmm_splitk_env = kq_qmm_splitk_env();
    const int splitk_min_m = kq_splitk_min_m(t);
    const bool nax_path = nax && codec_has_nax(t);
    const bool splitk_route = qmm_splitk_env > 1 ||
        (qmm_splitk_env == -1 && splitk_min_m == 1 && !nax_path);
    const int smallm_min = kq_smallm_route_min(t, N, K);
    if (vmma_route || (sk_nax_route && codec_has_nax(t) && nax) ||
        (splitk_route && kq_splitk_codec(t)) ||
        (kq_nax_small_bm_mode() != 0 && smallm_min == 1 && nax) ||
        get_qmv_batch_limit(K, N, d) <= 1) {
      return false;
    }
  }
  return kq_env_int("KQ_QMV_SPLITK", 1) != 0 &&
      kq_env_int("KQ_QMV_FINE", -1) == -1;
}

// The rows of x (bit m for m rows) the row-class rms epilogue takes unless
// KQ_QMV_NORM_M, read live, lists others: a comma list of row counts 2 to
// 8, or "none". On an 80-core M5 Ultra, an MLA query projection (q8_0, N
// 1024, K 3072, bfloat16) in a whole verify of 4 rows ran 0.040 ms a
// verify faster with it (11 of 12 paired blocks; two reads before gave
// +0.044 and -0.003). Other counts are untimed on this route.
constexpr unsigned kq_rows_rms_widths = 1u << 4;

static bool kq_rows_rms_width(int M) {
  unsigned mask = kq_rows_rms_widths;
  const char* e = kq_getenv("KQ_QMV_NORM_M");
  if (e != nullptr && e[0] != '\0') {
    mask = 0;
    for (const char* p = e; *p != '\0';) {
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p) {
        ++p;
        continue;
      }
      if (v >= 2 && v <= 8) {
        mask |= 1u << v;
      }
      p = end;
    }
  }
  return M >= 2 && M <= 8 && ((mask >> M) & 1u) != 0;
}

bool kq_q8_0_rows_rms_route(int M, int N, int K, mx::Dtype xt) {
  const std::string t = "q8_0";
  // eval_gpu_base's branches before the row-class kernel, at M 2 to 8, then
  // its own terms but the weight's kernel and dense_rows_run's K split, read
  // here on a unit of 128 weights. On the split-K rows kernel the epilogue
  // ran slower than the two ops on an 80-core M5 Ultra, so that route keeps
  // them.
  const int force_qmm_min_m = kq_force_qmm_min_m();
  return kq_rows_rms_width(M) && (xt == mx::float16 || xt == mx::bfloat16) &&
      !(force_qmm_min_m > 0 && M >= force_qmm_min_m) &&
      !kq_qmm_route_forced() && !kq_qmv_splitk_rows_takes(t, M, N, K, xt) &&
      kq_is_nax_available() && kq_dense_rows_on() &&
      kq_dense_rows_m_served(t, M) && !kq_dense_rows_yields(t, M) &&
      kq_rows_split(t, N, K, K / 128) == 1;
}

bool kq_q8_0_rows_rms(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    const array& nw,
    array& arrive,
    float eps,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s) {
  const std::string t = "q8_0";
  const mx::Dtype xt = x.dtype();
  if (w.ndim() != 2 || !kq_q8_0_rows_rms_route(M, N, K, xt) ||
      !kq_dense_rows_serves(w, t, M, N, K, xt)) {
    return false;
  }
  const KqRmsEpi epi{nw, arrive, eps};
  return dense_rows_run(x, w, scales, out, M, N, K, d, s, t, {}, &epi);
}

bool kq_rows_q8_0_splitk(int M, int N, int K, mx::Dtype xt) {
  const int force_min_m = kq_force_qmm_min_m();
  return !kq_qmm_route_forced() && !(force_min_m > 0 && M >= force_min_m) &&
      kq_qmv_splitk_rows_takes("q8_0", M, N, K, xt);
}

bool kq_gather_rows_nax(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int M,
    int N,
    int K,
    int B,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  return gather_rows_nax_impl(
      x,
      w,
      scales,
      lhs_indices,
      rhs_indices,
      out,
      transpose,
      M,
      N,
      K,
      B,
      d,
      s,
      kquant_type);
}

void KQuantMatmul::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  if (!(lora_flags_ & KQ_LORA_PRESENT)) {
    eval_gpu_base(inputs, outputs);
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  const auto& x = inputs[0];
  auto& out = outputs[0];
  const int K = x.shape(-1);
  const int N = out.shape(-1);
  const int rows = K > 0 ? static_cast<int>(x.size() / K) : 0;
  const KqLoraRows pre =
      kq_lora_rows_pre_gpu(d, s, x, inputs, 3, lora_flags_, rows, K, N);
  eval_gpu_base(inputs, outputs);
  if (out.size() > 0) {
    kq_lora_rows_post_gpu(d, s, x, pre, out, rows, K, N);
  }
}

void KQuantMatmul::eval_gpu_base(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];

  // inputs are row-contiguous (ensured by the op): x, w (uint8), scales.
  // x is bound once the route is chosen, from a 16-byte boundary
  // (kq_x_aligned_gpu), except by verify_nax: it reads x where it lands on
  // an 8-byte boundary, picking its x16 or x8 load pipeline by the start of
  // x (kq_verify_nax_pipeline), and from the aligned copy otherwise.
  const auto& x_in = inputs[0];
  auto bind_x = [&](int align) {
    return kq_x_aligned_gpu(x_in, s, "quantized_matmul x", align);
  };
  const auto& w = inputs[1];
  const auto& scales = inputs[2];
  // The output scale, when the call has one, is the last input.
  KqOutScale os;
  if (out_scale_mode_ != 0) {
    os = {&inputs.back(), out_scale_mode_};
  }
  kq_check_weight_base(w, kquant_type_, "quantized_matmul");
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  bool non_batched = w.ndim() == 2 && x_in.flags().row_contiguous;
  int K = x_in.shape(-1);
  int M = non_batched ? static_cast<int>(x_in.size()) / K : x_in.shape(-2);
  int N = out.shape(-1);

  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;

  // KQuant special cases.
  if (!transpose_ && M < vector_limit) {
    qmm(bind_x(16),
        w,
        scales,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        kquant_type_);
    return;
  }
  // There is no kquant qmv_quad kernel for K in {64,128}. Plain qmv is correct
  // for any K that is a multiple of the codec group size - K-quants (gs=256)
  // can never reach K=64/128, and the legacy gs=32 codecs only could on weights
  // whose input dim is exactly 64/128 (none in standard transformers). Fall
  // through to dispatch_qmv below rather than throw; a qmv_quad kernel would be
  // a perf-only path for an essentially-dead case.

  // Probe lever KQ_FORCE_QMM_MIN_M (kq_force_qmm_min_m).
  const int force_qmm_min_m = kq_force_qmm_min_m();
  if (force_qmm_min_m > 0 && transpose_ && M >= force_qmm_min_m) {
    qmm(bind_x(16),
        w,
        scales,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        kquant_type_,
        os);
    return;
  }

  // Probe lever: KQ_QMM_ROUTE=<route> forces one small-M route for
  // transpose, non-batched shapes with M <= 32 where the route serves the
  // codec and shape; anything else takes the default routing below, or
  // throws under KQ_QMM_ROUTE_STRICT=1 so a sweep never times the default
  // under a forced route's name. Routes: qmv, verify_qmv, mv_ext,
  // verify_mma, verify_nax, splitk, nax, nax_splitk. Read live so a route
  // sweep shares one process (benchmarks/bench_verify_routes.py).
  if (transpose_) {
    const char* route_e = kq_getenv("KQ_QMM_ROUTE");
    if (route_e != nullptr && route_e[0] != '\0') {
      if (non_batched && M <= 32 && x_in.dtype() != mx::float32 &&
          kq_forced_route(
              route_e,
              x_in,
              w,
              scales,
              out,
              group_size_,
              bits_,
              M,
              N,
              K,
              d,
              s,
              kquant_type_,
              os)) {
        return;
      }
      const char* strict_e = kq_getenv("KQ_QMM_ROUTE_STRICT");
      if (strict_e != nullptr && std::atoi(strict_e) == 1) {
        throw std::runtime_error(
            "[mlx_kquant] KQ_QMM_ROUTE=" + std::string(route_e) +
            " does not serve " + kquant_type_ + " at M=" + std::to_string(M) +
            ", N=" + std::to_string(N) + ", K=" + std::to_string(K) + ".");
      }
    }
  }

  // Split-K q8_0 mat-vec over rows: kq_qmv_splitk_rows_takes.
  if (transpose_ && non_batched && !os &&
      kq_qmv_splitk_rows_takes(kquant_type_, M, N, K, x_in.dtype()) &&
      qmv_splitk_rows(bind_x(16), w, out, M, N, K, d, s)) {
    return;
  }

  // Dense row-class kernel on NAX GPUs: kq_dense_rows_serves.
  if (transpose_ && non_batched &&
      kq_dense_rows_serves(w, kquant_type_, M, N, K, x_in.dtype())) {
    dense_rows(bind_x(16), w, scales, out, M, N, K, d, s, kquant_type_, os);
    return;
  }

  // Per-row qmv and verify_nax on NAX GPUs: kq_nax_small_m_route.
  if (transpose_ && non_batched && x_in.dtype() != mx::float32) {
    const KqSmallMRoute route = kq_nax_small_m_route(
        kquant_type_, M, N, K, x_in.dtype() == mx::float16);
    if (route == KqSmallMRoute::qmv) {
      dispatch_qmv(
          bind_x(16),
          w,
          scales,
          out,
          group_size_,
          bits_,
          M,
          N,
          K,
          d,
          s,
          kquant_type_,
          os);
      return;
    }
    const int kstep = route == KqSmallMRoute::verify_nax
        ? kq_verify_nax_call_kstep(N, K, kquant_type_)
        : 0;
    if (kq_verify_nax_fits(w, K, kstep, kquant_type_)) {
      const int sp = kq_verify_nax_splits(N, K, kstep, kquant_type_);
      verify_nax(
          bind_x(8),
          w,
          scales,
          out,
          group_size_,
          bits_,
          M,
          N,
          K,
          kstep,
          sp,
          d,
          s,
          kquant_type_,
          os);
      return;
    }
  }

  // Every other route reads x from a 16-byte boundary.
  const mx::array x = bind_x(16);

  // Register-resident MMA verify, from the per-device entry
  // (kq_verify_mma_min_m, kq_verify_mma_min_m_nax) through M8.
  // KQ_VERIFY_MMA=<m> forces the entry at M >= m, 0 or 1 disables; read
  // live so an A/B can flip arms on one generator. Decided ahead of NAX
  // split-K, whose default entry yields to it.
  const int vmma_env = kq_env_int("KQ_VERIFY_MMA", -1);
  const int vmma_rows = codec_verify_mma_rows(kquant_type_);
  int vmma_min_m = 0;
  if (vmma_env >= 2) {
    vmma_min_m = vmma_env;
  } else if (vmma_env == -1) {
    vmma_min_m = kq_is_nax_available()
        ? kq_verify_mma_min_m_nax(kquant_type_)
        : kq_verify_mma_min_m(kquant_type_, x.dtype() == mx::float16);
  }
  // verify_mma takes the output scale on the codecs of
  // kq_verify_mma_has_os.
  const bool vmma_route = (!os || kq_verify_mma_has_os(kquant_type_)) &&
      vmma_rows > 0 && vmma_min_m > 0 && M >= vmma_min_m && M <= 8 &&
      transpose_ && non_batched && x.dtype() != mx::float32;

  // NAX split-K, entering at kq_splitk_nax_min_m through M32; see
  // qmm_nax_splitk. Slice unit max(block, BK) keeps every slice starting
  // a loader at kt_base 0 for all three block sizes (32, 128, 256).
  // KQ_QMM_SPLITK_NAX=<splits> forces the route for all M <= 32, 1 uses
  // the default target, 0 disables. Read live so an A/B can flip arms
  // on one generator. The default entry yields to verify_mma, to a
  // forced KQ_QMM_SPLITK, and to a set KQ_VERIFY_EXT through M 12, so
  // those arms time the route they name.
  const int sk_nax_env = kq_env_int("KQ_QMM_SPLITK_NAX", -1);
  const int sk_nax_min_m = kq_splitk_nax_min_m(kquant_type_, N);
  const int ext_env = kq_verify_ext_env();
  const bool sk_nax_yields = vmma_route || kq_qmm_splitk_env() > 1 ||
      ((ext_env == 0 || ext_env == 1) && M <= 12);
  const bool sk_nax_route = sk_nax_env >= 1 ||
      (sk_nax_env == -1 && sk_nax_min_m > 0 && M >= sk_nax_min_m &&
       !sk_nax_yields);
  if (sk_nax_route && transpose_ && non_batched && M <= 32 &&
      codec_has_nax(kquant_type_) && kq_is_nax_available() && (K % 64 == 0) &&
      x.dtype() != mx::float32) {
    // The BM32 tile's grid, ceil(N/64) x ceil(M/32), sizes the cap.
    const int grid = ((N + 63) / 64) * ((M + 31) / 32);
    const int cap = kq_splitk_cap_env();
    const int qmm_splitk_nax_env = sk_nax_env > 1 ? sk_nax_env
        : cap >= 0 ? kq_splitk_capped(kq_splitk_nax_target, grid, cap)
                   : kq_splitk_nax_default(
                         M,
                         N,
                         K,
                         grid,
                         kquant_type_,
                         kq_splitk_partials(x.dtype()).dtype == mx::float32);
    const int q = std::max(group_size_, 64);
    int per = 0;
    const int sp = kq_nax_split(qmm_splitk_nax_env, K / q, per);
    if (sp > 1) {
      qmm_nax_splitk(
          x,
          w,
          scales,
          out,
          group_size_,
          bits_,
          M,
          N,
          K,
          sp,
          d,
          s,
          kquant_type_,
          per * q,
          os);
      return;
    }
  }

  if (vmma_route) {
    const int sp = kq_verify_mma_splits(N, K, group_size_, vmma_rows);
    verify_mma(
        x,
        w,
        scales,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        sp,
        d,
        s,
        kquant_type_,
        os);
    return;
  }

  // Split-K qmm: the occupancy lever for the small-M band; see
  // qmm_splitk. The route needs a >1 divisor of the wire-block count
  // at or under the target. Codecs in kq_splitk_codec (instantiation
  // coverage). Default routing is non-NAX only and
  // enters at kq_splitk_min_m. KQ_QMM_SPLITK=<target splits> forces
  // the route for all M <= 32 (A/B lever). KQ_QMM_SPLITK=0 disables
  // both.
  const int qmm_splitk_env = kq_qmm_splitk_env();
  const int splitk_min_m = kq_splitk_min_m(kquant_type_);
  // Hardware AND codec: KQ_DISABLE_NAX lands in codec_has_nax, so
  // keying off availability alone left this unreachable on NAX silicon.
  const bool nax_path = kq_is_nax_available() && codec_has_nax(kquant_type_);
  const bool splitk_route = qmm_splitk_env > 1 ||
      (qmm_splitk_env == -1 && splitk_min_m > 0 && M >= splitk_min_m &&
       !nax_path);
  if (splitk_route && transpose_ && non_batched && M <= 32 &&
      kq_splitk_codec(kquant_type_)) {
    const KqSplitkTile tile = kq_splitk_tile(M, kquant_type_);
    const int grid =
        ((N + tile.bn - 1) / tile.bn) * ((M + tile.bm - 1) / tile.bm);
    const int splitk_target = qmm_splitk_env > 1
        ? qmm_splitk_env
        : kq_splitk_capped(16, grid, kq_splitk_cap_env());
    const int sp = kq_split_count(splitk_target, K / group_size_);
    if (sp > 1) {
      qmm_splitk(
          x,
          w,
          scales,
          out,
          group_size_,
          bits_,
          M,
          N,
          K,
          sp,
          d,
          s,
          kquant_type_,
          os);
      return;
    }
  }

  // Small-M qmm route: the double-buffered BM=32 NAX tile beats the mv
  // paths' wide-M decay above a per-codec crossover (kq_smallbm_policy;
  // measured cold-stream, e.g. q6_k M>=9 274-305 vs 221-254, q4_k M>=7
  // 249-287 vs 149-256, q2_k M>=8 133-194 vs 88-135, iq3_xxs M>=8
  // 163-175 vs 102-158). KQ_NAX_SMALL_BM=0 restores the old routing
  // (same switch that picks the BM=32 tile in qmm_nax).
  const bool nax_smallm_route = kq_nax_small_bm_mode() != 0;
  int smallm_min = kq_smallm_route_min(kquant_type_, N, K);
  if (nax_smallm_route && transpose_ && non_batched && smallm_min > 0 &&
      M >= smallm_min && M <= 12 && kq_is_nax_available() && (K % 64 == 0) &&
      x.dtype() != mx::float32) {
    qmm(x,
        w,
        scales,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        kquant_type_,
        os);
    return;
  }

  // Mid-M split-K on non-NAX GPUs where kq_midm_splitk finds the qmm grid
  // short of threadgroups. KQ_QMM_MIDM (read live) is a probe lever: 0
  // keeps qmm and 1 takes split-K at every M 33-128. KQ_QMM_SPLITK=0 turns
  // it off with the small-M route, and a larger value sets its target.
  if (transpose_ && non_batched && M > 32 && M <= 128 && !nax_path &&
      qmm_splitk_env != 0 && kq_splitk_codec(kquant_type_) &&
      x.dtype() != mx::float32) {
    const int midm = kq_env_int("KQ_QMM_MIDM", -1);
    if (midm == 1 || (midm == -1 && kq_midm_splitk(M, N))) {
      const int target = qmm_splitk_env > 1 ? qmm_splitk_env : 16;
      const int sp = kq_split_count(target, K / group_size_);
      if (sp > 1) {
        qmm_splitk(
            x,
            w,
            scales,
            out,
            group_size_,
            bits_,
            M,
            N,
            K,
            sp,
            d,
            s,
            kquant_type_,
            os);
        return;
      }
    }
  }

  // Mid-M split-K on NAX GPUs where kq_midm_nax_target gives a target, on
  // the tile kq_nax_splitk_bm picks. KQ_QMM_MIDM (read live) is the same probe
  // lever. KQ_QMM_SPLITK_NAX=0 turns it off with the small-M route, and a
  // larger value sets its target.
  if (transpose_ && non_batched && M > 32 && M <= 128 && nax_path &&
      (K % 64 == 0) && x.dtype() != mx::float32) {
    const int midm = kq_env_int("KQ_QMM_MIDM", -1);
    const int sk_env = kq_env_int("KQ_QMM_SPLITK_NAX", -1);
    const int rule = kq_midm_nax_target(
        M,
        N,
        K,
        kquant_type_,
        kq_splitk_partials(x.dtype()).dtype == mx::float32);
    if (sk_env != 0 && (midm == 1 || (midm == -1 && rule > 0))) {
      const int target = sk_env > 1 ? sk_env
          : rule > 0                ? rule
                                    : kq_splitk_nax_target;
      const int q = std::max(group_size_, 64);
      int per = 0;
      const int sp = kq_nax_split(target, K / q, per);
      if (sp > 1) {
        qmm_nax_splitk(
            x,
            w,
            scales,
            out,
            group_size_,
            bits_,
            M,
            N,
            K,
            sp,
            d,
            s,
            kquant_type_,
            per * q,
            os);
        return;
      }
    }
  }

  if (M >= vector_limit) {
    // For transpose shapes in the mv_ext M-range, the weight-read-amortizing
    // kernel beats qmm's under-utilised BM=64 tile at small M. Let those fall
    // through to the mv_ext check below; vector_limit was calibrated for
    // qmv-vs-qmm, not mv_ext-vs-qmm.
    if (!(transpose_ && non_batched && M >= 2 && M <= 12)) {
      qmm(x,
          w,
          scales,
          out,
          transpose_,
          group_size_,
          bits_,
          M,
          N,
          K,
          d,
          s,
          kquant_type_,
          os);
      return;
    }
  }

  if (transpose_) {
    // The verify width goes through the flat-with-M mat-vec (kq_<codec>_mv_ext,
    // a port of ggml mul_mv_ext): one output row per thread with M register
    // accumulators + nypsg parallel rows per simdgroup, vs verify_qmv's
    // [MAX_VM][RPS] block that stays occupancy-exposed under saturation.
    // Measured flat with M (matching llama) and bit-exact (fp-noise) vs
    // verify_qmv and per-row qmv. On by default for the codecs in
    // mv_ext_default_on; KQ_VERIFY_EXT=0 forces the verify_qmv path, =1 forces
    // mv_ext for any codec that has the kernel (A/B lever).
    const int verify_ext = kq_verify_ext_env();
    const bool codec_has_mv_ext = kq_codec_has_mv_ext(kquant_type_);
    // The Prism codecs decode each block once per row in verify_qmv and
    // once per activation row in mv_ext, so M 2..4 takes verify_qmv;
    // verify_mma or split-K take the band above.
    const bool is_prism = kquant_type_ == "pq2_0" || kquant_type_ == "q2_0" ||
        kquant_type_ == "ptq1_0";
    const bool mv_ext_default_on =
        codec_has_mv_ext && !(is_prism && M <= kq_prism_verify_max_m());
    // Width gate for the DEFAULT path (the A/B force-on KQ_VERIFY_EXT=1 ignores
    // it). Measured DRAM-cold across every wired codec (M5 Max, [17408x5120],
    // working set streamed far past the SLC): at M==2 verify_qmv holds its
    // M==1 rate only for q4_k (495 vs mv_ext 422 GB/s) and q8_0 (540 vs 541);
    // every other codec craters there (q6_k 328, q3_k 179, legacy 213-298,
    // all vs mv_ext 353-536), and the wire codecs with no verify kernel
    // (mxfp4/nvfp4) fall to per-row qmv at half their M==1 rate (69/61 vs
    // mv_ext 392/432). M==2 is every B=2 decode step, not just the
    // draft-width-1 verify, so M==2 routes to mv_ext for all codecs except
    // the two where verify_qmv measures faster. IQ has no verify_qmv kernel,
    // so mv_ext stays on at every M>=2. stq1_0 (also verify_qmv-less) is not
    // caught by the "iq" prefix but passes via !verify_qmv_wins_m2. On NAX
    // GPUs per-row qmv claims the widths kq_nax_small_m gives it first.
    const bool is_iq = kquant_type_.rfind("iq", 0) == 0;
    const bool verify_qmv_wins_m2 =
        kquant_type_ == "q4_k" || kquant_type_ == "q8_0";
    const bool mv_ext_width_ok = is_iq || M >= 3 || !verify_qmv_wins_m2;
    // 32-weight blocks (legacy + q8_0 + iq4_nl) align K to 32; the 256-weight
    // super-block codecs (K-quants + the other IQ) align to 256. Pull the
    // modulus from the codec geometry rather than hard-coding per codec.
    const KQuantCodec* mv_ext_codec = codec_by_name(kquant_type_);
    const int mv_ext_k_align =
        mv_ext_codec ? mv_ext_codec->weights_per_block : 256;
    if (codec_has_mv_ext && non_batched && M >= 2 && M <= 12 &&
        (K % mv_ext_k_align == 0) &&
        (verify_ext == 1 ||
         (verify_ext != 0 && mv_ext_default_on && mv_ext_width_ok))) {
      verify_mv_ext(
          x,
          w,
          scales,
          out,
          group_size_,
          bits_,
          M,
          N,
          K,
          d,
          s,
          kquant_type_,
          os);
      return;
    }
    // Verify / small-batch regime: amortize the weight read across the M rows
    // instead of re-reading it per row (qmv puts M on grid_dims.x). Falls back
    // to qmv outside the supported codec/shape/row-count envelope.
    // KQ_DISABLE_VERIFY_QMV=1 forces the per-row qmv path (A/B harness lever).
    static const bool verify_disabled = []() {
      const char* e = kq_getenv("KQ_DISABLE_VERIFY_QMV");
      return e != nullptr && e[0] == '1';
    }();
    int bn = kquant_qmv_bn(kquant_type_);
    bool verify_ok = !os && !verify_disabled && non_batched && M >= 2 &&
        M <= verify_qmv_max_rows() && (N % bn == 0) &&
        (K % qmv_fast_k_align() == 0) && codec_has_verify_qmv(kquant_type_);
    if (verify_ok) {
      verify_qmv(
          x, w, scales, out, group_size_, bits_, M, N, K, d, s, kquant_type_);
      return;
    }
    dispatch_qmv(
        x, w, scales, out, group_size_, bits_, M, N, K, d, s, kquant_type_, os);
    return;
  }

  // The split-k qvm variant is omitted here; plain qvm is correct.
  qvm(x, w, scales, out, group_size_, bits_, M, N, K, d, s, kquant_type_);
}

#else

void KQuantMatmul::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] quantized_matmul has no GPU implementation.");
}

void KQuantMatmulMulti::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] quantized_matmul_multi has no GPU implementation.");
}

#endif // _METAL_

std::vector<mx::Shape> KQuantQmvBias::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  auto shape = x.shape();
  shape.back() = w.shape(-2); // transpose=true only: w is [N, K]
  return {shape};
}

bool KQuantQmvBias::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantQmvBias&>(other);
  return kquant_type_ == o.kquant_type_ && group_size_ == o.group_size_ &&
      bits_ == o.bits_ && lora_flags_ == o.lora_flags_;
}

void KQuantQmvBias::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  // inputs: x, w (uint8), scales placeholder (ignored), bias. The op-level
  // shape contract (quantized_matmul_qmv_bias) guarantees M=1 and
  // non-batched, so this needs no batch loop, unlike KQuantMatmul::eval_cpu.
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const auto& bias = inputs[3];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(bias);
  encoder.set_output_array(out);
  std::vector<mx::array> lora =
      kq_lora_capture_cpu(inputs, 4, lora_flags_, encoder, stream());
  encoder.dispatch([out = mx::array::unsafe_weak_copy(out),
                    x = mx::array::unsafe_weak_copy(x),
                    w = mx::array::unsafe_weak_copy(w),
                    bias = mx::array::unsafe_weak_copy(bias),
                    lora = std::move(lora),
                    lora_flags = lora_flags_,
                    kquant_type = kquant_type_]() mutable {
    int K = x.shape(-1);
    int N = out.shape(-1);
    auto run = [&](auto* tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      kquant_qmm_cpu<T>(
          out.data<T>(),
          x.data<T>(),
          w.data<uint8_t>(),
          1,
          N,
          K,
          /*transpose=*/true,
          kquant_type);
      const T* bias_ptr = bias.data<T>();
      T* out_ptr = out.data<T>();
      for (int i = 0; i < N; i++) {
        out_ptr[i] = static_cast<T>(
            static_cast<float>(out_ptr[i]) + static_cast<float>(bias_ptr[i]));
      }
      if (lora_flags & KQ_LORA_PRESENT) {
        kq_lora_epilogue_rows_cpu<T>(
            out_ptr, x.data<T>(), kq_lora_view(lora, 0, lora_flags), 1, K, N);
      }
    };
    auto dt = x.dtype();
    if (dt == mx::float32) {
      run(static_cast<float*>(nullptr));
    } else if (dt == mx::float16) {
      run(static_cast<mx::float16_t*>(nullptr));
    } else if (dt == mx::bfloat16) {
      run(static_cast<mx::bfloat16_t*>(nullptr));
    } else {
      throw std::runtime_error(
          "[mlx_kquant] quantized_matmul_qmv_bias: only float32/float16/"
          "bfloat16 inputs are supported.");
    }
  });
}

#ifdef _METAL_

void KQuantQmvBias::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];

  const mx::array x =
      kq_x_aligned_gpu(inputs[0], s, "quantized_matmul_qmv_bias x");
  const auto& w = inputs[1];
  const auto& scales = inputs[2];
  const auto& bias = inputs[3];
  kq_check_weight_base(w, kquant_type_, "quantized_matmul_qmv_bias");
  out.set_data(mx::allocator::malloc(out.nbytes()));

  int K = x.shape(-1);
  int N = out.shape(-1);

  std::optional<KqLoraRows> pre;
  if (lora_flags_ & KQ_LORA_PRESENT) {
    pre = kq_lora_rows_pre_gpu(d, s, x, inputs, 4, lora_flags_, 1, K, N);
  }
  qmv_bias(
      x, w, scales, bias, out, group_size_, bits_, N, K, d, s, kquant_type_);
  if (pre) {
    kq_lora_rows_post_gpu(d, s, x, *pre, out, 1, K, N);
  }
}

int qmv_fine_max_n(const std::string& kquant_type) {
  return codec_has_qmv_fine(kquant_type) ? kquant_qmv_fine_max_n(kquant_type)
                                         : 0;
}

// Every kernel name the split-K dispatchers can build, over the codecs
// their gates admit and the bfloat16 and float16 activations the ops pass,
// both N alignments, both partial dtypes and the verify_mma float and half
// kernels a codec has. The tiles, NAX tile rows and verify_nax steps come
// from the dispatch helpers over every M the split routes serve (1 to 128)
// and every K kind, under this process's levers. The gates read the codec
// table, not KQ_DISABLE_NAX. Names repeat across routes.
std::vector<int> nax_large_row(const std::string& kquant_type) {
  KqLargeM r = kq_largem_row(kquant_type);
  return {
      r.bm,
      r.bn,
      r.wm,
      r.wn,
      r.swizzle_log,
      r.min_m,
      r.min_n,
      r.max_k,
      r.inherited};
}

std::vector<std::string> split_kernel_names() {
  std::vector<std::string> out;
  auto each_suffix = [](mx::Dtype dt, auto&& f) {
    f(kq_splitk_partials(dt, false).suffix);
    f(kq_splitk_partials(dt, true).suffix);
  };
  for (mx::Dtype dt : {mx::bfloat16, mx::float16}) {
    const std::string ts = kq_type_string(dt);
    each_suffix(dt, [&](const std::string& sfx) {
      out.push_back(kq_splitk_accum_kname(ts, sfx));
    });
  }
  for (const std::string& t : codec_names()) {
    const KQuantCodec* codec = codec_by_name(t);
    const int gs = codec->weights_per_block;
    const int bits = codec->bits;
    std::set<std::pair<int, int>> tiles;
    std::set<int> nax_bms;
    for (int M = 1; M <= 128; ++M) {
      const KqSplitkTile tile = kq_splitk_tile(M, t);
      tiles.insert({tile.bm, tile.bn});
      nax_bms.insert(kq_nax_splitk_bm(M));
    }
    // K of whole codec steps, and a multiple of 256 steps on a small and
    // a vocab-head grid, which covers every step kq_verify_nax_call_kstep
    // picks.
    const int kstep = codec_verify_nax_kstep(t);
    std::set<int> ksteps;
    for (int K : {kstep, 256 * kstep}) {
      for (int N : {128, 262144}) {
        ksteps.insert(kq_verify_nax_call_kstep(N, K, t));
      }
    }
    for (mx::Dtype dt : {mx::bfloat16, mx::float16}) {
      const std::string ts = kq_type_string(dt);
      if (kq_splitk_codec(t)) {
        for (const auto& [bm, bn] : tiles) {
          const KqSplitkTile tile{bm, bn};
          for (bool aligned : {true, false}) {
            each_suffix(dt, [&](const std::string& sfx) {
              out.push_back(
                  kq_qmm_splitk_kname(t, ts, gs, bits, tile, aligned, sfx));
            });
          }
        }
      }
      if (codec->has_nax_kernel) {
        for (int bm : nax_bms) {
          for (bool aligned : {true, false}) {
            each_suffix(dt, [&](const std::string& sfx) {
              out.push_back(
                  kq_qmm_nax_splitk_kname(t, ts, gs, bits, bm, aligned, sfx));
            });
          }
        }
      }
      if (codec_verify_mma_rows(t) > 0) {
        for (bool half : {false, true}) {
          if (half && !kq_verify_mma_has_half(t)) {
            continue;
          }
          each_suffix(dt, [&](const std::string& sfx) {
            out.push_back(kq_verify_mma_kname(t, ts, gs, bits, half, sfx));
          });
        }
      }
      if (codec->has_nax_kernel && kstep > 0) {
        for (int k : ksteps) {
          each_suffix(dt, [&](const std::string& sfx) {
            out.push_back(kq_verify_nax_kname(t, ts, gs, bits, k, sfx));
            out.push_back(kq_verify_nax_multi_kname(t, ts, gs, bits, k, sfx));
          });
        }
      }
    }
  }
  return out;
}

#else

void KQuantQmvBias::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] quantized_matmul_qmv_bias has no GPU implementation.");
}

int qmv_fine_max_n(const std::string&) {
  return 0;
}

std::vector<int> nax_large_row(const std::string&) {
  return {};
}

std::vector<std::string> split_kernel_names() {
  return {};
}

#endif // _METAL_

} // namespace mlx_kquant

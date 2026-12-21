// KQSdpaSparseDecode: decode attention over a window plus index-listed pool
// rows (K == V), split over keys with a renormalizing merge. See
// kq_sdpa_sparse_decode.h. Inference-only (no CPU eval).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "../metal/mlx/backend/metal/kernels/kq_sdpa_sparse_decode_params.h"
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {
constexpr int kHeadGroup = 8; // heads per split threadgroup
constexpr int kKeyBlock = 8; // keys per staged block
constexpr int kMaxSplits = 32;
// The NAX kernel: heads per strip, keys per tile, and the threadgroups a
// call fans out to when the caller leaves the split count to the op.
constexpr int kNaxStrip = 32;
constexpr int kNaxKeyBlock = 16;
constexpr int kNaxGroups = 32;
// Queries per call: a batch dimension of the grid, bounded by the f32
// partials [B, L, splits, Hp, D] the merge reads back.
constexpr int kMaxQueries = 4096;

// A window [B, 1, S, D] or pool [B, P, D] as [B, rows * D]. The kernels
// address rows D apart from a per-batch base.
mx::array rows_flat(const mx::array& a, const char* op, mx::StreamOrDevice s) {
  const int nd = a.ndim();
  const int64_t rows = a.shape(nd - 2);
  const int64_t flat = rows * a.shape(nd - 1);
  if (flat > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        std::string(op) +
        " window or pool exceeds INT32_MAX elements per batch.");
  }
  return mx::reshape(a, {a.shape(0), static_cast<int>(flat)}, s);
}

#ifdef _METAL_
// The window, pool and pool scales as the kernels read them. A reshape to
// [B, rows * D] keeps a view whenever the dims of its input fold into the
// two of its output, so a row can come out with an element stride other
// than 1, which is copied here, as is a window or pool that starts or
// steps off a 16-byte boundary. The kernels step the batches of a packed
// pool by the stride of its codes and take an eighth of it for the scales,
// so codes and scales that step differently are copied too.
struct SparseRows {
  mx::array win;
  mx::array pool;
  mx::array scales; // the pool again when it is not packed
};

SparseRows sparse_rows(
    const mx::array& win,
    const mx::array& pool,
    const mx::array* scales,
    const mx::Stream& s,
    bool prefill) {
  // The kernels read window and pool rows as 16-byte vectors (4-byte words
  // for packed codes), so the rows start on 16-byte boundaries too.
  SparseRows r{
      kq_strides_aligned_gpu(
          win,
          s,
          prefill ? "sdpa_sparse_prefill win" : "sdpa_sparse_decode win"),
      kq_strides_aligned_gpu(
          pool,
          s,
          prefill ? "sdpa_sparse_prefill pool" : "sdpa_sparse_decode pool"),
      scales ? kq_unit_stride_gpu(*scales, s) : pool};
  if (scales && r.pool.size() > 0 && r.pool.shape(0) != 1 &&
      r.pool.strides(0) != 8 * r.scales.strides(0)) {
    r.pool = kq_dense_copy_gpu(r.pool, s);
    r.scales = kq_dense_copy_gpu(r.scales, s);
  }
  return r;
}
#endif
} // namespace

#ifdef _METAL_

void KQSdpaSparseDecode::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  // q is read as 16-byte vectors through its strides.
  const mx::array q =
      kq_strides_aligned_gpu(inputs[0], s, "sdpa_sparse_decode q");
  const auto& idx = inputs[3];
  size_t next = 4;
  const SparseRows rows = sparse_rows(
      inputs[1], inputs[2], packed_ ? &inputs[next++] : nullptr, s, false);
  const auto& win = rows.win; // [B|1, W * D], rows D apart
  const auto& pool = rows.pool; // [B|1, P * D] (packed: [B|1, P * D / 2] codes)
  const mx::array* pscales = packed_ ? &rows.scales : nullptr;
  const mx::array* sinks = has_sinks_ ? &inputs[next++] : nullptr;
  const mx::array* wmask = has_win_mask_ ? &inputs[next++] : nullptr;
  const mx::array* smask = has_sel_mask_ ? &inputs[next++] : nullptr;
  const mx::array* lpad = has_left_pad_ ? &inputs[next++] : nullptr;
  const bool has_rope = has_q_rope_ || has_o_inv_rope_;
  const mx::array* rfreqs = has_rope ? &inputs[next++] : nullptr;
  const mx::array* roffs = has_rope ? &inputs[next++] : nullptr;
  auto& o = outputs[0];
  o.set_data(mx::allocator::malloc(o.nbytes()));

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  // Window slots a query reads: the whole window, or its band of it.
  const int S = win.shape(1) / D;
  const int W = band_ > 0 ? band_ : S;
  const int P = packed_ ? pool.shape(1) * 2 / D : pool.shape(1) / D;
  const int N = idx.shape(2);
  const int total = W + N;

  // Tensor-op GPUs run a 512 latent, with or without the score-only tail,
  // or a packed FP4 pool without tail, on the NAX tile kernel: 32-head
  // strips, 16-key tiles. Other head dims stay on the simdgroup kernel, as
  // does every call under KQ_SDPA_SPARSE_NAX=0 (read at each call).
  // A band node exists only where sdpa_sparse_prefill found the NAX kernel
  // fit, and has no other kernel.
  const int64_t max_q_ld = std::numeric_limits<int>::max() / kNaxStrip;
  const bool use_nax = band_ > 0 ||
      ((!packed_ || score_tail_ == 0) && D - score_tail_ == 512 &&
       (score_tail_ == 0 || score_tail_ == 64) && kq_is_nax_available() &&
       q.strides(1) >= -max_q_ld && q.strides(1) <= max_q_ld &&
       kq_env_flag("KQ_SDPA_SPARSE_NAX", -1) != 0);

  // A decode step spreads its few queries over 8-head groups; a prefill
  // block has queries to spare, so 16 heads share each staged key block.
  // KQ_SDPA_SPARSE_HG=8|16|32|64 forces one (A/B lever).
  int hg = L > 1 ? 2 * kHeadGroup : kHeadGroup;
  {
    static const char* env = kq_getenv("KQ_SDPA_SPARSE_HG");
    const int v = env ? std::atoi(env) : 0;
    if (v == 8 || v == 16 || v == 32 || v == 64) {
      hg = v;
    }
  }
  if (use_nax) {
    hg = kNaxStrip;
  }
  // Enough threadgroups to cover the GPU: head groups x (B * L) x splits.
  // Splits hold whole key blocks, so the count can land off the ask.
  const int hgroups = (H + hg - 1) / hg;
  const int Hp = hgroups * hg;
  const int key_block = use_nax ? kNaxKeyBlock : kKeyBlock;
  const int groups = hgroups * B * L;
  int n_splits = splits_;
  if (n_splits <= 0) {
    static const char* env = kq_getenv("KQ_SDPA_SPARSE_SPLITS");
    n_splits = env ? std::atoi(env) : 0;
  }
  // Past the tuned core count the NAX kernel aims at 1.6 threadgroups a
  // core, and the tile rounding below keeps the grid at or under that. On
  // an 80-core M5 Ultra, 2048 selected keys and a 128-key window took 47.3
  // us at 4 queries in 16 splits (128 threadgroups) against 100.4 in 4,
  // and a grid of 132 to 144 ran up to 1.45x slower than one of 120 or 128.
  // At exactly 80 cores (kq_timed_cores) one shape keeps the tuned aim of
  // 8 splits, the one timed: a window-only call (at most one listed slot)
  // of one batch row, 2 queries and 64 heads, bfloat16 q with the 64-wide
  // score-only tail and int32 idx, over 513 or 514 keys (a 512-row window
  // at 2 queries).
  // There 9 splits (8 asked, whole tiles) ran in 0.972 of the time of 17
  // (23.20 against 23.87 us a call, ranges apart). At 1 and 3 queries 9
  // splits ran 1.09x and a tie against 17, so 17 stay there, as at every
  // other shape and core count past the tuned one.
  int64_t nax_cap = 0;
  if (n_splits <= 0) {
    const int cores = gpu_core_count();
    const bool window_pair = cores == kq_timed_cores && use_nax && band_ == 0 &&
        N <= 1 && B == 1 && L == 2 && H == 64 && score_tail_ == 64 &&
        q.dtype() == mx::bfloat16 && idx.dtype() == mx::int32 && total >= 513 &&
        total <= 514;
    if (use_nax && cores > kq_tuned_cores && !window_pair) {
      nax_cap = static_cast<int64_t>(cores) * 8 / 5;
    }
    // The NAX kernel fans a lone query out over splits; queries enough to
    // fill the GPU take one split each and write the output themselves.
    n_splits = use_nax
        ? std::max(
              1, static_cast<int>((nax_cap ? nax_cap : kNaxGroups) / groups))
        : (160 + groups - 1) / groups;
  }
  n_splits = std::max(1, std::min({n_splits, kMaxSplits, std::max(1, total)}));
  int keys_per_split = (total + n_splits - 1) / n_splits;
  if (use_nax && (band_ > 0 || n_splits == 1)) {
    // Whole tiles, rounded up: a short last tile costs less than a split
    // of its own for every query.
    keys_per_split = (keys_per_split + key_block - 1) / key_block * key_block;
  } else if (use_nax) {
    // The nearest whole tile: a lone padded slot past the last tile opens
    // one short split instead of a tile in every split.
    keys_per_split = std::max(
        key_block,
        (total + n_splits * key_block / 2) / (n_splits * key_block) *
            key_block);
    while ((total + keys_per_split - 1) / keys_per_split > kMaxSplits ||
           (nax_cap > 0 && keys_per_split < total &&
            (total + keys_per_split - 1) / keys_per_split * groups > nax_cap)) {
      keys_per_split += key_block;
    }
  } else {
    keys_per_split = ((keys_per_split + key_block - 1) / key_block) * key_block;
  }
  n_splits = std::max(1, (total + keys_per_split - 1) / keys_per_split);

  auto bcast = [](const mx::array& a, int axis) -> int64_t {
    return a.shape(axis) == 1 ? 0 : a.strides(axis);
  };
  KQSdpaSparseDecodeParams params{};
  params.B = B;
  params.H = H;
  params.Hp = Hp;
  params.L = L;
  params.W = W;
  params.P = P;
  params.N = N;
  params.n_splits = n_splits;
  params.keys_per_split = keys_per_split;
  params.has_sinks = sinks != nullptr;
  params.has_win_mask = wmask != nullptr;
  params.has_sel_mask = smask != nullptr;
  params.direct = n_splits == 1;
  params.Do = D - score_tail_;
  params.band = band_;
  params.koff = S - L;
  params.has_left_pad = lpad != nullptr;
  params.has_q_rope = has_q_rope_ ? 1 : 0;
  params.has_o_inv_rope = has_o_inv_rope_ ? 1 : 0;
  params.rope_nope_d =
      rfreqs ? (D - 2 * static_cast<int>(rfreqs->shape(0))) : D;
  params.o_groups = o_groups_;
  params.o_group_first = o_group_first_ ? 1 : 0;
  params.scale_log2 = scale_ * 1.4426950408889634f;
  params.q_strides[0] = q.strides(0);
  params.q_strides[1] = q.strides(1);
  params.q_strides[2] = q.strides(2);
  params.win_strides[0] = bcast(win, 0);
  params.win_strides[1] = D;
  // Packed batch stride in T units: the kernel halves it for the code
  // bytes and takes a sixteenth for the scale bytes.
  params.pool_strides[0] = bcast(pool, 0) * (packed_ ? 2 : 1);
  params.pool_strides[1] = D;
  params.idx_strides[0] = bcast(idx, 0);
  params.idx_strides[1] = idx.strides(1);
  if (wmask) {
    params.win_mask_strides[0] = bcast(*wmask, 0);
    params.win_mask_strides[1] = wmask->strides(1);
  }
  if (smask) {
    params.sel_mask_strides[0] = bcast(*smask, 0);
    params.sel_mask_strides[1] = smask->strides(1);
  }
  if (o_groups_ == 0) {
    params.o_strides[0] = o.strides(0);
    params.o_strides[1] = o.strides(1);
    params.o_strides[2] = o.strides(2);
  } else {
    params.o_strides[0] = 0;
    params.o_strides[1] = 0;
    params.o_strides[2] = 0;
  }

  const std::string ts = kq_type_string(q.dtype());
  const std::string is = idx.dtype() == mx::int32 ? "i32" : "u32";
  const std::string dtag = "_d" + std::to_string(D);
  const std::string split_name = use_nax ? "kq_sdpa_sparse_decode_nax_" + ts +
          "_" + is + "_t" + std::to_string(score_tail_) + (packed_ ? "_pk" : "")
                                         : "kq_sdpa_sparse_decode_split_" + ts +
          "_" + is + dtag + "_hg" + std::to_string(hg) + (packed_ ? "_pk" : "");
  // Function constant 470 (kq_sdpa_rope_grp_fc): specialize NAX, ALU split,
  // and merge pipelines when RoPE or grouped store is requested; default
  // callers pass false so the RoPE/group code is dead-code-eliminated and
  // keep the base kernel key name.
  constexpr int kFcSdpaRopeGrp = 470;
  const bool fc_rg = has_q_rope_ || has_o_inv_rope_ || o_groups_ > 0;
  auto get_rg_kernel = [&](const std::string& name) {
    mx::metal::MTLFCList fc;
    fc.emplace_back(&fc_rg, MTL::DataType::DataTypeBool, kFcSdpaRopeGrp);
    return kq_get_kernel(d, name, fc_rg ? (name + "_rg1") : name, fc);
  };
  auto split_kernel = get_rg_kernel(split_name);
  // Register-heavy pipeline: some GPUs cap it below the dispatch width, and
  // Metal turns an oversized dispatch into silent garbage, not an error.
  // The NAX kernel runs eight simdgroups.
  const size_t tg = use_nax ? size_t(256) : size_t(hg / 4) * 32;
  if (tg > split_kernel->maxTotalThreadsPerThreadgroup()) {
    throw std::runtime_error(
        "[mlx_kquant.sdpa_sparse_decode] threadgroup of " + std::to_string(tg) +
        " threads exceeds this GPU's pipeline limit (" +
        std::to_string(split_kernel->maxTotalThreadsPerThreadgroup()) + ").");
  }
  ce.set_compute_pipeline_state(split_kernel);
  // Absent optionals and zero-sized inputs bind q as a non-empty placeholder
  // the kernel never reads, keeping direct replay off null buffer binds.
  const mx::array& safe_ph = q;
  ce.set_input_array(q, 0);
  ce.set_input_array(win.size() > 0 ? win : safe_ph, 1);
  ce.set_input_array(pool.size() > 0 ? pool : safe_ph, 2);
  ce.set_input_array(idx.size() > 0 ? idx : safe_ph, 3);
  ce.set_input_array(wmask && wmask->size() > 0 ? *wmask : safe_ph, 4);
  ce.set_input_array(smask && smask->size() > 0 ? *smask : safe_ph, 5);
  ce.set_bytes(params, 9);
  ce.set_input_array(sinks ? *sinks : safe_ph, 10);
  ce.set_output_array(o, 11);
  ce.set_input_array(pscales && pscales->size() > 0 ? *pscales : safe_ph, 12);
  if (use_nax) {
    ce.set_input_array(lpad ? *lpad : safe_ph, 13);
  }
  if (fc_rg) {
    ce.set_input_array(rfreqs ? *rfreqs : safe_ph, 14);
    ce.set_input_array(roffs ? *roffs : safe_ph, 15);
  }
  const MTL::Size split_grid(n_splits, hgroups, B * L);
  const MTL::Size split_group =
      use_nax ? MTL::Size(32, tg / 32, 1) : MTL::Size(tg, 1, 1);
  if (params.direct) {
    // No partials: the split kernel writes O and never touches 6-8.
    ce.set_input_array(q, 6);
    ce.set_input_array(q, 7);
    ce.set_input_array(q, 8);
    ce.dispatch_threadgroups(split_grid, split_group);
    kq_log_dispatch(split_name, q, o, split_grid, split_group);
    return;
  }

  mx::array oacc({B, L, n_splits, Hp, D}, mx::float32, nullptr, {});
  mx::array ms({B, L, n_splits, Hp}, mx::float32, nullptr, {});
  mx::array ls({B, L, n_splits, Hp}, mx::float32, nullptr, {});
  oacc.set_data(mx::allocator::malloc(oacc.nbytes()));
  ms.set_data(mx::allocator::malloc(ms.nbytes()));
  ls.set_data(mx::allocator::malloc(ls.nbytes()));
  ce.add_temporary(oacc);
  ce.add_temporary(ms);
  ce.add_temporary(ls);
  ce.set_output_array(oacc, 6);
  ce.set_output_array(ms, 7);
  ce.set_output_array(ls, 8);
  ce.dispatch_threadgroups(split_grid, split_group);
  kq_log_dispatch(split_name, q, o, split_grid, split_group);

  auto merge_kernel = get_rg_kernel("kq_sdpa_sparse_decode_merge_" + ts + dtag);
  ce.set_compute_pipeline_state(merge_kernel);
  ce.set_input_array(oacc, 0);
  ce.set_input_array(ms, 1);
  ce.set_input_array(ls, 2);
  ce.set_input_array(sinks ? *sinks : q, 3);
  ce.set_output_array(o, 4);
  ce.set_bytes(params, 5);
  if (fc_rg) {
    ce.set_input_array(rfreqs ? *rfreqs : safe_ph, 6);
    ce.set_input_array(roffs ? *roffs : safe_ph, 7);
  }
  // A thread for each 4 output columns: a score-only tail has none (the NAX
  // split kernel leaves its partial columns unwritten), and the merge needs
  // only the output columns.
  ce.dispatch_threadgroups(MTL::Size(H, L, B), MTL::Size(params.Do / 4, 1, 1));
}

#else // !_METAL_

void KQSdpaSparseDecode::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_sparse_decode] requires a Metal build.");
}

#endif

void KQSdpaSparseDecode::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_sparse_decode] has no CPU implementation.");
}

std::vector<mx::Shape> KQSdpaSparseDecode::output_shapes(
    const std::vector<mx::array>& inputs) {
  auto shape = inputs[0].shape();
  const int Do = shape.back() - score_tail_;
  if (o_groups_ > 0) {
    const int B = shape[0];
    const int H = shape[1];
    const int L = shape[2];
    const int hpg = H / o_groups_;
    if (o_group_first_) {
      return {{o_groups_, B * L, hpg * Do}};
    }
    return {{B, o_groups_, L, hpg * Do}};
  }
  shape.back() = Do;
  return {shape};
}

bool KQSdpaSparseDecode::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQSdpaSparseDecode&>(other);
  return scale_ == o.scale_ && splits_ == o.splits_ &&
      has_sinks_ == o.has_sinks_ && has_win_mask_ == o.has_win_mask_ &&
      has_sel_mask_ == o.has_sel_mask_ && packed_ == o.packed_ &&
      score_tail_ == o.score_tail_ && band_ == o.band_ &&
      has_left_pad_ == o.has_left_pad_ && has_q_rope_ == o.has_q_rope_ &&
      has_o_inv_rope_ == o.has_o_inv_rope_ && o_groups_ == o.o_groups_ &&
      o_group_first_ == o.o_group_first_;
}

namespace {

// The pool's row width in values: D for a T pool, 2 * codes width for a
// packed one (whose scales must then be [B|1, P, D / 16] uint8).
void check_pool(
    const char* op,
    const mx::array& pool,
    const std::optional<mx::array>& scales,
    int D) {
  if (!scales.has_value()) {
    if (pool.shape(2) != D) {
      std::ostringstream msg;
      msg << op << " pool rows must be " << D << " wide; got " << pool.shape()
          << ".";
      throw std::invalid_argument(msg.str());
    }
    return;
  }
  if (pool.dtype() != mx::uint8 || scales->dtype() != mx::uint8 ||
      scales->ndim() != 3 || pool.shape(2) != D / 2 ||
      scales->shape(2) != D / 16 || scales->shape(0) != pool.shape(0) ||
      scales->shape(1) != pool.shape(1)) {
    std::ostringstream msg;
    msg << op << " a packed pool is uint8 codes [B, P, " << D / 2
        << "] with uint8 pool_scales [B, P, " << D / 16 << "]; got "
        << pool.shape() << " " << pool.dtype() << " and " << scales->shape()
        << " " << scales->dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
}

} // namespace

mx::array sdpa_sparse_decode(
    mx::array q,
    mx::array window,
    mx::array pool,
    mx::array idx,
    float scale,
    const std::optional<mx::array>& sinks,
    const std::optional<mx::array>& win_mask,
    const std::optional<mx::array>& sel_mask,
    int splits,
    const std::optional<mx::array>& pool_scales,
    int score_tail,
    const std::optional<mx::array>& rope_freqs,
    const std::optional<mx::array>& rope_offsets,
    bool rope_o_inv,
    int o_groups,
    bool o_group_first,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.sdpa_sparse_decode]";

  if (q.ndim() != 4 || window.ndim() != 4 || pool.ndim() != 3 ||
      idx.ndim() != 3) {
    std::ostringstream msg;
    msg << op << " expected q [B, H, L, D], window [B, 1, W, D], pool "
        << "[B, P, D], idx [B, L, N]; got " << q.shape() << ", "
        << window.shape() << ", " << pool.shape() << ", " << idx.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  if (score_tail == 0) {
    if (D != 128 && D != 256 && D != 512) {
      throw std::invalid_argument(
          std::string(op) + " head_dim must be 128, 256 or 512.");
    }
  } else if (score_tail != 64 || D != 576 || pool_scales.has_value()) {
    throw std::invalid_argument(
        std::string(op) +
        " score_tail is 0, or 64 on unpacked rows 576 wide (a 512 latent"
        " and its tail).");
  }
  check_pool(op, pool, pool_scales, D);
  if (window.shape(1) != 1 || window.shape(3) != D ||
      (window.shape(0) != B && window.shape(0) != 1) ||
      (pool.shape(0) != B && pool.shape(0) != 1) ||
      (idx.shape(0) != B && idx.shape(0) != 1) || idx.shape(1) != L) {
    std::ostringstream msg;
    msg << op << " incompatible shapes: " << q.shape() << ", " << window.shape()
        << ", " << pool.shape() << ", " << idx.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (idx.dtype() != mx::int32 && idx.dtype() != mx::uint32) {
    throw std::invalid_argument(
        std::string(op) + " idx must be int32 or uint32.");
  }
  if (L < 1 || L > kMaxQueries) {
    throw std::invalid_argument(
        std::string(op) + " needs 1 <= L <= " + std::to_string(kMaxQueries) +
        ".");
  }
  if (window.shape(2) + idx.shape(2) < 1) {
    throw std::invalid_argument(std::string(op) + " needs at least one key.");
  }
  if (window.shape(2) == 0 && pool.shape(1) == 0) {
    // A padded slot reads a row that exists, and there is none.
    throw std::invalid_argument(
        std::string(op) + " needs a window row or a pool row.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + " q must be float16 or bfloat16.");
  }
  if (splits < 0 || splits > kMaxSplits) {
    throw std::invalid_argument(
        std::string(op) + " splits must be in [0, 32].");
  }
  const bool has_rope = rope_freqs.has_value() || rope_offsets.has_value();
  if (rope_freqs.has_value() != rope_offsets.has_value()) {
    throw std::invalid_argument(
        std::string(op) +
        " rope_freqs and rope_offsets must be provided together.");
  }
  if (rope_o_inv && !has_rope) {
    throw std::invalid_argument(
        std::string(op) + " rope_o_inv requires rope_freqs and rope_offsets.");
  }
  if (has_rope) {
    if (score_tail != 0) {
      throw std::invalid_argument(
          std::string(op) + " rope_freqs is not supported with score_tail.");
    }
    if (rope_freqs->ndim() != 1 || rope_freqs->dtype() != mx::float32 ||
        rope_freqs->shape(0) <= 0 || rope_freqs->shape(0) > D / 2 ||
        (D - rope_freqs->shape(0) * 2) % 8 != 0) {
      throw std::invalid_argument(
          std::string(op) +
          " rope_freqs must be 1-D float32 with D - 2*n_pairs >= 0 and a "
          "multiple of 8.");
    }
    if (rope_offsets->ndim() != 1 || rope_offsets->shape(0) != B ||
        rope_offsets->dtype() != mx::int32) {
      throw std::invalid_argument(
          std::string(op) + " rope_offsets must be [B] int32.");
    }
  }
  if (o_groups < 0 || (o_groups > 0 && H % o_groups != 0)) {
    throw std::invalid_argument(
        std::string(op) + " o_groups must be 0 or divide H.");
  }
  if (o_group_first && o_groups <= 0) {
    throw std::invalid_argument(
        std::string(op) + " o_group_first requires o_groups > 0.");
  }

  // q is read through signed int64 q_strides when kq_strides_aligned_gpu
  // holds at eval time, so aligned views like [B, L, H, D].transpose(0, 2, 1,
  // 3) avoid a copy (unaligned or non-unit-last-dim views copy at eval). idx is
  // made contiguous here (Contiguous donates when the input already is). The
  // window and pool go through a reshape to [B, rows * D] instead: a cache's
  // prefix slice is a row-contiguous view, which Reshape keeps as a view at
  // eval while Contiguous would copy it (its buffer is larger than the view).
  // Reshape keeps other views too, and the eval copies one whose rows are not
  // dense.
  auto win_c = rows_flat(mx::astype(window, dt, s), op, s);
  auto pool_c = rows_flat(
      pool_scales.has_value() ? pool : mx::astype(pool, dt, s), op, s);
  auto idx_c = mx::contiguous(idx, false, s);
  std::vector<mx::array> inputs = {
      q, std::move(win_c), std::move(pool_c), std::move(idx_c)};
  if (pool_scales.has_value()) {
    inputs.push_back(rows_flat(*pool_scales, op, s));
  }

  if (sinks.has_value()) {
    if (sinks->size() != static_cast<size_t>(H)) {
      throw std::invalid_argument(
          std::string(op) + " sinks must have H elements.");
    }
    inputs.push_back(mx::contiguous(
        mx::astype(mx::reshape(*sinks, {H}, s), dt, s), false, s));
  }
  auto mask_in = [&](const mx::array& m, int X, const char* what) {
    if (m.dtype() != mx::bool_) {
      throw std::invalid_argument(
          std::string(op) + " " + what + " must be bool.");
    }
    const int64_t n = static_cast<int64_t>(m.size());
    if (n != int64_t(L) * X && n != int64_t(B) * L * X) {
      std::ostringstream msg;
      msg << op << " " << what << " must be [L, " << X << "] or [B, L, " << X
          << "]; got " << m.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    const int mb = n == int64_t(L) * X ? 1 : B;
    return mx::contiguous(mx::reshape(m, {mb, L, X}, s), false, s);
  };
  if (win_mask.has_value()) {
    inputs.push_back(mask_in(*win_mask, window.shape(2), "win_mask"));
  }
  if (sel_mask.has_value()) {
    inputs.push_back(mask_in(*sel_mask, idx.shape(2), "sel_mask"));
  }
  if (has_rope) {
    inputs.push_back(mx::contiguous(*rope_freqs, false, s));
    inputs.push_back(mx::contiguous(*rope_offsets, false, s));
  }

  mx::Shape out_shape;
  const int Do = D - score_tail;
  if (o_groups > 0) {
    const int hpg = H / o_groups;
    if (o_group_first) {
      out_shape = {o_groups, B * L, hpg * Do};
    } else {
      out_shape = {B, o_groups, L, hpg * Do};
    }
  } else {
    out_shape = q.shape();
    out_shape.back() = Do;
  }
  return mx::array(
      std::move(out_shape),
      dt,
      std::make_shared<KQSdpaSparseDecode>(
          s,
          scale,
          splits,
          sinks.has_value(),
          win_mask.has_value(),
          sel_mask.has_value(),
          pool_scales.has_value(),
          score_tail,
          0,
          false,
          has_rope,
          rope_o_inv,
          o_groups,
          o_group_first),
      std::move(inputs));
}

// ---------------------------------------------------------------------------
// Prefill form: one threadgroup per (head group, query), the band derived
// from the query position, no key split.

namespace {
struct PrefillCfg {
  int hg; // heads per threadgroup
  int ds; // simdgroups per 8-head subgroup (D slices)
  int kb; // keys per staged block
};
// The first entry is the default and is instantiated at every head dim;
// the rest exist at head dim 512 only (KQ_SDPA_SPARSE_PREFILL_CFG=hg,ds,kb).
constexpr PrefillCfg kPrefillCfgs[] = {
    {16, 4, 8},
    {32, 4, 8},
    {16, 2, 8},
};

PrefillCfg prefill_cfg(int D) {
  PrefillCfg cfg = kPrefillCfgs[0];
  const char* env = kq_getenv("KQ_SDPA_SPARSE_PREFILL_CFG");
  if (env == nullptr || D != 512) {
    return cfg;
  }
  int hg = 0, ds = 0, kb = 0;
  if (std::sscanf(env, "%d,%d,%d", &hg, &ds, &kb) != 3) {
    return cfg;
  }
  for (const auto& c : kPrefillCfgs) {
    if (c.hg == hg && c.ds == ds && c.kb == kb) {
      return c;
    }
  }
  return cfg;
}
} // namespace

#ifdef _METAL_

void KQSdpaSparsePrefill::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  const mx::array q =
      kq_strides_aligned_gpu(inputs[0], s, "sdpa_sparse_prefill q");
  const auto& idx = inputs[3];
  size_t next = 4;
  const SparseRows rows = sparse_rows(
      inputs[1], inputs[2], packed_ ? &inputs[next++] : nullptr, s, true);
  const auto& win = rows.win; // [B|1, S * D], rows D apart
  const auto& pool = rows.pool; // [B|1, P * D] (packed: [B|1, P * D / 2] codes)
  const mx::array* pscales = packed_ ? &rows.scales : nullptr;
  const mx::array* sinks = has_sinks_ ? &inputs[next++] : nullptr;
  const mx::array* smask = has_sel_mask_ ? &inputs[next++] : nullptr;
  const mx::array* lpad = has_left_pad_ ? &inputs[next++] : nullptr;
  auto& o = outputs[0];
  o.set_data(mx::allocator::malloc(o.nbytes()));

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  const int S = win.shape(1) / D;
  const int P = packed_ ? pool.shape(1) * 2 / D : pool.shape(1) / D;
  const int N = idx.shape(2);
  const PrefillCfg cfg = prefill_cfg(D);
  const int hgroups = (H + cfg.hg - 1) / cfg.hg;

  auto bcast = [](const mx::array& a, int axis) -> int64_t {
    return a.shape(axis) == 1 ? 0 : a.strides(axis);
  };
  KQSdpaSparsePrefillParams params{};
  params.B = B;
  params.H = H;
  params.L = L;
  params.S = S;
  params.P = P;
  params.N = N;
  params.band = band_;
  params.koff = S - L;
  params.has_sinks = sinks != nullptr;
  params.has_sel_mask = smask != nullptr;
  params.has_left_pad = lpad != nullptr;
  params.Do = D - score_tail_;
  params.scale_log2 = scale_ * 1.4426950408889634f;
  params.q_strides[0] = q.strides(0);
  params.q_strides[1] = q.strides(1);
  params.q_strides[2] = q.strides(2);
  params.win_strides[0] = bcast(win, 0);
  params.win_strides[1] = D;
  params.pool_strides[0] = bcast(pool, 0) * (packed_ ? 2 : 1);
  params.pool_strides[1] = D;
  params.idx_strides[0] = bcast(idx, 0);
  params.idx_strides[1] = idx.strides(1);
  if (smask) {
    params.sel_mask_strides[0] = bcast(*smask, 0);
    params.sel_mask_strides[1] = smask->strides(1);
  }
  params.o_strides[0] = o.strides(0);
  params.o_strides[1] = o.strides(1);
  params.o_strides[2] = o.strides(2);

  const std::string ts = kq_type_string(q.dtype());
  const std::string is = idx.dtype() == mx::int32 ? "i32" : "u32";
  auto kernel = kq_get_kernel(
      d,
      "kq_sdpa_sparse_prefill_" + ts + "_" + is + "_d" + std::to_string(D) +
          "_hg" + std::to_string(cfg.hg) + "_ds" + std::to_string(cfg.ds) +
          "_kb" + std::to_string(cfg.kb) + (packed_ ? "_pk" : ""));
  // Register-heavy pipeline: some GPUs cap it below the dispatch width, and
  // Metal turns an oversized dispatch into silent garbage, not an error.
  const size_t tg = size_t(cfg.hg / 8) * cfg.ds * 32;
  if (tg > kernel->maxTotalThreadsPerThreadgroup()) {
    throw std::runtime_error(
        "[mlx_kquant.sdpa_sparse_prefill] threadgroup of " +
        std::to_string(tg) + " threads exceeds this GPU's pipeline limit (" +
        std::to_string(kernel->maxTotalThreadsPerThreadgroup()) + ").");
  }
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(q, 0);
  ce.set_input_array(win.size() > 0 ? win : q, 1);
  ce.set_input_array(pool.size() > 0 ? pool : q, 2);
  // Absent optionals and zero-sized inputs bind q as a non-empty placeholder
  // the kernel never reads.
  ce.set_input_array(idx.size() > 0 ? idx : q, 3);
  ce.set_input_array(smask && smask->size() > 0 ? *smask : q, 4);
  ce.set_input_array(sinks ? *sinks : q, 5);
  ce.set_output_array(o, 6);
  ce.set_bytes(params, 7);
  ce.set_input_array(pscales && pscales->size() > 0 ? *pscales : q, 8);
  ce.set_input_array(lpad ? *lpad : q, 9);
  ce.dispatch_threadgroups(MTL::Size(1, hgroups, B * L), MTL::Size(tg, 1, 1));
}

#else // !_METAL_

void KQSdpaSparsePrefill::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_sparse_prefill] requires a Metal build.");
}

#endif

void KQSdpaSparsePrefill::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.sdpa_sparse_prefill] has no CPU implementation.");
}

std::vector<mx::Shape> KQSdpaSparsePrefill::output_shapes(
    const std::vector<mx::array>& inputs) {
  auto shape = inputs[0].shape();
  shape.back() -= score_tail_;
  return {shape};
}

bool KQSdpaSparsePrefill::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQSdpaSparsePrefill&>(other);
  return scale_ == o.scale_ && band_ == o.band_ && has_sinks_ == o.has_sinks_ &&
      has_sel_mask_ == o.has_sel_mask_ && packed_ == o.packed_ &&
      score_tail_ == o.score_tail_ && has_left_pad_ == o.has_left_pad_;
}

mx::array sdpa_sparse_prefill(
    mx::array q,
    mx::array window,
    mx::array pool,
    mx::array idx,
    float scale,
    int band,
    const std::optional<mx::array>& sinks,
    const std::optional<mx::array>& sel_mask,
    const std::optional<mx::array>& pool_scales,
    int score_tail,
    const std::optional<mx::array>& left_padding,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.sdpa_sparse_prefill]";

  if (q.ndim() != 4 || window.ndim() != 4 || pool.ndim() != 3 ||
      idx.ndim() != 3) {
    std::ostringstream msg;
    msg << op << " expected q [B, H, L, D], window [B, 1, S, D], pool "
        << "[B, P, D], idx [B, L, N]; got " << q.shape() << ", "
        << window.shape() << ", " << pool.shape() << ", " << idx.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  if (score_tail == 0) {
    if (D != 128 && D != 256 && D != 512) {
      throw std::invalid_argument(
          std::string(op) + " head_dim must be 128, 256 or 512.");
    }
  } else if (score_tail != 64 || D != 576 || pool_scales.has_value()) {
    throw std::invalid_argument(
        std::string(op) +
        " score_tail is 0, or 64 on unpacked rows 576 wide (a 512 latent"
        " and its tail).");
  }
  check_pool(op, pool, pool_scales, D);
  if (window.shape(1) != 1 || window.shape(3) != D ||
      (window.shape(0) != B && window.shape(0) != 1) ||
      (pool.shape(0) != B && pool.shape(0) != 1) ||
      (idx.shape(0) != B && idx.shape(0) != 1) || idx.shape(1) != L) {
    std::ostringstream msg;
    msg << op << " incompatible shapes: " << q.shape() << ", " << window.shape()
        << ", " << pool.shape() << ", " << idx.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (L < 1 || window.shape(2) < L) {
    std::ostringstream msg;
    msg << op << " window needs at least L rows (the queries' own); got "
        << window.shape() << " for L = " << L << ".";
    throw std::invalid_argument(msg.str());
  }
  if (band < 1) {
    throw std::invalid_argument(std::string(op) + " band must be >= 1.");
  }
  if (idx.dtype() != mx::int32 && idx.dtype() != mx::uint32) {
    throw std::invalid_argument(
        std::string(op) + " idx must be int32 or uint32.");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + " q must be float16 or bfloat16.");
  }

  // As in sdpa_sparse_decode: the window and pool pass as row views.
  auto q_c = mx::contiguous(q, false, s);
  auto win_c = rows_flat(mx::astype(window, dt, s), op, s);
  auto pool_c = rows_flat(
      pool_scales.has_value() ? pool : mx::astype(pool, dt, s), op, s);
  auto idx_c = mx::contiguous(idx, false, s);
  std::vector<mx::array> inputs = {
      std::move(q_c), std::move(win_c), std::move(pool_c), std::move(idx_c)};
  if (pool_scales.has_value()) {
    inputs.push_back(rows_flat(*pool_scales, op, s));
  }

  if (sinks.has_value()) {
    if (sinks->size() != static_cast<size_t>(H)) {
      throw std::invalid_argument(
          std::string(op) + " sinks must have H elements.");
    }
    inputs.push_back(mx::contiguous(
        mx::astype(mx::reshape(*sinks, {H}, s), dt, s), false, s));
  }
  if (sel_mask.has_value()) {
    const int N = idx.shape(2);
    if (sel_mask->dtype() != mx::bool_) {
      throw std::invalid_argument(std::string(op) + " sel_mask must be bool.");
    }
    const int64_t n = static_cast<int64_t>(sel_mask->size());
    if (n != int64_t(L) * N && n != int64_t(B) * L * N) {
      std::ostringstream msg;
      msg << op << " sel_mask must be [L, " << N << "] or [B, L, " << N
          << "]; got " << sel_mask->shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    const int mb = n == int64_t(L) * N ? 1 : B;
    inputs.push_back(
        mx::contiguous(mx::reshape(*sel_mask, {mb, L, N}, s), false, s));
  }
  if (left_padding.has_value()) {
    if (left_padding->dtype() != mx::int32) {
      throw std::invalid_argument(
          std::string(op) + " left_padding must be int32.");
    }
    if (left_padding->ndim() != 1 || left_padding->shape(0) != B) {
      std::ostringstream msg;
      msg << op << " left_padding must have shape [" << B << "]; got "
          << left_padding->shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    inputs.push_back(mx::contiguous(*left_padding, false, s));
  }

  auto out_shape = q.shape();
  out_shape.back() -= score_tail;
  // Tensor-op GPUs run a 512 latent on the NAX split kernel of
  // sdpa_sparse_decode, the band in place of its window, and its merge:
  // the inputs are the ones that node reads. KQ_SDPA_SPARSE_NAX=0 keeps
  // the simdgroup kernel.
  if ((!pool_scales.has_value() || score_tail == 0) && D - score_tail == 512 &&
      L <= kMaxQueries && s.device == mx::Device::gpu && nax_available() &&
      kq_env_flag("KQ_SDPA_SPARSE_NAX", -1) != 0) {
    return mx::array(
        std::move(out_shape),
        dt,
        std::make_shared<KQSdpaSparseDecode>(
            s,
            scale,
            0,
            sinks.has_value(),
            false,
            sel_mask.has_value(),
            pool_scales.has_value(),
            score_tail,
            band,
            left_padding.has_value()),
        std::move(inputs));
  }
  return mx::array(
      std::move(out_shape),
      dt,
      std::make_shared<KQSdpaSparsePrefill>(
          s,
          scale,
          band,
          sinks.has_value(),
          sel_mask.has_value(),
          pool_scales.has_value(),
          score_tail,
          left_padding.has_value()),
      std::move(inputs));
}

#ifdef _METAL_

void KQuantQSABatchDenseAttend::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = static_cast<int>(bls_.size());
  const mx::array q = kq_x_aligned_gpu(inputs[0], s, "qsa_batch_dense q", 16);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  const int Hkv = inputs[1].shape(1);
  const mx::Dtype kv_dt = inputs[1].dtype();

  std::vector<mx::array> kbs;
  std::vector<mx::array> kts;
  std::vector<mx::array> vbs;
  std::vector<mx::array> vts;
  kbs.reserve(B);
  kts.reserve(B);
  vbs.reserve(B);
  vts.reserve(B);
  auto prep_seg = [&](const mx::array& a) -> mx::array {
    return a.size() == 0 ? a : kq_x_aligned_gpu(a, s, "qsa_batch_dense", 16);
  };
  int max_len = 0;
  for (int i = 0; i < B; i++) {
    kbs.push_back(prep_seg(inputs[1 + i]));
    kts.push_back(prep_seg(inputs[1 + B + i]));
    vbs.push_back(prep_seg(inputs[1 + 2 * B + i]));
    vts.push_back(prep_seg(inputs[1 + 3 * B + i]));
    max_len = std::max(max_len, lens_[i]);
  }

  const int G = H / Hkv;
  const char* gqa_min_env = kq_getenv("KQ_QSA_DENSE_GQA_MIN_LEN");
  const int gqa_min_len =
      gqa_min_env ? std::max(0, std::atoi(gqa_min_env)) : 384;
  if (G >= 2 && max_len >= gqa_min_len &&
      kq_env_flag("KQ_QSA_DENSE_GQA", 1) != 0) {
    int g_tile = 8;
    while (g_tile > 1 && (G % g_tile != 0)) {
      g_tile--;
    }
    const std::string gkname = "kq_qsa_batch_sparse_gqa_" +
        kq_type_string(q.dtype()) + "_" + kq_type_string(kv_dt);
    bool is_dense = true;
    mx::metal::MTLFCList fc = {
        {&is_dense, MTL::DataType::DataTypeBool, 450},
    };
    auto gkernel = kq_get_kernel(d, gkname, gkname + "_dense", fc);
    const size_t max_sg =
        std::max<size_t>(1, gkernel->maxTotalThreadsPerThreadgroup() / 32);
    while (g_tile > static_cast<int>(max_sg) || (G % g_tile != 0)) {
      g_tile--;
    }
    if (g_tile >= 2) {
      const int g_blocks = G / g_tile;
      const int base_tgs = B * Hkv * g_blocks * L;
      const int target_tgs = std::max(64, gpu_core_count() * 2);
      int splits = (target_tgs + base_tgs - 1) / std::max(1, base_tgs);
      splits = std::clamp(splits, 1, 16);
      const int max_by_rows = std::max(1, max_len / 64);
      splits = std::min(splits, max_by_rows);

      mx::array part_o(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1,
           splits > 1 ? D : 1},
          mx::float32,
          nullptr,
          {});
      mx::array part_max(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1},
          mx::float32,
          nullptr,
          {});
      mx::array part_sum(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1},
          mx::float32,
          nullptr,
          {});
      part_o.set_data(mx::allocator::malloc(part_o.nbytes()));
      part_max.set_data(mx::allocator::malloc(part_max.nbytes()));
      part_sum.set_data(mx::allocator::malloc(part_sum.nbytes()));

      auto& ce = mx::metal::get_command_encoder(s);
      ce.add_temporary(part_o);
      ce.add_temporary(part_max);
      ce.add_temporary(part_sum);

      struct {
        int B_chunk;
        int b0;
        int H;
        int Hkv;
        int G;
        int g_tile;
        int g_blocks;
        int L;
        int D;
        float scale;
        int causal;
        int n_pages;
        int page_rows;
        int tail_page;
        int splits;
        int bl[4];
        int len[4];
        int kb_cap[4];
        int kt_cap[4];
      } args{};
      args.H = H;
      args.Hkv = Hkv;
      args.G = G;
      args.g_tile = g_tile;
      args.g_blocks = g_blocks;
      args.L = L;
      args.D = D;
      args.scale = scale_;
      args.causal = causal_ ? 1 : 0;
      args.n_pages = 0;
      args.page_rows = 1;
      args.tail_page = 0;
      args.splits = splits;

      {
        auto cc = ce.start_concurrent();
        for (int b0 = 0; b0 < B; b0 += 4) {
          const int chunk = std::min(4, B - b0);
          args.B_chunk = chunk;
          args.b0 = b0;
          for (int j = 0; j < 4; j++) {
            const int bi = b0 + std::min(j, chunk - 1);
            args.bl[j] = bls_[bi];
            args.len[j] = lens_[bi];
            args.kb_cap[j] = kbs[bi].shape(2);
            args.kt_cap[j] = kts[bi].shape(2);
          }
          ce.set_compute_pipeline_state(gkernel);
          ce.set_input_array(q, 0);
          ce.set_output_array(out, 1);
          ce.set_bytes(args, 2);
          for (int j = 0; j < 4; j++) {
            const int bi = b0 + std::min(j, chunk - 1);
            ce.set_input_array(kbs[bi].size() > 0 ? kbs[bi] : q, 3 + j);
            ce.set_input_array(kts[bi].size() > 0 ? kts[bi] : q, 7 + j);
            ce.set_input_array(vbs[bi].size() > 0 ? vbs[bi] : q, 11 + j);
            ce.set_input_array(vts[bi].size() > 0 ? vts[bi] : q, 15 + j);
          }
          ce.set_input_array(q, 19);
          ce.set_output_array(part_o, 20);
          ce.set_output_array(part_max, 21);
          ce.set_output_array(part_sum, 22);
          ce.dispatch_threadgroups(
              MTL::Size(Hkv * g_blocks, chunk, L * splits),
              MTL::Size(32, g_tile, 1));
        }
      }
      if (splits > 1) {
        const std::string mkname =
            "kq_qsa_batch_sparse_merge_" + kq_type_string(q.dtype());
        auto mkernel = kq_get_kernel(d, mkname);
        ce.set_compute_pipeline_state(mkernel);
        ce.set_input_array(part_o, 0);
        ce.set_input_array(part_max, 1);
        ce.set_input_array(part_sum, 2);
        ce.set_output_array(out, 3);
        ce.set_bytes(H, 4);
        ce.set_bytes(L, 5);
        ce.set_bytes(D, 6);
        ce.set_bytes(splits, 7);
        ce.dispatch_threadgroups(MTL::Size(H, B, L), MTL::Size(32, 1, 1));
      }
      return;
    }
  }

  const std::string kname = "kq_qsa_batch_dense_" + kq_type_string(q.dtype()) +
      "_" + kq_type_string(kv_dt);
  auto kernel = kq_get_kernel(d, kname);
  const size_t max_sg =
      std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup() / 32);
  const size_t nsg = std::min<size_t>(8, max_sg);

  struct {
    int B_chunk;
    int b0;
    int H;
    int Hkv;
    int L;
    int D;
    float scale;
    int causal;
    int bl[4];
    int len[4];
    int kb_cap[4];
    int kt_cap[4];
  } args{};
  args.H = H;
  args.Hkv = Hkv;
  args.L = L;
  args.D = D;
  args.scale = scale_;
  args.causal = causal_ ? 1 : 0;

  auto& ce = mx::metal::get_command_encoder(s);
  auto cc = ce.start_concurrent();
  for (int b0 = 0; b0 < B; b0 += 4) {
    const int chunk = std::min(4, B - b0);
    args.B_chunk = chunk;
    args.b0 = b0;
    for (int j = 0; j < 4; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      args.bl[j] = bls_[bi];
      args.len[j] = lens_[bi];
      args.kb_cap[j] = kbs[bi].shape(2);
      args.kt_cap[j] = kts[bi].shape(2);
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(out, 1);
    ce.set_bytes(args, 2);
    for (int j = 0; j < 4; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      ce.set_input_array(kbs[bi].size() > 0 ? kbs[bi] : q, 3 + j);
      ce.set_input_array(kts[bi].size() > 0 ? kts[bi] : q, 7 + j);
      ce.set_input_array(vbs[bi].size() > 0 ? vbs[bi] : q, 11 + j);
      ce.set_input_array(vts[bi].size() > 0 ? vts[bi] : q, 15 + j);
    }
    ce.dispatch_threadgroups(MTL::Size(H, chunk, L), MTL::Size(32, nsg, 1));
  }
}

#else // !_METAL_

void KQuantQSABatchDenseAttend::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qsa_batch_dense_attend] GPU eval requires a Metal build.");
}

#endif // _METAL_

namespace {

template <typename T>
inline float qsa_read_f32(const mx::array& a, int64_t idx) {
  return static_cast<float>(a.data<T>()[idx]);
}

inline float qsa_elem_f32(const mx::array& a, int64_t flat) {
  const int64_t loc = elem_to_loc64(flat, a.shape(), a.strides());
  if (a.dtype() == mx::float32) {
    return qsa_read_f32<float>(a, loc);
  }
  if (a.dtype() == mx::bfloat16) {
    return qsa_read_f32<mx::bfloat16_t>(a, loc);
  }
  return qsa_read_f32<mx::float16_t>(a, loc);
}

inline void qsa_write_f32(mx::array& a, int64_t idx, float v) {
  if (a.dtype() == mx::float32) {
    a.data<float>()[idx] = v;
  } else if (a.dtype() == mx::bfloat16) {
    a.data<mx::bfloat16_t>()[idx] = static_cast<mx::bfloat16_t>(v);
  } else {
    a.data<mx::float16_t>()[idx] = static_cast<mx::float16_t>(v);
  }
}

} // namespace

void KQuantQSABatchDenseAttend::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const int B = static_cast<int>(bls_.size());
  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(out);
  std::vector<mx::array> ins_w;
  ins_w.reserve(inputs.size());
  for (const auto& in : inputs) {
    ins_w.push_back(mx::array::unsafe_weak_copy(in));
  }
  auto out_w = mx::array::unsafe_weak_copy(out);
  auto bls = bls_;
  auto lens = lens_;
  const float scale = scale_;
  const bool causal = causal_;
  encoder.dispatch([ins = std::move(ins_w),
                    out = std::move(out_w),
                    bls = std::move(bls),
                    lens = std::move(lens),
                    scale,
                    causal,
                    B]() mutable {
    const auto& q = ins[0];
    const int H = q.shape(1);
    const int L = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = ins[1].shape(1);
    const int G = H / Hkv;
    std::vector<float> acc(D);
    for (int b = 0; b < B; b++) {
      const auto& kb = ins[1 + b];
      const auto& kt = ins[1 + B + b];
      const auto& vb = ins[1 + 2 * B + b];
      const auto& vt = ins[1 + 3 * B + b];
      const int bl = bls[b];
      const int len = lens[b];
      const int kb_cap = kb.shape(2);
      const int kt_cap = kt.shape(2);
      for (int h = 0; h < H; h++) {
        const int kvh = h / G;
        for (int l = 0; l < L; l++) {
          const int key_end = causal ? (len - L + l + 1) : len;
          const int64_t q_base = ((int64_t(b) * H + h) * L + l) * D;
          float max_s = -std::numeric_limits<float>::infinity();
          float sum_e = 0.0f;
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (int row = 0; row < key_end; row++) {
            const bool in_b = row < bl;
            const auto& ksrc = in_b ? kb : kt;
            const auto& vsrc = in_b ? vb : vt;
            const int cap = in_b ? kb_cap : kt_cap;
            const int r = in_b ? row : (row - bl);
            const int64_t kv_base = (int64_t(kvh) * cap + r) * D;
            float score = 0.0f;
            for (int d = 0; d < D; d++) {
              score += scale * qsa_elem_f32(q, q_base + d) *
                  qsa_elem_f32(ksrc, kv_base + d);
            }
            const float new_max = std::max(max_s, score);
            const float factor =
                std::isinf(max_s) ? 0.0f : std::exp(max_s - new_max);
            const float e = std::exp(score - new_max);
            max_s = new_max;
            sum_e = sum_e * factor + e;
            for (int d = 0; d < D; d++) {
              acc[d] = acc[d] * factor + e * qsa_elem_f32(vsrc, kv_base + d);
            }
          }
          const float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
          for (int d = 0; d < D; d++) {
            qsa_write_f32(out, q_base + d, acc[d] * inv);
          }
        }
      }
    }
  });
}

mx::array qsa_batch_dense_attend(
    mx::array q,
    std::vector<mx::array> kbs,
    std::vector<mx::array> kts,
    std::vector<mx::array> vbs,
    std::vector<mx::array> vts,
    std::vector<int> bls,
    std::vector<int> lens,
    float scale,
    bool causal,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.qsa_batch_dense_attend]";
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + " q must be [B, H, L, D].");
  }
  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  if (B <= 0 || H <= 0 || L <= 0 || D <= 0 || D % 32 != 0 || D > 256) {
    throw std::invalid_argument(
        op + " q must have B>0, H>0, L>0, and D a multiple of 32 at most 256.");
  }
  if (static_cast<int>(kbs.size()) != B || static_cast<int>(kts.size()) != B ||
      static_cast<int>(vbs.size()) != B || static_cast<int>(vts.size()) != B ||
      static_cast<int>(bls.size()) != B || static_cast<int>(lens.size()) != B) {
    throw std::invalid_argument(
        op + " kbs, kts, vbs, vts, bls and lens must each have length B.");
  }
  const mx::Dtype kv_dt = kbs[0].dtype();
  if (kv_dt != mx::bfloat16 && kv_dt != mx::float16) {
    throw std::invalid_argument(
        op + " cache dtype must be bfloat16 or float16.");
  }
  if (q.dtype() != mx::float32 && q.dtype() != kv_dt) {
    throw std::invalid_argument(
        op + " q dtype must be float32 or match the cache dtype.");
  }
  if (kbs[0].ndim() != 4) {
    throw std::invalid_argument(
        op + " kb must be [1, Hkv, cap, D] in the cache dtype.");
  }
  const int Hkv = kbs[0].shape(1);
  if (Hkv <= 0 || H % Hkv != 0) {
    throw std::invalid_argument(op + " H must be a multiple of Hkv.");
  }
  for (int i = 0; i < B; i++) {
    auto check_seg = [&](const mx::array& a, const char* name) {
      if (a.ndim() != 4 || a.shape(0) != 1 || a.shape(1) != Hkv ||
          a.shape(3) != D || a.dtype() != kv_dt) {
        throw std::invalid_argument(
            op + " " + name + " must be [1, Hkv, cap, D] in the cache dtype.");
      }
    };
    check_seg(kbs[i], "kb");
    check_seg(kts[i], "kt");
    check_seg(vbs[i], "vb");
    check_seg(vts[i], "vt");
    if (kbs[i].shape(2) != vbs[i].shape(2) ||
        kts[i].shape(2) != vts[i].shape(2)) {
      throw std::invalid_argument(
          op + " kb/vb and kt/vt capacities must match per row.");
    }
    if (bls[i] < 0 || lens[i] < bls[i] || bls[i] > kbs[i].shape(2) ||
        (lens[i] - bls[i]) > kts[i].shape(2)) {
      throw std::invalid_argument(
          op + " bl and len must lie within kb and kt capacities.");
    }
  }
  auto out_shape = q.shape();
  auto out_dt = q.dtype();
  std::vector<mx::array> inputs;
  inputs.reserve(1 + 4 * B);
  inputs.push_back(std::move(q));
  for (auto& a : kbs) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : kts) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : vbs) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : vts) {
    inputs.push_back(std::move(a));
  }
  return mx::array(
      std::move(out_shape),
      out_dt,
      std::make_shared<KQuantQSABatchDenseAttend>(
          s, std::move(bls), std::move(lens), scale, causal),
      std::move(inputs));
}

#ifdef _METAL_

void KQuantQSABatchSparseAttend::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  const mx::array q = kq_x_aligned_gpu(inputs[0], s, "qsa_batch_sparse q", 16);
  const mx::array pages = inputs[1].size() == 0
      ? inputs[1]
      : kq_x_aligned_gpu(inputs[1], s, "qsa_batch_sparse pages", 4);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));

  const int B = static_cast<int>(bls_.size());
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  const int Hkv = inputs[2].shape(1);
  const mx::Dtype kv_dt = inputs[2].dtype();
  const int n_pages = pages.shape(2);

  std::vector<mx::array> kbs, kts, vbs, vts;
  kbs.reserve(B);
  kts.reserve(B);
  vbs.reserve(B);
  vts.reserve(B);
  auto prep_seg = [&](const mx::array& a) -> mx::array {
    return a.size() == 0 ? a : kq_x_aligned_gpu(a, s, "qsa_batch_sparse", 16);
  };
  for (int i = 0; i < B; i++) {
    kbs.push_back(prep_seg(inputs[2 + i]));
    kts.push_back(prep_seg(inputs[2 + B + i]));
    vbs.push_back(prep_seg(inputs[2 + 2 * B + i]));
    vts.push_back(prep_seg(inputs[2 + 3 * B + i]));
  }

  const int G = H / Hkv;
  if (G >= 16 && (G % 16 == 0) && (H % 16 == 0) && D == 256 &&
      q.dtype() == kv_dt && kq_is_nax_available() &&
      kq_env_flag("KQ_QSA_MQA_NAX", 1) != 0 &&
      static_cast<int64_t>(B) * (H / 16) * L >= 32) {
    const std::string nkname = "kq_qsa_sparse_mqa_nax_" + kq_type_string(kv_dt);
    auto nkernel = kq_get_kernel(d, nkname);
    if (nkernel->maxTotalThreadsPerThreadgroup() >= 256) {
      struct {
        int B_chunk;
        int b0;
        int H;
        int Hkv;
        int G;
        int L;
        int D;
        float scale;
        int causal;
        int n_pages;
        int page_rows;
        int tail_page;
        int pages_u32;
        int bl[4];
        int len[4];
        int kb_cap[4];
        int kt_cap[4];
      } args{};
      args.H = H;
      args.Hkv = Hkv;
      args.G = G;
      args.L = L;
      args.D = D;
      args.scale = scale_;
      args.causal = causal_ ? 1 : 0;
      args.n_pages = n_pages;
      args.page_rows = page_rows_;
      args.tail_page = tail_page_ ? 1 : 0;
      args.pages_u32 = pages.dtype() == mx::uint32 ? 1 : 0;

      auto& ce = mx::metal::get_command_encoder(s);
      auto cc = ce.start_concurrent();
      for (int b0 = 0; b0 < B; b0 += 4) {
        const int chunk = std::min(4, B - b0);
        args.B_chunk = chunk;
        args.b0 = b0;
        for (int j = 0; j < 4; j++) {
          const int bi = b0 + std::min(j, chunk - 1);
          args.bl[j] = bls_[bi];
          args.len[j] = lens_[bi];
          args.kb_cap[j] = kbs[bi].shape(2);
          args.kt_cap[j] = kts[bi].shape(2);
        }
        ce.set_compute_pipeline_state(nkernel);
        ce.set_input_array(q, 0);
        ce.set_output_array(out, 1);
        ce.set_bytes(args, 2);
        for (int j = 0; j < 4; j++) {
          const int bi = b0 + std::min(j, chunk - 1);
          ce.set_input_array(kbs[bi].size() > 0 ? kbs[bi] : q, 3 + j);
          ce.set_input_array(kts[bi].size() > 0 ? kts[bi] : q, 7 + j);
          ce.set_input_array(vbs[bi].size() > 0 ? vbs[bi] : q, 11 + j);
          ce.set_input_array(vts[bi].size() > 0 ? vts[bi] : q, 15 + j);
        }
        ce.set_input_array(pages.size() > 0 ? pages : q, 19);
        ce.dispatch_threadgroups(
            MTL::Size(H / 16, chunk, L), MTL::Size(32, 8, 1));
      }
      return;
    }
  }
  if (G >= 4) {
    int g_tile = 8;
    while (g_tile > 1 && (G % g_tile != 0)) {
      g_tile--;
    }
    const std::string gkname = "kq_qsa_batch_sparse_gqa_" +
        kq_type_string(q.dtype()) + "_" + kq_type_string(kv_dt);
    bool is_dense = false;
    mx::metal::MTLFCList fc = {
        {&is_dense, MTL::DataType::DataTypeBool, 450},
    };
    auto gkernel = kq_get_kernel(d, gkname, gkname + "_sparse", fc);
    const size_t max_sg =
        std::max<size_t>(1, gkernel->maxTotalThreadsPerThreadgroup() / 32);
    while (g_tile > static_cast<int>(max_sg) || (G % g_tile != 0)) {
      g_tile--;
    }
    if (g_tile >= 4) {
      const int g_blocks = G / g_tile;
      const int base_tgs = B * Hkv * g_blocks * L;
      const int target_tgs = std::max(64, gpu_core_count() * 2);
      int splits = (target_tgs + base_tgs - 1) / std::max(1, base_tgs);
      splits = std::clamp(splits, 1, 16);
      const int max_by_pages = std::max(1, (n_pages + 1) / 16);
      splits = std::min(splits, max_by_pages);

      mx::array part_o(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1,
           splits > 1 ? D : 1},
          mx::float32,
          nullptr,
          {});
      mx::array part_max(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1},
          mx::float32,
          nullptr,
          {});
      mx::array part_sum(
          {splits > 1 ? B : 1,
           splits > 1 ? H : 1,
           splits > 1 ? L : 1,
           splits > 1 ? splits : 1},
          mx::float32,
          nullptr,
          {});
      part_o.set_data(mx::allocator::malloc(part_o.nbytes()));
      part_max.set_data(mx::allocator::malloc(part_max.nbytes()));
      part_sum.set_data(mx::allocator::malloc(part_sum.nbytes()));

      auto& ce = mx::metal::get_command_encoder(s);
      ce.add_temporary(part_o);
      ce.add_temporary(part_max);
      ce.add_temporary(part_sum);

      struct {
        int B_chunk;
        int b0;
        int H;
        int Hkv;
        int G;
        int g_tile;
        int g_blocks;
        int L;
        int D;
        float scale;
        int causal;
        int n_pages;
        int page_rows;
        int tail_page;
        int splits;
        int bl[4];
        int len[4];
        int kb_cap[4];
        int kt_cap[4];
      } args{};
      args.H = H;
      args.Hkv = Hkv;
      args.G = G;
      args.g_tile = g_tile;
      args.g_blocks = g_blocks;
      args.L = L;
      args.D = D;
      args.scale = scale_;
      args.causal = causal_ ? 1 : 0;
      args.n_pages = n_pages;
      args.page_rows = page_rows_;
      args.tail_page = tail_page_ ? 1 : 0;
      args.splits = splits;

      {
        auto cc = ce.start_concurrent();
        for (int b0 = 0; b0 < B; b0 += 4) {
          const int chunk = std::min(4, B - b0);
          args.B_chunk = chunk;
          args.b0 = b0;
          for (int j = 0; j < 4; j++) {
            const int bi = b0 + std::min(j, chunk - 1);
            args.bl[j] = bls_[bi];
            args.len[j] = lens_[bi];
            args.kb_cap[j] = kbs[bi].shape(2);
            args.kt_cap[j] = kts[bi].shape(2);
          }
          ce.set_compute_pipeline_state(gkernel);
          ce.set_input_array(q, 0);
          ce.set_output_array(out, 1);
          ce.set_bytes(args, 2);
          for (int j = 0; j < 4; j++) {
            const int bi = b0 + std::min(j, chunk - 1);
            ce.set_input_array(kbs[bi].size() > 0 ? kbs[bi] : q, 3 + j);
            ce.set_input_array(kts[bi].size() > 0 ? kts[bi] : q, 7 + j);
            ce.set_input_array(vbs[bi].size() > 0 ? vbs[bi] : q, 11 + j);
            ce.set_input_array(vts[bi].size() > 0 ? vts[bi] : q, 15 + j);
          }
          ce.set_input_array(pages.size() > 0 ? pages : q, 19);
          ce.set_output_array(part_o, 20);
          ce.set_output_array(part_max, 21);
          ce.set_output_array(part_sum, 22);
          ce.dispatch_threadgroups(
              MTL::Size(Hkv * g_blocks, chunk, L * splits),
              MTL::Size(32, g_tile, 1));
        }
      }
      if (splits > 1) {
        const std::string mkname =
            "kq_qsa_batch_sparse_merge_" + kq_type_string(q.dtype());
        auto mkernel = kq_get_kernel(d, mkname);
        ce.set_compute_pipeline_state(mkernel);
        ce.set_input_array(part_o, 0);
        ce.set_input_array(part_max, 1);
        ce.set_input_array(part_sum, 2);
        ce.set_output_array(out, 3);
        ce.set_bytes(H, 4);
        ce.set_bytes(L, 5);
        ce.set_bytes(D, 6);
        ce.set_bytes(splits, 7);
        ce.dispatch_threadgroups(MTL::Size(H, B, L), MTL::Size(32, 1, 1));
      }
      return;
    }
  }

  const std::string kname = "kq_qsa_batch_sparse_" + kq_type_string(q.dtype()) +
      "_" + kq_type_string(kv_dt);
  auto kernel = kq_get_kernel(d, kname);
  const size_t max_sg =
      std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup() / 32);
  const size_t nsg = std::min<size_t>(8, max_sg);

  struct {
    int B_chunk;
    int b0;
    int H;
    int Hkv;
    int L;
    int D;
    float scale;
    int causal;
    int n_pages;
    int page_rows;
    int tail_page;
    int bl[4];
    int len[4];
    int kb_cap[4];
    int kt_cap[4];
  } args{};
  args.H = H;
  args.Hkv = Hkv;
  args.L = L;
  args.D = D;
  args.scale = scale_;
  args.causal = causal_ ? 1 : 0;
  args.n_pages = n_pages;
  args.page_rows = page_rows_;
  args.tail_page = tail_page_ ? 1 : 0;

  auto& ce = mx::metal::get_command_encoder(s);
  auto cc = ce.start_concurrent();
  for (int b0 = 0; b0 < B; b0 += 4) {
    const int chunk = std::min(4, B - b0);
    args.B_chunk = chunk;
    args.b0 = b0;
    for (int j = 0; j < 4; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      args.bl[j] = bls_[bi];
      args.len[j] = lens_[bi];
      args.kb_cap[j] = kbs[bi].shape(2);
      args.kt_cap[j] = kts[bi].shape(2);
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q, 0);
    ce.set_output_array(out, 1);
    ce.set_bytes(args, 2);
    for (int j = 0; j < 4; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      ce.set_input_array(kbs[bi].size() > 0 ? kbs[bi] : q, 3 + j);
      ce.set_input_array(kts[bi].size() > 0 ? kts[bi] : q, 7 + j);
      ce.set_input_array(vbs[bi].size() > 0 ? vbs[bi] : q, 11 + j);
      ce.set_input_array(vts[bi].size() > 0 ? vts[bi] : q, 15 + j);
    }
    ce.set_input_array(pages.size() > 0 ? pages : q, 19);
    ce.dispatch_threadgroups(MTL::Size(H, chunk, L), MTL::Size(32, nsg, 1));
  }
}

#else // !_METAL_

void KQuantQSABatchSparseAttend::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qsa_batch_sparse_attend] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantQSABatchSparseAttend::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const int B = static_cast<int>(bls_.size());
  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(out);
  std::vector<mx::array> ins_w;
  ins_w.reserve(inputs.size());
  for (const auto& in : inputs) {
    ins_w.push_back(mx::array::unsafe_weak_copy(in));
  }
  auto out_w = mx::array::unsafe_weak_copy(out);
  auto bls = bls_;
  auto lens = lens_;
  const float scale = scale_;
  const int pr = page_rows_;
  const bool tail_page = tail_page_;
  const bool causal = causal_;
  encoder.dispatch([ins = std::move(ins_w),
                    out = std::move(out_w),
                    bls = std::move(bls),
                    lens = std::move(lens),
                    scale,
                    pr,
                    tail_page,
                    causal,
                    B]() mutable {
    const auto& q = ins[0];
    const auto& pages = ins[1];
    const int H = q.shape(1);
    const int L = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = ins[2].shape(1);
    const int G = H / Hkv;
    const int n_pages = pages.shape(2);
    std::vector<float> acc(D);
    for (int b = 0; b < B; b++) {
      const auto& kb = ins[2 + b];
      const auto& kt = ins[2 + B + b];
      const auto& vb = ins[2 + 2 * B + b];
      const auto& vt = ins[2 + 3 * B + b];
      const int bl = bls[b];
      const int len = lens[b];
      const int kb_cap = kb.shape(2);
      const int kt_cap = kt.shape(2);
      for (int h = 0; h < H; h++) {
        const int kvh = h / G;
        for (int l = 0; l < L; l++) {
          const int key_end = causal ? (len - L + l + 1) : len;
          const int64_t q_base = ((int64_t(b) * H + h) * L + l) * D;
          const bool has_tail = tail_page && key_end > 0 && (key_end % pr != 0);
          const int tail_pg = key_end / pr;
          const int total_pages = n_pages + (has_tail ? 1 : 0);
          float max_s = -std::numeric_limits<float>::infinity();
          float sum_e = 0.0f;
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (int pi = 0; pi < total_pages; pi++) {
            int pg = tail_pg;
            if (pi < n_pages) {
              const int64_t pflat = (int64_t(b) * L + l) * n_pages + pi;
              const int64_t ploc =
                  elem_to_loc64(pflat, pages.shape(), pages.strides());
              pg = pages.dtype() == mx::uint32
                  ? static_cast<int>(pages.data<uint32_t>()[ploc])
                  : pages.data<int32_t>()[ploc];
            }
            if (pg < 0) {
              continue;
            }
            for (int r = 0; r < pr; r++) {
              const int64_t row = int64_t(pg) * pr + r;
              if (row >= key_end) {
                break;
              }
              const mx::array& ksrc = row < bl ? kb : kt;
              const mx::array& vsrc = row < bl ? vb : vt;
              const int64_t cap = row < bl ? kb_cap : kt_cap;
              const int64_t rr = row < bl ? row : (row - bl);
              const int64_t kv_base = (int64_t(kvh) * cap + rr) * D;
              float score = 0.0f;
              for (int d = 0; d < D; d++) {
                score += qsa_elem_f32(q, q_base + d) *
                    qsa_elem_f32(ksrc, kv_base + d);
              }
              score *= scale;
              const float new_max = std::max(max_s, score);
              const float factor =
                  sum_e > 0.0f ? std::exp(max_s - new_max) : 0.0f;
              const float e = std::exp(score - new_max);
              max_s = new_max;
              sum_e = sum_e * factor + e;
              for (int d = 0; d < D; d++) {
                acc[d] = acc[d] * factor + e * qsa_elem_f32(vsrc, kv_base + d);
              }
            }
          }
          const float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
          for (int d = 0; d < D; d++) {
            qsa_write_f32(out, q_base + d, acc[d] * inv);
          }
        }
      }
    }
  });
}

mx::array qsa_batch_sparse_attend(
    mx::array q,
    std::vector<mx::array> kbs,
    std::vector<mx::array> kts,
    std::vector<mx::array> vbs,
    std::vector<mx::array> vts,
    std::vector<int> bls,
    std::vector<int> lens,
    mx::array pages,
    float scale,
    int page_rows,
    bool tail_page,
    bool causal,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.qsa_batch_sparse_attend]";
  if (q.ndim() != 4) {
    throw std::invalid_argument(op + " q must be [B, H, L, D].");
  }
  const int B = q.shape(0);
  const int H = q.shape(1);
  const int L = q.shape(2);
  const int D = q.shape(3);
  if (B <= 0 || H <= 0 || L <= 0 || D <= 0 || D % 32 != 0 || D > 256) {
    throw std::invalid_argument(
        op + " q must have B>0, H>0, L>0, and D a multiple of 32 at most 256.");
  }
  if (page_rows <= 0) {
    throw std::invalid_argument(op + " page_rows must be positive.");
  }
  if (pages.ndim() != 3 || pages.shape(0) != B || pages.shape(1) != L ||
      (pages.dtype() != mx::int32 && pages.dtype() != mx::uint32)) {
    throw std::invalid_argument(
        op + " pages must be [B, L, n_pages] in int32 or uint32.");
  }
  if (static_cast<int>(kbs.size()) != B || static_cast<int>(kts.size()) != B ||
      static_cast<int>(vbs.size()) != B || static_cast<int>(vts.size()) != B ||
      static_cast<int>(bls.size()) != B || static_cast<int>(lens.size()) != B) {
    throw std::invalid_argument(
        op + " kbs, kts, vbs, vts, bls and lens must each have length B.");
  }
  const mx::Dtype kv_dt = kbs[0].dtype();
  if (kv_dt != mx::bfloat16 && kv_dt != mx::float16) {
    throw std::invalid_argument(
        op + " cache dtype must be bfloat16 or float16.");
  }
  if (q.dtype() != mx::float32 && q.dtype() != kv_dt) {
    throw std::invalid_argument(
        op + " q dtype must be float32 or match the cache dtype.");
  }
  if (kbs[0].ndim() != 4) {
    throw std::invalid_argument(
        op + " kb must be [1, Hkv, cap, D] in the cache dtype.");
  }
  const int Hkv = kbs[0].shape(1);
  if (Hkv <= 0 || H % Hkv != 0) {
    throw std::invalid_argument(op + " H must be a multiple of Hkv.");
  }
  for (int i = 0; i < B; i++) {
    auto check_seg = [&](const mx::array& a, const char* name) {
      if (a.ndim() != 4 || a.shape(0) != 1 || a.shape(1) != Hkv ||
          a.shape(3) != D || a.dtype() != kv_dt) {
        throw std::invalid_argument(
            op + " " + name + " must be [1, Hkv, cap, D] in the cache dtype.");
      }
    };
    check_seg(kbs[i], "kb");
    check_seg(kts[i], "kt");
    check_seg(vbs[i], "vb");
    check_seg(vts[i], "vt");
    if (kbs[i].shape(2) != vbs[i].shape(2) ||
        kts[i].shape(2) != vts[i].shape(2)) {
      throw std::invalid_argument(
          op + " kb/vb and kt/vt capacities must match per row.");
    }
    if (bls[i] < 0 || lens[i] < bls[i] || bls[i] > kbs[i].shape(2) ||
        (lens[i] - bls[i]) > kts[i].shape(2)) {
      throw std::invalid_argument(
          op + " bl and len must lie within kb and kt capacities.");
    }
  }
  auto out_shape = q.shape();
  auto out_dt = q.dtype();
  std::vector<mx::array> inputs;
  inputs.reserve(2 + 4 * B);
  inputs.push_back(std::move(q));
  inputs.push_back(std::move(pages));
  for (auto& a : kbs) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : kts) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : vbs) {
    inputs.push_back(std::move(a));
  }
  for (auto& a : vts) {
    inputs.push_back(std::move(a));
  }
  return mx::array(
      std::move(out_shape),
      out_dt,
      std::make_shared<KQuantQSABatchSparseAttend>(
          s,
          std::move(bls),
          std::move(lens),
          scale,
          page_rows,
          tail_page,
          causal),
      std::move(inputs));
}

} // namespace mlx_kquant

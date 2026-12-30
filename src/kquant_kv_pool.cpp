// Paged KV pool primitives: head-strided in-place append, zero-copy slab views,
// multi-stream gather/scatter, and multi-extent row copy / 0xFF audit fill.
// Every byte and element offset is computed in 64-bit integers so slabs past
// 2 GiB address cleanly. All ops provide CPU eval paths and host input guards.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kquant.h"
#include "kquant_internal.h"
#include "kquant_kv_pool_common.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h"
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

void kq_kv_append_strided_check_offset(int64_t offset, int64_t n, int64_t cap) {
  if (offset < 0 || n < 0 || n > cap || offset > cap - n) {
    throw std::invalid_argument(
        "[mlx_kquant.kv_append_strided] rows [offset, offset + x.shape[2]) "
        "must lie within buf.");
  }
}

void kq_kv_append_strided_check_strides(const mx::array& buf) {
  const int64_t H = buf.shape(1);
  const int64_t cap = buf.shape(2);
  const int64_t D = buf.shape(3);
  const auto& st = buf.strides();
  const int64_t head_stride = st[1];
  int64_t min_head_stride = 0;
  int64_t expected_b_stride = 0;
  if (st[3] != 1 || st[2] != D || mul_overflow_i64(cap, D, min_head_stride) ||
      head_stride < min_head_stride ||
      mul_overflow_i64(H, head_stride, expected_b_stride) ||
      st[0] != expected_b_stride) {
    throw std::invalid_argument(
        "[mlx_kquant.kv_append_strided] buf strides must be "
        "[H * head_stride, head_stride, width, 1] with "
        "head_stride >= cap * width.");
  }
  const int64_t item = static_cast<int64_t>(buf.itemsize());
  if (buf.offset() % item != 0) {
    throw std::invalid_argument(
        "[mlx_kquant.kv_append_strided] buf byte offset must be aligned to "
        "itemsize.");
  }
}

void validate_slabs_and_streams(
    const std::vector<mx::array>& slabs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const std::vector<KVStream>& streams,
    int pool_page_rows,
    const std::string& op) {
  const size_t n_extents = slabs.size();
  if (n_extents == 0 || n_extents > kKVPoolMaxExtents) {
    throw std::invalid_argument(op + " slabs must contain 1 to 16 extents.");
  }
  if (extent_pages.size() != n_extents) {
    throw std::invalid_argument(
        op + " extent_pages length must match slabs length.");
  }
  const size_t n_streams = streams.size();
  if (n_streams == 0) {
    throw std::invalid_argument(op + " streams must be non-empty.");
  }
  if (region_offsets.size() != n_extents * n_streams) {
    throw std::invalid_argument(
        op + " region_offsets length must equal len(slabs) * len(streams).");
  }
  for (size_t si = 0; si < n_streams; ++si) {
    validate_kv_stream(streams[si], pool_page_rows, op);
  }
  for (size_t e = 0; e < n_extents; ++e) {
    if (extent_pages[e] <= 0 || extent_pages[e] > kKVPoolMaxExtentPages) {
      throw std::invalid_argument(
          op + " extent_pages must be in [1, 1048576].");
    }
    const auto& sl = slabs[e];
    if (kq_has_layout(sl)) {
      kq_check_row_major(sl, op + " slab");
    }
    const int64_t slab_bytes = static_cast<int64_t>(sl.nbytes());
    for (size_t si = 0; si < n_streams; ++si) {
      const int64_t item = static_cast<int64_t>(mx::size_of(streams[si].dtype));
      const int64_t roff = region_offsets[e * n_streams + si];
      if (roff < 0 || roff % item != 0) {
        throw std::invalid_argument(
            op +
            " region_offset must be non-negative and aligned to stream "
            "itemsize.");
      }
      if (kq_has_layout(sl) && (sl.offset() % item != 0)) {
        throw std::invalid_argument(
            op + " slab byte offset must be aligned to stream itemsize.");
      }
      const int64_t rbytes =
          stream_region_bytes(extent_pages[e], pool_page_rows, streams[si], op);
      int64_t end_bytes = 0;
      if (add_overflow_i64(roff, rbytes, end_bytes) || end_bytes > slab_bytes) {
        throw std::invalid_argument(
            op + " stream region exceeds slab byte length.");
      }
    }
  }
}

void validate_pool_ref(const KVPoolRef& pool, const std::string& op) {
  validate_slabs_and_streams(
      pool.slabs,
      pool.extent_pages,
      pool.region_offsets,
      pool.streams,
      pool.pool_page_rows,
      op);
  if (pool.table.ndim() != 2 || pool.table.dtype() != mx::int32 ||
      pool.table.shape(0) <= 0 || pool.table.shape(1) <= 0) {
    throw std::invalid_argument(
        op + " table must be a non-empty 2-D int32 array [T, C].");
  }
  if (kq_has_layout(pool.table)) {
    kq_check_row_major(pool.table, op + " table");
  }
  if (pool.params.ndim() != 1 || pool.params.dtype() != mx::int32 ||
      pool.params.size() == 0) {
    throw std::invalid_argument(
        op + " params must be a non-empty 1-D int32 array.");
  }
  if (kq_has_layout(pool.params)) {
    kq_check_row_major(pool.params, op + " params");
  }
  const int64_t n_params = static_cast<int64_t>(pool.params.size());
  if (pool.row_slot < 0 || pool.row_slot >= n_params) {
    throw std::invalid_argument(op + " row_slot must index within params.");
  }
  if (pool.len_slot < -1 || pool.len_slot >= n_params) {
    throw std::invalid_argument(
        op + " len_slot must be -1 or index within params.");
  }
}

void check_slabs_at_eval(
    const std::vector<mx::array>& inputs,
    size_t n_extents,
    const std::vector<KVStream>& streams,
    const std::string& op) {
  for (size_t e = 0; e < n_extents; ++e) {
    const auto& sl = inputs[e];
    kq_check_row_major(sl, op + " slab");
    for (const auto& st : streams) {
      const int64_t item = static_cast<int64_t>(mx::size_of(st.dtype));
      if (sl.offset() % item != 0) {
        throw std::invalid_argument(
            op + " slab byte offset must be aligned to stream itemsize.");
      }
    }
  }
}

bool aliases_any_slab(
    const mx::array& a,
    const std::vector<mx::array>& slabs,
    size_t n_extents) {
  const void* p = a.buffer().ptr();
  if (p == nullptr) {
    return false;
  }
  for (size_t e = 0; e < n_extents; ++e) {
    if (slabs[e].buffer().ptr() == p) {
      return true;
    }
  }
  return false;
}

void validate_pid_host(
    int32_t pid,
    const std::vector<int64_t>& extent_pages,
    const std::string& op,
    const char* what) {
  if (pid < 0) {
    throw std::invalid_argument(
        op + " " + what + " must be mapped (got negative page id).");
  }
  const int32_t ext = pid >> kKVPoolSlotBits;
  const int32_t slot = pid & kKVPoolSlotMask;
  if (ext < 0 || static_cast<size_t>(ext) >= extent_pages.size() || slot < 0 ||
      static_cast<int64_t>(slot) >= extent_pages[ext]) {
    throw std::invalid_argument(
        op + " " + what + " (extent " + std::to_string(ext) + ", slot " +
        std::to_string(slot) + ") is out of bounds.");
  }
}

void validate_scatter_pages_host(
    const mx::array& table,
    const mx::array& params,
    int row_slot,
    int64_t start,
    int64_t count,
    int pool_page_rows,
    const std::vector<int64_t>& extent_pages,
    const std::string& op) {
  if (count <= 0 || !table.is_available() || !params.is_available()) {
    return;
  }
  const int64_t T = table.shape(0);
  const int64_t C = table.shape(1);
  const int64_t trow = static_cast<int64_t>(params.data<int32_t>()[row_slot]);
  if (trow < 0 || trow >= T) {
    throw std::invalid_argument(
        op + " params[row_slot] (" + std::to_string(trow) +
        ") is out of table row bounds.");
  }
  const int32_t* tp = table.data<int32_t>();
  const int64_t p0 = start / pool_page_rows;
  const int64_t p1 = (start + count - 1) / pool_page_rows;
  for (int64_t p = p0; p <= p1; ++p) {
    validate_pid_host(tp[trow * C + p], extent_pages, op, "target page");
  }
}

void validate_append_pages_host(
    const mx::array& table,
    const mx::array& params,
    int row_slot,
    int len_slot,
    int batch_size,
    int64_t count,
    int pool_page_rows,
    const std::vector<KVStream>& streams,
    const std::vector<int64_t>& extent_pages,
    const std::string& op) {
  if (!table.is_available() || !params.is_available()) {
    return;
  }
  const int64_t T = table.shape(0);
  const int64_t C = table.shape(1);
  const int64_t max_tokens = C * pool_page_rows;
  const int32_t* tp = table.data<int32_t>();
  const int32_t* pp = params.data<int32_t>();
  std::unordered_map<int32_t, std::vector<std::pair<int64_t, int64_t>>>
      written_spans;
  for (int b = 0; b < batch_size; ++b) {
    const int64_t trow = static_cast<int64_t>(pp[row_slot + b]);
    const int64_t start_tok = static_cast<int64_t>(pp[len_slot + b]);
    if (trow < 0 || start_tok < 0) {
      continue;
    }
    if (trow >= T) {
      throw std::invalid_argument(
          op + " params[row_slot + " + std::to_string(b) + "] (" +
          std::to_string(trow) + ") is out of table row bounds.");
    }
    if (start_tok > max_tokens || count > max_tokens - start_tok) {
      throw std::invalid_argument(
          op + " [params[len_slot + " + std::to_string(b) +
          "], +count) exceeds table capacity.");
    }
    for (const auto& st : streams) {
      if (start_tok % st.tokens_per_row != 0) {
        throw std::invalid_argument(
            op + " params[len_slot + " + std::to_string(b) +
            "] must be divisible by stream.tokens_per_row.");
      }
    }
    if (count <= 0) {
      continue;
    }
    const int64_t p0 = start_tok / pool_page_rows;
    const int64_t p1 = (start_tok + count - 1) / pool_page_rows;
    for (int64_t p = p0; p <= p1; ++p) {
      const int32_t pid = tp[trow * C + p];
      validate_pid_host(pid, extent_pages, op, "target page");
      const int64_t r0 =
          std::max(start_tok, p * pool_page_rows) - p * pool_page_rows;
      const int64_t r1 = std::min(start_tok + count, (p + 1) * pool_page_rows) -
          p * pool_page_rows;
      auto& spans = written_spans[pid];
      for (const auto& prev : spans) {
        if (!(r1 <= prev.first || prev.second <= r0)) {
          throw std::invalid_argument(
              op + " batch rows write overlapping rows of the same page.");
        }
      }
      spans.emplace_back(r0, r1);
    }
  }
}

void validate_moves_host(
    const mx::array& moves,
    const std::vector<int64_t>& extent_pages,
    int pool_page_rows,
    const std::string& op) {
  if (!moves.is_available() || moves.shape(0) == 0) {
    return;
  }
  const int64_t n = moves.shape(0);
  const int32_t* mp = moves.data<int32_t>();
  const bool contig = moves.flags().row_contiguous;
  auto at = [&](int64_t idx) -> int32_t {
    return contig ? mp[idx]
                  : mp[elem_to_loc64(idx, moves.shape(), moves.strides())];
  };
  std::unordered_set<int32_t> srcs;
  std::unordered_set<int32_t> dsts;
  srcs.reserve(static_cast<size_t>(n));
  dsts.reserve(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const int32_t src_pid = at(i * 3 + 0);
    const int32_t dst_pid = at(i * 3 + 1);
    const int32_t rows = at(i * 3 + 2);
    validate_pid_host(src_pid, extent_pages, op, "moves src_page");
    validate_pid_host(dst_pid, extent_pages, op, "moves dst_page");
    if (rows < 0 || rows > pool_page_rows) {
      throw std::invalid_argument(
          op + " moves rows must lie in [0, pool_page_rows].");
    }
    if (rows > 0 && src_pid != dst_pid) {
      if (!dsts.insert(dst_pid).second) {
        throw std::invalid_argument(op + " moves has duplicate dst_page.");
      }
      srcs.insert(src_pid);
    }
  }
  for (int32_t d : dsts) {
    if (srcs.count(d) != 0) {
      throw std::invalid_argument(
          op + " moves has overlapping src_page and dst_page.");
    }
  }
}

void validate_ranges_host(
    const mx::array& ranges,
    const std::vector<int64_t>& extent_pages,
    const std::vector<KVStream>& streams,
    int pool_page_rows,
    const std::string& op) {
  if (!ranges.is_available() || ranges.shape(0) == 0) {
    return;
  }
  const int64_t n = ranges.shape(0);
  const int32_t* rp = ranges.data<int32_t>();
  const bool contig = ranges.flags().row_contiguous;
  auto at = [&](int64_t idx) -> int32_t {
    return contig ? rp[idx]
                  : rp[elem_to_loc64(idx, ranges.shape(), ranges.strides())];
  };
  for (int64_t i = 0; i < n; ++i) {
    const int32_t pid = at(i * 3 + 0);
    const int32_t first_row = at(i * 3 + 1);
    const int32_t rows = at(i * 3 + 2);
    validate_pid_host(pid, extent_pages, op, "ranges page");
    if (first_row < 0 || rows < 0 || first_row > pool_page_rows ||
        rows > pool_page_rows - first_row) {
      throw std::invalid_argument(
          op +
          " ranges [first_row, first_row + rows) must lie within "
          "[0, pool_page_rows].");
    }
    for (const auto& st : streams) {
      if (first_row % st.tokens_per_row != 0 || rows % st.tokens_per_row != 0) {
        throw std::invalid_argument(
            op +
            " ranges first_row and rows must be divisible by "
            "stream.tokens_per_row.");
      }
    }
  }
}

#ifdef _METAL_
MTL::Size clamp_tg_3d(size_t gx, size_t gy, size_t max_tg) {
  const size_t limit = std::max<size_t>(1, max_tg);
  const size_t tx = std::min<size_t>(gx, std::min<size_t>(64, limit));
  const size_t ty = std::min<size_t>(
      gy, std::max<size_t>(1, limit / std::max<size_t>(1, tx)));
  return MTL::Size(tx, ty, 1);
}
#endif

} // namespace

// ============================================================================
// KQuantKVAppendStrided
// ============================================================================

#ifdef _METAL_

void KQuantKVAppendStrided::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& out = outputs[0];
  const auto& buf = inputs[0];
  const auto& x_in = inputs[1];
  kq_kv_append_strided_check_strides(buf);
  const int64_t offset = param_slot_ >= 0
      ? static_cast<int64_t>(kq_param_value(inputs[2], param_slot_))
      : offset_;
  kq_kv_append_strided_check_offset(offset, x_in.shape(2), out.shape(2));
  // 1-arg copy_shared_buffer preserves buf's exact offset, strides, flags, and
  // data_size. Never use the 5-arg overload here.
  out.copy_shared_buffer(buf);
  if (x_in.size() == 0) {
    return;
  }
  mx::array x = x_in;
  if (x.buffer().ptr() == out.buffer().ptr()) {
    x = kq_dense_copy_gpu(x, s);
  }
  // Must match KqKvAppendStridedArgs in kq_kv_pool.h.
  struct Args {
    int shape[4];
    int64_t x_strides[4];
    int64_t head_stride;
    int64_t offset;
    int64_t size;
  };
  Args args{};
  for (int i = 0; i < 4; ++i) {
    args.shape[i] = x.shape(i);
    args.x_strides[i] = x.strides()[i];
  }
  args.head_stride = buf.strides()[1];
  args.offset = offset;
  args.size = static_cast<int64_t>(x.size());

  auto& d = mx::metal::device(s.device);
  auto kernel =
      kq_get_kernel(d, "kq_kv_append_strided_" + std::to_string(x.itemsize()));
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_output_array(out, 1);
  ce.set_bytes(args, 2);
  if (param_slot_ >= 0) {
    kq_param_site(
        2,
        static_cast<int>(offsetof(Args, offset)),
        param_slot_,
        1,
        0,
        0,
        out.shape(2) - x.shape(2));
  }
  const size_t max_tg =
      std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup());
  const size_t tg = std::min<size_t>(x.size() < 256 ? x.size() : 256, max_tg);
  ce.dispatch_threads(MTL::Size(x.size(), 1, 1), MTL::Size(tg, 1, 1));
}

#else // !_METAL_

void KQuantKVAppendStrided::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_append_strided] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVAppendStrided::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& buf = inputs[0];
  const auto& x = inputs[1];
  auto& out = outputs[0];
  kq_kv_append_strided_check_strides(buf);
  const int64_t offset = param_slot_ >= 0
      ? static_cast<int64_t>(kq_param_value(inputs[2], param_slot_))
      : offset_;
  kq_kv_append_strided_check_offset(offset, x.shape(2), out.shape(2));
  out.copy_shared_buffer(buf);
  if (x.size() == 0) {
    return;
  }
  const int64_t head_stride = buf.strides()[1];
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(inputs[0]);
  encoder.set_input_array(inputs[1]);
  encoder.set_output_array(out);
  encoder.dispatch([x = mx::array::unsafe_weak_copy(inputs[1]),
                    out = mx::array::unsafe_weak_copy(out),
                    head_stride,
                    offset]() mutable {
    const size_t item = out.itemsize();
    const int64_t item_i64 = static_cast<int64_t>(item);
    char* op = out.data<char>();
    const int64_t H = x.shape(1);
    const int64_t n = x.shape(2);
    const int64_t D = x.shape(3);
    const int64_t total = static_cast<int64_t>(x.size());
    const bool aliased = x.buffer().ptr() == out.buffer().ptr();
    std::vector<char> x_copy;
    if (aliased) {
      x_copy.resize(static_cast<size_t>(total) * item);
      const char* xp_raw = x.data<char>();
      if (x.flags().row_contiguous) {
        std::memcpy(x_copy.data(), xp_raw, x_copy.size());
      } else {
        for (int64_t i = 0; i < total; ++i) {
          const int64_t loc = elem_to_loc64(i, x.shape(), x.strides());
          std::memcpy(
              x_copy.data() + i * item_i64, xp_raw + loc * item_i64, item);
        }
      }
    }
    const char* xp = aliased ? x_copy.data() : x.data<char>();
    for (int64_t i = 0; i < total; ++i) {
      int64_t rem = i;
      const int64_t d = rem % D;
      rem /= D;
      const int64_t t = rem % n;
      rem /= n;
      const int64_t h = rem % H;
      const int64_t b = rem / H;
      const int64_t dst = (b * H + h) * head_stride + (offset + t) * D + d;
      const int64_t src_loc =
          aliased ? i : elem_to_loc64(i, x.shape(), x.strides());
      std::memcpy(op + dst * item_i64, xp + src_loc * item_i64, item);
    }
  });
}

mx::array kv_append_strided(
    mx::array buf,
    mx::array x,
    int64_t offset,
    mx::StreamOrDevice s_,
    const std::optional<mx::array>& params,
    int offset_slot) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_append_strided]";
  if (params &&
      (params->dtype() != mx::int32 || params->ndim() != 1 || offset_slot < 0 ||
       offset_slot >= static_cast<int>(params->size()))) {
    throw std::invalid_argument(
        op + " params must be an int32 vector holding offset_slot.");
  }
  if (params && !params->is_available()) {
    throw std::invalid_argument(op + " params must be evaluated.");
  }
  if (buf.ndim() != 4 || x.ndim() != 4) {
    throw std::invalid_argument(
        op + " buf and x must both be [B, H, rows, D].");
  }
  if (buf.dtype() != x.dtype()) {
    throw std::invalid_argument(op + " x must have the dtype of buf.");
  }
  if (!kv_itemsize_ok(buf.itemsize())) {
    throw std::invalid_argument(op + " dtype must be 1, 2 or 4 bytes wide.");
  }
  if (buf.shape(0) != x.shape(0) || buf.shape(1) != x.shape(1) ||
      buf.shape(3) != x.shape(3)) {
    throw std::invalid_argument(op + " x must match buf in axes 0, 1 and 3.");
  }
  kq_kv_append_strided_check_offset(offset, x.shape(2), buf.shape(2));
  if (x.size() > UINT32_MAX) {
    throw std::invalid_argument(
        op + " x must have at most 4294967295 elements.");
  }
  if (kq_has_layout(buf)) {
    kq_kv_append_strided_check_strides(buf);
  }
  auto shape = buf.shape();
  auto dtype = buf.dtype();
  std::vector<mx::array> inputs = {std::move(buf), std::move(x)};
  if (params) {
    inputs.push_back(*params);
  }
  return mx::array(
      std::move(shape),
      dtype,
      std::make_shared<KQuantKVAppendStrided>(
          s, offset, params ? offset_slot : -1),
      std::move(inputs));
}

// ============================================================================
// KQuantKVPoolView
// ============================================================================

void KQuantKVPoolView::eval_view(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) const {
  const std::string op = "[mlx_kquant.kv_pool_view]";
  const auto& slab = inputs[0];
  auto& out = outputs[0];
  kq_check_row_major(slab, op + " slab");
  const int64_t item = static_cast<int64_t>(out.itemsize());
  if (slab.offset() % item != 0) {
    throw std::invalid_argument(
        op + " slab byte offset must be aligned to stream itemsize.");
  }
  const int64_t rbytes =
      stream_region_bytes(extent_pages_, pool_page_rows_, kv_stream_, op);
  int64_t end_bytes = 0;
  if (add_overflow_i64(region_offset_, rbytes, end_bytes) ||
      end_bytes > static_cast<int64_t>(slab.nbytes())) {
    throw std::invalid_argument(
        op + " stream region exceeds slab byte length.");
  }
  const int64_t H = kv_stream_.heads;
  const int64_t W = kv_stream_.width;
  const int64_t extent_rows =
      extent_pages_ * (pool_page_rows_ / kv_stream_.tokens_per_row);
  const int64_t head_stride = extent_rows * W;
  const mx::Strides strides = {H * head_stride, head_stride, W, 1};
  const auto& shape = out.shape();

  mx::array::Flags flags{true, true, true};
  if (rows_ > 0) {
    bool row_c = true;
    int64_t expected = 1;
    for (int i = 3; i >= 0; --i) {
      if (shape[i] > 1) {
        if (strides[i] != expected) {
          row_c = false;
          break;
        }
        expected *= shape[i];
      }
    }
    bool col_c = true;
    expected = 1;
    for (int i = 0; i < 4; ++i) {
      if (shape[i] > 1) {
        if (strides[i] != expected) {
          col_c = false;
          break;
        }
        expected *= shape[i];
      }
    }
    flags = {row_c || col_c, row_c, col_c};
  }
  const size_t data_size =
      rows_ == 0 ? 0 : static_cast<size_t>((H - 1) * head_stride + rows_ * W);
  const int64_t elem_offset = (region_offset_ / item) + row0_ * W;
  out.copy_shared_buffer(slab, strides, flags, data_size, elem_offset);
}

void KQuantKVPoolView::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  eval_view(inputs, outputs);
}

void KQuantKVPoolView::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  eval_view(inputs, outputs);
}

bool KQuantKVPoolView::is_equivalent(const mx::Primitive& other) const {
  const auto* o = dynamic_cast<const KQuantKVPoolView*>(&other);
  if (o == nullptr) {
    return false;
  }
  return extent_pages_ == o->extent_pages_ &&
      pool_page_rows_ == o->pool_page_rows_ &&
      kv_stream_.heads == o->kv_stream_.heads &&
      kv_stream_.width == o->kv_stream_.width &&
      kv_stream_.tokens_per_row == o->kv_stream_.tokens_per_row &&
      kv_stream_.dtype == o->kv_stream_.dtype &&
      region_offset_ == o->region_offset_ && row0_ == o->row0_ &&
      rows_ == o->rows_;
}

mx::array kv_pool_view(
    mx::array slab,
    int64_t extent_pages,
    int pool_page_rows,
    const KVStream& kv_stream,
    int64_t region_offset,
    int64_t row0,
    int64_t rows,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_view]";
  validate_kv_stream(kv_stream, pool_page_rows, op);
  if (extent_pages <= 0 || extent_pages > kKVPoolMaxExtentPages) {
    throw std::invalid_argument(op + " extent_pages must be in [1, 1048576].");
  }
  const int64_t stream_page_rows = pool_page_rows / kv_stream.tokens_per_row;
  int64_t extent_rows = 0;
  if (mul_overflow_i64(extent_pages, stream_page_rows, extent_rows)) {
    throw std::invalid_argument(op + " extent_rows overflows int64.");
  }
  if (row0 < 0 || rows < 0 || rows > std::numeric_limits<int32_t>::max() ||
      row0 > extent_rows || rows > extent_rows - row0) {
    throw std::invalid_argument(
        op + " [row0, row0 + rows) must lie within extent_rows.");
  }
  const int64_t item = static_cast<int64_t>(mx::size_of(kv_stream.dtype));
  if (region_offset < 0 || region_offset % item != 0) {
    throw std::invalid_argument(
        op +
        " region_offset must be non-negative and aligned to stream itemsize.");
  }
  const int64_t rbytes =
      stream_region_bytes(extent_pages, pool_page_rows, kv_stream, op);
  int64_t end_bytes = 0;
  if (add_overflow_i64(region_offset, rbytes, end_bytes) ||
      end_bytes > static_cast<int64_t>(slab.nbytes())) {
    throw std::invalid_argument(
        op + " stream region exceeds slab byte length.");
  }
  if (kq_has_layout(slab)) {
    kq_check_row_major(slab, op + " slab");
    if (slab.offset() % item != 0) {
      throw std::invalid_argument(
          op + " slab byte offset must be aligned to stream itemsize.");
    }
  }
  mx::Shape out_shape = {
      1, kv_stream.heads, static_cast<int>(rows), kv_stream.width};
  return mx::array(
      std::move(out_shape),
      kv_stream.dtype,
      std::make_shared<KQuantKVPoolView>(
          s,
          extent_pages,
          pool_page_rows,
          kv_stream,
          region_offset,
          row0,
          rows),
      {std::move(slab)});
}

// ============================================================================
// KQuantKVPoolGather
// ============================================================================

#ifdef _METAL_

void KQuantKVPoolGather::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_gather]";
  auto& s = stream();
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");

  for (size_t si = 0; si < n_streams; ++si) {
    outputs[si].set_data(mx::allocator::malloc(outputs[si].nbytes()));
  }
  if (count_ == 0) {
    return;
  }

  struct Args {
    int64_t region_offsets[16];
    int64_t extent_rows[16];
    int64_t extent_pages[16];
    int64_t start_row;
    int64_t count_rows;
    int32_t n_extents;
    int32_t table_rows;
    int32_t table_cols;
    int32_t row_slot;
    int32_t heads;
    int32_t width;
    int32_t stream_page_rows;
    int32_t _pad;
  };

  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);
  auto cc = ce.start_concurrent();
  for (size_t si = 0; si < n_streams; ++si) {
    const auto& st = streams_[si];
    const int64_t tpr = st.tokens_per_row;
    const int64_t spr = pool_page_rows_ / tpr;
    const int64_t count_rows = count_ / tpr;
    Args args{};
    for (size_t e = 0; e < 16; ++e) {
      const size_t ei = std::min(e, n_extents - 1);
      args.region_offsets[e] = region_offsets_[ei * n_streams + si];
      args.extent_rows[e] = extent_pages_[ei] * spr;
      args.extent_pages[e] = extent_pages_[ei];
    }
    args.start_row = start_ / tpr;
    args.count_rows = count_rows;
    args.n_extents = static_cast<int32_t>(n_extents);
    args.table_rows = table.shape(0);
    args.table_cols = table.shape(1);
    args.row_slot = row_slot_;
    args.heads = st.heads;
    args.width = st.width;
    args.stream_page_rows = static_cast<int32_t>(spr);

    auto kernel = kq_get_kernel(
        d, "kq_kv_pool_gather_" + std::to_string(mx::size_of(st.dtype)));
    ce.set_compute_pipeline_state(kernel);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[std::min(e, n_extents - 1)], static_cast<int>(e));
    }
    ce.set_input_array(table, 16);
    ce.set_input_array(params, 17);
    ce.set_output_array(outputs[si], 18);
    ce.set_bytes(args, 19);
    const MTL::Size tg = clamp_tg_3d(
        static_cast<size_t>(st.width),
        static_cast<size_t>(count_rows),
        kernel->maxTotalThreadsPerThreadgroup());
    ce.dispatch_threads(
        MTL::Size(
            static_cast<size_t>(st.width),
            static_cast<size_t>(count_rows),
            static_cast<size_t>(st.heads)),
        tg);
  }
}

#else // !_METAL_

void KQuantKVPoolGather::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_gather] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVPoolGather::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_gather]";
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");

  for (size_t si = 0; si < n_streams; ++si) {
    outputs[si].set_data(mx::allocator::malloc(outputs[si].nbytes()));
  }
  if (count_ == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[e]));
  }
  std::vector<mx::array> outs_w;
  outs_w.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[si]));
  }
  auto table_w = mx::array::unsafe_weak_copy(table);
  auto params_w = mx::array::unsafe_weak_copy(params);
  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  auto streams = streams_;
  const int pool_page_rows = pool_page_rows_;
  const int row_slot = row_slot_;
  const int64_t start = start_;
  const int64_t count = count_;

  encoder.dispatch([slabs_w = std::move(slabs_w),
                    outs_w = std::move(outs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    streams = std::move(streams),
                    pool_page_rows,
                    row_slot,
                    start,
                    count]() mutable {
    const size_t n_extents_c = slabs_w.size();
    const size_t n_streams_c = streams.size();
    const int64_t T = table.shape(0);
    const int64_t C = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    const int64_t trow = static_cast<int64_t>(pp[row_slot]);
    std::vector<const char*> slab_ptrs(n_extents_c);
    for (size_t e = 0; e < n_extents_c; ++e) {
      slab_ptrs[e] = slabs_w[e].data<char>();
    }
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const int64_t tpr = st.tokens_per_row;
      const int64_t spr = pool_page_rows / tpr;
      const int64_t start_row = start / tpr;
      const int64_t count_rows = count / tpr;
      const int64_t row_bytes = static_cast<int64_t>(st.width) *
          static_cast<int64_t>(mx::size_of(st.dtype));
      char* op_ptr = outs_w[si].data<char>();
      for (int64_t h = 0; h < st.heads; ++h) {
        for (int64_t r = 0; r < count_rows; ++r) {
          char* dst = op_ptr + (h * count_rows + r) * row_bytes;
          const int64_t logical_row = start_row + r;
          const int64_t page_idx = logical_row / spr;
          const int64_t row_in_page = logical_row - page_idx * spr;
          if (trow < 0 || trow >= T || page_idx < 0 || page_idx >= C) {
            std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
            continue;
          }
          const int32_t pid = tp[trow * C + page_idx];
          if (pid < 0) {
            std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
            continue;
          }
          const int32_t ext = pid >> kKVPoolSlotBits;
          const int32_t slot = pid & kKVPoolSlotMask;
          if (ext < 0 || static_cast<size_t>(ext) >= n_extents_c || slot < 0 ||
              static_cast<int64_t>(slot) >= extent_pages[ext]) {
            std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
            continue;
          }
          const int64_t extent_rows = extent_pages[ext] * spr;
          const int64_t phys_row =
              static_cast<int64_t>(slot) * spr + row_in_page;
          const int64_t src_off = region_offsets[ext * n_streams_c + si] +
              (h * extent_rows + phys_row) * row_bytes;
          std::memcpy(
              dst, slab_ptrs[ext] + src_off, static_cast<size_t>(row_bytes));
        }
      }
    }
  });
}

std::vector<mx::array> kv_pool_gather(
    const KVPoolRef& pool,
    int64_t start,
    int64_t count,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_gather]";
  validate_pool_ref(pool, op);
  const int64_t max_tokens =
      static_cast<int64_t>(pool.table.shape(1)) * pool.pool_page_rows;
  if (start < 0 || count < 0 || start > max_tokens ||
      count > max_tokens - start) {
    throw std::invalid_argument(
        op + " [start, start + count) must lie within table capacity.");
  }
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(pool.streams.size());
  out_dtypes.reserve(pool.streams.size());
  for (const auto& st : pool.streams) {
    if (start % st.tokens_per_row != 0 || count % st.tokens_per_row != 0) {
      throw std::invalid_argument(
          op + " start and count must be divisible by stream.tokens_per_row.");
    }
    const int64_t count_rows = count / st.tokens_per_row;
    if (count_rows > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument(op + " output row count overflows int32.");
    }
    out_shapes.push_back({1, st.heads, static_cast<int>(count_rows), st.width});
    out_dtypes.push_back(st.dtype);
  }
  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 2);
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolGather>(
          s,
          pool.extent_pages,
          pool.region_offsets,
          pool.streams,
          pool.pool_page_rows,
          pool.row_slot,
          start,
          count),
      std::move(inputs));
}

// ============================================================================
// KQuantKVPoolGatherRows
// ============================================================================

#ifdef _METAL_

void KQuantKVPoolGatherRows::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_gather_rows]";
  auto& s = stream();
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  const auto& indices = inputs[n_extents + 2];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");
  if (indices.offset() % 4 != 0) {
    throw std::invalid_argument(
        op + " indices byte offset must be 4-byte aligned.");
  }

  for (size_t si = 0; si < n_streams; ++si) {
    outputs[si].set_data(mx::allocator::malloc(outputs[si].nbytes()));
  }
  const int64_t batch_size = indices.ndim() == 1 ? 1 : indices.shape(0);
  const int64_t count_rows =
      indices.ndim() == 1 ? indices.shape(0) : indices.shape(1);
  if (count_rows == 0) {
    return;
  }
  const int64_t idx_stride_b = indices.ndim() == 1 ? 0 : indices.strides()[0];
  const int64_t idx_stride_n =
      indices.ndim() == 1 ? indices.strides()[0] : indices.strides()[1];
  const int32_t indices_u32 = indices.dtype() == mx::uint32 ? 1 : 0;

  struct Args {
    int64_t region_offsets[16];
    int64_t extent_rows[16];
    int64_t extent_pages[16];
    int64_t idx_stride_b;
    int64_t idx_stride_n;
    int64_t count_rows;
    int32_t batch_size;
    int32_t n_extents;
    int32_t table_rows;
    int32_t table_cols;
    int32_t row_slot;
    int32_t len_slot;
    int32_t heads;
    int32_t width;
    int32_t stream_page_rows;
    int32_t tokens_per_row;
    int32_t indices_u32;
    int32_t _pad;
  };

  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);
  auto cc = ce.start_concurrent();
  for (size_t si = 0; si < n_streams; ++si) {
    const auto& st = streams_[si];
    const int64_t tpr = st.tokens_per_row;
    const int64_t spr = pool_page_rows_ / tpr;
    const int64_t bh_total = batch_size * st.heads;
    if (static_cast<int64_t>(st.width) > UINT32_MAX ||
        count_rows > UINT32_MAX || bh_total > UINT32_MAX) {
      throw std::invalid_argument(op + " dispatch grid exceeds limit.");
    }
    Args args{};
    for (size_t e = 0; e < 16; ++e) {
      const size_t ei = std::min(e, n_extents - 1);
      args.region_offsets[e] = region_offsets_[ei * n_streams + si];
      args.extent_rows[e] = extent_pages_[ei] * spr;
      args.extent_pages[e] = extent_pages_[ei];
    }
    args.idx_stride_b = idx_stride_b;
    args.idx_stride_n = idx_stride_n;
    args.count_rows = count_rows;
    args.batch_size = static_cast<int32_t>(batch_size);
    args.n_extents = static_cast<int32_t>(n_extents);
    args.table_rows = table.shape(0);
    args.table_cols = table.shape(1);
    args.row_slot = row_slot_;
    args.len_slot = len_slot_;
    args.heads = st.heads;
    args.width = st.width;
    args.stream_page_rows = static_cast<int32_t>(spr);
    args.tokens_per_row = st.tokens_per_row;
    args.indices_u32 = indices_u32;

    auto kernel = kq_get_kernel(
        d, "kq_kv_pool_gather_rows_" + std::to_string(mx::size_of(st.dtype)));
    ce.set_compute_pipeline_state(kernel);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_input_array(
          inputs[std::min(e, n_extents - 1)], static_cast<int>(e));
    }
    ce.set_input_array(table, 16);
    ce.set_input_array(params, 17);
    ce.set_input_array(indices, 18);
    ce.set_output_array(outputs[si], 19);
    ce.set_bytes(args, 20);
    const MTL::Size tg = clamp_tg_3d(
        static_cast<size_t>(st.width),
        static_cast<size_t>(count_rows),
        kernel->maxTotalThreadsPerThreadgroup());
    ce.dispatch_threads(
        MTL::Size(
            static_cast<size_t>(st.width),
            static_cast<size_t>(count_rows),
            static_cast<size_t>(bh_total)),
        tg);
  }
}

#else // !_METAL_

void KQuantKVPoolGatherRows::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_gather_rows] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVPoolGatherRows::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_gather_rows]";
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  const auto& indices = inputs[n_extents + 2];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");
  if (indices.offset() % 4 != 0) {
    throw std::invalid_argument(
        op + " indices byte offset must be 4-byte aligned.");
  }

  for (size_t si = 0; si < n_streams; ++si) {
    outputs[si].set_data(mx::allocator::malloc(outputs[si].nbytes()));
  }
  const int64_t batch_size = indices.ndim() == 1 ? 1 : indices.shape(0);
  const int64_t count_rows =
      indices.ndim() == 1 ? indices.shape(0) : indices.shape(1);
  if (count_rows == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> slabs_w;
  slabs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    slabs_w.push_back(mx::array::unsafe_weak_copy(inputs[e]));
  }
  std::vector<mx::array> outs_w;
  outs_w.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[si]));
  }
  auto table_w = mx::array::unsafe_weak_copy(table);
  auto params_w = mx::array::unsafe_weak_copy(params);
  auto indices_w = mx::array::unsafe_weak_copy(indices);
  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  auto streams = streams_;
  const int pool_page_rows = pool_page_rows_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;

  encoder.dispatch([slabs_w = std::move(slabs_w),
                    outs_w = std::move(outs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    indices = std::move(indices_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    streams = std::move(streams),
                    pool_page_rows,
                    row_slot,
                    len_slot,
                    batch_size,
                    count_rows]() mutable {
    const size_t n_extents_c = slabs_w.size();
    const size_t n_streams_c = streams.size();
    const int64_t T = table.shape(0);
    const int64_t C = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    const uint32_t* ip = indices.data<uint32_t>();
    const bool indices_u32 = indices.dtype() == mx::uint32;
    const int64_t idx_stride_b = indices.ndim() == 1 ? 0 : indices.strides()[0];
    const int64_t idx_stride_n =
        indices.ndim() == 1 ? indices.strides()[0] : indices.strides()[1];
    std::vector<const char*> slab_ptrs(n_extents_c);
    for (size_t e = 0; e < n_extents_c; ++e) {
      slab_ptrs[e] = slabs_w[e].data<char>();
    }
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const int64_t tpr = st.tokens_per_row;
      const int64_t spr = pool_page_rows / tpr;
      const int64_t row_bytes = static_cast<int64_t>(st.width) *
          static_cast<int64_t>(mx::size_of(st.dtype));
      char* op_ptr = outs_w[si].data<char>();
      for (int64_t b = 0; b < batch_size; ++b) {
        const int64_t trow = static_cast<int64_t>(pp[row_slot + b]);
        int64_t row_end = -1;
        int64_t max_pages = C;
        bool len_bad = false;
        if (len_slot >= 0) {
          const int64_t len_tok = static_cast<int64_t>(pp[len_slot + b]);
          if (len_tok < 0) {
            len_bad = true;
          } else {
            row_end = len_tok / tpr;
            const int64_t live_pages = (row_end + spr - 1) / spr;
            if (live_pages < max_pages) {
              max_pages = live_pages;
            }
          }
        }
        for (int64_t h = 0; h < st.heads; ++h) {
          for (int64_t r = 0; r < count_rows; ++r) {
            char* dst =
                op_ptr + ((b * st.heads + h) * count_rows + r) * row_bytes;
            const uint32_t raw_idx = ip[b * idx_stride_b + r * idx_stride_n];
            const int64_t logical_row = indices_u32
                ? static_cast<int64_t>(raw_idx)
                : static_cast<int64_t>(static_cast<int32_t>(raw_idx));
            if (logical_row < 0) {
              std::memset(dst, 0, static_cast<size_t>(row_bytes));
              continue;
            }
            if (len_bad || (len_slot >= 0 && logical_row >= row_end)) {
              std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
              continue;
            }
            const int64_t page_idx = logical_row / spr;
            const int64_t row_in_page = logical_row - page_idx * spr;
            if (trow < 0 || trow >= T || page_idx < 0 ||
                page_idx >= max_pages) {
              std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
              continue;
            }
            const int32_t pid = tp[trow * C + page_idx];
            if (pid < 0) {
              std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
              continue;
            }
            const int32_t ext = pid >> kKVPoolSlotBits;
            const int32_t slot = pid & kKVPoolSlotMask;
            if (ext < 0 || static_cast<size_t>(ext) >= n_extents_c ||
                slot < 0 || static_cast<int64_t>(slot) >= extent_pages[ext]) {
              std::memset(dst, 0xFF, static_cast<size_t>(row_bytes));
              continue;
            }
            const int64_t extent_rows = extent_pages[ext] * spr;
            const int64_t phys_row =
                static_cast<int64_t>(slot) * spr + row_in_page;
            const int64_t src_off = region_offsets[ext * n_streams_c + si] +
                (h * extent_rows + phys_row) * row_bytes;
            std::memcpy(
                dst, slab_ptrs[ext] + src_off, static_cast<size_t>(row_bytes));
          }
        }
      }
    }
  });
}

std::vector<mx::Shape> KQuantKVPoolGatherRows::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& indices = inputs[extent_pages_.size() + 2];
  const int B = indices.ndim() == 1 ? 1 : indices.shape(0);
  const int N = indices.ndim() == 1 ? indices.shape(0) : indices.shape(1);
  std::vector<mx::Shape> shapes;
  shapes.reserve(streams_.size());
  for (const auto& st : streams_) {
    shapes.push_back({B, st.heads, N, st.width});
  }
  return shapes;
}

std::vector<mx::array> kv_pool_gather_rows(
    const KVPoolRef& pool,
    mx::array indices,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_gather_rows]";
  validate_pool_ref(pool, op);
  if (indices.ndim() != 1 && indices.ndim() != 2) {
    throw std::invalid_argument(op + " indices must be 1-D [N] or 2-D [B, N].");
  }
  if (indices.dtype() != mx::int32 && indices.dtype() != mx::uint32) {
    throw std::invalid_argument(op + " indices must be int32 or uint32.");
  }
  const int B = indices.ndim() == 1 ? 1 : indices.shape(0);
  const int N = indices.ndim() == 1 ? indices.shape(0) : indices.shape(1);
  if (B < 1) {
    throw std::invalid_argument(op + " batch size B must be >= 1.");
  }
  if (kq_has_layout(indices) && (indices.offset() % 4 != 0)) {
    throw std::invalid_argument(
        op + " indices byte offset must be 4-byte aligned.");
  }
  const int64_t n_params = static_cast<int64_t>(pool.params.size());
  if (static_cast<int64_t>(pool.row_slot) + B > n_params) {
    throw std::invalid_argument(
        op + " params must hold B entries starting at row_slot.");
  }
  if (pool.len_slot >= 0 &&
      static_cast<int64_t>(pool.len_slot) + B > n_params) {
    throw std::invalid_argument(
        op + " params must hold B entries starting at len_slot.");
  }

  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(pool.streams.size());
  out_dtypes.reserve(pool.streams.size());
  for (const auto& st : pool.streams) {
    out_shapes.push_back({B, st.heads, N, st.width});
    out_dtypes.push_back(st.dtype);
  }
  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 3);
  for (const auto& sl : pool.slabs) {
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  inputs.push_back(std::move(indices));
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolGatherRows>(
          s,
          pool.extent_pages,
          pool.region_offsets,
          pool.streams,
          pool.pool_page_rows,
          pool.row_slot,
          pool.len_slot),
      std::move(inputs));
}

// ============================================================================
// KQuantKVPoolScatter
// ============================================================================

#ifdef _METAL_

void KQuantKVPoolScatter::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_scatter]";
  auto& s = stream();
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table_in = inputs[n_extents];
  const auto& params_in = inputs[n_extents + 1];
  kq_check_row_major(table_in, op + " table");
  kq_check_row_major(params_in, op + " params");

  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  if (count_ == 0) {
    return;
  }

  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  mx::array table = table_in;
  if (aliases_any_slab(table, outputs, n_extents)) {
    table = kq_dense_copy_gpu(table, s);
  }
  mx::array params = params_in;
  if (aliases_any_slab(params, outputs, n_extents)) {
    params = kq_dense_copy_gpu(params, s);
  }

  struct Args {
    int64_t region_offsets[16];
    int64_t extent_rows[16];
    int64_t extent_pages[16];
    int64_t x_strides[4];
    int64_t start_row;
    int64_t count_rows;
    int32_t n_extents;
    int32_t table_rows;
    int32_t table_cols;
    int32_t row_slot;
    int32_t heads;
    int32_t width;
    int32_t stream_page_rows;
    int32_t _pad;
  };

  // Snapshot every slab-aliasing input before any stream writes to a slab so
  // cross-stream aliasing on the same slab reads the pre-scatter bytes.
  std::vector<mx::array> x_snaps;
  x_snaps.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    mx::array x = inputs[n_extents + 2 + si];
    if (aliases_any_slab(x, outputs, n_extents)) {
      x = kq_dense_copy_gpu(x, s);
    }
    x_snaps.push_back(std::move(x));
  }

  for (size_t si = 0; si < n_streams; ++si) {
    const auto& st = streams_[si];
    const auto& x = x_snaps[si];
    const int64_t tpr = st.tokens_per_row;
    const int64_t spr = pool_page_rows_ / tpr;
    const int64_t count_rows = count_ / tpr;
    Args args{};
    for (size_t e = 0; e < 16; ++e) {
      const size_t ei = std::min(e, n_extents - 1);
      args.region_offsets[e] = region_offsets_[ei * n_streams + si];
      args.extent_rows[e] = extent_pages_[ei] * spr;
      args.extent_pages[e] = extent_pages_[ei];
    }
    for (int i = 0; i < 4; ++i) {
      args.x_strides[i] = x.strides()[i];
    }
    args.start_row = start_ / tpr;
    args.count_rows = count_rows;
    args.n_extents = static_cast<int32_t>(n_extents);
    args.table_rows = table.shape(0);
    args.table_cols = table.shape(1);
    args.row_slot = row_slot_;
    args.heads = st.heads;
    args.width = st.width;
    args.stream_page_rows = static_cast<int32_t>(spr);

    auto kernel = kq_get_kernel(
        d, "kq_kv_pool_scatter_" + std::to_string(mx::size_of(st.dtype)));
    ce.set_compute_pipeline_state(kernel);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_output_array(
          outputs[std::min(e, n_extents - 1)], static_cast<int>(e));
    }
    ce.set_input_array(table, 16);
    ce.set_input_array(params, 17);
    ce.set_input_array(x, 18);
    ce.set_bytes(args, 19);
    const MTL::Size tg = clamp_tg_3d(
        static_cast<size_t>(st.width),
        static_cast<size_t>(count_rows),
        kernel->maxTotalThreadsPerThreadgroup());
    ce.dispatch_threads(
        MTL::Size(
            static_cast<size_t>(st.width),
            static_cast<size_t>(count_rows),
            static_cast<size_t>(st.heads)),
        tg);
  }
}

#else // !_METAL_

void KQuantKVPoolScatter::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_scatter] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVPoolScatter::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_scatter]";
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");

  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  if (count_ == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> outs_w;
  outs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[e]));
  }
  std::vector<mx::array> xs_w;
  xs_w.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    xs_w.push_back(mx::array::unsafe_weak_copy(inputs[n_extents + 2 + si]));
  }
  auto table_w = mx::array::unsafe_weak_copy(table);
  auto params_w = mx::array::unsafe_weak_copy(params);
  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  auto streams = streams_;
  const int pool_page_rows = pool_page_rows_;
  const int row_slot = row_slot_;
  const int64_t start = start_;
  const int64_t count = count_;

  encoder.dispatch([outs_w = std::move(outs_w),
                    xs_w = std::move(xs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    streams = std::move(streams),
                    pool_page_rows,
                    row_slot,
                    start,
                    count]() mutable {
    const size_t n_extents_c = outs_w.size();
    const size_t n_streams_c = streams.size();
    const int64_t T = table.shape(0);
    const int64_t C = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    const int64_t trow = static_cast<int64_t>(pp[row_slot]);
    if (trow < 0 || trow >= T) {
      return;
    }
    std::vector<int32_t> table_row_copy(tp + trow * C, tp + trow * C + C);
    std::vector<char*> slab_ptrs(n_extents_c);
    for (size_t e = 0; e < n_extents_c; ++e) {
      slab_ptrs[e] = outs_w[e].data<char>();
    }
    // Snapshot every slab-aliasing input before writing any stream.
    std::vector<bool> x_aliased(n_streams_c, false);
    std::vector<std::vector<char>> x_copies(n_streams_c);
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const auto& x = xs_w[si];
      if (!aliases_any_slab(x, outs_w, n_extents_c)) {
        continue;
      }
      x_aliased[si] = true;
      const size_t item = mx::size_of(st.dtype);
      const int64_t item_i64 = static_cast<int64_t>(item);
      x_copies[si].resize(x.size() * item);
      const char* xp_raw = x.data<char>();
      if (x.flags().row_contiguous) {
        std::memcpy(x_copies[si].data(), xp_raw, x_copies[si].size());
      } else {
        const int64_t xn = static_cast<int64_t>(x.size());
        for (int64_t i = 0; i < xn; ++i) {
          const int64_t loc = elem_to_loc64(i, x.shape(), x.strides());
          std::memcpy(
              x_copies[si].data() + i * item_i64,
              xp_raw + loc * item_i64,
              item);
        }
      }
    }
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const auto& x = xs_w[si];
      const size_t item = mx::size_of(st.dtype);
      const int64_t item_i64 = static_cast<int64_t>(item);
      const int64_t tpr = st.tokens_per_row;
      const int64_t spr = pool_page_rows / tpr;
      const int64_t start_row = start / tpr;
      const int64_t count_rows = count / tpr;
      const int64_t W = st.width;
      const bool aliased = x_aliased[si];
      const char* xp = aliased ? x_copies[si].data() : x.data<char>();
      const bool x_flat = aliased || x.flags().row_contiguous;
      for (int64_t h = 0; h < st.heads; ++h) {
        for (int64_t r = 0; r < count_rows; ++r) {
          const int64_t logical_row = start_row + r;
          const int64_t page_idx = logical_row / spr;
          const int64_t row_in_page = logical_row - page_idx * spr;
          if (page_idx < 0 || page_idx >= C) {
            continue;
          }
          const int32_t pid = table_row_copy[static_cast<size_t>(page_idx)];
          if (pid < 0) {
            continue;
          }
          const int32_t ext = pid >> kKVPoolSlotBits;
          const int32_t slot = pid & kKVPoolSlotMask;
          if (ext < 0 || static_cast<size_t>(ext) >= n_extents_c || slot < 0 ||
              static_cast<int64_t>(slot) >= extent_pages[ext]) {
            continue;
          }
          const int64_t extent_rows = extent_pages[ext] * spr;
          const int64_t phys_row =
              static_cast<int64_t>(slot) * spr + row_in_page;
          char* dst = slab_ptrs[ext] + region_offsets[ext * n_streams_c + si] +
              (h * extent_rows + phys_row) * W * item_i64;
          if (x_flat) {
            std::memcpy(
                dst,
                xp + (h * count_rows + r) * W * item_i64,
                static_cast<size_t>(W) * item);
          } else {
            for (int64_t d = 0; d < W; ++d) {
              const int64_t src_loc =
                  h * x.strides()[1] + r * x.strides()[2] + d * x.strides()[3];
              std::memcpy(dst + d * item_i64, xp + src_loc * item_i64, item);
            }
          }
        }
      }
    }
  });
}

std::vector<mx::array> kv_pool_scatter(
    const KVPoolRef& pool,
    std::vector<mx::array> xs,
    int64_t start,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_scatter]";
  validate_pool_ref(pool, op);
  if (xs.size() != pool.streams.size()) {
    throw std::invalid_argument(
        op + " xs length must match pool.streams length.");
  }
  int64_t count = -1;
  for (size_t si = 0; si < pool.streams.size(); ++si) {
    const auto& st = pool.streams[si];
    const auto& x = xs[si];
    if (x.ndim() != 4 || x.shape(0) != 1 || x.shape(1) != st.heads ||
        x.shape(3) != st.width) {
      throw std::invalid_argument(
          op +
          " each x must have shape [1, heads, rows, width] matching its "
          "stream.");
    }
    if (x.dtype() != st.dtype) {
      throw std::invalid_argument(op + " each x must match its stream dtype.");
    }
    if (start < 0 || start % st.tokens_per_row != 0) {
      throw std::invalid_argument(
          op +
          " start must be non-negative and divisible by "
          "stream.tokens_per_row.");
    }
    int64_t stream_tokens = 0;
    if (mul_overflow_i64(x.shape(2), st.tokens_per_row, stream_tokens)) {
      throw std::invalid_argument(op + " token count overflows int64.");
    }
    if (count < 0) {
      count = stream_tokens;
    } else if (stream_tokens != count) {
      throw std::invalid_argument(
          op + " all stream inputs must cover the same number of tokens.");
    }
  }
  const int64_t max_tokens =
      static_cast<int64_t>(pool.table.shape(1)) * pool.pool_page_rows;
  if (start > max_tokens || count > max_tokens - start) {
    throw std::invalid_argument(
        op + " [start, start + count) must lie within table capacity.");
  }
  validate_scatter_pages_host(
      pool.table,
      pool.params,
      pool.row_slot,
      start,
      count,
      pool.pool_page_rows,
      pool.extent_pages,
      op);
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(pool.slabs.size());
  out_dtypes.reserve(pool.slabs.size());
  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 2 + xs.size());
  for (const auto& sl : pool.slabs) {
    out_shapes.push_back(sl.shape());
    out_dtypes.push_back(sl.dtype());
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  for (auto& x : xs) {
    inputs.push_back(std::move(x));
  }
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolScatter>(
          s,
          pool.extent_pages,
          pool.region_offsets,
          pool.streams,
          pool.pool_page_rows,
          pool.row_slot,
          start,
          count),
      std::move(inputs));
}

// ============================================================================
// KQuantKVPoolAppend
// ============================================================================

#ifdef _METAL_

void KQuantKVPoolAppend::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_append]";
  auto& s = stream();
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table_in = inputs[n_extents];
  const auto& params_in = inputs[n_extents + 1];
  kq_check_row_major(table_in, op + " table");
  kq_check_row_major(params_in, op + " params");

  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  if (count_ == 0) {
    return;
  }

  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);

  mx::array table = table_in;
  if (aliases_any_slab(table, outputs, n_extents)) {
    table = kq_dense_copy_gpu(table, s);
  }
  mx::array params = params_in;
  if (aliases_any_slab(params, outputs, n_extents)) {
    params = kq_dense_copy_gpu(params, s);
  }

  struct Args {
    int64_t region_offsets[16];
    int64_t extent_rows[16];
    int64_t extent_pages[16];
    int64_t x_strides[4];
    int64_t count_rows;
    int32_t batch_size;
    int32_t n_extents;
    int32_t table_rows;
    int32_t table_cols;
    int32_t row_slot;
    int32_t len_slot;
    int32_t heads;
    int32_t width;
    int32_t stream_page_rows;
    int32_t tokens_per_row;
  };

  std::vector<mx::array> x_snaps;
  x_snaps.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    mx::array x = inputs[n_extents + 2 + si];
    if (aliases_any_slab(x, outputs, n_extents)) {
      x = kq_dense_copy_gpu(x, s);
    }
    x_snaps.push_back(std::move(x));
  }

  for (size_t si = 0; si < n_streams; ++si) {
    const auto& st = streams_[si];
    const auto& x = x_snaps[si];
    const int64_t tpr = st.tokens_per_row;
    const int64_t spr = pool_page_rows_ / tpr;
    const int64_t count_rows = count_ / tpr;
    const int64_t bh_total = static_cast<int64_t>(batch_size_) * st.heads;
    if (static_cast<int64_t>(st.width) > UINT32_MAX ||
        count_rows > UINT32_MAX || bh_total > UINT32_MAX) {
      throw std::invalid_argument(op + " dispatch grid exceeds limit.");
    }
    Args args{};
    for (size_t e = 0; e < 16; ++e) {
      const size_t ei = std::min(e, n_extents - 1);
      args.region_offsets[e] = region_offsets_[ei * n_streams + si];
      args.extent_rows[e] = extent_pages_[ei] * spr;
      args.extent_pages[e] = extent_pages_[ei];
    }
    for (int i = 0; i < 4; ++i) {
      args.x_strides[i] = x.strides()[i];
    }
    args.count_rows = count_rows;
    args.batch_size = batch_size_;
    args.n_extents = static_cast<int32_t>(n_extents);
    args.table_rows = table.shape(0);
    args.table_cols = table.shape(1);
    args.row_slot = row_slot_;
    args.len_slot = len_slot_;
    args.heads = st.heads;
    args.width = st.width;
    args.stream_page_rows = static_cast<int32_t>(spr);
    args.tokens_per_row = st.tokens_per_row;

    auto kernel = kq_get_kernel(
        d, "kq_kv_pool_append_" + std::to_string(mx::size_of(st.dtype)));
    ce.set_compute_pipeline_state(kernel);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_output_array(
          outputs[std::min(e, n_extents - 1)], static_cast<int>(e));
    }
    ce.set_input_array(table, 16);
    ce.set_input_array(params, 17);
    ce.set_input_array(x, 18);
    ce.set_bytes(args, 19);
    const MTL::Size tg = clamp_tg_3d(
        static_cast<size_t>(st.width),
        static_cast<size_t>(count_rows),
        kernel->maxTotalThreadsPerThreadgroup());
    ce.dispatch_threads(
        MTL::Size(
            static_cast<size_t>(st.width),
            static_cast<size_t>(count_rows),
            static_cast<size_t>(bh_total)),
        tg);
  }
}

#else // !_METAL_

void KQuantKVPoolAppend::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_append] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVPoolAppend::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const std::string op = "[mlx_kquant.kv_pool_append]";
  const size_t n_extents = extent_pages_.size();
  const size_t n_streams = streams_.size();
  check_slabs_at_eval(inputs, n_extents, streams_, op);
  const auto& table = inputs[n_extents];
  const auto& params = inputs[n_extents + 1];
  kq_check_row_major(table, op + " table");
  kq_check_row_major(params, op + " params");

  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  if (count_ == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }

  std::vector<mx::array> outs_w;
  outs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[e]));
  }
  std::vector<mx::array> xs_w;
  xs_w.reserve(n_streams);
  for (size_t si = 0; si < n_streams; ++si) {
    xs_w.push_back(mx::array::unsafe_weak_copy(inputs[n_extents + 2 + si]));
  }
  auto table_w = mx::array::unsafe_weak_copy(table);
  auto params_w = mx::array::unsafe_weak_copy(params);
  auto extent_pages = extent_pages_;
  auto region_offsets = region_offsets_;
  auto streams = streams_;
  const int pool_page_rows = pool_page_rows_;
  const int row_slot = row_slot_;
  const int len_slot = len_slot_;
  const int batch_size = batch_size_;
  const int64_t count = count_;

  encoder.dispatch([outs_w = std::move(outs_w),
                    xs_w = std::move(xs_w),
                    table = std::move(table_w),
                    params = std::move(params_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    streams = std::move(streams),
                    pool_page_rows,
                    row_slot,
                    len_slot,
                    batch_size,
                    count]() mutable {
    const size_t n_extents_c = outs_w.size();
    const size_t n_streams_c = streams.size();
    const int64_t T = table.shape(0);
    const int64_t C = table.shape(1);
    const int32_t* tp = table.data<int32_t>();
    const int32_t* pp = params.data<int32_t>();
    std::vector<int32_t> trows(static_cast<size_t>(batch_size));
    std::vector<int32_t> lens(static_cast<size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
      trows[static_cast<size_t>(b)] = pp[row_slot + b];
      lens[static_cast<size_t>(b)] = pp[len_slot + b];
    }
    std::vector<std::vector<int32_t>> table_rows_copy(
        static_cast<size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
      const int64_t trow = static_cast<int64_t>(trows[static_cast<size_t>(b)]);
      const int64_t start_tok =
          static_cast<int64_t>(lens[static_cast<size_t>(b)]);
      if (trow >= 0 && trow < T && start_tok >= 0) {
        table_rows_copy[static_cast<size_t>(b)].assign(
            tp + trow * C, tp + trow * C + C);
      }
    }
    std::vector<char*> slab_ptrs(n_extents_c);
    for (size_t e = 0; e < n_extents_c; ++e) {
      slab_ptrs[e] = outs_w[e].data<char>();
    }
    std::vector<bool> x_aliased(n_streams_c, false);
    std::vector<std::vector<char>> x_copies(n_streams_c);
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const auto& x = xs_w[si];
      if (!aliases_any_slab(x, outs_w, n_extents_c)) {
        continue;
      }
      x_aliased[si] = true;
      const size_t item = mx::size_of(st.dtype);
      const int64_t item_i64 = static_cast<int64_t>(item);
      x_copies[si].resize(x.size() * item);
      const char* xp_raw = x.data<char>();
      if (x.flags().row_contiguous) {
        std::memcpy(x_copies[si].data(), xp_raw, x_copies[si].size());
      } else {
        const int64_t xn = static_cast<int64_t>(x.size());
        for (int64_t i = 0; i < xn; ++i) {
          const int64_t loc = elem_to_loc64(i, x.shape(), x.strides());
          std::memcpy(
              x_copies[si].data() + i * item_i64,
              xp_raw + loc * item_i64,
              item);
        }
      }
    }
    for (size_t si = 0; si < n_streams_c; ++si) {
      const auto& st = streams[si];
      const auto& x = xs_w[si];
      const size_t item = mx::size_of(st.dtype);
      const int64_t item_i64 = static_cast<int64_t>(item);
      const int64_t tpr = st.tokens_per_row;
      const int64_t spr = pool_page_rows / tpr;
      const int64_t count_rows = count / tpr;
      const int64_t W = st.width;
      const bool aliased = x_aliased[si];
      const char* xp = aliased ? x_copies[si].data() : x.data<char>();
      const bool x_flat = aliased || x.flags().row_contiguous;
      for (int b = 0; b < batch_size; ++b) {
        const auto& trow_vec = table_rows_copy[static_cast<size_t>(b)];
        if (trow_vec.empty()) {
          continue;
        }
        const int64_t start_tok =
            static_cast<int64_t>(lens[static_cast<size_t>(b)]);
        if (start_tok < 0 || (start_tok % tpr) != 0) {
          continue;
        }
        const int64_t start_row = start_tok / tpr;
        for (int64_t h = 0; h < st.heads; ++h) {
          for (int64_t r = 0; r < count_rows; ++r) {
            const int64_t logical_row = start_row + r;
            const int64_t page_idx = logical_row / spr;
            const int64_t row_in_page = logical_row - page_idx * spr;
            if (page_idx < 0 || page_idx >= C) {
              continue;
            }
            const int32_t pid = trow_vec[static_cast<size_t>(page_idx)];
            if (pid < 0) {
              continue;
            }
            const int32_t ext = pid >> kKVPoolSlotBits;
            const int32_t slot = pid & kKVPoolSlotMask;
            if (ext < 0 || static_cast<size_t>(ext) >= n_extents_c ||
                slot < 0 || static_cast<int64_t>(slot) >= extent_pages[ext]) {
              continue;
            }
            const int64_t extent_rows = extent_pages[ext] * spr;
            const int64_t phys_row =
                static_cast<int64_t>(slot) * spr + row_in_page;
            char* dst = slab_ptrs[ext] +
                region_offsets[ext * n_streams_c + si] +
                (h * extent_rows + phys_row) * W * item_i64;
            if (x_flat) {
              std::memcpy(
                  dst,
                  xp +
                      ((static_cast<int64_t>(b) * st.heads + h) * count_rows +
                       r) *
                          W * item_i64,
                  static_cast<size_t>(W) * item);
            } else {
              for (int64_t d = 0; d < W; ++d) {
                const int64_t src_loc = b * x.strides()[0] +
                    h * x.strides()[1] + r * x.strides()[2] +
                    d * x.strides()[3];
                std::memcpy(dst + d * item_i64, xp + src_loc * item_i64, item);
              }
            }
          }
        }
      }
    }
  });
}

std::vector<mx::array> kv_pool_append(
    const KVPoolRef& pool,
    std::vector<mx::array> xs,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_append]";
  validate_pool_ref(pool, op);
  if (pool.len_slot < 0) {
    throw std::invalid_argument(
        op + " pool.len_slot must be non-negative for kv_pool_append.");
  }
  if (xs.size() != pool.streams.size()) {
    throw std::invalid_argument(
        op + " xs length must match pool.streams length.");
  }
  int batch_size = -1;
  int64_t count = -1;
  for (size_t si = 0; si < pool.streams.size(); ++si) {
    const auto& st = pool.streams[si];
    const auto& x = xs[si];
    if (x.ndim() != 4 || x.shape(0) < 1 || x.shape(1) != st.heads ||
        x.shape(3) != st.width) {
      throw std::invalid_argument(
          op +
          " each x must have shape [B, heads, rows, width] with B >= 1 "
          "matching its stream.");
    }
    if (x.dtype() != st.dtype) {
      throw std::invalid_argument(op + " each x must match its stream dtype.");
    }
    if (batch_size < 0) {
      batch_size = x.shape(0);
    } else if (x.shape(0) != batch_size) {
      throw std::invalid_argument(
          op + " all stream inputs must share batch size B.");
    }
    int64_t stream_tokens = 0;
    if (mul_overflow_i64(x.shape(2), st.tokens_per_row, stream_tokens)) {
      throw std::invalid_argument(op + " token count overflows int64.");
    }
    if (count < 0) {
      count = stream_tokens;
    } else if (stream_tokens != count) {
      throw std::invalid_argument(
          op + " all stream inputs must cover the same number of tokens.");
    }
  }
  const int64_t n_params = static_cast<int64_t>(pool.params.size());
  if (static_cast<int64_t>(pool.row_slot) + batch_size > n_params ||
      static_cast<int64_t>(pool.len_slot) + batch_size > n_params) {
    throw std::invalid_argument(
        op + " params must hold B entries from both row_slot and len_slot.");
  }
  validate_append_pages_host(
      pool.table,
      pool.params,
      pool.row_slot,
      pool.len_slot,
      batch_size,
      count,
      pool.pool_page_rows,
      pool.streams,
      pool.extent_pages,
      op);

  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(pool.slabs.size());
  out_dtypes.reserve(pool.slabs.size());
  std::vector<mx::array> inputs;
  inputs.reserve(pool.slabs.size() + 2 + xs.size());
  for (const auto& sl : pool.slabs) {
    out_shapes.push_back(sl.shape());
    out_dtypes.push_back(sl.dtype());
    inputs.push_back(sl);
  }
  inputs.push_back(pool.table);
  inputs.push_back(pool.params);
  for (auto& x : xs) {
    inputs.push_back(std::move(x));
  }
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolAppend>(
          s,
          pool.extent_pages,
          pool.region_offsets,
          pool.streams,
          pool.pool_page_rows,
          pool.row_slot,
          pool.len_slot,
          batch_size,
          count),
      std::move(inputs));
}

// ============================================================================
// KQuantKVPoolCopyRows & KQuantKVPoolFill (shared Metal kernel)
// ============================================================================

namespace {

#ifdef _METAL_
void eval_pool_copy_or_fill_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs,
    const std::vector<int64_t>& extent_pages,
    const std::vector<int64_t>& region_offsets,
    const std::vector<KVStream>& streams,
    int pool_page_rows,
    bool fill_mode,
    const mx::Stream& s,
    const std::string& op) {
  const size_t n_extents = extent_pages.size();
  const size_t n_streams = streams.size();
  check_slabs_at_eval(inputs, n_extents, streams, op);
  const auto& ops_in = inputs[n_extents];
  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  const int64_t n_ops = ops_in.shape(0);
  if (n_ops == 0) {
    return;
  }
  mx::array ops = ops_in;
  if (!ops.flags().row_contiguous ||
      aliases_any_slab(ops, outputs, n_extents)) {
    ops = kq_dense_copy_gpu(ops, s);
  }

  struct Args {
    int64_t region_offsets[16];
    int64_t extent_rows[16];
    int64_t extent_pages[16];
    int64_t row_bytes;
    int32_t n_extents;
    int32_t n_ops;
    int32_t heads;
    int32_t unit_bytes;
    int32_t stream_page_rows;
    int32_t tokens_per_row;
    int32_t fill_mode;
    int32_t _pad;
  };

  auto& d = mx::metal::device(s.device);
  auto kernel = kq_get_kernel(d, "kq_kv_pool_copy_rows");
  auto& ce = mx::metal::get_command_encoder(s);

  for (size_t si = 0; si < n_streams; ++si) {
    const auto& st = streams[si];
    const int64_t tpr = st.tokens_per_row;
    const int64_t spr = pool_page_rows / tpr;
    const int64_t row_bytes = static_cast<int64_t>(st.width) *
        static_cast<int64_t>(mx::size_of(st.dtype));
    bool aligned4 = (row_bytes % 4 == 0);
    for (size_t e = 0; e < n_extents && aligned4; ++e) {
      if ((region_offsets[e * n_streams + si] % 4 != 0) ||
          (outputs[e].offset() % 4 != 0)) {
        aligned4 = false;
      }
    }
    const int32_t unit_bytes = aligned4 ? 4 : 1;
    const int64_t gx_i64 = row_bytes / unit_bytes;
    const int64_t gy_i64 = static_cast<int64_t>(st.heads) * spr;
    if (gx_i64 > UINT32_MAX || gy_i64 > UINT32_MAX ||
        n_ops > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument(op + " dispatch grid exceeds limit.");
    }
    Args args{};
    for (size_t e = 0; e < 16; ++e) {
      const size_t ei = std::min(e, n_extents - 1);
      args.region_offsets[e] = region_offsets[ei * n_streams + si];
      args.extent_rows[e] = extent_pages[ei] * spr;
      args.extent_pages[e] = extent_pages[ei];
    }
    args.row_bytes = row_bytes;
    args.n_extents = static_cast<int32_t>(n_extents);
    args.n_ops = static_cast<int32_t>(n_ops);
    args.heads = st.heads;
    args.unit_bytes = unit_bytes;
    args.stream_page_rows = static_cast<int32_t>(spr);
    args.tokens_per_row = st.tokens_per_row;
    args.fill_mode = fill_mode ? 1 : 0;

    ce.set_compute_pipeline_state(kernel);
    for (size_t e = 0; e < 16; ++e) {
      ce.set_output_array(
          outputs[std::min(e, n_extents - 1)], static_cast<int>(e));
    }
    ce.set_input_array(ops, 16);
    ce.set_bytes(args, 17);
    const size_t gx = static_cast<size_t>(gx_i64);
    const size_t gy = static_cast<size_t>(gy_i64);
    const size_t gz = static_cast<size_t>(n_ops);
    const MTL::Size tg =
        clamp_tg_3d(gx, gy, kernel->maxTotalThreadsPerThreadgroup());
    ce.dispatch_threads(MTL::Size(gx, gy, gz), tg);
  }
}
#endif

void eval_pool_copy_or_fill_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs,
    const std::vector<int64_t>& extent_pages_in,
    const std::vector<int64_t>& region_offsets_in,
    const std::vector<KVStream>& streams_in,
    int pool_page_rows,
    bool fill_mode,
    const mx::Stream& s,
    const std::string& op) {
  const size_t n_extents = extent_pages_in.size();
  check_slabs_at_eval(inputs, n_extents, streams_in, op);
  const auto& ops_in = inputs[n_extents];
  for (size_t e = 0; e < n_extents; ++e) {
    outputs[e].copy_shared_buffer(inputs[e]);
  }
  if (ops_in.shape(0) == 0) {
    return;
  }
  auto& encoder = mx::cpu::get_command_encoder(s);
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  for (auto& out : outputs) {
    encoder.set_output_array(out);
  }
  std::vector<mx::array> outs_w;
  outs_w.reserve(n_extents);
  for (size_t e = 0; e < n_extents; ++e) {
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[e]));
  }
  auto ops_w = mx::array::unsafe_weak_copy(ops_in);
  auto extent_pages = extent_pages_in;
  auto region_offsets = region_offsets_in;
  auto streams = streams_in;

  encoder.dispatch([outs_w = std::move(outs_w),
                    ops = std::move(ops_w),
                    extent_pages = std::move(extent_pages),
                    region_offsets = std::move(region_offsets),
                    streams = std::move(streams),
                    pool_page_rows,
                    fill_mode]() mutable {
    const size_t n_extents_c = outs_w.size();
    const size_t n_streams_c = streams.size();
    const int64_t n_ops = ops.shape(0);
    std::vector<int32_t> ops_copy(static_cast<size_t>(n_ops) * 3);
    const int32_t* ops_raw = ops.data<int32_t>();
    if (ops.flags().row_contiguous) {
      std::memcpy(ops_copy.data(), ops_raw, ops_copy.size() * sizeof(int32_t));
    } else {
      for (int64_t i = 0; i < n_ops * 3; ++i) {
        ops_copy[static_cast<size_t>(i)] =
            ops_raw[elem_to_loc64(i, ops.shape(), ops.strides())];
      }
    }
    std::vector<char*> slab_ptrs(n_extents_c);
    for (size_t e = 0; e < n_extents_c; ++e) {
      slab_ptrs[e] = outs_w[e].data<char>();
    }
    for (int64_t oi = 0; oi < n_ops; ++oi) {
      const int32_t a0 = ops_copy[static_cast<size_t>(oi) * 3 + 0];
      const int32_t a1 = ops_copy[static_cast<size_t>(oi) * 3 + 1];
      const int32_t a2 = ops_copy[static_cast<size_t>(oi) * 3 + 2];
      if (!fill_mode) {
        if (a0 < 0 || a1 < 0 || a0 == a1 || a2 <= 0) {
          continue;
        }
        const int32_t se = a0 >> kKVPoolSlotBits;
        const int32_t ss = a0 & kKVPoolSlotMask;
        const int32_t de = a1 >> kKVPoolSlotBits;
        const int32_t ds = a1 & kKVPoolSlotMask;
        if (se < 0 || static_cast<size_t>(se) >= n_extents_c || de < 0 ||
            static_cast<size_t>(de) >= n_extents_c || ss < 0 ||
            static_cast<int64_t>(ss) >= extent_pages[se] || ds < 0 ||
            static_cast<int64_t>(ds) >= extent_pages[de]) {
          continue;
        }
        for (size_t si = 0; si < n_streams_c; ++si) {
          const auto& st = streams[si];
          const int64_t tpr = st.tokens_per_row;
          const int64_t spr = pool_page_rows / tpr;
          const int64_t s_rows = std::min<int64_t>(
              (static_cast<int64_t>(a2) + tpr - 1) / tpr, spr);
          const int64_t row_bytes = static_cast<int64_t>(st.width) *
              static_cast<int64_t>(mx::size_of(st.dtype));
          const int64_t src_ext_rows = extent_pages[se] * spr;
          const int64_t dst_ext_rows = extent_pages[de] * spr;
          for (int64_t h = 0; h < st.heads; ++h) {
            const int64_t src_off = region_offsets[se * n_streams_c + si] +
                (h * src_ext_rows + static_cast<int64_t>(ss) * spr) * row_bytes;
            const int64_t dst_off = region_offsets[de * n_streams_c + si] +
                (h * dst_ext_rows + static_cast<int64_t>(ds) * spr) * row_bytes;
            std::memcpy(
                slab_ptrs[de] + dst_off,
                slab_ptrs[se] + src_off,
                static_cast<size_t>(s_rows * row_bytes));
          }
        }
      } else {
        if (a0 < 0 || a1 < 0 || a2 <= 0) {
          continue;
        }
        const int32_t pe = a0 >> kKVPoolSlotBits;
        const int32_t ps = a0 & kKVPoolSlotMask;
        if (pe < 0 || static_cast<size_t>(pe) >= n_extents_c || ps < 0 ||
            static_cast<int64_t>(ps) >= extent_pages[pe]) {
          continue;
        }
        for (size_t si = 0; si < n_streams_c; ++si) {
          const auto& st = streams[si];
          const int64_t tpr = st.tokens_per_row;
          const int64_t spr = pool_page_rows / tpr;
          const int64_t r0 = (static_cast<int64_t>(a1) + tpr - 1) / tpr;
          const int64_t r1 = std::min<int64_t>(
              (static_cast<int64_t>(a1) + static_cast<int64_t>(a2)) / tpr, spr);
          if (r0 >= r1) {
            continue;
          }
          const int64_t row_bytes = static_cast<int64_t>(st.width) *
              static_cast<int64_t>(mx::size_of(st.dtype));
          const int64_t ext_rows = extent_pages[pe] * spr;
          for (int64_t h = 0; h < st.heads; ++h) {
            const int64_t dst_off = region_offsets[pe * n_streams_c + si] +
                (h * ext_rows + static_cast<int64_t>(ps) * spr + r0) *
                    row_bytes;
            std::memset(
                slab_ptrs[pe] + dst_off,
                0xFF,
                static_cast<size_t>((r1 - r0) * row_bytes));
          }
        }
      }
    }
  });
}

} // namespace

void KQuantKVPoolCopyRows::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
#ifdef _METAL_
  eval_pool_copy_or_fill_gpu(
      inputs,
      outputs,
      extent_pages_,
      region_offsets_,
      streams_,
      pool_page_rows_,
      false,
      stream(),
      "[mlx_kquant.kv_pool_copy_rows]");
#else
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_copy_rows] GPU eval requires a Metal build.");
#endif
}

void KQuantKVPoolCopyRows::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  eval_pool_copy_or_fill_cpu(
      inputs,
      outputs,
      extent_pages_,
      region_offsets_,
      streams_,
      pool_page_rows_,
      false,
      stream(),
      "[mlx_kquant.kv_pool_copy_rows]");
}

void KQuantKVPoolFill::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
#ifdef _METAL_
  eval_pool_copy_or_fill_gpu(
      inputs,
      outputs,
      extent_pages_,
      region_offsets_,
      streams_,
      pool_page_rows_,
      true,
      stream(),
      "[mlx_kquant.kv_pool_fill]");
#else
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "[mlx_kquant.kv_pool_fill] GPU eval requires a Metal build.");
#endif
}

void KQuantKVPoolFill::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  eval_pool_copy_or_fill_cpu(
      inputs,
      outputs,
      extent_pages_,
      region_offsets_,
      streams_,
      pool_page_rows_,
      true,
      stream(),
      "[mlx_kquant.kv_pool_fill]");
}

std::vector<mx::array> kv_pool_copy_rows(
    std::vector<mx::array> slabs,
    std::vector<int64_t> extent_pages,
    std::vector<int64_t> region_offsets,
    std::vector<KVStream> streams,
    mx::array moves,
    int pool_page_rows,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_copy_rows]";
  validate_slabs_and_streams(
      slabs, extent_pages, region_offsets, streams, pool_page_rows, op);
  if (moves.ndim() != 2 || moves.shape(1) != 3 || moves.dtype() != mx::int32) {
    throw std::invalid_argument(op + " moves must be an int32 array [n, 3].");
  }
  validate_moves_host(moves, extent_pages, pool_page_rows, op);
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(slabs.size());
  out_dtypes.reserve(slabs.size());
  std::vector<mx::array> inputs;
  inputs.reserve(slabs.size() + 1);
  for (auto& sl : slabs) {
    out_shapes.push_back(sl.shape());
    out_dtypes.push_back(sl.dtype());
    inputs.push_back(std::move(sl));
  }
  inputs.push_back(std::move(moves));
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolCopyRows>(
          s,
          std::move(extent_pages),
          std::move(region_offsets),
          std::move(streams),
          pool_page_rows),
      std::move(inputs));
}

std::vector<mx::array> kv_pool_fill(
    std::vector<mx::array> slabs,
    std::vector<int64_t> extent_pages,
    std::vector<int64_t> region_offsets,
    std::vector<KVStream> streams,
    mx::array ranges,
    int pool_page_rows,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_pool_fill]";
  validate_slabs_and_streams(
      slabs, extent_pages, region_offsets, streams, pool_page_rows, op);
  if (ranges.ndim() != 2 || ranges.shape(1) != 3 ||
      ranges.dtype() != mx::int32) {
    throw std::invalid_argument(op + " ranges must be an int32 array [n, 3].");
  }
  validate_ranges_host(ranges, extent_pages, streams, pool_page_rows, op);
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(slabs.size());
  out_dtypes.reserve(slabs.size());
  std::vector<mx::array> inputs;
  inputs.reserve(slabs.size() + 1);
  for (auto& sl : slabs) {
    out_shapes.push_back(sl.shape());
    out_dtypes.push_back(sl.dtype());
    inputs.push_back(std::move(sl));
  }
  inputs.push_back(std::move(ranges));
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVPoolFill>(
          s,
          std::move(extent_pages),
          std::move(region_offsets),
          std::move(streams),
          pool_page_rows),
      std::move(inputs));
}

} // namespace mlx_kquant

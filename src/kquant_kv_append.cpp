// KV cache append without a copy of the cache. The output shares the cache
// buffer and one small kernel writes the new rows into it, where a slice
// update copies the whole buffer whenever a pending step still holds it.
// This is the one kq op that writes through a shared buffer; the caller
// keeps every other holder off the written rows (see kv_append in kquant.h).
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

void kq_kv_append_check(int64_t offset, int64_t n, int64_t cap) {
  if (offset < 0 || offset + n > cap) {
    throw std::invalid_argument(
        "[mlx_kquant.kv_append] rows [offset, offset + x.shape[2]) must lie "
        "within buf.");
  }
}

} // namespace

#ifdef _METAL_

void KQuantKVAppend::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& out = outputs[0];
  const auto& buf = inputs[0];
  const auto& x = inputs[1];
  if (buf.size() == 0 || buf.flags().row_contiguous) {
    out.copy_shared_buffer(buf);
  } else {
    kq_dense_copy_into_gpu(buf, out, s);
  }
  if (x.size() == 0) {
    return;
  }
  // KqKvAppendArgs in kq_kv_append.h.
  struct {
    int shape[4];
    int64_t strides[4];
    int64_t cap;
    int64_t offset;
    int64_t size;
  } args{};
  for (int i = 0; i < 4; i++) {
    args.shape[i] = x.shape(i);
    args.strides[i] = x.strides()[i];
  }
  args.cap = out.shape(2);
  args.offset =
      param_slot_ >= 0 ? kq_param_value(inputs[2], param_slot_) : offset_;
  args.size = static_cast<int64_t>(x.size());
  kq_kv_append_check(args.offset, x.shape(2), args.cap);

  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(
      kq_get_kernel(d, "kq_kv_append_" + std::to_string(x.itemsize())));
  ce.set_input_array(x, 0);
  ce.set_output_array(out, 1);
  ce.set_bytes(args, 2);
  if (param_slot_ >= 0) {
    // The low word of the 64-bit offset; the high word stays 0. A replay
    // writes only offsets the rows fit at.
    kq_param_site(2, 56, param_slot_, 1, 0, 0, args.cap - x.shape(2));
  }
  const size_t tg = x.size() < 256 ? x.size() : 256;
  ce.dispatch_threads(MTL::Size(x.size(), 1, 1), MTL::Size(tg, 1, 1));
}

#else // !_METAL_

void KQuantKVAppend::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_append] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVAppend::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& buf = inputs[0];
  auto& out = outputs[0];
  const int64_t offset = param_slot_ >= 0
      ? int64_t(kq_param_value(inputs[2], param_slot_))
      : offset_;
  kq_kv_append_check(offset, inputs[1].shape(2), out.shape(2));
  const bool shared = buf.flags().row_contiguous;
  if (shared) {
    out.copy_shared_buffer(buf);
  } else {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(inputs[0]);
  encoder.set_input_array(inputs[1]);
  encoder.set_output_array(out);
  encoder.dispatch([buf = mx::array::unsafe_weak_copy(inputs[0]),
                    x = mx::array::unsafe_weak_copy(inputs[1]),
                    out = mx::array::unsafe_weak_copy(out),
                    shared,
                    offset]() mutable {
    const size_t item = out.itemsize();
    char* op = out.data<char>();
    if (!shared) {
      const char* bp = buf.data<char>();
      const int64_t n = static_cast<int64_t>(buf.size());
      for (int64_t i = 0; i < n; i++) {
        const int64_t loc = elem_to_loc64(i, buf.shape(), buf.strides());
        std::memcpy(op + i * item, bp + loc * item, item);
      }
    }
    const int64_t H = x.shape(1);
    const int64_t n = x.shape(2);
    const int64_t D = x.shape(3);
    const int64_t cap = out.shape(2);
    const char* xp = x.data<char>();
    const int64_t total = static_cast<int64_t>(x.size());
    for (int64_t i = 0; i < total; i++) {
      int64_t rem = i;
      const int64_t d = rem % D;
      rem /= D;
      const int64_t t = rem % n;
      rem /= n;
      const int64_t h = rem % H;
      const int64_t b = rem / H;
      const int64_t dst = ((b * H + h) * cap + offset + t) * D + d;
      std::memcpy(
          op + dst * item,
          xp + elem_to_loc64(i, x.shape(), x.strides()) * item,
          item);
    }
  });
}

mx::array kv_append(
    mx::array buf,
    mx::array x,
    int64_t offset,
    mx::StreamOrDevice s_,
    const std::optional<mx::array>& params,
    int offset_slot) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_append]";
  if (params &&
      (params->dtype() != mx::int32 || params->ndim() != 1 || offset_slot < 0 ||
       offset_slot >= params->size())) {
    throw std::invalid_argument(
        op + " params must be an int32 vector holding offset_slot.");
  }
  // The offset is read on the host when the append is encoded.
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
  if (buf.itemsize() != 1 && buf.itemsize() != 2 && buf.itemsize() != 4) {
    throw std::invalid_argument(op + " dtype must be 1, 2 or 4 bytes wide.");
  }
  if (buf.shape(0) != x.shape(0) || buf.shape(1) != x.shape(1) ||
      buf.shape(3) != x.shape(3)) {
    throw std::invalid_argument(op + " x must match buf in axes 0, 1 and 3.");
  }
  if (offset < 0 || offset + x.shape(2) > buf.shape(2)) {
    throw std::invalid_argument(
        op + " rows [offset, offset + x.shape[2]) must lie within buf.");
  }
  if (x.size() > UINT32_MAX) {
    throw std::invalid_argument(
        op + " x must have at most 4294967295 elements.");
  }
  // Read before the move: argument evaluation order is unspecified, and GCC
  // moves buf first.
  auto shape = buf.shape();
  auto dtype = buf.dtype();
  std::vector<mx::array> inputs = {std::move(buf), std::move(x)};
  if (params) {
    inputs.push_back(*params);
  }
  return mx::array(
      std::move(shape),
      dtype,
      std::make_shared<KQuantKVAppend>(s, offset, params ? offset_slot : -1),
      std::move(inputs));
}

std::optional<uintptr_t> buffer_id(const mx::array& a) {
  // An evaluated array has its memory even while its kernel is in flight.
  if (a.status() == mx::array::Status::unscheduled ||
      a.data_shared_ptr() == nullptr) {
    return std::nullopt;
  }
  const void* ptr = a.buffer().ptr();
  if (ptr == nullptr) {
    return std::nullopt;
  }
  return reinterpret_cast<uintptr_t>(ptr);
}

#ifdef _METAL_

void KQuantKVAppendBatch::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  const int B = static_cast<int>(outputs.size());
  const auto& x = inputs[B];
  for (int i = 0; i < B; i++) {
    const auto& buf = inputs[i];
    auto& out = outputs[i];
    if (buf.size() == 0 || buf.flags().row_contiguous) {
      out.copy_shared_buffer(buf);
    } else {
      kq_dense_copy_into_gpu(buf, out, s);
    }
  }
  if (x.size() == 0) {
    return;
  }
  struct {
    int B_chunk;
    int b0;
    int H;
    int n;
    int D;
    int64_t strides[4];
    int64_t cap[16];
    int64_t offset[16];
    int64_t size;
  } args{};
  args.H = x.shape(1);
  args.n = x.shape(2);
  args.D = x.shape(3);
  for (int i = 0; i < 4; i++) {
    args.strides[i] = x.strides()[i];
  }
  auto& d = mx::metal::device(s.device);
  auto kernel =
      kq_get_kernel(d, "kq_kv_append_batch_" + std::to_string(x.itemsize()));
  auto& ce = mx::metal::get_command_encoder(s);
  auto cc = ce.start_concurrent();
  for (int b0 = 0; b0 < B; b0 += 16) {
    const int chunk = std::min(16, B - b0);
    args.B_chunk = chunk;
    args.b0 = b0;
    args.size = int64_t(chunk) * args.H * args.n * args.D;
    for (int j = 0; j < 16; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      args.cap[j] = outputs[bi].shape(2);
      args.offset[j] = offsets_[bi];
    }
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(x, 0);
    ce.set_bytes(args, 1);
    for (int j = 0; j < 16; j++) {
      const int bi = b0 + std::min(j, chunk - 1);
      ce.set_output_array(outputs[bi], 2 + j);
    }
    const size_t max_tg =
        std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup());
    const size_t tg =
        std::min<size_t>(args.size < 256 ? size_t(args.size) : 256, max_tg);
    ce.dispatch_threads(
        MTL::Size(size_t(args.size), 1, 1), MTL::Size(tg, 1, 1));
  }
}

#else // !_METAL_

void KQuantKVAppendBatch::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.kv_append_batch] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantKVAppendBatch::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const int B = static_cast<int>(outputs.size());
  std::vector<bool> shared(B);
  for (int i = 0; i < B; i++) {
    shared[i] = inputs[i].flags().row_contiguous;
    if (shared[i]) {
      outputs[i].copy_shared_buffer(inputs[i]);
    } else {
      outputs[i].set_data(mx::allocator::malloc(outputs[i].nbytes()));
    }
  }
  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (int i = 0; i <= B; i++) {
    encoder.set_input_array(inputs[i]);
  }
  for (int i = 0; i < B; i++) {
    encoder.set_output_array(outputs[i]);
  }
  std::vector<mx::array> bufs_w;
  std::vector<mx::array> outs_w;
  bufs_w.reserve(B);
  outs_w.reserve(B);
  for (int i = 0; i < B; i++) {
    bufs_w.push_back(mx::array::unsafe_weak_copy(inputs[i]));
    outs_w.push_back(mx::array::unsafe_weak_copy(outputs[i]));
  }
  auto x_w = mx::array::unsafe_weak_copy(inputs[B]);
  auto offsets = offsets_;
  encoder.dispatch([bufs_w = std::move(bufs_w),
                    outs_w = std::move(outs_w),
                    x = std::move(x_w),
                    shared = std::move(shared),
                    offsets = std::move(offsets),
                    B]() mutable {
    const int64_t item = static_cast<int64_t>(x.itemsize());
    const int64_t H = x.shape(1);
    const int64_t n = x.shape(2);
    const int64_t D = x.shape(3);
    const char* xp = x.data<char>();
    for (int b = 0; b < B; b++) {
      char* op = outs_w[b].data<char>();
      if (!shared[b]) {
        const char* bp = bufs_w[b].data<char>();
        const int64_t bn = static_cast<int64_t>(bufs_w[b].size());
        for (int64_t i = 0; i < bn; i++) {
          const int64_t loc =
              elem_to_loc64(i, bufs_w[b].shape(), bufs_w[b].strides());
          std::memcpy(
              op + i * item, bp + loc * item, static_cast<size_t>(item));
        }
      }
      const int64_t cap = outs_w[b].shape(2);
      const int64_t off = offsets[b];
      for (int64_t h = 0; h < H; h++) {
        for (int64_t t = 0; t < n; t++) {
          for (int64_t d = 0; d < D; d++) {
            const int64_t flat = ((b * H + h) * n + t) * D + d;
            const int64_t dst = (h * cap + off + t) * D + d;
            std::memcpy(
                op + dst * item,
                xp + elem_to_loc64(flat, x.shape(), x.strides()) * item,
                static_cast<size_t>(item));
          }
        }
      }
    }
  });
}

std::vector<mx::array> kv_append_batch(
    std::vector<mx::array> bufs,
    mx::array x,
    std::vector<int64_t> offsets,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.kv_append_batch]";
  const int B = static_cast<int>(bufs.size());
  if (B == 0) {
    throw std::invalid_argument(op + " bufs must be non-empty.");
  }
  if (static_cast<int>(offsets.size()) != B) {
    throw std::invalid_argument(op + " offsets length must match bufs length.");
  }
  if (x.ndim() != 4 || x.shape(0) != B) {
    throw std::invalid_argument(op + " x must be [B, H, n, D] matching bufs.");
  }
  if (x.itemsize() != 1 && x.itemsize() != 2 && x.itemsize() != 4) {
    throw std::invalid_argument(op + " dtype must be 1, 2 or 4 bytes wide.");
  }
  if (x.size() > UINT32_MAX) {
    throw std::invalid_argument(
        op + " x must have at most 4294967295 elements.");
  }
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(B);
  out_dtypes.reserve(B);
  for (int i = 0; i < B; i++) {
    const auto& b = bufs[i];
    if (b.ndim() != 4 || b.shape(0) != 1 || b.shape(1) != x.shape(1) ||
        b.shape(3) != x.shape(3)) {
      throw std::invalid_argument(
          op + " each buf must be [1, H, cap, D] matching x.");
    }
    if (b.dtype() != x.dtype()) {
      throw std::invalid_argument(op + " each buf must match x dtype.");
    }
    if (offsets[i] < 0 || x.shape(2) > b.shape(2) ||
        offsets[i] > b.shape(2) - x.shape(2)) {
      throw std::invalid_argument(
          op + " rows [offset, offset + n) must lie within buf.");
    }
    out_shapes.push_back(b.shape());
    out_dtypes.push_back(b.dtype());
  }
  std::vector<mx::array> inputs;
  inputs.reserve(B + 1);
  for (auto& b : bufs) {
    inputs.push_back(std::move(b));
  }
  inputs.push_back(std::move(x));
  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<KQuantKVAppendBatch>(s, std::move(offsets)),
      std::move(inputs));
}

#ifdef _METAL_

void KQuantSlotWrite::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& out = outputs[0];
  const auto& buf = inputs[0];
  const auto& x_in = inputs[1];
  const auto& slots_in = inputs[2];
  if (buf.size() == 0 || buf.flags().row_contiguous) {
    out.copy_shared_buffer(buf);
  } else {
    kq_dense_copy_into_gpu(buf, out, s);
  }
  if (buf.size() == 0 || x_in.size() == 0) {
    return;
  }
  auto& ce = mx::metal::get_command_encoder(s);
  mx::array x = x_in;
  const bool x_aliases_out = x.buffer().ptr() == out.buffer().ptr();
  if (!x.flags().row_contiguous || x_aliases_out) {
    mx::array tmp(x.shape(), x.dtype(), nullptr, {});
    if (x.flags().row_contiguous && (x.itemsize() > 4 || x.ndim() > 8)) {
      // Copy contiguous >4-byte or >8-D buffer as 1-D uint32/uint8 bytes so
      // kq_dense_copy_into_gpu handles any dtype/rank cleanly.
      const bool mul4 = (x.nbytes() % 4 == 0) && (x.offset() % 4 == 0);
      const size_t n_elems = mul4 ? x.nbytes() / 4 : x.nbytes();
      if (n_elems > static_cast<size_t>(INT32_MAX)) {
        throw std::invalid_argument(
            "[mlx_kquant.slot_write] self-aliasing unaligned >2 GiB copy "
            "exceeds 1-D limit.");
      }
      const mx::Dtype cdt = mul4 ? mx::uint32 : mx::uint8;
      const int n = static_cast<int>(n_elems);
      mx::array x_flat({n}, cdt, nullptr, {});
      x_flat.copy_shared_buffer(x, {1}, x.flags(), n_elems, 0);
      mx::array t_flat({n}, cdt, nullptr, {});
      kq_dense_copy_into_gpu(x_flat, t_flat, s);
      tmp.copy_shared_buffer(t_flat, x.strides(), x.flags(), x.size(), 0);
    } else {
      kq_dense_copy_into_gpu(x, tmp, s);
    }
    ce.add_temporary(tmp);
    x = std::move(tmp);
  }
  mx::array slots = slots_in;
  if (!slots.flags().row_contiguous) {
    mx::array tmp(slots.shape(), slots.dtype(), nullptr, {});
    kq_dense_copy_into_gpu(slots, tmp, s);
    ce.add_temporary(tmp);
    slots = std::move(tmp);
  }
  const int64_t M = x.shape(0);
  const int64_t cap = out.shape(0);
  const int64_t row_bytes =
      static_cast<int64_t>(x.size() / static_cast<size_t>(M)) *
      static_cast<int64_t>(x.itemsize());
  const bool use16 = (row_bytes % 16 == 0) && (x.offset() % 16 == 0) &&
      (out.offset() % 16 == 0);
  const int64_t unit_bytes = use16 ? 16 : 1;
  struct {
    int64_t M;
    int64_t cap;
    int64_t row_units;
  } args{M, cap, row_bytes / unit_bytes};
  const int64_t total = M * args.row_units;
  auto& d = mx::metal::device(s.device);
  auto kernel =
      kq_get_kernel(d, use16 ? "kq_slot_write_16" : "kq_slot_write_1");
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(slots, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(args, 3);
  const size_t max_tg =
      std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup());
  const size_t tg =
      std::min<size_t>(total < 256 ? static_cast<size_t>(total) : 256, max_tg);
  ce.dispatch_threads(
      MTL::Size(static_cast<size_t>(total), 1, 1), MTL::Size(tg, 1, 1));
}

#else // !_METAL_

void KQuantSlotWrite::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.slot_write] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantSlotWrite::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& buf = inputs[0];
  auto& out = outputs[0];
  const bool shared = buf.size() == 0 || buf.flags().row_contiguous;
  if (shared) {
    out.copy_shared_buffer(buf);
  } else {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(inputs[0]);
  encoder.set_input_array(inputs[1]);
  encoder.set_input_array(inputs[2]);
  encoder.set_output_array(out);
  encoder.dispatch([buf = mx::array::unsafe_weak_copy(inputs[0]),
                    x = mx::array::unsafe_weak_copy(inputs[1]),
                    slots = mx::array::unsafe_weak_copy(inputs[2]),
                    out = mx::array::unsafe_weak_copy(out),
                    shared]() mutable {
    const size_t item = out.itemsize();
    char* op = out.data<char>();
    if (!shared) {
      const char* bp = buf.data<char>();
      const int64_t bn = static_cast<int64_t>(buf.size());
      for (int64_t i = 0; i < bn; i++) {
        const int64_t loc = elem_to_loc64(i, buf.shape(), buf.strides());
        std::memcpy(op + i * item, bp + loc * item, item);
      }
    }
    const int64_t M = x.shape(0);
    if (out.size() == 0 || M == 0 || x.size() == 0) {
      return;
    }
    const int64_t cap = out.shape(0);
    const int64_t row_elems =
        static_cast<int64_t>(x.size()) / static_cast<int64_t>(M);
    const size_t row_bytes = static_cast<size_t>(row_elems) * item;
    std::vector<char> x_copy;
    const bool x_aliases_out = x.buffer().ptr() == out.buffer().ptr();
    const bool x_contig = x.flags().row_contiguous;
    if (x_aliases_out) {
      x_copy.resize(static_cast<size_t>(x.size()) * item);
      const char* xp_raw = x.data<char>();
      if (x_contig) {
        std::memcpy(x_copy.data(), xp_raw, x_copy.size());
      } else {
        const int64_t xn = static_cast<int64_t>(x.size());
        for (int64_t i = 0; i < xn; i++) {
          const int64_t xloc = elem_to_loc64(i, x.shape(), x.strides());
          std::memcpy(x_copy.data() + i * item, xp_raw + xloc * item, item);
        }
      }
    }
    const char* xp = x_aliases_out ? x_copy.data() : x.data<char>();
    const bool x_flat = x_aliases_out || x_contig;
    const int32_t* sp = slots.data<int32_t>();
    const bool s_contig = slots.flags().row_contiguous;
    for (int64_t m = 0; m < M; m++) {
      const int64_t sloc =
          s_contig ? m : elem_to_loc64(m, slots.shape(), slots.strides());
      const int64_t s = static_cast<int64_t>(sp[sloc]);
      if (s < 0 || s >= cap) {
        continue;
      }
      if (x_flat) {
        std::memcpy(
            op + static_cast<size_t>(s) * row_bytes,
            xp + static_cast<size_t>(m) * row_bytes,
            row_bytes);
      } else {
        for (int64_t j = 0; j < row_elems; j++) {
          const int64_t flat = m * row_elems + j;
          const int64_t xloc = elem_to_loc64(flat, x.shape(), x.strides());
          std::memcpy(op + (s * row_elems + j) * item, xp + xloc * item, item);
        }
      }
    }
  });
}

mx::array
slot_write(mx::array buf, mx::array x, mx::array slots, mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.slot_write]";
  if (buf.ndim() < 1 || x.ndim() != buf.ndim()) {
    throw std::invalid_argument(
        op + " buf and x must have the same rank >= 1.");
  }
  if (buf.dtype() != x.dtype()) {
    throw std::invalid_argument(op + " x must have the dtype of buf.");
  }
  for (int i = 1; i < buf.ndim(); i++) {
    if (buf.shape(i) != x.shape(i)) {
      throw std::invalid_argument(
          op + " x must match buf on every axis after axis 0.");
    }
  }
  if (slots.ndim() != 1 || slots.dtype() != mx::int32 ||
      slots.shape(0) != x.shape(0)) {
    throw std::invalid_argument(
        op + " slots must be a 1-D int32 array matching x.shape[0].");
  }
  if (x.nbytes() > UINT32_MAX) {
    throw std::invalid_argument(op + " x exceeds 4 GiB dispatch limit.");
  }
  if (s.device == mx::Device::gpu) {
    // kq_dense_copy_into_gpu supports 1/2/4-byte dtypes and <= 8 dims; densify
    // wider dtypes or higher-rank inputs upfront via mx::contiguous when they
    // are unscheduled or non-contiguous (unscheduled views report
    // row_contiguous == true until evaluated).
    if ((buf.itemsize() > 4 || buf.ndim() > 8) &&
        (buf.status() == mx::array::Status::unscheduled ||
         !buf.flags().row_contiguous)) {
      buf = mx::contiguous(buf, false, s);
    }
    if ((x.itemsize() > 4 || x.ndim() > 8) &&
        (x.status() == mx::array::Status::unscheduled ||
         !x.flags().row_contiguous)) {
      x = mx::contiguous(x, false, s);
    }
  }
  auto shape = buf.shape();
  auto dtype = buf.dtype();
  std::vector<mx::array> inputs = {
      std::move(buf), std::move(x), std::move(slots)};
  return mx::array(
      std::move(shape),
      dtype,
      std::make_shared<KQuantSlotWrite>(s),
      std::move(inputs));
}

} // namespace mlx_kquant

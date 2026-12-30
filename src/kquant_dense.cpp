// Dense matrix rows for weight operands, decided at eval.
//
// The matmul kernels walk the last two dims of a packed weight as dense
// rows. An op builder can check that only on an array that has memory: an
// unevaluated view reports the default dense strides at build time, so a
// lazy w[0::2] looks dense and the kernel then reads the rows in between.
// kq_matrix_dense keeps the build-time check for an array with memory and
// gives any other array a KQuantMatrixDense node. The node aliases an input
// whose matrix rows are dense, whatever the stride of its leading dims and
// the size of its buffer, and copies any other input row-major.
// kq_row_major is the same for an operand that a kernel reads as one
// row-major run, such as the bytes dequantize decodes: there the node
// aliases only an input that is row-major in all of its dims.
//
// The _gpu forms decide inside a primitive's own eval, where every input
// has memory: they return the input when its layout is the one the kernel
// reads and a row-major copy otherwise. An op uses them for an operand that
// is unevaluated on most calls, such as an activation, which then costs no
// node when it is dense.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"

#ifdef _METAL_
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

// Dtypes and ranks the copy kernels take (kq_lora_densify_<itemsize>).
bool dense_copy_ok(const mx::array& a) {
  const size_t isz = a.itemsize();
  return (isz == 1 || isz == 2 || isz == 4) && a.ndim() <= 8;
}

} // namespace

mx::array kq_matrix_dense(const mx::array& x, const mx::Stream& s) {
  if (x.status() != mx::array::Status::unscheduled) {
    if (kq_matrix_rows_dense(x)) {
      return x;
    }
    if (x.offset() % x.itemsize() != 0 &&
        (dense_copy_ok(x) || (x.itemsize() == 8 && x.ndim() <= 8))) {
      return mx::array(
          x.shape(), x.dtype(), std::make_shared<KQuantMatrixDense>(s), {x});
    }
    return mx::contiguous(x, false, s);
  }
  // One element or none has no layout to get wrong.
  if (x.size() <= 1) {
    return x;
  }
  if (!dense_copy_ok(x)) {
    return mx::contiguous(x, false, s);
  }
  return mx::array(
      x.shape(), x.dtype(), std::make_shared<KQuantMatrixDense>(s), {x});
}

mx::array kq_row_major(const mx::array& x, const mx::Stream& s) {
  if (x.status() != mx::array::Status::unscheduled) {
    if (x.flags().row_contiguous) {
      return x;
    }
    if (x.offset() % x.itemsize() != 0 &&
        (dense_copy_ok(x) || (x.itemsize() == 8 && x.ndim() <= 8))) {
      return mx::array(
          x.shape(),
          x.dtype(),
          std::make_shared<KQuantMatrixDense>(s, true),
          {x});
    }
    return mx::contiguous(x, false, s);
  }
  if (x.size() <= 1) {
    return x;
  }
  if (!dense_copy_ok(x)) {
    return mx::contiguous(x, false, s);
  }
  return mx::array(
      x.shape(), x.dtype(), std::make_shared<KQuantMatrixDense>(s, true), {x});
}

mx::array kq_row_major_weight(const mx::array& w, const mx::Stream& s) {
  if (w.status() == mx::array::Status::unscheduled && w.size() > UINT32_MAX) {
    return mx::contiguous(w, false, s);
  }
  return kq_row_major(w, s);
}

bool KQuantMatrixDense::passes(const mx::array& in) const {
  if (in.size() == 0) {
    return true;
  }
  return whole_ ? in.flags().row_contiguous : kq_matrix_rows_dense(in);
}

#ifdef _METAL_

namespace {

// Copies a (any strides or byte offset) into out (row-major, allocated).
void dense_copy_gpu(const mx::array& a, mx::array& out, const mx::Stream& s) {
  if (a.size() == 0) {
    return;
  }
  const size_t isz = a.itemsize();
  const bool byte_mode = (a.offset() % isz != 0) || (isz == 8);
  if (!(isz == 1 || isz == 2 || isz == 4 || isz == 8) || a.ndim() > 8) {
    throw std::invalid_argument(
        "[mlx_kquant] a strided view must have a 1-, 2-, 4- or 8-byte dtype "
        "and at most 8 dims.");
  }
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);
  // KqLoraDensifyArgs in kq_lora_epilogue.h.
  struct {
    int shape[8];
    int64_t strides[8];
    int ndim;
    int _pad;
    int64_t size;
  } args{};
  size_t total_threads = 0;
  std::string kname;
  if (byte_mode) {
    // Byte-wise copy through kq_lora_densify_1 avoids misaligned 16-/32-bit
    // Metal buffer bindings when a.offset() % itemsize != 0 (and handles
    // 8-byte dtypes without extra kernel instantiations).
    if (a.nbytes() > UINT32_MAX) {
      throw std::invalid_argument(
          "[mlx_kquant] a byte-misaligned or 8-byte view of more than "
          "4294967295 bytes cannot be copied at eval. Evaluate a contiguous "
          "copy of it first, for example with mx.contiguous(w).");
    }
    const int64_t isz64 = static_cast<int64_t>(isz);
    if (a.flags().row_contiguous) {
      if (a.nbytes() <= static_cast<size_t>(INT32_MAX)) {
        args.ndim = 1;
        args.shape[0] = static_cast<int>(a.nbytes());
        args.strides[0] = 1;
      } else {
        // isz >= 2 so a.size() == a.nbytes() / isz <= INT32_MAX.
        args.ndim = 2;
        args.shape[0] = static_cast<int>(a.size());
        args.strides[0] = isz64;
        args.shape[1] = static_cast<int>(isz);
        args.strides[1] = 1;
      }
    } else {
      // Collapse size-1 and adjacent contiguous dims so an inner byte dim
      // (shape=isz, stride=1) fits within the 8-dim KqLoraDensifyArgs limit.
      int c_shape[8];
      int64_t c_stride[8];
      int nc = 0;
      for (int i = 0; i < static_cast<int>(a.ndim()); i++) {
        const int dim = a.shape(i);
        const int64_t st = a.strides()[i];
        if (dim == 1) {
          continue;
        }
        if (nc > 0 && c_stride[nc - 1] == st * dim &&
            static_cast<int64_t>(c_shape[nc - 1]) * dim <= INT32_MAX) {
          c_shape[nc - 1] *= dim;
          c_stride[nc - 1] = st;
        } else {
          c_shape[nc] = dim;
          c_stride[nc] = st;
          nc++;
        }
      }
      if (nc > 7) {
        throw std::invalid_argument(
            "[mlx_kquant] a byte-misaligned strided view with more than 7 "
            "non-contiguous dims cannot be copied at eval. Evaluate a "
            "contiguous copy of it first, for example with mx.contiguous(w).");
      }
      for (int i = 0; i < nc; i++) {
        args.shape[i] = c_shape[i];
        args.strides[i] = c_stride[i] * isz64;
      }
      args.shape[nc] = static_cast<int>(isz);
      args.strides[nc] = 1;
      args.ndim = nc + 1;
    }
    args.size = static_cast<int64_t>(a.nbytes());
    total_threads = a.nbytes();
    kname = "kq_lora_densify_1";
  } else {
    // The copy kernel indexes its threads with 32 bits.
    if (a.size() > UINT32_MAX) {
      throw std::invalid_argument(
          "[mlx_kquant] a strided view of more than 4294967295 elements "
          "cannot be copied at eval. Evaluate a contiguous copy of it first, "
          "for example with mx.contiguous(w).");
    }
    for (int i = 0; i < static_cast<int>(a.ndim()); i++) {
      args.shape[i] = a.shape(i);
      args.strides[i] = a.strides()[i];
    }
    args.ndim = static_cast<int>(a.ndim());
    args.size = static_cast<int64_t>(a.size());
    total_threads = a.size();
    kname = "kq_lora_densify_" + std::to_string(isz);
  }
  auto kernel = kq_get_kernel(d, kname);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(a, 0);
  ce.set_output_array(out, 1);
  ce.set_bytes(args, 2);
  const size_t tg = std::min<size_t>(
      total_threads,
      std::min<size_t>(
          256, std::max<size_t>(1, kernel->maxTotalThreadsPerThreadgroup())));
  ce.dispatch_threads(MTL::Size(total_threads, 1, 1), MTL::Size(tg, 1, 1));
}

} // namespace

mx::array kq_dense_copy_gpu(const mx::array& a, const mx::Stream& s) {
  mx::array t(a.shape(), a.dtype(), nullptr, {});
  t.set_data(mx::allocator::malloc(t.nbytes()));
  dense_copy_gpu(a, t, s);
  mx::metal::get_command_encoder(s).add_temporary(t);
  return t;
}

void kq_dense_copy_into_gpu(
    const mx::array& a,
    mx::array& out,
    const mx::Stream& s) {
  out.set_data(mx::allocator::malloc(out.nbytes()));
  dense_copy_gpu(a, out, s);
}

mx::array kq_matrix_dense_gpu(const mx::array& a, const mx::Stream& s) {
  if (a.size() == 0 || kq_matrix_rows_dense(a)) {
    return a;
  }
  return kq_dense_copy_gpu(a, s);
}

mx::array kq_row_major_gpu(const mx::array& a, const mx::Stream& s) {
  if (a.size() == 0 || a.flags().row_contiguous) {
    return a;
  }
  return kq_dense_copy_gpu(a, s);
}

namespace {

// The copy of an operand that does not start on its kernels' alignment,
// logged under KQ_QMM_LOG with the byte offset it came at.
mx::array aligned_copy(
    const mx::array& a,
    const mx::Stream& s,
    const char* what,
    int align) {
  if (kq_qmm_log_on()) {
    std::fprintf(
        stderr,
        "[kq align] %s xin=%d\n",
        what,
        static_cast<int>(a.offset() % align));
  }
  return kq_dense_copy_gpu(a, s);
}

} // namespace

mx::array kq_x_aligned_gpu(
    const mx::array& a,
    const mx::Stream& s,
    const char* what,
    int align) {
  if (a.size() == 0 || (a.flags().row_contiguous && a.offset() % align == 0)) {
    return a;
  }
  return aligned_copy(a, s, what, align);
}

mx::array kq_strides_aligned_gpu(
    const mx::array& a,
    const mx::Stream& s,
    const char* what,
    int align) {
  if (a.size() == 0) {
    return a;
  }
  const int nd = static_cast<int>(a.ndim());
  bool ok = a.offset() % align == 0 &&
      (nd == 0 || a.shape(nd - 1) == 1 || a.strides()[nd - 1] == 1);
  for (int i = 0; ok && i + 1 < nd; i++) {
    ok = a.shape(i) == 1 ||
        (a.strides()[i] * static_cast<int64_t>(a.itemsize())) % align == 0;
  }
  return ok ? a : aligned_copy(a, s, what, align);
}

mx::array kq_unit_stride_gpu(const mx::array& a, const mx::Stream& s) {
  if (a.size() == 0 || a.ndim() == 0 || a.strides().back() == 1) {
    return a;
  }
  return kq_dense_copy_gpu(a, s);
}

void KQuantMatrixDense::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& in = inputs[0];
  auto& out = outputs[0];
  if (passes(in)) {
    out.copy_shared_buffer(in);
    return;
  }
  out.set_data(mx::allocator::malloc(out.nbytes()));
  dense_copy_gpu(in, out, stream());
}

#else // !_METAL_

mx::array kq_matrix_dense_gpu(const mx::array&, const mx::Stream&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

mx::array kq_dense_copy_gpu(const mx::array&, const mx::Stream&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

void kq_dense_copy_into_gpu(const mx::array&, mx::array&, const mx::Stream&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

mx::array kq_row_major_gpu(const mx::array&, const mx::Stream&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

mx::array
kq_x_aligned_gpu(const mx::array&, const mx::Stream&, const char*, int) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

mx::array
kq_strides_aligned_gpu(const mx::array&, const mx::Stream&, const char*, int) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

mx::array kq_unit_stride_gpu(const mx::array&, const mx::Stream&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

void KQuantMatrixDense::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant] GPU eval requires a Metal build.");
}

#endif // _METAL_

void KQuantMatrixDense::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& in = inputs[0];
  auto& out = outputs[0];
  if (passes(in)) {
    out.copy_shared_buffer(in);
    return;
  }
  out.set_data(mx::allocator::malloc(out.nbytes()));
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(in);
  encoder.set_output_array(out);
  encoder.dispatch([src = mx::array::unsafe_weak_copy(in),
                    dst = mx::array::unsafe_weak_copy(out)]() mutable {
    const size_t isz = src.itemsize();
    const char* ip = src.data<char>();
    char* op = dst.data<char>();
    const int64_t n = static_cast<int64_t>(src.size());
    for (int64_t i = 0; i < n; i++) {
      const int64_t loc = elem_to_loc64(i, src.shape(), src.strides());
      std::memcpy(op + i * isz, ip + loc * static_cast<int64_t>(isz), isz);
    }
  });
}

// The output holds the input's values, so the cotangent passes through: an
// activation laid out by kq_matrix_dense (gather_qmm's x) trains as one
// laid out by mx::contiguous.
std::vector<mx::array> KQuantMatrixDense::vjp(
    const std::vector<mx::array>&,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>&,
    const std::vector<mx::array>&) {
  return {cotangents[0]};
}

} // namespace mlx_kquant

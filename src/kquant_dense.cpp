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
    return kq_matrix_rows_dense(x) ? x : mx::contiguous(x, false, s);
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
    return x.flags().row_contiguous ? x : mx::contiguous(x, false, s);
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

// Copies a (any strides) into out (row-major, allocated) with one thread
// per element.
void dense_copy_gpu(const mx::array& a, mx::array& out, const mx::Stream& s) {
  if (!dense_copy_ok(a)) {
    throw std::invalid_argument(
        "[mlx_kquant] a strided view must have a 1-, 2- or 4-byte dtype "
        "and at most 8 dims.");
  }
  // The copy kernel indexes its threads with 32 bits.
  if (a.size() > UINT32_MAX) {
    throw std::invalid_argument(
        "[mlx_kquant] a strided view of more than 4294967295 elements "
        "cannot be copied at eval. Evaluate a contiguous copy of it first, "
        "for example with mx.contiguous(w).");
  }
  auto& d = mx::metal::device(s.device);
  auto& ce = mx::metal::get_command_encoder(s);
  // KqLoraDensifyArgs in kq_lora_epilogue.h.
  struct {
    int shape[8];
    int64_t strides[8];
    int ndim;
    int64_t size;
  } args{};
  for (int i = 0; i < static_cast<int>(a.ndim()); i++) {
    args.shape[i] = a.shape(i);
    args.strides[i] = a.strides()[i];
  }
  args.ndim = static_cast<int>(a.ndim());
  args.size = static_cast<int64_t>(a.size());
  auto kernel =
      kq_get_kernel(d, "kq_lora_densify_" + std::to_string(a.itemsize()));
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(a, 0);
  ce.set_output_array(out, 1);
  ce.set_bytes(args, 2);
  const size_t tg = a.size() < 1024 ? a.size() : 1024;
  ce.dispatch_threads(MTL::Size(a.size(), 1, 1), MTL::Size(tg, 1, 1));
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

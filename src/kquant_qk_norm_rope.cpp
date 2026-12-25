// Fused per-head RMSNorm and optional interleaved RoPE of attention q and k
// (see kq_qk_norm_rope.h for the kernel). On the GPU one dispatch reads q
// [B, L, Hq, D] and k [B, L, Hk, D] through their strides and writes both in
// the [B, H, L, D] attention layout. CPU streams, and head dims without a
// kernel, run the same math as a composition of stock ops: f32 throughout,
// one round at the end.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string

#include "mlx/fast.h"
#include "mlx/ops.h"

#ifdef _METAL_
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

// Head dims with a kernel; each is a multiple of 32 so a 16-lane group
// holds an even number of elements per lane.
bool qknr_kernel_dim(int D) {
  return D == 64 || D == 96 || D == 128 || D == 256;
}

// Non-interleaved (NeoX split-half) kernel needs half = rotary_dims / 2 to be
// a power-of-2 multiple (1, 2, 4 or 8) of EPL = D / 16 so simd_shuffle_xor
// pairs every half in registers with zero threadgroup memory.
bool qknr_neox_kernel_ok(int D, int rotary_dims) {
  const int epl = D / 16;
  const int half = rotary_dims / 2;
  if (half <= 0 || half % epl != 0) {
    return false;
  }
  const int lanes = half / epl;
  return lanes == 1 || lanes == 2 || lanes == 4 || lanes == 8;
}

// f32 rms_norm over the last axis, then optional interleaved or split-half
// RoPE, written as [B, H, L, D]. cos/sin are either empty (norm-only),
// [L, P] (shared table), or [B_or_1, L, P] (from direct base + offsets).
mx::array qknr_compose(
    const mx::array& x,
    const mx::array& w,
    const std::optional<mx::array>& cos,
    const std::optional<mx::array>& sin,
    float eps,
    bool traditional,
    int rotary_dims,
    mx::Stream s) {
  const int B = x.shape(0);
  const int L = x.shape(1);
  const int H = x.shape(2);
  const int D = x.shape(3);
  const int RD = rotary_dims > 0 ? rotary_dims : D;
  const int P = RD / 2;
  mx::array y = [&] {
    if (!traditional) {
      auto wn = w.dtype() == x.dtype() ? w : mx::astype(w, x.dtype(), s);
      return mx::astype(mx::fast::rms_norm(x, wn, eps, s), mx::float32, s);
    }
    auto xf = mx::astype(x, mx::float32, s);
    auto wf = w.dtype() == mx::float32 ? w : mx::astype(w, mx::float32, s);
    auto ms = mx::mean(mx::square(xf, s), -1, true, s);
    auto inv = mx::rsqrt(mx::add(ms, mx::array(eps, mx::float32), s), s);
    return mx::multiply(mx::multiply(xf, inv, s), wf, s);
  }();
  mx::array o = y;
  if (cos.has_value()) {
    const int cb = cos->ndim() == 3 ? cos->shape(0) : 1;
    auto c = mx::reshape(*cos, {cb, L, 1, P}, s);
    auto sn = mx::reshape(*sin, {cb, L, 1, P}, s);
    auto y_rot = RD == D ? y : mx::slice(y, {0, 0, 0, 0}, {B, L, H, RD}, s);
    mx::array rot = y_rot;
    if (traditional) {
      auto yr = mx::reshape(y_rot, {B, L, H, P, 2}, s);
      auto y0 = mx::reshape(
          mx::slice(yr, {0, 0, 0, 0, 0}, {B, L, H, P, 1}, s), {B, L, H, P}, s);
      auto y1 = mx::reshape(
          mx::slice(yr, {0, 0, 0, 0, 1}, {B, L, H, P, 2}, s), {B, L, H, P}, s);
      auto o0 =
          mx::subtract(mx::multiply(y0, c, s), mx::multiply(y1, sn, s), s);
      auto o1 = mx::add(mx::multiply(y0, sn, s), mx::multiply(y1, c, s), s);
      rot = mx::reshape(mx::stack({o0, o1}, -1, s), {B, L, H, RD}, s);
    } else {
      auto y0 = mx::slice(y_rot, {0, 0, 0, 0}, {B, L, H, P}, s);
      auto y1 = mx::slice(y_rot, {0, 0, 0, P}, {B, L, H, RD}, s);
      auto o0 =
          mx::subtract(mx::multiply(y0, c, s), mx::multiply(y1, sn, s), s);
      auto o1 = mx::add(mx::multiply(y0, sn, s), mx::multiply(y1, c, s), s);
      rot = mx::concatenate({o0, o1}, -1, s);
    }
    if (RD < D) {
      auto tail = mx::slice(y, {0, 0, 0, RD}, {B, L, H, D}, s);
      o = mx::concatenate({rot, tail}, -1, s);
    } else {
      o = rot;
    }
  }
  o = mx::astype(o, x.dtype(), s);
  return mx::contiguous(mx::transpose(o, {0, 2, 1, 3}, s), false, s);
}

std::pair<mx::array, mx::array> qknr_direct_tables(
    const mx::array& offsets,
    int L,
    int P,
    float base,
    float scale,
    mx::Stream s) {
  const int ob =
      (offsets.ndim() == 0 || offsets.size() == 1) ? 1 : offsets.shape(0);
  auto off_i = mx::reshape(offsets, {ob, 1}, s);
  auto l_idx = mx::reshape(mx::arange(0, L, 1, mx::int32, s), {1, L}, s);
  auto pos_f = mx::astype(mx::add(off_i, l_idx, s), mx::float32, s);
  auto pos = mx::multiply(pos_f, mx::array(scale, mx::float32), s);
  const float step = static_cast<float>(-std::log2(double(base)) / double(P));
  auto p_idx = mx::arange(0, P, 1, mx::float32, s);
  auto inv_freq = mx::power(
      mx::array(2.0f, mx::float32),
      mx::multiply(p_idx, mx::array(step, mx::float32), s),
      s);
  auto theta = mx::multiply(
      mx::reshape(pos, {ob, L, 1}, s), mx::reshape(inv_freq, {1, 1, P}, s), s);
  return {mx::cos(theta, s), mx::sin(theta, s)};
}

} // namespace

#ifdef _METAL_

namespace {

// Mirror of the Metal-side KQQkNormRopeParams (kq_qk_norm_rope.h); the
// layouts must match field for field.
struct KQQkNormRopeParams {
  int64_t q_b;
  int64_t q_l;
  int64_t q_h;
  int64_t q_d;
  int64_t k_b;
  int64_t k_l;
  int64_t k_h;
  int64_t k_d;
  int32_t L;
  int32_t Hq;
  int32_t Hk;
  int32_t off_stride;
  float eps;
  float neg_log2_base_step;
  float rope_scale;
  int32_t rotary_dims;
};

// Elements per vector load: a lane holds D / 16 elements and loads them 4
// at a time when that count is a multiple of 4, else 2 (head dim 96).
int qknr_vec_width(int D) {
  return (D / 16) % 4 == 0 ? 4 : 2;
}

// True when x can take vector loads: a unit d stride, and every head row
// start aligned to the vector width. Size-1 axes never move the start.
bool qknr_vec_ok(const mx::array& x, int vw) {
  if (x.strides(3) != 1) {
    return false;
  }
  for (int ax = 0; ax < 3; ++ax) {
    if (x.shape(ax) > 1 && x.strides(ax) % vw != 0) {
      return false;
    }
  }
  return x.offset() % (int64_t(vw) * x.itemsize()) == 0;
}

// Simdgroups per threadgroup: a (b, l) row holds total_h head rows, two per
// simdgroup pass. When few rows are launched, spread more simdgroups across
// the heads so decode and verify rows finish in one or two waves.
int qknr_simdgroups(int total_h, int rows, int max_sg) {
  const int passes = (total_h + 1) / 2;
  if (rows <= 64) {
    return std::max(1, std::min({passes, 16, max_sg}));
  }
  for (int n : {5, 6, 4, 3, 8, 2}) {
    if (passes % n == 0 && n <= max_sg) {
      return n;
    }
  }
  return std::max(1, std::min(4, max_sg));
}

} // namespace

void KQuantQkNormRope::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const auto& q = inputs[0];
  const auto& k = inputs[1];
  const int B = q.shape(0);
  const int L = q.shape(1);
  const int Hq = q.shape(2);
  const int Hk = k.shape(2);
  const int D = q.shape(3);
  if (q.size() == 0) {
    return;
  }

  const int vw = qknr_vec_width(D);
  bool vec = qknr_vec_ok(q, vw) && qknr_vec_ok(k, vw);
  int rope_mode = rope_mode_;
  bool w_f32 = inputs[2].dtype() == mx::float32;
  const bool direct_rope = rope_mode == 1 || rope_mode == 3;
  const int off_stride =
      (direct_rope && inputs[4].ndim() == 1 && inputs[4].shape(0) > 1) ? 1 : 0;
  const int rd = rotary_dims_ > 0 ? rotary_dims_ : D;
  const float neg_log2_step = direct_rope
      ? static_cast<float>(-std::log2(double(base_)) / double(rd / 2))
      : 0.0f;
  KQQkNormRopeParams p{
      q.strides(0),
      q.strides(1),
      q.strides(2),
      q.strides(3),
      k.strides(0),
      k.strides(1),
      k.strides(2),
      k.strides(3),
      L,
      Hq,
      Hk,
      off_stride,
      eps_,
      neg_log2_step,
      scale_,
      rd};

  const int rows = B * L;
  const int passes = (Hq + Hk + 1) / 2;
  bool one_pass = rows <= 64;
  const std::string kname =
      "kq_qk_norm_rope_" + kq_type_string(q.dtype()) + "_" + std::to_string(D);
  mx::metal::MTLFCList func_consts = {
      {&vec, MTL::DataType::DataTypeBool, 350},
      {&rope_mode, MTL::DataType::DataTypeInt, 351},
      {&w_f32, MTL::DataType::DataTypeBool, 352},
      {&one_pass, MTL::DataType::DataTypeBool, 353},
  };
  std::string hash = kname + (vec ? "_vec" : "_strided");
  if (rope_mode != 0) {
    hash += "_m" + std::to_string(rope_mode);
  }
  if (!w_f32) {
    hash += "_wt";
  }
  if (one_pass) {
    hash += "_op";
  }
  auto kernel = kq_get_kernel(d, kname, hash, func_consts);
  const int cap = std::min(int(kernel->maxTotalThreadsPerThreadgroup()), 1024);
  const int grid_y = one_pass ? passes : 1;
  const int nsg = one_pass ? 1 : qknr_simdgroups(Hq + Hk, rows, cap / 32);

  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(rope_mode == 0 ? inputs[4] : inputs[2], 4);
  ce.set_input_array(rope_mode == 0 ? inputs[5] : inputs[2], 5);
  ce.set_output_array(outputs[0], 6);
  ce.set_output_array(outputs[1], 7);
  ce.set_bytes(p, 8);
  ce.set_input_array(direct_rope ? inputs[4] : inputs[2], 9);
  ce.dispatch_threadgroups(
      MTL::Size(size_t(rows), size_t(grid_y), 1), MTL::Size(nsg * 32, 1, 1));
}

#else // !_METAL_

void KQuantQkNormRope::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.qk_norm_rope] requires Metal.");
}

#endif

void KQuantQkNormRope::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.qk_norm_rope] CPU streams build the composed ops.");
}

bool KQuantQkNormRope::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantQkNormRope&>(other);
  return eps_ == o.eps_ && rope_mode_ == o.rope_mode_ && base_ == o.base_ &&
      scale_ == o.scale_ && rotary_dims_ == o.rotary_dims_;
}

std::vector<mx::Shape> KQuantQkNormRope::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& q = inputs[0];
  const auto& k = inputs[1];
  return {
      {q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
      {k.shape(0), k.shape(2), k.shape(1), k.shape(3)}};
}

std::pair<mx::array, mx::array> qk_norm_rope(
    mx::array q,
    mx::array k,
    mx::array q_w,
    mx::array k_w,
    const std::optional<mx::array>& cos,
    const std::optional<mx::array>& sin,
    float eps,
    const std::optional<mx::array>& offsets,
    float base,
    float scale,
    bool apply_rope,
    bool traditional,
    int rotary_dims,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.qk_norm_rope]";
  if (q.ndim() != 4 || k.ndim() != 4) {
    throw std::invalid_argument(op + " q and k must be [B, L, H, D].");
  }
  if (k.shape(0) != q.shape(0) || k.shape(1) != q.shape(1) ||
      k.shape(3) != q.shape(3) || k.dtype() != q.dtype()) {
    throw std::invalid_argument(
        op + " k must match q in batch, length, head dim and dtype.");
  }
  const auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(op + " q and k must be float16 or bfloat16.");
  }
  const int B = q.shape(0);
  const int L = q.shape(1);
  const int Hq = q.shape(2);
  const int Hk = k.shape(2);
  const int D = q.shape(3);
  if (Hq < 1 || Hk < 1) {
    throw std::invalid_argument(op + " q and k must have at least one head.");
  }
  if (D < 2 || D % 2 != 0) {
    throw std::invalid_argument(op + " head dim must be even.");
  }
  const int rd = rotary_dims == 0 ? D : rotary_dims;
  if (apply_rope && (rd < 2 || rd > D || rd % 2 != 0)) {
    throw std::invalid_argument(
        op + " rotary_dims must be even and in [2, D].");
  }
  for (const auto* w : {&q_w, &k_w}) {
    if (w->ndim() != 1 || w->shape(0) != D ||
        !mx::issubdtype(w->dtype(), mx::floating)) {
      throw std::invalid_argument(
          op + " q_w and k_w must be floating [" + std::to_string(D) + "].");
    }
  }

  int rope_mode = 0;
  if (!apply_rope) {
    if (cos.has_value() || sin.has_value() || offsets.has_value()) {
      throw std::invalid_argument(
          op +
          " apply_rope=False cannot be combined with cos, sin or offsets.");
    }
    rope_mode = traditional ? 2 : 4;
  } else if (cos.has_value() || sin.has_value()) {
    if (!cos.has_value() || !sin.has_value() || offsets.has_value()) {
      throw std::invalid_argument(
          op + " pass both cos and sin, or pass offsets with base.");
    }
    for (const auto* t : {&*cos, &*sin}) {
      if (t->ndim() != 2 || t->shape(0) != L || t->shape(1) != rd / 2 ||
          !mx::issubdtype(t->dtype(), mx::floating)) {
        throw std::invalid_argument(
            op + " cos and sin must be floating [L, rotary_dims / 2] = [" +
            std::to_string(L) + ", " + std::to_string(rd / 2) + "].");
      }
    }
    rope_mode = 0;
  } else if (offsets.has_value()) {
    if (!(base > 0.0f) || !std::isfinite(base)) {
      throw std::invalid_argument(
          op + " base must be positive and finite when using offsets.");
    }
    if (!std::isfinite(scale)) {
      throw std::invalid_argument(
          op + " scale must be finite when using offsets.");
    }
    if (offsets->dtype() != mx::int32) {
      throw std::invalid_argument(op + " offsets must be int32.");
    }
    if (offsets->ndim() > 1 ||
        (offsets->ndim() == 1 && offsets->shape(0) != 1 &&
         offsets->shape(0) != B)) {
      throw std::invalid_argument(
          op + " offsets must be scalar or [1] or [B].");
    }
    rope_mode = traditional ? 1 : 3;
  } else {
    throw std::invalid_argument(
        op + " pass cos and sin, offsets with base, or apply_rope=False.");
  }

  auto f32 = [&](const mx::array& a) {
    return a.dtype() == mx::float32
        ? mx::contiguous(a, false, s)
        : mx::contiguous(mx::astype(a, mx::float32, s), false, s);
  };

  const bool gpu_kernel_ok = s.device.type != mx::Device::DeviceType::cpu &&
      qknr_kernel_dim(D) &&
      (rope_mode == 2 || rope_mode == 4 ||
       (rope_mode == 3 && qknr_neox_kernel_ok(D, rd)) ||
       (traditional && rd == D));
  if (!gpu_kernel_ok) {
    auto qw_c = f32(q_w);
    auto kw_c = f32(k_w);
    std::optional<mx::array> cos_c, sin_c;
    if (rope_mode == 0) {
      cos_c = f32(*cos);
      sin_c = f32(*sin);
    } else if (rope_mode == 1 || rope_mode == 3) {
      auto tabs = qknr_direct_tables(*offsets, L, rd / 2, base, scale, s);
      cos_c = std::move(tabs.first);
      sin_c = std::move(tabs.second);
    }
    return {
        qknr_compose(q, qw_c, cos_c, sin_c, eps, traditional, rd, s),
        qknr_compose(k, kw_c, cos_c, sin_c, eps, traditional, rd, s)};
  }

  // Keep matching native-dtype weights on GPU without an astype dispatch.
  mx::array qw_c = (q_w.dtype() == dt && k_w.dtype() == dt)
      ? mx::contiguous(q_w, false, s)
      : f32(q_w);
  mx::array kw_c = (q_w.dtype() == dt && k_w.dtype() == dt)
      ? mx::contiguous(k_w, false, s)
      : f32(k_w);

  std::vector<mx::array> inputs = {
      std::move(q), std::move(k), std::move(qw_c), std::move(kw_c)};
  if (rope_mode == 0) {
    inputs.push_back(f32(*cos));
    inputs.push_back(f32(*sin));
  } else if (rope_mode == 1 || rope_mode == 3) {
    inputs.push_back(mx::contiguous(*offsets, false, s));
  }

  mx::Shape q_shape = {B, Hq, L, D};
  mx::Shape k_shape = {B, Hk, L, D};
  auto outs = mx::array::make_arrays(
      {q_shape, k_shape},
      {dt, dt},
      std::make_shared<KQuantQkNormRope>(s, eps, rope_mode, base, scale, rd),
      std::move(inputs));
  return {outs[0], outs[1]};
}

} // namespace mlx_kquant

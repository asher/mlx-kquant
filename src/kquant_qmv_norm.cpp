// Quantized matmul of 1 to 8 rows with an RMSNorm epilogue (kernels:
// kq_qmv_norm.h at one row, kq_rms_rows.h at 2 to 8).
//
//   y = rms_norm(x @ W^T, norm_weight, eps)
//
// For a q8_0 weight and float16 or bfloat16 rows on a GPU, where
// quantized_matmul takes the split-K mat-vec (one row) or the row-class
// kernel with no K split (2 to 8 rows), one dispatch computes the product
// and the norm with the bits of quantized_matmul then mx.fast.rms_norm. Over
// 2 to 8 rows where the row-class kernel does not take the call at build,
// past 8 rows, and off the GPU, the op builds the two ops. On another route
// at eval the two run as quantized_matmul and a norm pass.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kquant.h"
#include "kquant_codec.h"
#include "kquant_internal.h"

#include "mlx/allocator.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

#ifdef _METAL_
#include "kquant_metal_internal.h"
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

const char* kQmvNormOp = "[mlx_kquant.quantized_matmul_rms_norm]";

// The widest row mlx's rms_single_row norms in one threadgroup.
constexpr int kQmvNormMaxN = 4096;

// The most rows of x the op runs as one kernel.
constexpr int kQmvNormMaxM = 8;

mx::array qmv_norm_composed(
    const mx::array& x,
    const mx::array& w,
    const mx::array& scales,
    const mx::array& nw,
    float eps,
    const std::string& kquant_type,
    mx::Stream s) {
  auto y = quantized_matmul(
      x,
      w,
      scales,
      kquant_type,
      true,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      s);
  return mx::fast::rms_norm(y, nw, eps, s);
}

const char* kQmvNormPairOp = "[mlx_kquant.quantized_matmul_rms_norm_pair]";

// The rows of x (bit m for m rows) the pair kernel takes unless
// KQ_QMV_NORM_PAIR_M lists others. On an 80-core M5 Ultra, an MLA
// attention's q_a (N 1024) and kv_a (N 576) at K 3072, bfloat16, in a whole
// verify of one row ran 0.021 to 0.066 ms a verify faster with it (medians
// of three reads, 44 of 72 paired blocks positive); at 2 rows it read
// -0.011 and +0.010 ms. Other counts are untimed on this route.
constexpr unsigned kQmvNormPairWidths = 1u << 1;

// Whether the pair kernel takes M rows of x: KQ_QMV_NORM_PAIR_M, read live,
// a comma list of row counts 1 to 8 ("none" for no count), else
// kQmvNormPairWidths.
bool qmv_norm_pair_width(int M) {
  unsigned mask = kQmvNormPairWidths;
  const char* e = kq_getenv("KQ_QMV_NORM_PAIR_M");
  if (e != nullptr && e[0] != '\0') {
    mask = 0;
    for (const char* p = e; *p != '\0';) {
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p) {
        ++p;
        continue;
      }
      if (v >= 1 && v <= 8) {
        mask |= 1u << v;
      }
      p = end;
    }
  }
  return M >= 1 && M <= 8 && ((mask >> M) & 1u) != 0;
}

std::vector<mx::array> qmv_norm_pair_composed(
    const mx::array& x,
    const mx::array& w,
    const mx::array& scales,
    const mx::array& nw,
    const mx::array& w2,
    const mx::array& scales2,
    float eps,
    mx::Stream s) {
  return {
      quantized_matmul_rms_norm(x, w, scales, "q8_0", nw, eps, s),
      quantized_matmul(
          x,
          w2,
          scales2,
          "q8_0",
          true,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          s)};
}

} // namespace

#ifdef _METAL_

void KQuantQmvNorm::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  const mx::array w = kq_matrix_dense_gpu(inputs[1], s);
  const int K = inputs[0].shape(-1);
  const int N = w.shape(0);
  const std::string kname =
      "kq_q8_0_qmv_splitk_norm_" + kq_type_string(inputs[0].dtype());
  MTL::ComputePipelineState* kernel = kq_get_kernel(d, kname);
  const int max_sgs = int(kernel->maxTotalThreadsPerThreadgroup()) / 32;
  const mx::array nw = kq_row_major_gpu(inputs[3], s);
  auto& ce = mx::metal::get_command_encoder(s);
  const int M = static_cast<int>(inputs[0].size()) / K;
  // A fresh arrival counter per dispatch, cleared on the CPU, kept until
  // the command buffer completes (kq_hc_front_expand_collapse).
  auto counter = []() {
    mx::array arrive({1}, mx::uint32, nullptr, {});
    arrive.set_data(mx::allocator::malloc(arrive.nbytes()));
    std::memset(arrive.data<uint32_t>(), 0, arrive.nbytes());
    return arrive;
  };
  if (M > 1) {
    const mx::array x =
        kq_x_aligned_gpu(inputs[0], s, "quantized_matmul x", 16);
    kq_check_weight_base(w, "q8_0", "quantized_matmul_rms_norm");
    out.set_data(mx::allocator::malloc(out.nbytes()));
    mx::array arrive = counter();
    if (kq_q8_0_rows_rms(
            x, w, inputs[2], out, nw, arrive, eps_, M, N, K, d, s)) {
      ce.add_temporary(arrive);
      kq_direct_counter(arrive);
      return;
    }
  }
  const int norm_only = M > 1 || max_sgs < kq_q8_0_splitk_nsg ||
          !kq_one_row_q8_0_splitk(w, N, K, inputs[0].dtype(), d)
      ? 1
      : 0;
  if (norm_only != 0) {
    // quantized_matmul's own route into out, then each row normed in
    // place: the bits of the two ops.
    KQuantMatmul(s, "q8_0", 32, 8, true)
        .eval_gpu({inputs[0], inputs[1], inputs[2]}, outputs);
    const MTL::Size group_dims(32, std::min(kq_q8_0_splitk_nsg, max_sgs), 1);
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(w, 0);
    ce.set_input_array(inputs[0], 1);
    ce.set_input_array(nw, 2);
    ce.set_output_array(out, 3);
    ce.set_output_array(out, 4);
    ce.set_bytes(K, 5);
    ce.set_bytes(N, 6);
    ce.set_bytes(eps_, 7);
    ce.set_bytes(norm_only, 8);
    ce.dispatch_threadgroups(MTL::Size(1, M, 1), group_dims);
    return;
  }

  const mx::array x = kq_x_aligned_gpu(inputs[0], s, "quantized_matmul x", 16);
  kq_check_weight_base(w, "q8_0", "quantized_matmul_rms_norm");
  out.set_data(mx::allocator::malloc(out.nbytes()));
  mx::array arrive = counter();
  ce.add_temporary(arrive);
  kq_direct_counter(arrive);

  const MTL::Size grid_dims(1, N / kq_q8_0_splitk_rps, 1);
  const MTL::Size group_dims(32, kq_qmv_splitk_sgs(false, K), 1);
  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(w, 0);
  ce.set_input_array(x, 1);
  ce.set_input_array(nw, 2);
  ce.set_output_array(out, 3);
  ce.set_output_array(arrive, 4);
  ce.set_bytes(K, 5);
  ce.set_bytes(N, 6);
  ce.set_bytes(eps_, 7);
  ce.set_bytes(norm_only, 8);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

void KQuantQmvNormPair::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& ya = outputs[0];
  auto& yb = outputs[1];
  const mx::array wa = kq_matrix_dense_gpu(inputs[1], s);
  const mx::array wb = kq_matrix_dense_gpu(inputs[4], s);
  const mx::Dtype xt = inputs[0].dtype();
  const int K = inputs[0].shape(-1);
  const int M = static_cast<int>(inputs[0].size() / K);
  const int na = wa.shape(0);
  const int nb = wb.shape(0);
  const std::string kname =
      "kq_q8_0_qmv_splitk_norm_pair_" + kq_type_string(xt);
  MTL::ComputePipelineState* kernel = kq_get_kernel(d, kname);
  const bool fits =
      int(kernel->maxTotalThreadsPerThreadgroup()) >= 32 * kq_q8_0_splitk_nsg;
  // Past one row the build checked each weight's route.
  const bool take = fits &&
      (forced_ || M > 1 ||
       (kq_one_row_q8_0_splitk(wa, na, K, xt, d) &&
        kq_one_row_q8_0_splitk(wb, nb, K, xt, d)));
  if (!take) {
    if (M > 1) {
      throw std::runtime_error(
          std::string(kQmvNormPairOp) + " the kernel does not launch.");
    }
    // Each op's own route at one row.
    std::vector<mx::array> oa{ya};
    std::vector<mx::array> ob{yb};
    KQuantQmvNorm(s, eps_).eval_gpu(
        {inputs[0], inputs[1], inputs[2], inputs[3]}, oa);
    KQuantMatmul(s, "q8_0", 32, 8, true)
        .eval_gpu({inputs[0], inputs[4], inputs[5]}, ob);
    return;
  }

  const mx::array x = kq_x_aligned_gpu(inputs[0], s, "quantized_matmul x", 16);
  const mx::array nw = kq_row_major_gpu(inputs[3], s);
  kq_check_weight_base(wa, "q8_0", "quantized_matmul_rms_norm_pair");
  kq_check_weight_base(wb, "q8_0", "quantized_matmul_rms_norm_pair");
  ya.set_data(mx::allocator::malloc(ya.nbytes()));
  yb.set_data(mx::allocator::malloc(yb.nbytes()));
  // A fresh arrival counter per dispatch, as KQuantQmvNorm keeps one.
  mx::array arrive({1}, mx::uint32, nullptr, {});
  arrive.set_data(mx::allocator::malloc(arrive.nbytes()));
  std::memset(arrive.data<uint32_t>(), 0, arrive.nbytes());
  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(arrive);
  kq_direct_counter(arrive);

  const MTL::Size grid_dims(
      1, na / kq_q8_0_splitk_rps + nb / kq_q8_0_splitk_rps, 1);
  const MTL::Size group_dims(32, kq_qmv_splitk_sgs(false, K), 1);
  kq_log_dispatch(kname, x, ya, grid_dims, group_dims);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(wa, 0);
  ce.set_input_array(wb, 1);
  ce.set_input_array(x, 2);
  ce.set_input_array(nw, 3);
  ce.set_output_array(ya, 4);
  ce.set_output_array(yb, 5);
  ce.set_output_array(arrive, 6);
  ce.set_bytes(K, 7);
  ce.set_bytes(na, 8);
  ce.set_bytes(nb, 9);
  ce.set_bytes(M, 10);
  ce.set_bytes(eps_, 11);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

#else // !_METAL_

void KQuantQmvNorm::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(std::string(kQmvNormOp) + " requires Metal.");
}

void KQuantQmvNormPair::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(std::string(kQmvNormPairOp) + " requires Metal.");
}

#endif

void KQuantQmvNormPair::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      std::string(kQmvNormPairOp) + " CPU streams build the composed ops.");
}

std::vector<mx::array> KQuantQmvNormPair::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  for (auto arg : argnums) {
    if (arg != 0 && arg != 3) {
      throw std::invalid_argument(
          "[mlx_kquant] quantized_matmul_rms_norm_pair vjp: no gradient wrt "
          "the quantized weights (the kquant base is frozen).");
    }
  }
  auto fun = [&](const std::vector<mx::array>& in) {
    return qmv_norm_pair_composed(
        in[0],
        primals[1],
        primals[2],
        in[1],
        primals[4],
        primals[5],
        eps_,
        stream());
  };
  auto vjps = mx::vjp(fun, {primals[0], primals[3]}, cotangents).second;
  std::vector<mx::array> out;
  for (auto arg : argnums) {
    out.push_back(vjps[arg == 0 ? 0 : 1]);
  }
  return out;
}

std::vector<mx::array> KQuantQmvNormPair::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  auto fun = [&](const std::vector<mx::array>& in) {
    std::vector<mx::array> full = primals;
    for (size_t i = 0; i < argnums.size(); i++) {
      full[argnums[i]] = in[i];
    }
    return qmv_norm_pair_composed(
        full[0], full[1], full[2], full[3], full[4], full[5], eps_, stream());
  };
  std::vector<mx::array> at;
  for (auto arg : argnums) {
    at.push_back(primals[arg]);
  }
  return mx::jvp(fun, at, tangents).second;
}

std::pair<std::vector<mx::array>, std::vector<int>> KQuantQmvNormPair::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  auto fun = [&](const std::vector<mx::array>& in) {
    return qmv_norm_pair_composed(
        in[0], in[1], in[2], in[3], in[4], in[5], eps_, stream());
  };
  return {mx::vmap(fun, axes, {0, 0})(inputs), {0, 0}};
}

bool KQuantQmvNormPair::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantQmvNormPair&>(other);
  return eps_ == o.eps_ && forced_ == o.forced_;
}

std::vector<mx::Shape> KQuantQmvNormPair::output_shapes(
    const std::vector<mx::array>& inputs) {
  auto a = inputs[0].shape();
  auto b = a;
  a.back() = inputs[1].shape(0);
  b.back() = inputs[4].shape(0);
  return {a, b};
}

void KQuantQmvNorm::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      std::string(kQmvNormOp) + " CPU streams build the composed ops.");
}

// The transforms are the composition's, with the quantized weight frozen as
// in quantized_matmul.
std::vector<mx::array> KQuantQmvNorm::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  for (auto arg : argnums) {
    if (arg == 1 || arg == 2) {
      throw std::invalid_argument(
          "[mlx_kquant] quantized_matmul_rms_norm vjp: no gradient wrt the "
          "quantized weight (the kquant base is frozen).");
    }
  }
  auto fun = [&](const std::vector<mx::array>& in) {
    return std::vector<mx::array>{qmv_norm_composed(
        in[0], primals[1], primals[2], in[1], eps_, "q8_0", stream())};
  };
  auto vjps = mx::vjp(fun, {primals[0], primals[3]}, cotangents).second;
  std::vector<mx::array> out;
  for (auto arg : argnums) {
    out.push_back(vjps[arg == 0 ? 0 : 1]);
  }
  return out;
}

std::vector<mx::array> KQuantQmvNorm::jvp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& tangents,
    const std::vector<int>& argnums) {
  auto fun = [&](const std::vector<mx::array>& in) {
    std::vector<mx::array> full = primals;
    for (size_t i = 0; i < argnums.size(); i++) {
      full[argnums[i]] = in[i];
    }
    return std::vector<mx::array>{qmv_norm_composed(
        full[0], full[1], full[2], full[3], eps_, "q8_0", stream())};
  };
  std::vector<mx::array> at;
  for (auto arg : argnums) {
    at.push_back(primals[arg]);
  }
  return mx::jvp(fun, at, tangents).second;
}

std::pair<std::vector<mx::array>, std::vector<int>> KQuantQmvNorm::vmap(
    const std::vector<mx::array>& inputs,
    const std::vector<int>& axes) {
  auto fun = [&](const std::vector<mx::array>& in) {
    return std::vector<mx::array>{
        qmv_norm_composed(in[0], in[1], in[2], in[3], eps_, "q8_0", stream())};
  };
  return {mx::vmap(fun, axes, {0})(inputs), {0}};
}

bool KQuantQmvNorm::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantQmvNorm&>(other);
  return eps_ == o.eps_;
}

std::vector<mx::Shape> KQuantQmvNorm::output_shapes(
    const std::vector<mx::array>& inputs) {
  auto shape = inputs[0].shape();
  shape.back() = inputs[1].shape(0);
  return {shape};
}

mx::array quantized_matmul_rms_norm(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    mx::array norm_weight,
    float eps,
    mx::StreamOrDevice s_) {
  const std::string op = kQmvNormOp;
  const KQuantCodec* codec = codec_by_name(kquant_type);
  if (codec == nullptr) {
    throw std::invalid_argument(
        op + " Unknown kquant_type: '" + kquant_type + "'.");
  }
  if (w.dtype() != mx::uint8 || w.ndim() != 2) {
    throw std::invalid_argument(
        op + " w must be 2-D uint8 (raw GGUF wire bytes).");
  }
  const int N = w.shape(0);
  if (norm_weight.ndim() != 1 || norm_weight.shape(0) != N) {
    throw std::invalid_argument(
        op + " norm_weight must be [N], N " + std::to_string(N) + ".");
  }
  auto s = mx::to_stream(s_);
  // The checks of quantized_matmul run where it builds; the kernel's own
  // terms follow. quantized_matmul's dequantize route has no q8_0 row, and
  // its route is checked where the call runs (kq_one_row_q8_0_splitk,
  // kq_q8_0_rows_rms), since it reads the weight's address.
  const bool x16 = x.dtype() == mx::float16 || x.dtype() == mx::bfloat16;
  const int K = x.ndim() >= 1 ? x.shape(-1) : 0;
  bool fused = s.device == mx::Device::gpu && kquant_type == "q8_0" && x16 &&
      x.ndim() >= 1 && K > 0 && x.size() > 0 &&
      x.size() <= static_cast<size_t>(K) * kQmvNormMaxM &&
      w.shape(-1) % codec->bytes_per_block == 0 &&
      (w.shape(-1) / codec->bytes_per_block) * codec->weights_per_block == K &&
      K > 0 && K % 256 == 0 && N > 0 && N <= kQmvNormMaxN && N % 2 == 0 &&
      norm_weight.dtype() == x.dtype() && kq_env_flag("KQ_QMV_NORM", 1) != 0;
#ifdef _METAL_
  const int M = fused ? static_cast<int>(x.size() / K) : 0;
  fused = fused && (M == 1 || kq_q8_0_rows_rms_route(M, N, K, x.dtype()));
#else
  fused = false;
#endif
  if (!fused) {
    return qmv_norm_composed(x, w, scales, norm_weight, eps, kquant_type, s);
  }
  kq_check_weight_base_at_build(w, kquant_type, s, "quantized_matmul_rms_norm");
  auto out_shape = x.shape();
  out_shape.back() = N;
  return mx::array(
      std::move(out_shape),
      x.dtype(),
      std::make_shared<KQuantQmvNorm>(s, eps),
      {mx::contiguous(x, false, s),
       kq_matrix_dense(w, s),
       scales,
       mx::contiguous(norm_weight, false, s)});
}

std::vector<mx::array> quantized_matmul_rms_norm_pair(
    mx::array x,
    mx::array w,
    mx::array scales,
    const std::string& kquant_type,
    mx::array norm_weight,
    float eps,
    mx::array w2,
    mx::array scales2,
    mx::StreamOrDevice s_) {
  const std::string op = kQmvNormPairOp;
  const KQuantCodec* codec = codec_by_name(kquant_type);
  if (codec == nullptr) {
    throw std::invalid_argument(
        op + " Unknown kquant_type: '" + kquant_type + "'.");
  }
  if (w.dtype() != mx::uint8 || w.ndim() != 2 || w2.dtype() != mx::uint8 ||
      w2.ndim() != 2) {
    throw std::invalid_argument(
        op + " w and w2 must be 2-D uint8 (raw GGUF wire bytes).");
  }
  const int na = w.shape(0);
  const int nb = w2.shape(0);
  if (norm_weight.ndim() != 1 || norm_weight.shape(0) != na) {
    throw std::invalid_argument(
        op + " norm_weight must be [N], N " + std::to_string(na) + ".");
  }
  auto s = mx::to_stream(s_);
  if (kquant_type != "q8_0") {
    return {
        quantized_matmul_rms_norm(
            x, w, scales, kquant_type, norm_weight, eps, s),
        quantized_matmul(
            x,
            w2,
            scales2,
            kquant_type,
            true,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            s)};
  }
  // The kernel's terms; past one row of x, each weight's own route too,
  // unless KQ_QMV_NORM_PAIR=1. The route at one row reads the weight's
  // address, so it is checked where the call runs.
  const int lever = kq_env_flag("KQ_QMV_NORM_PAIR", -1);
  const bool x16 = x.dtype() == mx::float16 || x.dtype() == mx::bfloat16;
  const int K = x.ndim() >= 1 ? x.shape(-1) : 0;
  const int M = K > 0 ? static_cast<int>(x.size() / K) : 0;
  const int bpb = codec->bytes_per_block;
  const int wpb = codec->weights_per_block;
  bool fused = lever != 0 && s.device == mx::Device::gpu && x16 && K > 0 &&
      K % 256 == 0 && M >= 1 && M <= 8 && w.shape(-1) % bpb == 0 &&
      (w.shape(-1) / bpb) * wpb == K && w2.shape(-1) == w.shape(-1) && na > 0 &&
      na <= kQmvNormMaxN && na % 2 == 0 && nb > 0 && nb % 2 == 0 &&
      norm_weight.dtype() == x.dtype() && kq_env_flag("KQ_QMV_NORM", 1) != 0 &&
      qmv_norm_pair_width(M);
#ifdef _METAL_
  if (fused && M > 1 && lever != 1) {
    fused = kq_rows_q8_0_splitk(M, na, K, x.dtype()) &&
        kq_rows_q8_0_splitk(M, nb, K, x.dtype());
  }
#else
  fused = false;
#endif
  if (!fused) {
    return qmv_norm_pair_composed(
        x, w, scales, norm_weight, w2, scales2, eps, s);
  }
  kq_check_weight_base_at_build(
      w, kquant_type, s, "quantized_matmul_rms_norm_pair");
  kq_check_weight_base_at_build(
      w2, kquant_type, s, "quantized_matmul_rms_norm_pair");
  auto sa = x.shape();
  auto sb = x.shape();
  sa.back() = na;
  sb.back() = nb;
  return mx::array::make_arrays(
      {std::move(sa), std::move(sb)},
      {x.dtype(), x.dtype()},
      std::make_shared<KQuantQmvNormPair>(s, eps, lever == 1),
      {mx::contiguous(x, false, s),
       kq_matrix_dense(w, s),
       scales,
       mx::contiguous(norm_weight, false, s),
       kq_matrix_dense(w2, s),
       scales2});
}

} // namespace mlx_kquant

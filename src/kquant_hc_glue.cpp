// Fused deepseek4 hyper-connection glue ops for the single-token decode
// route (see kq_hc_glue.h for the kernel shapes). Four streams (hc_mult 4)
// baked; the gmlx caller gates on that. GPU only, like the dsa ops.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include "kquant.h"
#include "kquant_internal.h" // kq_type_string

#include "mlx/ops.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h" // kq_get_kernel
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

constexpr int HC = 4;
constexpr int MIX = (2 + HC) * HC;

mx::array prep_hc_act(
    const mx::array& x,
    const char* op,
    const char* what,
    mx::Stream s) {
  auto dt = x.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument(
        std::string(op) + " " + what + " must be float16 or bfloat16.");
  }
  return mx::contiguous(x, false, s);
}

mx::array prep_hc_f32(
    const mx::array& a,
    const char* op,
    const char* what,
    mx::Stream s) {
  if (a.dtype() != mx::float32) {
    throw std::invalid_argument(
        std::string(op) + " " + what + " must be float32.");
  }
  return mx::contiguous(a, false, s);
}

// [..., 4, D] stream tensor: validates the stream axis and the D limits the
// kernels assume, returns D.
int check_streams(const mx::array& x, const char* op, const char* what) {
  if (x.ndim() < 2 || x.shape(-2) != HC) {
    throw std::invalid_argument(
        std::string(op) + " " + what + " must be [..., 4, D].");
  }
  int D = x.shape(-1);
  if (D <= 0 || D % 8 != 0 || D > 8 * 1024) {
    throw std::invalid_argument(
        std::string(op) +
        " D must be a positive multiple of 8 and at most 8192.");
  }
  return D;
}

// Threads per threadgroup the front, collapse and fused kernels ask for;
// mirrors KQ_HC_NT in kq_hc_glue.h. The expand kernel asks for fewer.
constexpr int kHcThreads = 1024;
constexpr int kHcExpandThreads = 256;

void check_fn(const mx::array& fn, int D, const char* op) {
  if (fn.ndim() != 2 || fn.shape(0) != MIX || fn.shape(1) != HC * D) {
    throw std::invalid_argument(
        std::string(op) + " fn must be [24, 4 * D] float32.");
  }
}

} // namespace

#ifdef _METAL_

namespace {

// The kernels read the stream, residual and collapsed rows, fn, the mixes
// and the base biases as vectors of four elements.
mx::array hc_vec(const mx::array& a, const mx::Stream& s, const char* what) {
  return kq_x_aligned_gpu(a, s, what, 4 * static_cast<int>(a.itemsize()));
}

// Threads per threadgroup for one launch: the smaller of the count the
// kernel prefers and what this pipeline supports, rounded down to a whole
// simdgroup. Register pressure puts the pipeline limit below the preferred
// count on some GPUs, and an oversized dispatch is silent garbage rather
// than an error (the same trap kq_sdpa_vector guards), so the kernels read
// their own [[threads_per_threadgroup]] and stride by it. least is the
// smallest width the kernel runs at. KQ_HC_NT_LOG=1 prints the limit and
// the choice once per kernel.
template <typename K>
inline int
kq_hc_threads(K kernel, const std::string& kname, int want, int least) {
  int cap = int(kernel->maxTotalThreadsPerThreadgroup());
  static const int forced = []() {
    const char* e = kq_getenv("KQ_HC_NT");
    return e != nullptr ? std::atoi(e) : 0;
  }();
  if (forced > 0) {
    cap = std::min(cap, forced);
  }
  const int nt = (std::min(want, cap) / 32) * 32;
  if (nt < least) {
    throw std::runtime_error(
        "[mlx_kquant.hc] " + kname + " supports only " + std::to_string(cap) +
        " threads per threadgroup, below the " + std::to_string(least) +
        " it needs.");
  }
  static const bool log = kq_getenv("KQ_HC_NT_LOG") != nullptr;
  if (log) {
    static std::set<std::string> seen;
    if (seen.insert(kname).second) {
      std::fprintf(
          stderr,
          "[kq_hc] %s pipeline max %d, launching %d\n",
          kname.c_str(),
          cap,
          nt);
    }
  }
  return nt;
}

// The five kernels that reduce in f32 (the fronts, collapses and fused cycle)
// must launch the same width as each other, not just a width their own
// pipeline supports. Their threadgroup reductions sum in simdgroup order, so
// a kernel that launches narrower sums in a different order and its last ulp
// moves, which breaks the bit-identity hc_front_expand_reduce claims against
// hc_front_reduce and hc_front_expand_collapse claims against the split pair.
// Register pressure differs per kernel, so the caps can differ on one GPU.
// Take the smallest cap in the family and give it to all five. hc_expand
// reduces nothing and keeps its own width. The collapse gives one simdgroup
// to the sinkhorn and the others to the columns, so the family needs two
// simdgroups.
inline int kq_hc_family_threads(mx::metal::Device& d, const std::string& t) {
  static std::mutex mu;
  static std::map<std::string, int> cached;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cached.find(t);
  if (it != cached.end()) {
    return it->second;
  }
  const char* family[] = {
      "kq_hc_front_reduce_",
      "kq_hc_front_expand_reduce_",
      "kq_hc_sinkhorn_collapse_",
      "kq_hc_sinkhorn_collapse_lag_",
      "kq_hc_front_expand_collapse_"};
  int nt = kHcThreads;
  for (const char* base : family) {
    const std::string kname = base + t;
    nt = std::min(
        nt, kq_hc_threads(kq_get_kernel(d, kname), kname, kHcThreads, 64));
  }
  cached.emplace(t, nt);
  return nt;
}

} // namespace

void KQuantHcFrontReduce::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  // The operands the kernels read as vectors are bound from boundaries of
  // four of their elements (hc_vec), here and in the evals below.
  const mx::array x = hc_vec(inputs[0], s, "hc_front_reduce x");
  const mx::array fn = hc_vec(inputs[1], s, "hc_front_reduce fn");
  int D = x.shape(-1);
  int rows = int(x.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  std::string kname = "kq_hc_front_reduce_" + kq_type_string(x.dtype());
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(fn, 1);
  ce.set_output_array(outputs[0], 2);
  ce.set_output_array(outputs[1], 3);
  ce.set_bytes(D, 4);
  const int nt = kq_hc_family_threads(d, kq_type_string(x.dtype()));
  ce.dispatch_threadgroups(
      MTL::Size(rows * (MIX + 1), 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcFrontExpandReduce::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const mx::array x_sub = hc_vec(inputs[0], s, "hc_front_expand_reduce x_sub");
  const mx::array resid = hc_vec(inputs[1], s, "hc_front_expand_reduce resid");
  const mx::array fn = hc_vec(inputs[4], s, "hc_front_expand_reduce fn");
  int D = resid.shape(-1);
  int rows = int(resid.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  std::string kname =
      "kq_hc_front_expand_reduce_" + kq_type_string(resid.dtype());
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x_sub, 0);
  ce.set_input_array(resid, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(fn, 4);
  ce.set_output_array(outputs[0], 5);
  ce.set_output_array(outputs[1], 6);
  ce.set_output_array(outputs[2], 7);
  ce.set_bytes(D, 8);
  const int nt = kq_hc_family_threads(d, kq_type_string(resid.dtype()));
  ce.dispatch_threadgroups(
      MTL::Size(rows * (MIX + 1), 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcSinkhornCollapse::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const mx::array x = hc_vec(inputs[0], s, "hc_sinkhorn_collapse x");
  const mx::array mixes = hc_vec(inputs[1], s, "hc_sinkhorn_collapse mixes");
  const mx::array base = hc_vec(inputs[4], s, "hc_sinkhorn_collapse base");
  int D = x.shape(-1);
  int rows = int(x.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  std::string kname = "kq_hc_sinkhorn_collapse_" + kq_type_string(x.dtype());
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(mixes, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(base, 4);
  ce.set_input_array(inputs[5], 5);
  ce.set_output_array(outputs[0], 6);
  ce.set_output_array(outputs[1], 7);
  ce.set_output_array(outputs[2], 8);
  ce.set_bytes(D, 9);
  ce.set_bytes(iters_, 10);
  ce.set_bytes(hc_eps_, 11);
  ce.set_bytes(norm_eps_, 12);
  const int nt = kq_hc_family_threads(d, kq_type_string(x.dtype()));
  ce.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcSinkhornCollapseLag::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const mx::array x = hc_vec(inputs[0], s, "hc_sinkhorn_collapse_lag x");
  const mx::array mixes =
      hc_vec(inputs[1], s, "hc_sinkhorn_collapse_lag mixes");
  const mx::array base = hc_vec(inputs[4], s, "hc_sinkhorn_collapse_lag base");
  int D = x.shape(-1);
  int rows = int(x.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  std::string kname =
      "kq_hc_sinkhorn_collapse_lag_" + kq_type_string(x.dtype());
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(mixes, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(base, 4);
  ce.set_input_array(inputs[5], 5);
  ce.set_input_array(inputs[6], 6);
  ce.set_output_array(outputs[0], 7);
  ce.set_output_array(outputs[1], 8);
  ce.set_output_array(outputs[2], 9);
  ce.set_output_array(outputs[3], 10);
  ce.set_bytes(D, 11);
  ce.set_bytes(iters_, 12);
  ce.set_bytes(hc_eps_, 13);
  ce.set_bytes(norm_eps_, 14);
  const int nt = kq_hc_family_threads(d, kq_type_string(x.dtype()));
  ce.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcFrontExpandCollapse::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const mx::array x_sub =
      hc_vec(inputs[0], s, "hc_front_expand_collapse x_sub");
  const mx::array resid =
      hc_vec(inputs[1], s, "hc_front_expand_collapse resid");
  const mx::array fn = hc_vec(inputs[4], s, "hc_front_expand_collapse fn");
  const mx::array base = hc_vec(inputs[6], s, "hc_front_expand_collapse base");
  int D = resid.shape(-1);
  int rows = int(resid.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  mx::array mixes_raw({rows, MIX}, mx::float32, nullptr, {});
  mx::array sumsq({rows, 1}, mx::float32, nullptr, {});
  mx::array arrive({rows}, mx::uint32, nullptr, {});
  mixes_raw.set_data(mx::allocator::malloc(mixes_raw.nbytes()));
  sumsq.set_data(mx::allocator::malloc(sumsq.nbytes()));
  arrive.set_data(mx::allocator::malloc(arrive.nbytes()));
  std::memset(arrive.data<uint32_t>(), 0, arrive.nbytes());

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(mixes_raw);
  ce.add_temporary(sumsq);
  ce.add_temporary(arrive);
  kq_direct_counter(arrive);

  std::string kname =
      "kq_hc_front_expand_collapse_" + kq_type_string(resid.dtype());
  auto kernel = kq_get_kernel(d, kname);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x_sub, 0);
  ce.set_input_array(resid, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(fn, 4);
  ce.set_input_array(inputs[5], 5);
  ce.set_input_array(base, 6);
  ce.set_input_array(inputs[7], 7);
  ce.set_output_array(outputs[0], 8);
  ce.set_output_array(mixes_raw, 9);
  ce.set_output_array(sumsq, 10);
  ce.set_output_array(arrive, 11);
  ce.set_output_array(outputs[1], 12);
  ce.set_output_array(outputs[2], 13);
  ce.set_output_array(outputs[3], 14);
  ce.set_bytes(D, 15);
  ce.set_bytes(iters_, 16);
  ce.set_bytes(hc_eps_, 17);
  ce.set_bytes(norm_eps_, 18);
  const int nt = kq_hc_family_threads(d, kq_type_string(resid.dtype()));
  ce.dispatch_threadgroups(
      MTL::Size(rows * (MIX + 1), 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcFrontExpandCollapseLag::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const mx::array x_sub =
      hc_vec(inputs[0], s, "hc_front_expand_collapse_lag x_sub");
  const mx::array resid =
      hc_vec(inputs[1], s, "hc_front_expand_collapse_lag resid");
  const mx::array fn = hc_vec(inputs[4], s, "hc_front_expand_collapse_lag fn");
  const mx::array base =
      hc_vec(inputs[6], s, "hc_front_expand_collapse_lag base");
  const mx::array w = hc_vec(inputs[7], s, "hc_front_expand_collapse_lag w");
  int D = resid.shape(-1);
  int rows = int(resid.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  const int D4 = D / 4;
  const int cores = gpu_core_count();
  const bool wide_gpu = cores > kq_tuned_cores;
  const int want_nt = (wide_gpu && D >= 2048) ? 128 : kHcExpandThreads;
  std::string kname =
      "kq_hc_front_expand_collapse_lag_" + kq_type_string(resid.dtype());
  auto kernel = kq_get_kernel(d, kname);
  const int nt = kq_hc_threads(kernel, kname, want_nt, 64);

  // Split K across threadgroups on low-row calls so wide GPUs saturate DRAM
  // bandwidth on fn ([24, 4*D] f32), capped so every thread has work.
  int splits = 1;
  if (wide_gpu) {
    if (rows == 1 && D >= 4096) {
      splits = 8;
    } else if (rows == 1 && D >= 1024) {
      splits = 4;
    } else if (rows <= 8 && D >= 4096) {
      splits = 2;
    }
    splits = std::min(splits, std::max(1, D4 / nt));
  } else if (rows == 1 && D >= 1024) {
    splits = 2;
  }

  mx::array col_tmp({rows, D}, mx::float32, nullptr, {});
  mx::array parts({rows, MIX + 2, splits}, mx::float32, nullptr, {});
  mx::array arrive({rows}, mx::uint32, nullptr, {});
  col_tmp.set_data(mx::allocator::malloc(col_tmp.nbytes()));
  parts.set_data(mx::allocator::malloc(parts.nbytes()));
  arrive.set_data(mx::allocator::malloc(arrive.nbytes()));
  std::memset(arrive.data<uint32_t>(), 0, arrive.nbytes());

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(col_tmp);
  ce.add_temporary(parts);
  ce.add_temporary(arrive);
  kq_direct_counter(arrive);

  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x_sub, 0);
  ce.set_input_array(resid, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(fn, 4);
  ce.set_input_array(inputs[5], 5);
  ce.set_input_array(base, 6);
  ce.set_input_array(w, 7);
  ce.set_input_array(inputs[8], 8);
  ce.set_output_array(outputs[0], 9);
  ce.set_output_array(col_tmp, 10);
  ce.set_output_array(parts, 11);
  ce.set_output_array(arrive, 12);
  ce.set_output_array(outputs[1], 13);
  ce.set_output_array(outputs[2], 14);
  ce.set_output_array(outputs[3], 15);
  ce.set_output_array(outputs[4], 16);
  ce.set_bytes(D, 17);
  ce.set_bytes(iters_, 18);
  ce.set_bytes(hc_eps_, 19);
  ce.set_bytes(norm_eps_, 20);
  ce.set_bytes(splits, 21);
  ce.dispatch_threadgroups(
      MTL::Size(rows * (MIX + 1) * splits, 1, 1), MTL::Size(nt, 1, 1));
}

void KQuantHcExpand::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  const mx::array x = hc_vec(inputs[0], s, "hc_expand x");
  const mx::array resid = hc_vec(inputs[1], s, "hc_expand resid");
  int D = resid.shape(-1);
  int rows = int(resid.size() / (HC * D));
  if (rows == 0) {
    return;
  }

  std::string kname = "kq_hc_expand_" + kq_type_string(resid.dtype());
  auto kernel = kq_get_kernel(d, kname);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(resid, 1);
  ce.set_input_array(inputs[2], 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_output_array(out, 4);
  ce.set_bytes(D, 5);
  const int nt = kq_hc_threads(kernel, kname, kHcExpandThreads, 32);
  ce.dispatch_threadgroups(MTL::Size(rows * 2, 1, 1), MTL::Size(nt, 1, 1));
}

#else // !_METAL_

void KQuantHcFrontReduce::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.hc_front_reduce] requires Metal.");
}

void KQuantHcFrontExpandReduce::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_reduce] requires Metal.");
}

void KQuantHcSinkhornCollapse::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.hc_sinkhorn_collapse] requires Metal.");
}

void KQuantHcFrontExpandCollapse::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_collapse] requires Metal.");
}

void KQuantHcSinkhornCollapseLag::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_sinkhorn_collapse_lag] requires Metal.");
}

void KQuantHcFrontExpandCollapseLag::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_collapse_lag] requires Metal.");
}

void KQuantHcExpand::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.hc_expand] requires Metal.");
}

#endif

void KQuantHcFrontReduce::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_reduce] has no CPU implementation.");
}

void KQuantHcFrontExpandReduce::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_reduce] has no CPU implementation.");
}

void KQuantHcSinkhornCollapse::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_sinkhorn_collapse] has no CPU implementation.");
}

void KQuantHcFrontExpandCollapse::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_collapse] has no CPU implementation.");
}

void KQuantHcSinkhornCollapseLag::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_sinkhorn_collapse_lag] has no CPU implementation.");
}

void KQuantHcFrontExpandCollapseLag::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.hc_front_expand_collapse_lag] has no CPU implementation.");
}

void KQuantHcExpand::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.hc_expand] has no CPU implementation.");
}

bool KQuantHcSinkhornCollapse::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantHcSinkhornCollapse&>(other);
  return iters_ == o.iters_ && hc_eps_ == o.hc_eps_ && norm_eps_ == o.norm_eps_;
}

bool KQuantHcFrontExpandCollapse::is_equivalent(
    const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantHcFrontExpandCollapse&>(other);
  return iters_ == o.iters_ && hc_eps_ == o.hc_eps_ && norm_eps_ == o.norm_eps_;
}

bool KQuantHcSinkhornCollapseLag::is_equivalent(
    const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantHcSinkhornCollapseLag&>(other);
  return iters_ == o.iters_ && hc_eps_ == o.hc_eps_ && norm_eps_ == o.norm_eps_;
}

bool KQuantHcFrontExpandCollapseLag::is_equivalent(
    const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantHcFrontExpandCollapseLag&>(other);
  return iters_ == o.iters_ && hc_eps_ == o.hc_eps_ && norm_eps_ == o.norm_eps_;
}

std::vector<mx::array>
hc_front_reduce(mx::array x, mx::array fn, mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_front_reduce]";
  int D = check_streams(x, op, "x");
  check_fn(fn, D, op);
  auto x_c = prep_hc_act(x, op, "x", s);
  auto fn_c = prep_hc_f32(fn, op, "fn", s);

  auto lead = x.shape();
  lead.pop_back();
  lead.pop_back();
  auto mix_shape = lead;
  mix_shape.push_back(MIX);
  auto ssq_shape = lead;
  ssq_shape.push_back(1);
  return mx::array::make_arrays(
      {std::move(mix_shape), std::move(ssq_shape)},
      {mx::float32, mx::float32},
      std::make_shared<KQuantHcFrontReduce>(s),
      {std::move(x_c), std::move(fn_c)});
}

std::vector<mx::array> hc_front_expand_reduce(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_front_expand_reduce]";
  int D = check_streams(resid, op, "resid");
  check_fn(fn, D, op);
  if (x_sub.ndim() < 1 || x_sub.shape(-1) != D ||
      x_sub.size() != resid.size() / HC) {
    throw std::invalid_argument(
        std::string(op) + " x_sub must be [..., D] matching resid.");
  }
  if (x_sub.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " x_sub and resid dtypes must match.");
  }
  int64_t rows = resid.size() / (int64_t(HC) * D);
  if (int64_t(post.size()) != rows * HC ||
      int64_t(comb.size()) != rows * HC * HC) {
    throw std::invalid_argument(
        std::string(op) + " post/comb must be [..., 4] / [..., 4, 4].");
  }
  auto xs_c = prep_hc_act(x_sub, op, "x_sub", s);
  auto r_c = prep_hc_act(resid, op, "resid", s);
  auto p_c = prep_hc_f32(post, op, "post", s);
  auto c_c = prep_hc_f32(comb, op, "comb", s);
  auto fn_c = prep_hc_f32(fn, op, "fn", s);

  auto lead = resid.shape();
  lead.pop_back();
  lead.pop_back();
  auto mix_shape = lead;
  mix_shape.push_back(MIX);
  auto ssq_shape = lead;
  ssq_shape.push_back(1);
  return mx::array::make_arrays(
      {resid.shape(), std::move(mix_shape), std::move(ssq_shape)},
      {resid.dtype(), mx::float32, mx::float32},
      std::make_shared<KQuantHcFrontExpandReduce>(s),
      {std::move(xs_c),
       std::move(r_c),
       std::move(p_c),
       std::move(c_c),
       std::move(fn_c)});
}

std::vector<mx::array> hc_sinkhorn_collapse(
    mx::array x,
    mx::array mixes_raw,
    mx::array sumsq,
    mx::array scale,
    mx::array base,
    mx::array w,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_sinkhorn_collapse]";
  int D = check_streams(x, op, "x");
  int64_t rows = x.size() / (int64_t(HC) * D);
  if (int64_t(mixes_raw.size()) != rows * MIX ||
      int64_t(sumsq.size()) != rows) {
    throw std::invalid_argument(
        std::string(op) + " mixes_raw/sumsq must be [..., 24] / [..., 1].");
  }
  if (scale.size() != 3 || int(base.size()) != MIX) {
    throw std::invalid_argument(
        std::string(op) + " scale must be [3] and base [24].");
  }
  if (w.ndim() != 1 || w.shape(0) != D || w.dtype() != x.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " w must be [D] in the activation dtype.");
  }
  if (iters < 1) {
    throw std::invalid_argument(std::string(op) + " iters must be >= 1.");
  }
  auto x_c = prep_hc_act(x, op, "x", s);
  auto m_c = prep_hc_f32(mixes_raw, op, "mixes_raw", s);
  auto q_c = prep_hc_f32(sumsq, op, "sumsq", s);
  auto sc_c = prep_hc_f32(scale, op, "scale", s);
  auto b_c = prep_hc_f32(base, op, "base", s);
  auto w_c = kq_row_major_weight(w, s);

  auto lead = x.shape();
  lead.pop_back();
  lead.pop_back();
  auto col_shape = lead;
  col_shape.push_back(D);
  auto post_shape = lead;
  post_shape.push_back(HC);
  auto comb_shape = lead;
  comb_shape.push_back(HC);
  comb_shape.push_back(HC);
  return mx::array::make_arrays(
      {std::move(col_shape), std::move(post_shape), std::move(comb_shape)},
      {x.dtype(), mx::float32, mx::float32},
      std::make_shared<KQuantHcSinkhornCollapse>(s, iters, hc_eps, norm_eps),
      {std::move(x_c),
       std::move(m_c),
       std::move(q_c),
       std::move(sc_c),
       std::move(b_c),
       std::move(w_c)});
}

std::vector<mx::array> hc_front_expand_collapse(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::array scale,
    mx::array base,
    mx::array w,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_front_expand_collapse]";
  int D = check_streams(resid, op, "resid");
  check_fn(fn, D, op);
  int64_t rows = resid.size() / (int64_t(HC) * D);
  if (x_sub.ndim() < 1 || x_sub.shape(-1) != D ||
      x_sub.size() != resid.size() / HC) {
    throw std::invalid_argument(
        std::string(op) + " x_sub must be [..., D] matching resid.");
  }
  if (x_sub.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " x_sub and resid dtypes must match.");
  }
  if (int64_t(post.size()) != rows * HC ||
      int64_t(comb.size()) != rows * HC * HC) {
    throw std::invalid_argument(
        std::string(op) + " post/comb must be [..., 4] / [..., 4, 4].");
  }
  if (scale.size() != 3 || int(base.size()) != MIX) {
    throw std::invalid_argument(
        std::string(op) + " scale must be [3] and base [24].");
  }
  if (w.ndim() != 1 || w.shape(0) != D || w.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " w must be [D] in the activation dtype.");
  }
  if (iters < 1) {
    throw std::invalid_argument(std::string(op) + " iters must be >= 1.");
  }
  auto xs_c = prep_hc_act(x_sub, op, "x_sub", s);
  auto r_c = prep_hc_act(resid, op, "resid", s);
  auto p_c = prep_hc_f32(post, op, "post", s);
  auto c_c = prep_hc_f32(comb, op, "comb", s);
  auto fn_c = prep_hc_f32(fn, op, "fn", s);
  auto sc_c = prep_hc_f32(scale, op, "scale", s);
  auto b_c = prep_hc_f32(base, op, "base", s);
  auto w_c = kq_row_major_weight(w, s);

  auto lead = resid.shape();
  lead.pop_back();
  lead.pop_back();
  auto col_shape = lead;
  col_shape.push_back(D);
  auto post_shape = lead;
  post_shape.push_back(HC);
  auto comb_shape = lead;
  comb_shape.push_back(HC);
  comb_shape.push_back(HC);
  return mx::array::make_arrays(
      {resid.shape(),
       std::move(col_shape),
       std::move(post_shape),
       std::move(comb_shape)},
      {resid.dtype(), resid.dtype(), mx::float32, mx::float32},
      std::make_shared<KQuantHcFrontExpandCollapse>(s, iters, hc_eps, norm_eps),
      {std::move(xs_c),
       std::move(r_c),
       std::move(p_c),
       std::move(c_c),
       std::move(fn_c),
       std::move(sc_c),
       std::move(b_c),
       std::move(w_c)});
}

std::vector<mx::array> hc_sinkhorn_collapse_lag(
    mx::array x,
    mx::array mixes_raw,
    mx::array sumsq,
    mx::array scale,
    mx::array base,
    mx::array w,
    mx::array pre_in,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_sinkhorn_collapse_lag]";
  int D = check_streams(x, op, "x");
  int64_t rows = x.size() / (int64_t(HC) * D);
  if (int64_t(mixes_raw.size()) != rows * MIX ||
      int64_t(sumsq.size()) != rows) {
    throw std::invalid_argument(
        std::string(op) + " mixes_raw/sumsq must be [..., 24] / [..., 1].");
  }
  if (scale.size() != 3 || int(base.size()) != MIX) {
    throw std::invalid_argument(
        std::string(op) + " scale must be [3] and base [24].");
  }
  if (w.ndim() != 1 || w.shape(0) != D || w.dtype() != x.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " w must be [D] in the activation dtype.");
  }
  if (int64_t(pre_in.size()) != rows * HC) {
    throw std::invalid_argument(
        std::string(op) + " pre_in must be [..., 4] float32.");
  }
  if (iters < 1) {
    throw std::invalid_argument(std::string(op) + " iters must be >= 1.");
  }
  auto x_c = prep_hc_act(x, op, "x", s);
  auto m_c = prep_hc_f32(mixes_raw, op, "mixes_raw", s);
  auto q_c = prep_hc_f32(sumsq, op, "sumsq", s);
  auto sc_c = prep_hc_f32(scale, op, "scale", s);
  auto b_c = prep_hc_f32(base, op, "base", s);
  auto w_c = kq_row_major_weight(w, s);
  auto pi_c = prep_hc_f32(pre_in, op, "pre_in", s);

  auto lead = x.shape();
  lead.pop_back();
  lead.pop_back();
  auto col_shape = lead;
  col_shape.push_back(D);
  auto pre_shape = lead;
  pre_shape.push_back(HC);
  auto post_shape = pre_shape;
  auto comb_shape = lead;
  comb_shape.push_back(HC);
  comb_shape.push_back(HC);
  return mx::array::make_arrays(
      {std::move(col_shape),
       std::move(pre_shape),
       std::move(post_shape),
       std::move(comb_shape)},
      {x.dtype(), mx::float32, mx::float32, mx::float32},
      std::make_shared<KQuantHcSinkhornCollapseLag>(s, iters, hc_eps, norm_eps),
      {std::move(x_c),
       std::move(m_c),
       std::move(q_c),
       std::move(sc_c),
       std::move(b_c),
       std::move(w_c),
       std::move(pi_c)});
}

std::vector<mx::array> hc_front_expand_collapse_lag(
    mx::array x_sub,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::array fn,
    mx::array scale,
    mx::array base,
    mx::array w,
    mx::array pre_in,
    int iters,
    float hc_eps,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_front_expand_collapse_lag]";
  int D = check_streams(resid, op, "resid");
  check_fn(fn, D, op);
  int64_t rows = resid.size() / (int64_t(HC) * D);
  if (x_sub.ndim() < 1 || x_sub.shape(-1) != D ||
      x_sub.size() != resid.size() / HC) {
    throw std::invalid_argument(
        std::string(op) + " x_sub must be [..., D] matching resid.");
  }
  if (x_sub.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " x_sub and resid dtypes must match.");
  }
  if (int64_t(post.size()) != rows * HC ||
      int64_t(comb.size()) != rows * HC * HC) {
    throw std::invalid_argument(
        std::string(op) + " post/comb must be [..., 4] / [..., 4, 4].");
  }
  if (scale.size() != 3 || int(base.size()) != MIX) {
    throw std::invalid_argument(
        std::string(op) + " scale must be [3] and base [24].");
  }
  if (w.ndim() != 1 || w.shape(0) != D || w.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " w must be [D] in the activation dtype.");
  }
  if (int64_t(pre_in.size()) != rows * HC) {
    throw std::invalid_argument(
        std::string(op) + " pre_in must be [..., 4] float32.");
  }
  if (iters < 1) {
    throw std::invalid_argument(std::string(op) + " iters must be >= 1.");
  }
  auto xs_c = prep_hc_act(x_sub, op, "x_sub", s);
  auto r_c = prep_hc_act(resid, op, "resid", s);
  auto p_c = prep_hc_f32(post, op, "post", s);
  auto c_c = prep_hc_f32(comb, op, "comb", s);
  auto fn_c = prep_hc_f32(fn, op, "fn", s);
  auto sc_c = prep_hc_f32(scale, op, "scale", s);
  auto b_c = prep_hc_f32(base, op, "base", s);
  auto w_c = kq_row_major_weight(w, s);
  auto pi_c = prep_hc_f32(pre_in, op, "pre_in", s);

  auto lead = resid.shape();
  lead.pop_back();
  lead.pop_back();
  auto col_shape = lead;
  col_shape.push_back(D);
  auto pre_shape = lead;
  pre_shape.push_back(HC);
  auto post_shape = pre_shape;
  auto comb_shape = lead;
  comb_shape.push_back(HC);
  comb_shape.push_back(HC);
  return mx::array::make_arrays(
      {resid.shape(),
       std::move(col_shape),
       std::move(pre_shape),
       std::move(post_shape),
       std::move(comb_shape)},
      {resid.dtype(), resid.dtype(), mx::float32, mx::float32, mx::float32},
      std::make_shared<KQuantHcFrontExpandCollapseLag>(
          s, iters, hc_eps, norm_eps),
      {std::move(xs_c),
       std::move(r_c),
       std::move(p_c),
       std::move(c_c),
       std::move(fn_c),
       std::move(sc_c),
       std::move(b_c),
       std::move(w_c),
       std::move(pi_c)});
}

mx::array hc_expand(
    mx::array x,
    mx::array resid,
    mx::array post,
    mx::array comb,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const char* op = "[mlx_kquant.hc_expand]";
  int D = check_streams(resid, op, "resid");
  if (x.ndim() < 1 || x.shape(-1) != D || x.size() != resid.size() / HC ||
      x.dtype() != resid.dtype()) {
    throw std::invalid_argument(
        std::string(op) + " x must be [..., D] matching resid.");
  }
  int64_t rows = resid.size() / (int64_t(HC) * D);
  if (int64_t(post.size()) != rows * HC ||
      int64_t(comb.size()) != rows * HC * HC) {
    throw std::invalid_argument(
        std::string(op) + " post/comb must be [..., 4] / [..., 4, 4].");
  }
  auto x_c = prep_hc_act(x, op, "x", s);
  auto r_c = prep_hc_act(resid, op, "resid", s);
  auto p_c = prep_hc_f32(post, op, "post", s);
  auto c_c = prep_hc_f32(comb, op, "comb", s);

  return mx::array(
      resid.shape(),
      resid.dtype(),
      std::make_shared<KQuantHcExpand>(s),
      {std::move(x_c), std::move(r_c), std::move(p_c), std::move(c_c)});
}

} // namespace mlx_kquant

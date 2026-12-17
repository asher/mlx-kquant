// Metal-side dispatch helpers shared between KQuantMatmul (kquant_matmul.cpp),
// KQuantQmvBias (kquant_matmul.cpp), and KQuantGatherQMM (kquant_gather.cpp).
// Header-inline so all translation units share a single definition; compiled
// only where _METAL_ is defined. Kernels are fetched from the bundled
// metallib via kq_get_kernel, NAX availability is probed via
// kq_is_nax_available, and kq_collapse_contiguous_dims collapses adjacent
// contiguous index axes. Most kquant paths carry no bias buffer; the q8_0
// decode-only qmv/qmv_fast kernels are the exception (see KQuantQmvBias).
#pragma once

// The mlx wheel is built with NDEBUG, which leaves debug-only members out of
// CommandEncoder and the allocator. Without it this extension would read
// those structs at the wrong offsets. mlx.extension.CMakeBuild configures a
// Debug build when DEBUG is set to a nonzero value in the environment or
// build_ext runs with --debug. A CMake configure with no build type on a
// single-config generator builds Release (CMakeLists.txt).
#ifndef NDEBUG
#error \
    "mlx_kquant must be built with NDEBUG (a Release build), as mlx is. This build has no NDEBUG: DEBUG=1 in the environment or build_ext --debug, or a CMake build whose CMAKE_BUILD_TYPE is Debug or empty, or the Debug configuration of a multi-config generator. Unset DEBUG and drop --debug, or configure with -DCMAKE_BUILD_TYPE=Release (build with --config Release on a multi-config generator), then build again."
#endif

#ifdef _METAL_

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "kquant.h" // metallib_dir
#include "kquant_codec.h" // codec_by_name
#include "kquant_internal.h" // kq_qmm_log_on

#include "mlx/array.h" // Shape, Strides
#include "mlx/backend/metal/device.h"

namespace mx = mlx::core;

namespace mlx_kquant {

using mx::array;
using Device = mx::metal::Device;
using CommandEncoder = mx::metal::CommandEncoder;

// Probe whether the GPU supports NAX (tensor-core) matmul. metal::device is
// exported and get_architecture()/get_architecture_gen() are inline header
// methods, so the check runs here directly. Cached process-wide.
inline bool kq_is_nax_available() {
#ifdef MLX_METAL_NO_NAX
  return false;
#else
  static bool available = []() {
    bool can_use_nax = false;
    if (__builtin_available(
            macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
      can_use_nax = true;
    }
    auto& d = mx::metal::device(mx::Device::gpu);
    auto arch = d.get_architecture().back();
    auto gen = d.get_architecture_gen();
    can_use_nax &= gen >= (arch == 'p' ? 18 : 17);
    return can_use_nax;
  }();
  return available;
#endif
}

// quantized.cpp:52-58
inline int kquant_qmv_bn(const std::string& kquant_type) {
  if (kquant_type == "q2_k" || kquant_type == "q3_k" || kquant_type == "q4_k" ||
      kquant_type == "q5_k" || kquant_type == "iq4_xs" ||
      kquant_type == "iq3_s" || kquant_type == "iq3_xxs" ||
      kquant_type == "iq2_xxs" || kquant_type == "iq2_xs" ||
      kquant_type == "iq2_s" || kquant_type == "iq1_s" ||
      kquant_type == "iq1_m" || kquant_type == "stq1_0" ||
      kquant_type == "pq2_0" || kquant_type == "q2_0" ||
      kquant_type == "ptq1_0") {
    return 4;
  }
  return 8;
}

// Rows per threadgroup of the M=1 qmv_fast kernel: kquant_qmv_bn, except
// ptq1_0, whose qmv_fast runs four rows per simdgroup
// (KQ_PRISM_DEFINE_KERNELS FAST_RPS).
inline int kquant_qmv_fast_bn(const std::string& kquant_type) {
  return kquant_type == "ptq1_0" ? 8 : kquant_qmv_bn(kquant_type);
}

// Output rows and simdgroups per threadgroup of the split-K M=1 qmv. Must
// match KQ_Q6_K_SPLITK_RPS and KQ_Q6_K_SPLITK_NSG in kq_quantized_kquants.h.
constexpr int kq_q6_k_splitk_rps = 4;
constexpr int kq_q6_k_splitk_nsg = 8;

// Output rows and simdgroups per threadgroup of the split-K M=1 q8_0 qmv,
// kq_q8_0_qmv_splitk in kq_quantized.h.
constexpr int kq_q8_0_splitk_rps = 2;
constexpr int kq_q8_0_splitk_nsg = 8;

// Simdgroups per threadgroup of the split-K M=1 qmv at row width K: one per
// 256-weight step (q8_0) or superblock pair (q6_k), at most the tile's nsg.
// The kernels sum only the partials of the simdgroups that launched and
// hold work, so the count does not change the output. KQ_QMV_SPLITK_TRIM=0
// (read live) dispatches the full nsg at every K.
int kq_qmv_splitk_sgs(bool q6, int K);

// Whether quantized_matmul on one row of a float16 or bfloat16 x of type
// xt and a q8_0 weight w [N, K bytes], with no output scale or LoRA, takes
// the split-K mat-vec (kq_q8_0_qmv_splitk) under the levers set now.
bool kq_one_row_q8_0_splitk(
    const array& w,
    int N,
    int K,
    mx::Dtype xt,
    Device& d);

// Function constant 46 (kq_rms_rows.h): the q8_0 row-class kernel norms its
// output rows in place in the same dispatch.
constexpr int kq_fc_rms_epi = 46;
// Function constant 47 (kq_dense_rows.h): batched gather_qmm over B slices in
// grid.z using dense row-class NAX kernels.
constexpr int kq_fc_rows_batch = 47;

// Batched row-class NAX dispatch for gather_qmm at 2 <= M <= 16 (transpose,
// no output scale, flat batch strides, single-axis collapsed indices).
// Returns false, dispatching nothing, when any guard declines.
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
    const mx::Stream& s,
    const std::string& kquant_type);

// Whether kq_q8_0_rows_rms can take M rows under the levers set now, from
// the shape alone: the weight's kernel and the pipeline are checked where it
// runs.
bool kq_q8_0_rows_rms_route(int M, int N, int K, mx::Dtype xt);

// quantized_matmul over M rows (2 to 8) of a float16 or bfloat16 x (row
// contiguous, on a 16-byte boundary) and a q8_0 weight w [N, K bytes], with
// no output scale or LoRA, then mx.fast.rms_norm with nw and eps, in one
// dispatch: where quantized_matmul takes the row-class kernel with no K
// split under the levers set now, that kernel with the RMSNorm epilogue
// into out, with arrive a zeroed uint32 counter. Returns false, dispatching
// nothing, on any other route.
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
    const mx::Stream& s);

// Whether quantized_matmul on M rows (2 to 8) of a row-contiguous float16
// or bfloat16 x of type xt and a q8_0 weight [N, K bytes], with no output
// scale or LoRA, takes the split-K mat-vec over rows
// (kq_q8_0_qmv_splitk_rows) under the levers set now.
bool kq_rows_q8_0_splitk(int M, int N, int K, mx::Dtype xt);

// quantized.cpp:63-65 (kquant branch). KQuant blocks are 32 or 256 weights.
inline int qmv_fast_k_align() {
  return 256;
}

inline bool codec_has_matmul(const std::string& kquant_type) {
  const KQuantCodec* codec = codec_by_name(kquant_type);
  return codec != nullptr && codec->has_matmul_kernel;
}

// Gates the NAX (tensor-core) dispatch per codec (has_nax_kernel in the
// codec table); codecs without a NAX kernel route to the ALU kernels.
inline bool codec_has_nax(const std::string& kquant_type) {
  // KQ_DISABLE_NAX=1 forces the ALU qmm/gather path (A/B harness lever). Read
  // through kq_getenv: live, unless the process turned the lever cache on.
  const char* e = kq_getenv("KQ_DISABLE_NAX");
  if (e != nullptr && e[0] == '1') {
    return false;
  }
  const KQuantCodec* codec = codec_by_name(kquant_type);
  return codec != nullptr && codec->has_nax_kernel;
}

// gather_qmm_seg takes its NAX kernel: a NAX GPU, a NAX codec and
// K % 64 == 0. KQ_DISABLE_GATHER_SEG_NAX (read once) forces the ALU kernel.
inline bool kq_seg_nax_ok(const std::string& kquant_type, int K) {
  static const bool disabled =
      kq_getenv("KQ_DISABLE_GATHER_SEG_NAX") != nullptr;
  return !disabled && kq_is_nax_available() && K % 64 == 0 &&
      codec_has_nax(kquant_type);
}

// Codecs with qmv_fast_fine/qmv_fine instantiations (2 output rows per
// threadgroup vs kquant_qmv_bn rows, multiplying the threadgroup count for
// the same N). Explicit allow-list like codec_has_verify_qmv below: the
// dispatch may only route to kernels actually instantiated in
// kq_quantized.metal.
inline bool codec_has_qmv_fine(const std::string& kquant_type) {
  return kquant_type == "q8_0" || kquant_type == "q4_0" ||
      kquant_type == "q4_1" || kquant_type == "q5_0" || kquant_type == "q5_1" ||
      kquant_type == "q2_k" || kquant_type == "q3_k" || kquant_type == "q4_k" ||
      kquant_type == "q5_k" || kquant_type == "q6_k" ||
      kquant_type == "iq4_nl" || kquant_type == "mxfp4" ||
      kquant_type == "nvfp4" || kquant_type == "iq4_xs" ||
      kquant_type == "iq3_xxs" || kquant_type == "iq3_s" ||
      kquant_type == "iq2_xxs" || kquant_type == "iq2_xs" ||
      kquant_type == "iq2_s" || kquant_type == "iq1_s" ||
      kquant_type == "iq1_m" || kquant_type == "stq1_0" ||
      kquant_type == "pq2_0" || kquant_type == "q2_0" ||
      kquant_type == "ptq1_0";
}

// Default fine-tiling ceiling per codec: the qmv dispatch uses the fine
// (2 rows per threadgroup) variant when M == 1, B == 1, and N <= this value.
// Calibrated on M5 Max via thermally-paired A/B (mlx-quant-lab
// tools/gemv-fine-ab.py): fine wins on occupancy-starved layer-size
// dispatches and loses at embedding-size N, where the grid already
// saturates and finer tiling only repeats per-threadgroup x reads. 0 =
// stay coarse by default (measured negative or not yet calibrated).
// KQ_QMV_FINE=1/0 overrides in either direction.
inline int kquant_qmv_fine_default_max_n(const std::string& kquant_type) {
  // Uniform wins across layer shapes; lm_head-size N excluded.
  if (kquant_type == "q6_k" || kquant_type == "q4_k" || kquant_type == "q5_k" ||
      kquant_type == "q5_0" || kquant_type == "iq4_xs" ||
      kquant_type == "iq3_s" || kquant_type == "iq3_xxs" ||
      kquant_type == "iq2_s" || kquant_type == "iq1_m") {
    return 16384;
  }
  // Wins through mid-N; measured negative at the largest layer shape.
  if (kquant_type == "q3_k" || kquant_type == "iq4_nl") {
    return 8192;
  }
  if (kquant_type == "q5_1") {
    return 4096;
  }
  // nvfp4: fine ran 0.66-1.00x the coarse time at N 512 to 1536 and
  // 0.88-1.07x from N 2816 to 32768 (M5 Max, bfloat16 and float16), with a
  // coarse band between (kquant_qmv_fine_default).
  if (kquant_type == "nvfp4") {
    return 32768;
  }
  // Only kv-size dispatches reproducibly win.
  if (kquant_type == "q8_0" || kquant_type == "q2_k" || kquant_type == "q4_0" ||
      kquant_type == "q4_1") {
    return 2048;
  }
  // mxfp4/iq2_xxs/iq2_xs/iq1_s: no synthetic encoder, so no paired
  // A/B yet -- coarse by default until calibrated on real wire data.
  // stq1_0 is encodable but unmeasured; coarse for now.
  return 0;
}

// The ceilings above were calibrated on a 40-core GPU. A part with fewer
// cores saturates its grid at a proportionally smaller N, so when
// KQ_GPU_CORES names the part's core count the ceiling scales with it.
// Unset, the calibrated value applies on a part of 40 cores or fewer (the
// scaling is not yet measured on a smaller GPU), and a larger part scales.
constexpr int kq_fine_reference_cores = 40;
inline int kq_fine_cores_scaled(int n) {
  if (n == 0) {
    return n;
  }
  const int cores = gpu_core_count();
  if (kq_getenv("KQ_GPU_CORES") == nullptr && cores <= kq_tuned_cores) {
    return n;
  }
  if (cores <= 0 || cores == kq_fine_reference_cores) {
    return n;
  }
  const long scaled = static_cast<long>(n) * cores / kq_fine_reference_cores;
  return static_cast<int>(scaled / 256 * 256);
}
inline int kquant_qmv_fine_max_n(const std::string& kquant_type) {
  const int base = kquant_qmv_fine_default_max_n(kquant_type);
  const int scaled = kq_fine_cores_scaled(base);
  return scaled == base ? base : std::min(std::max(scaled, 512), 32768);
}

// Whether a one-row matmul takes the fine tiling by default. nvfp4 keeps
// the coarse tiling at N 2049 to 2560, and at N 1537 to 2048 from K 5120,
// where fine ran 0.98-1.09x the coarse time (M5 Max, both activation
// types). The band scales with KQ_GPU_CORES as the ceiling does.
inline bool kquant_qmv_fine_default(const std::string& t, int N, int K) {
  if (N > kquant_qmv_fine_max_n(t)) {
    return false;
  }
  if (t == "nvfp4") {
    return N <= kq_fine_cores_scaled(K >= 5120 ? 1536 : 2048) ||
        N > kq_fine_cores_scaled(2560);
  }
  return true;
}

// Codecs with a verify_qmv kernel (the small-M weight-read-amortizing leaf).
// Kept as an explicit allow-list so the dispatch only routes to a kernel that
// was actually instantiated in kq_quantized.metal; new codecs are added here
// once their verify_qmv instantiation lands.
inline bool codec_has_verify_qmv(const std::string& kquant_type) {
  return kquant_type == "q6_k" || kquant_type == "q8_0" ||
      kquant_type == "q4_k" || kquant_type == "q5_k" || kquant_type == "q5_1" ||
      kquant_type == "q3_k" || kquant_type == "q2_k" || kquant_type == "q4_0" ||
      kquant_type == "q4_1" || kquant_type == "q5_0" ||
      kquant_type == "pq2_0" || kquant_type == "q2_0" ||
      kquant_type == "ptq1_0";
}

// Largest activation-row count (M) the verify_qmv kernels are instantiated for;
// must match MAX_VM in kq_*_verify_qmv_impl. M above this falls back to qmv.
inline int verify_qmv_max_rows() {
  return 8;
}

// Codecs with a register-resident MMA verify kernel (kq_verify_mma.h) and
// the output rows one of its threadgroups covers: 8 simdgroups of 8-row
// tiles, two tiles each for q4_0, q4_1, q8_0 and nvfp4 and one for pq2_0,
// q2_0 and ptq1_0; 0 for codecs without the kernel. M <= 8 only.
inline int codec_verify_mma_rows(const std::string& kquant_type) {
  if (kquant_type == "q4_0" || kquant_type == "q4_1" || kquant_type == "q8_0" ||
      kquant_type == "nvfp4") {
    return 128;
  }
  if (kquant_type == "pq2_0" || kquant_type == "q2_0" ||
      kquant_type == "ptq1_0") {
    return 64;
  }
  return 0;
}

// Codecs with a register-fed NAX verify kernel (kq_verify_nax.h) and the K
// its loop consumes per iteration (units per iteration times the unit
// width); 0 for codecs without the kernel. NAX GPUs, M <= 8 only. q4_0
// and q4_1 list their two-block kernels; the host runs the eight-block
// kernels (256) where K is a multiple of 256 (kq_verify_nax_call_kstep).
inline int codec_verify_nax_kstep(const std::string& kquant_type) {
  if (kquant_type == "pq2_0" || kquant_type == "q2_0" ||
      kquant_type == "q8_0" || kquant_type == "nvfp4") {
    return 128;
  }
  if (kquant_type == "q4_0" || kquant_type == "q4_1") {
    return 64;
  }
  if (kquant_type == "q4_k" || kquant_type == "iq4_xs" ||
      kquant_type == "iq4_nl") {
    return 256;
  }
  if (kquant_type == "q5_k" || kquant_type == "q6_k" || kquant_type == "q3_k" ||
      kquant_type == "q2_k") {
    return 128;
  }
  return 0;
}

// quantized.cpp:133-175
inline int get_qmv_batch_limit(int D, int O, Device& d) {
  auto arch_size = d.get_architecture().back();
  auto arch_gen = d.get_architecture_gen();
  if (arch_gen == 13 || arch_gen == 14) {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 14;
        } else if (D <= 4096 && O <= 4096) {
          return 10;
        } else {
          return 6;
        }
    }
  } else {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 18;
        } else if (D <= 4096 && O <= 4096) {
          return 12;
        } else {
          return 10;
        }
    }
  }
}

// quantized.cpp:177-205, bias buffer dropped (kquant has no biases). Used by
// both the plain matmul leaf fns and the gather leaf fns.
inline int add_strides_and_shapes(
    CommandEncoder& ce,
    bool skip,
    const array& x,
    const array& w,
    const array& scales,
    int offset) {
  if (skip) {
    return 0;
  }
  int x_batch_ndims = x.ndim() - 2;
  int w_batch_ndims = w.ndim() - 2;
  ce.set_bytes(x_batch_ndims, offset++);
  ce.set_vector_bytes(x.shape(), offset++);
  ce.set_vector_bytes(x.strides(), offset++);
  ce.set_bytes(w_batch_ndims, offset++);
  ce.set_vector_bytes(w.shape(), offset++);
  ce.set_vector_bytes(w.strides(), offset++);
  ce.set_vector_bytes(scales.strides(), offset++);
  return offset;
}

// Collapse adjacent contiguous axes of the index tensors. The kernel's
// flat-offset math is identical whether or not the dims are collapsed; this
// just reduces the loop-trip count.
inline std::tuple<mx::Shape, std::vector<mx::Strides>>
kq_collapse_contiguous_dims(
    const mx::Shape& shape,
    const std::vector<mx::Strides>& strides) {
  const int64_t size_cap = std::numeric_limits<int32_t>::max();

  // Mark axes with -1 separators; collapse runs between separators.
  mx::Shape to_collapse;
  if (shape.size() > 0) {
    if (shape[0] != 1) {
      to_collapse.push_back(0);
    }
    int64_t size = shape[0];
    for (int i = 1; i < static_cast<int>(shape.size()); i++) {
      bool contiguous = true;
      size *= shape[i];
      for (const auto& st : strides) {
        if (st[i] * shape[i] != st[i - 1] || size > size_cap) {
          contiguous = false;
          size = shape[i];
          break;
        }
      }
      if (!contiguous) {
        to_collapse.push_back(-1);
      }
      if (shape[i] != 1) {
        to_collapse.push_back(i);
      }
    }
    to_collapse.push_back(-1);
  }

  mx::Shape out_shape;
  std::vector<mx::Strides> out_strides(strides.size());
  for (int i = 0;;) {
    while (i < static_cast<int>(to_collapse.size()) && to_collapse[i] == -1) {
      ++i;
    }
    if (i == static_cast<int>(to_collapse.size())) {
      break;
    }
    int current_shape = shape[to_collapse[i]];
    int k = i;
    while (to_collapse[++k] != -1) {
      current_shape *= shape[to_collapse[k]];
    }
    out_shape.push_back(current_shape);
    for (int j = 0; j < static_cast<int>(strides.size()); j++) {
      out_strides[j].push_back(strides[j][to_collapse[k - 1]]);
    }
    i = k + 1;
  }

  if (!shape.empty() && out_shape.empty()) {
    out_shape.push_back(1);
    for (auto& out_stride : out_strides) {
      out_stride.push_back(0);
    }
  }
  return std::make_tuple(out_shape, out_strides);
}

// Append the collapsed index ndims/shape/strides for the gather leaf kernels.
inline int add_gather_strides_and_shapes(
    CommandEncoder& ce,
    const array& lhs_indices,
    const array& rhs_indices,
    int offset) {
  auto [shape, strides] = kq_collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  int ndims = shape.size();
  ce.set_bytes(ndims, offset++);
  ce.set_vector_bytes(shape, offset++);
  ce.set_vector_bytes(strides[0], offset++);
  ce.set_vector_bytes(strides[1], offset++);
  return offset;
}

// One KQ_QMM_LOG line for a gather or MoE dispatch: the kernel name, M and
// N of out's rows, K of x's last dim, the grid, the threadgroup size and xa.
void kq_log_dispatch(
    const std::string& kname,
    const array& x,
    const array& out,
    const MTL::Size& grid,
    const MTL::Size& group);

// True when skinny_matmul uses the MMA kernel (kq_skinny_mma).
bool kq_skinny_use_mma(int K);

// The skinny matmul dispatch (kquant_skinny_mv.cpp): out [..., M, N] =
// x [..., M, K] @ w [N, K].T with x and w bound as they are, both
// row-major from a 16-byte boundary, and out allocated by the caller.
void kq_skinny_mv_gpu(
    Device& d,
    const mx::Stream& s,
    const array& x,
    const array& w,
    array& out);

// Function constants 390 (kq_x16.h) and 391 (kq_moe_glu_kq.h). A kernel
// compiled once for float16 and bfloat16 activations has "kq_x16" in place
// of the type at the end of its name, and kq_x_bf16 picks the type. A GLU
// kernel compiled once for silu, gelu and silu_limit has "act" in place of
// the activation, and kq_glu_act picks it (0, 1 and 2). Callers name the
// typed kernel; kq_find_function maps the name to the library function and
// the constant values.
constexpr int kq_fc_x_bf16 = 390;
constexpr int kq_fc_glu_act = 391;
// Function constant 396 (kq_moe_glu_kq.h): half-float shared-expert weight
// format for KqF16xExt (true = bfloat16, false = float16).
constexpr int kq_fc_sw_bf16 = 396;
// Function constant 397 (kq_moe_glu_kq.h): K-lane count NX (8, 16 or 32)
// for the generic MoE gather kernels compiled with KQ_EXT_NX_FC.
constexpr int kq_fc_moe_nx = 397;

struct KqFoundFunction {
  NS::SharedPtr<MTL::Function> fn;
  std::string name;
  int x_bf16 = -1; // -1: the function does not take the constant
  int glu_act = -1;
  int sw_bf16 = -1;
  int moe_nx = -1;
};

inline KqFoundFunction kq_find_function(
    MTL::Library* lib,
    const std::string& kname) {
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  KqFoundFunction f;
  auto get = [&](const std::string& n) {
    f.fn = NS::TransferPtr(lib->newFunction(
        NS::String::string(n.c_str(), NS::UTF8StringEncoding)));
    if (f.fn) {
      f.name = n;
    }
    return f.fn.get() != nullptr;
  };
  if (get(kname)) {
    return f;
  }
  auto ends = [&](const std::string& s) {
    return kname.size() > s.size() &&
        kname.compare(kname.size() - s.size(), s.size(), s) == 0;
  };
  std::string n;
  if (ends("_bfloat16_t")) {
    n = kname.substr(0, kname.size() - 11) + "_kq_x16";
    f.x_bf16 = 1;
  } else if (ends("_float16_t")) {
    n = kname.substr(0, kname.size() - 10) + "_kq_x16";
    f.x_bf16 = 0;
  } else {
    static const std::pair<std::string, int> mv_ext_types[] = {
        {"_mv_ext_bfloat16_t_", 1}, {"_mv_ext_float16_t_", 0}};
    for (const auto& [tok, v] : mv_ext_types) {
      const size_t p = kname.find(tok);
      if (p != std::string::npos) {
        f.x_bf16 = v;
        if (get(kname.substr(0, p) + "_mv_ext_kq_x16_" +
                kname.substr(p + tok.size()))) {
          return f;
        }
        break;
      }
    }
    return {};
  }
  static const std::pair<std::string, int> sx_half[] = {
      {"_sx_bf16_", 1}, {"_sx_f16_", 0}};
  for (const auto& [tok, v] : sx_half) {
    const size_t p = n.find(tok);
    if (p != std::string::npos) {
      n = n.substr(0, p) + "_sx_f16x_" + n.substr(p + tok.size());
      f.sw_bf16 = v;
      break;
    }
  }
  auto try_direct = [&](const std::string& cand) {
    if (get(cand)) {
      return true;
    }
    static const std::pair<std::string, int> acts[] = {
        {"_silu_limit_", 2}, {"_gelu_", 1}, {"_silu_", 0}};
    for (const auto& [tok, v] : acts) {
      const size_t p = cand.find(tok);
      if (p != std::string::npos) {
        f.glu_act = v;
        if (get(cand.substr(0, p) + "_act_" + cand.substr(p + tok.size()))) {
          return true;
        }
        f.glu_act = -1;
        break;
      }
    }
    return false;
  };
  if (try_direct(n)) {
    return f;
  }
  const size_t p16 = n.find("_nx16_");
  if (p16 != std::string::npos) {
    n = n.substr(0, p16) + "_" + n.substr(p16 + 6);
    f.moe_nx = 16;
  } else {
    const size_t p32 = n.find("_nx32_");
    if (p32 != std::string::npos) {
      if (n.find("_grp_") != std::string::npos ||
          n.find("_sx_q5_k_") != std::string::npos ||
          n.find("_sx_f16x_") != std::string::npos ||
          n.find("_c32_") != std::string::npos ||
          n.find("_h_") != std::string::npos) {
        return {};
      }
      n = n.substr(0, p32) + "_" + n.substr(p32 + 6);
      f.moe_nx = 32;
    } else {
      return {};
    }
  }
  auto finish = [&](const std::string& cand) {
    if (!get(cand)) {
      return false;
    }
    NS::Dictionary* fcs = f.fn->functionConstantsDictionary();
    if (fcs == nullptr ||
        fcs->object(NS::String::string(
            "kq_moe_nx_fc", NS::UTF8StringEncoding)) == nullptr) {
      f.fn.reset();
      f.name.clear();
      return false;
    }
    return true;
  };
  if (finish(n)) {
    return f;
  }
  static const std::pair<std::string, int> acts[] = {
      {"_silu_limit_", 2}, {"_gelu_", 1}, {"_silu_", 0}};
  for (const auto& [tok, v] : acts) {
    const size_t p = n.find(tok);
    if (p != std::string::npos) {
      f.glu_act = v;
      if (finish(n.substr(0, p) + "_act_" + n.substr(p + tok.size()))) {
        return f;
      }
      break;
    }
  }
  return {};
}

// True when the bundled metallib carries the kernel kname. Looks the name
// up without building a pipeline, so a tile override can raise with the
// kernel name before any dispatch.
inline bool kq_has_kernel(Device& d, const std::string& kname) {
  static MTL::Library* lib = d.get_library("mlx_kquant", metallib_dir());
  return kq_find_function(lib, kname).fn.get() != nullptr;
}

// The error for a lever setting that selects a kernel the metallib does not
// carry, naming the setting and the kernel.
inline std::invalid_argument kq_missing_kernel(
    const std::string& setting,
    const std::string& kname) {
  return std::invalid_argument(
      "[mlx_kquant] " + setting + " selects kernel " + kname +
      ", which is not instantiated.");
}

// Raises kq_missing_kernel when the metallib does not carry kname.
inline void kq_require_kernel(
    Device& d,
    const std::string& setting,
    const std::string& kname) {
  if (!kq_has_kernel(d, kname)) {
    throw kq_missing_kernel(setting, kname);
  }
}

// Function constant 370 (kq_kquant_word in kq_quantized_kquants.h): the
// q2_k, q4_k and q5_k chunk decodes form four codes per 32-bit word.
// KQ_KQUANT_WORD=0 restores the per-byte loop (read once per process unless
// KQ_TUNE_LIVE=1, since every dispatch asks). The constant has no default,
// so a function that declares it builds only with a value, and
// kq_get_kernel gives it one: the function's constant table in the library
// says whether it declares it. Functions without the chunk decode do not.
constexpr int kq_fc_kquant_word = 370;
bool kq_kquant_word_on();

// Function constant 380 (kq_out_scale.h): the output scale mode of the
// kernels that take one, with the scale buffer at kq_out_scale_slot.
// kq_get_kernel gives mode 0 to a function that declares the constant when
// the caller passes none.
constexpr int kq_fc_out_scale = 380;
constexpr int kq_out_scale_slot = 30;
// Function constant 420 (kq_hc_lowrank.h): hc front/norm folds h + out * inj
// (mode 1: out in half dtype H, mode 2: out in float32) and writes hn.
constexpr int kq_fc_hc_combine = 420;
// Function constants 421 to 423 (kq_hc_lowrank.h): hc_lowrank_epilogue_mma
// and hc_lowrank_front_fn read half-float (H) up/down/inject weights directly.
constexpr int kq_fc_hc_up_half = 421;
constexpr int kq_fc_hc_down_half = 422;
constexpr int kq_fc_hc_inj_half = 423;
constexpr int kq_fc_hc_h_half = 424;
// Function constant 392 (kq_hc_lowrank.h): an hc epilogue of float32
// streams writes its mixed row in the half dtype. kq_get_kernel gives
// false to a function that declares the constant when the caller passes
// none.
constexpr int kq_fc_hc_mixed_half = 392;
// Function constant 393 (kq_hc_ext.h): the codec epilogue rebuilds xn from
// the streams, inv and gamma (the folded-norm front's partner).
constexpr int kq_fc_hc_epi_fn = 393;
// Function constant 394 (kq_hc_lowrank.h): the front reads the streams and
// folds the norm in with the norm kernel's bits.
constexpr int kq_fc_hc_front_norm = 394;
// Function constant 395 (kq_moe_glu_kq.h): chunks a MoE gather lane
// decodes ahead of its sums (kq_get_kernel_step).
constexpr int kq_fc_moe_step = 395;
// Function constants 400 to 407 (kq_shape.h): shapes the host gives at
// pipeline build (kq_get_kernel_shaped). kq_get_kernel gives slot 0 the
// value -1, read at dispatch, to a function that declares it when the
// caller passes none. KQ_SHAPE_FC=0 keeps every shape at dispatch (read
// once per process unless KQ_TUNE_LIVE=1).
constexpr int kq_fc_shape0 = 400;
constexpr int kq_shape_slots = 8;
bool kq_shape_fc_on();
// The fused MoE ops (kq_moe_glu_kq.h) also bind a GLU's up scale and a
// shared expert's scales.
constexpr int kq_up_scale_slot = 29;
constexpr int kq_shexp_scale_slot = 28;
constexpr int kq_shexp_up_scale_slot = 27;
// With act swiglu_oai (bit 4 of the constant) a fused MoE GLU also binds
// its sigmoid slope.
constexpr int kq_glu_alpha_slot = 26;
// A fused MoE mix whose shared expert ran on the dense route binds the
// shared down product.
constexpr int kq_shexp_pre_slot = 25;

// Whether the codec has BK=128 NAX kernels (a pair or half loader).
bool kq_nax_has_bk128(const std::string& t);

// The library function that serves kname (kq_find_function), and whether
// it declares the decode constant, the output scale constant and the hc
// constants. Reads the unspecialized function once.
struct KqFunctionInfo {
  bool exists = false;
  bool word = false;
  bool out_scale = false;
  bool hc_mixed_half = false;
  bool hc_epi_fn = false;
  bool hc_front_norm = false;
  bool hc_combine = false;
  bool hc_up_half = false;
  bool hc_down_half = false;
  bool hc_inj_half = false;
  bool hc_h_half = false;
  std::string fn;
  int x_bf16 = -1;
  int glu_act = -1;
  int sw_bf16 = -1;
  int moe_nx = -1;
  bool shape = false;
};
inline KqFunctionInfo kq_function_info(
    MTL::Library* lib,
    const std::string& kname) {
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  const KqFoundFunction f = kq_find_function(lib, kname);
  KqFunctionInfo info;
  if (f.fn.get() == nullptr) {
    return info;
  }
  info.exists = true;
  info.fn = f.name;
  info.x_bf16 = f.x_bf16;
  info.glu_act = f.glu_act;
  info.sw_bf16 = f.sw_bf16;
  NS::Dictionary* fcs = f.fn->functionConstantsDictionary();
  auto declares = [&](const char* fc) {
    return fcs != nullptr &&
        fcs->object(NS::String::string(fc, NS::UTF8StringEncoding)) != nullptr;
  };
  info.word = declares("kq_kquant_word");
  info.out_scale = declares("kq_out_scale_fc");
  info.hc_mixed_half = declares("kq_hc_mixed_half_fc");
  info.hc_epi_fn = declares("kq_hc_epi_fn_fc");
  info.hc_front_norm = declares("kq_hc_front_norm_fc");
  info.hc_combine = declares("kq_hc_combine_fc");
  info.hc_up_half = declares("kq_hc_up_half_fc");
  info.hc_down_half = declares("kq_hc_down_half_fc");
  info.hc_inj_half = declares("kq_hc_inj_half_fc");
  info.hc_h_half = declares("kq_hc_h_half_fc");
  info.shape = declares("kq_shape0_fc");
  if (declares("kq_moe_nx_fc")) {
    info.moe_nx = f.moe_nx > 0 ? f.moe_nx : 8;
  }
  return info;
}

// The pipelines of one kq_get_kernel key: the function and constants of
// kq_function_info, and its pipeline for each value of the decode constant
// (a function without it has one pipeline, in slot 1).
struct KqPipelines {
  bool word = false;
  bool out_scale = false;
  bool hc_mixed_half = false;
  bool hc_epi_fn = false;
  bool hc_front_norm = false;
  bool hc_combine = false;
  bool hc_up_half = false;
  bool hc_down_half = false;
  bool hc_inj_half = false;
  bool hc_h_half = false;
  std::string fn;
  int x_bf16 = -1;
  int glu_act = -1;
  int sw_bf16 = -1;
  int moe_nx = -1;
  MTL::ComputePipelineState* ps[2] = {nullptr, nullptr};
  bool shape = false;
};

// The keys of the pipelines kq_get_kernel has built in this process, in
// build order (kernel_keys in the bindings; tests read it to see what a
// call built). With a key it appends, with none it returns a copy.
inline std::vector<std::string> kq_kernel_keys(
    const std::string* add = nullptr) {
  static std::mutex mu;
  static std::vector<std::string> keys;
  std::lock_guard<std::mutex> lock(mu);
  if (add != nullptr) {
    keys.push_back(*add);
    return {};
  }
  return keys;
}

// Fetch a kq kernel from the bundled metallib, specialized via an MTLFCList.
// hash_name must encode the func-const values so each specialization gets a
// distinct pipeline-state cache entry (d.get_kernel(name, lib, hash, consts)).
// A function that declares the decode constant gets the lever's value
// appended, and the "_kw0" suffix keys its off value; KQ_QMM_LOG prints
// "[kq decode] byte <key>" for each fetch with it off. A missing function
// raises kq_missing_kernel when the caller names the lever setting that
// selected it.
//
// The first fetch of a key reads the function's constants and builds the
// pipeline; both are cached here by key, under a lock, since engines on
// separate threads fetch concurrently (the build itself runs unlocked). A later
// fetch costs one locked map lookup, which takes the place of the device's own
// lookup. The lever value picks the pipeline on every fetch, so a live flip
// switches forms. The pipelines live for the process: the device keeps them,
// and the "mlx_kquant" library is never cleared.
inline MTL::ComputePipelineState* kq_get_kernel(
    Device& d,
    const std::string& kname,
    const std::string& hash_name,
    const mx::metal::MTLFCList& func_consts,
    const char* setting = nullptr) {
  static MTL::Library* lib = d.get_library("mlx_kquant", metallib_dir());
  static std::shared_mutex mu;
  static std::unordered_map<std::string, KqPipelines> cache;
  const std::string& key = hash_name.empty() ? kname : hash_name;
  const int on = kq_kquant_word_on() ? 1 : 0;
  MTL::ComputePipelineState* ps = nullptr;
  bool byte = false;
  {
    std::shared_lock<std::shared_mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      const int i = it->second.word ? on : 1;
      ps = it->second.ps[i];
      byte = i == 0;
    }
  }
  if (ps == nullptr) {
    bool word = false;
    bool out_scale = false;
    bool hc_mixed_half = false;
    bool hc_epi_fn = false;
    bool hc_front_norm = false;
    bool hc_combine = false;
    bool hc_up_half = false;
    bool hc_down_half = false;
    bool hc_inj_half = false;
    bool hc_h_half = false;
    std::string fn;
    int x_bf16 = -1;
    int glu_act = -1;
    int sw_bf16 = -1;
    int moe_nx = -1;
    bool shape = false;
    {
      std::unique_lock<std::shared_mutex> lock(mu);
      auto it = cache.find(key);
      if (it == cache.end()) {
        const KqFunctionInfo info = kq_function_info(lib, kname);
        if (!info.exists) {
          if (setting != nullptr) {
            throw kq_missing_kernel(setting, kname);
          }
          // The device raises its load error; nothing is cached.
          return d.get_kernel(kname, lib, key, func_consts);
        }
        it = cache
                 .emplace(
                     key,
                     KqPipelines{
                         info.word,
                         info.out_scale,
                         info.hc_mixed_half,
                         info.hc_epi_fn,
                         info.hc_front_norm,
                         info.hc_combine,
                         info.hc_up_half,
                         info.hc_down_half,
                         info.hc_inj_half,
                         info.hc_h_half,
                         info.fn,
                         info.x_bf16,
                         info.glu_act,
                         info.sw_bf16,
                         info.moe_nx,
                         {nullptr, nullptr}})
                 .first;
        it->second.shape = info.shape;
      }
      word = it->second.word;
      out_scale = it->second.out_scale;
      hc_mixed_half = it->second.hc_mixed_half;
      hc_epi_fn = it->second.hc_epi_fn;
      hc_front_norm = it->second.hc_front_norm;
      hc_combine = it->second.hc_combine;
      hc_up_half = it->second.hc_up_half;
      hc_down_half = it->second.hc_down_half;
      hc_inj_half = it->second.hc_inj_half;
      hc_h_half = it->second.hc_h_half;
      fn = it->second.fn;
      x_bf16 = it->second.x_bf16;
      glu_act = it->second.glu_act;
      sw_bf16 = it->second.sw_bf16;
      moe_nx = it->second.moe_nx;
      shape = it->second.shape;
      ps = it->second.ps[word ? on : 1];
    }
    const int i = word ? on : 1;
    if (ps == nullptr) {
      // The build runs outside the lock, so a thread that builds pipelines
      // ahead of use (moe_store_warm) does not hold up fetches of built
      // ones. The device's own cache, keyed the same and locked, makes two
      // threads building one key end on one pipeline.
      mx::metal::MTLFCList fc = func_consts;
      if (out_scale && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_out_scale;
          })) {
        static const int off = 0;
        fc.emplace_back(&off, MTL::DataType::DataTypeInt, kq_fc_out_scale);
      }
      if (hc_mixed_half &&
          std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_mixed_half;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_mixed_half);
      }
      if (hc_epi_fn && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_epi_fn;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_epi_fn);
      }
      if (hc_front_norm &&
          std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_front_norm;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_front_norm);
      }
      if (hc_combine && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_combine;
          })) {
        static const int off = 0;
        fc.emplace_back(&off, MTL::DataType::DataTypeInt, kq_fc_hc_combine);
      }
      if (hc_up_half && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_up_half;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_up_half);
      }
      if (hc_down_half && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_down_half;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_down_half);
      }
      if (hc_inj_half && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_inj_half;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_inj_half);
      }
      if (hc_h_half && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_hc_h_half;
          })) {
        static const bool off = false;
        fc.emplace_back(&off, MTL::DataType::DataTypeBool, kq_fc_hc_h_half);
      }
      if (shape && std::none_of(fc.begin(), fc.end(), [](const auto& c) {
            return std::get<2>(c) == kq_fc_shape0;
          })) {
        static const int at_dispatch = -1;
        fc.emplace_back(&at_dispatch, MTL::DataType::DataTypeInt, kq_fc_shape0);
      }
      static const bool bf16[2] = {false, true};
      static const int acts[3] = {0, 1, 2};
      static const int nxs[3] = {8, 16, 32};
      if (x_bf16 >= 0) {
        fc.emplace_back(
            &bf16[x_bf16], MTL::DataType::DataTypeBool, kq_fc_x_bf16);
      }
      if (sw_bf16 >= 0) {
        fc.emplace_back(
            &bf16[sw_bf16], MTL::DataType::DataTypeBool, kq_fc_sw_bf16);
      }
      if (glu_act >= 0) {
        fc.emplace_back(
            &acts[glu_act], MTL::DataType::DataTypeInt, kq_fc_glu_act);
      }
      if (moe_nx > 0) {
        const int ni = moe_nx == 32 ? 2 : (moe_nx == 16 ? 1 : 0);
        fc.emplace_back(&nxs[ni], MTL::DataType::DataTypeInt, kq_fc_moe_nx);
      }
      MTL::ComputePipelineState* built = nullptr;
      if (word) {
        static const bool values[2] = {false, true};
        fc.emplace_back(
            &values[i], MTL::DataType::DataTypeBool, kq_fc_kquant_word);
        built = d.get_kernel(fn, lib, i ? key : key + "_kw0", fc);
      } else {
        built = d.get_kernel(fn, lib, key, fc);
      }
      std::unique_lock<std::shared_mutex> lock(mu);
      KqPipelines& p = cache.find(key)->second;
      if (p.ps[i] == nullptr) {
        p.ps[i] = built;
        const std::string k = (word && i == 0) ? key + "_kw0" : key;
        kq_kernel_keys(&k);
      }
      ps = p.ps[i];
    }
    byte = i == 0;
  }
  if (byte && kq_qmm_log_on()) {
    std::fprintf(stderr, "[kq decode] byte %s_kw0\n", key.c_str());
  }
  return ps;
}

// Fetch a kq kernel with no function constants of its own.
inline MTL::ComputePipelineState* kq_get_kernel(
    Device& d,
    const std::string& kname) {
  return kq_get_kernel(d, kname, kname, {});
}

// kname's pipeline with shapes folded in (kq_shape.h): shapes[i] is slot i,
// a negative value leaves that slot to dispatch. The key gains "_s" and the
// values. The kernel still binds every shape at dispatch, so the same call
// serves KQ_SHAPE_FC=0. Give only shapes that are fixed for a model: each
// distinct list builds a pipeline that lives for the process.
inline MTL::ComputePipelineState* kq_get_kernel_shaped(
    Device& d,
    const std::string& kname,
    const std::vector<int>& shapes,
    const std::string& hash_name = std::string(),
    mx::metal::MTLFCList fc = {}) {
  const std::string& base = hash_name.empty() ? kname : hash_name;
  if (!kq_shape_fc_on() || shapes.empty()) {
    return kq_get_kernel(d, kname, base, fc);
  }
  if (static_cast<int>(shapes.size()) > kq_shape_slots) {
    throw std::invalid_argument("[mlx_kquant] too many kernel shapes");
  }
  std::string key = base + "_s";
  for (size_t i = 0; i < shapes.size(); i++) {
    key += "_" + std::to_string(shapes[i]);
    fc.emplace_back(
        &shapes[i], MTL::DataType::DataTypeInt, kq_fc_shape0 + int(i));
  }
  return kq_get_kernel(d, kname, key, fc);
}

// The same, for a kernel a lever setting selects: a name the metallib does
// not carry raises with the setting.
inline MTL::ComputePipelineState*
kq_get_kernel(Device& d, const std::string& kname, const char* setting) {
  return kq_get_kernel(d, kname, kname, {}, setting);
}

// The output scale of a call (kq_out_scale.h): the float32 buffer and the
// kernel mode, 1 one value, 2 one per column, 3 one per expert, 4 one per
// expert and column. Mode 0 is no scale.
struct KqOutScale {
  const array* buf = nullptr;
  int mode = 0;
  explicit operator bool() const {
    return mode != 0;
  }
};

// kname's pipeline under the function constants fc and hash. With an output
// scale, the mode is function constant kq_fc_out_scale and the hash gains
// "_os<mode>".
inline MTL::ComputePipelineState* kq_get_kernel_os(
    Device& d,
    const std::string& kname,
    const std::string& hash,
    mx::metal::MTLFCList fc,
    const KqOutScale& os) {
  if (!os) {
    return kq_get_kernel(d, kname, hash, fc);
  }
  fc.emplace_back(&os.mode, MTL::DataType::DataTypeInt, kq_fc_out_scale);
  return kq_get_kernel(d, kname, hash + "_os" + std::to_string(os.mode), fc);
}

inline MTL::ComputePipelineState*
kq_get_kernel_os(Device& d, const std::string& kname, const KqOutScale& os) {
  return kq_get_kernel_os(d, kname, kname, {}, os);
}

inline void kq_bind_out_scale(CommandEncoder& ce, const KqOutScale& os) {
  if (os) {
    ce.set_input_array(*os.buf, kq_out_scale_slot);
  }
}

// kname's pipeline under the output scale bits of a fused MoE op (0 for
// none), for a kernel a lever setting may select.
inline MTL::ComputePipelineState* kq_get_kernel_os(
    Device& d,
    const std::string& kname,
    int bits,
    const char* setting) {
  if (bits == 0) {
    return kq_get_kernel(d, kname, kname, {}, setting);
  }
  mx::metal::MTLFCList fc;
  fc.emplace_back(&bits, MTL::DataType::DataTypeInt, kq_fc_out_scale);
  return kq_get_kernel(
      d, kname, kname + "_os" + std::to_string(bits), fc, setting);
}

// The same with shapes folded in (kq_get_kernel_shaped).
inline MTL::ComputePipelineState* kq_get_kernel_os(
    Device& d,
    const std::string& kname,
    int bits,
    const char* setting,
    const std::vector<int>& shapes) {
  if (!kq_shape_fc_on() || shapes.empty()) {
    return kq_get_kernel_os(d, kname, bits, setting);
  }
  if (static_cast<int>(shapes.size()) > kq_shape_slots) {
    throw std::invalid_argument("[mlx_kquant] too many kernel shapes");
  }
  mx::metal::MTLFCList fc;
  std::string key = kname;
  if (bits != 0) {
    fc.emplace_back(&bits, MTL::DataType::DataTypeInt, kq_fc_out_scale);
    key += "_os" + std::to_string(bits);
  }
  key += "_s";
  for (size_t i = 0; i < shapes.size(); i++) {
    key += "_" + std::to_string(shapes[i]);
    fc.emplace_back(
        &shapes[i], MTL::DataType::DataTypeInt, kq_fc_shape0 + int(i));
  }
  return kq_get_kernel(d, kname, key, fc, setting);
}

} // namespace mlx_kquant

#endif // _METAL_

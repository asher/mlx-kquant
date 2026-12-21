// KQuantGatherQMM primitive: mixture-of-experts quantized matmul. The GPU path
// dispatches the gather leaf kernels (gather_qmm / gather_qmm_nax / gather_qmv)
// from the bundled metallib via kq_get_kernel; the op guarantees row-contiguity
// before dispatch, kernel-name type tokens come from kq_type_string, NAX
// availability is probed via kq_is_nax_available, and kquant carries no biases
// so no bias buffer is plumbed through.
//
// The gather_qmm_rhs fast path has two backends: gather_qmm_rhs_nax - the
// only function-constant kernel (align_M/N/K at constant ids 200/201/202) -
// and the steel-mma gather_qmm_rhs for GPUs without NAX. Both
// require right_sorted_ == true, which holds when lhs_indices is defaulted AND
// sorted_indices is requested. mlx-lm's SwitchGLU sorts tokens by expert
// (do_sort when indices.size>=64) and passes rhs_indices only, so
// right_sorted_ == do_sort: MoE PREFILL takes this sorted per-expert GEMM
// (~=6-8x faster than B separate gather_qmv vector-matmuls), while decode
// (top_k<64 -> no sort -> B<16) falls through to gather_qmv.
//
// At M 1, q8_0 and q6_k gathers whose K fills the split-K tile run the dense
// split-K mat-vec per batch entry (gather_qmv_splitk). Above M 1 there is no
// split-K: this grid already spans the active experts, and verify cost grows
// with M because more experts get touched, not from starvation. At [E=256,
// N=2048, K=7168, top_k=8] it holds 78-83% of roofline across M8-M32, so a
// split has nothing to recover.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "kquant.h"
#include "kquant_codec.h"
#include "kquant_cpu_decode.h"
#include "kquant_internal.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/utils.h" // elem_to_loc
#include "mlx/backend/cpu/encoder.h"
#include "mlx/types/half_types.h"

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
// array / Device / CommandEncoder and the shared dispatch helpers come from
// kquant_metal_internal.h.

// NAX (tensor-core) GEMM dispatch for the gathered (MoE) matmul (no biases).
void gather_qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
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
    const KqOutScale& os) {
  int B = out.size() / M / N;
  int wm = 2, wn = 2, bm = 64, bn = 64, bk = 64;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  bool aligned = N % bn == 0;
  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (transpose ? "gather_qmm_t_nax_" : "gather_qmm_n_nax_"),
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
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "");

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(lhs_indices, c++);
  ce.set_input_array(rhs_indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  c = add_strides_and_shapes(ce, false, x, w, scales, c);
  add_gather_strides_and_shapes(ce, lhs_indices, rhs_indices, c);
  kq_bind_out_scale(ce, os);

  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Tiled gathered (MoE) quantized GEMM dispatch (no biases).
void gather_qmm(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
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
    const KqOutScale& os) {
  // enable_tf32 dropped (always short-circuited; op promotes f32 x -> bf16).
  if (kq_is_nax_available() && transpose && (K % 64 == 0) &&
      (x.dtype() != mx::float32) && codec_has_nax(kquant_type)) {
    return gather_qmm_nax(
        x,
        w,
        scales,
        lhs_indices,
        rhs_indices,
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
  int wm = 2, wn = 2, bm = 32, bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  bool aligned = N % 32 == 0;
  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (transpose ? "gather_qmm_t_" : "gather_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "");

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(lhs_indices, c++);
  ce.set_input_array(rhs_indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(M, c++);
  c = add_strides_and_shapes(ce, false, x, w, scales, c);
  add_gather_strides_and_shapes(ce, lhs_indices, rhs_indices, c);
  kq_bind_out_scale(ce, os);

  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Gathered (MoE) matrix-times-vector quantized kernel dispatch (no biases).
void gather_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os) {
  int B = out.size() / M / N;
  int bn = kquant_qmv_bn(kquant_type);
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string type_string = kq_type_string(x.dtype());
  int k_align = qmv_fast_k_align();
  bool fast = (N % bn == 0) && (K % k_align == 0);
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (fast ? "gather_qmv_fast_" : "gather_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(lhs_indices, c++);
  ce.set_input_array(rhs_indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  c = add_strides_and_shapes(ce, false, x, w, scales, c);
  add_gather_strides_and_shapes(ce, lhs_indices, rhs_indices, c);
  kq_bind_out_scale(ce, os);

  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Entry rule of the split-K gathered mat-vec at one activation row, from the
// codec, K and the output row count N * B. Measured on M5 Max at 0.85 to 1.6
// GHz over B 1 to 128 and N 128 to 7168: from K 2048 and under 16384 rows
// split-K matched or beat gather_qmv. A grouped attention output projection,
// 8 groups of 1024 x 4096: q8_0 -6 to -7%, q6_k -4 to -6%; one entry up to
// -38%. From 16384 rows the gather_qmv grid fills the GPU, and at sustained
// clocks split-K ran up to 23% slower there.
// With the trimmed launch (kq_qmv_splitk_sgs), q6_k at K 1024 to 3584 and B
// 1 to 16 ran -38% to +1% at 1.1 to 1.4 GHz. q8_0 below K 2048 moved
// between -4% and +4%, the sign changing from run to run. q6_k at K 768 ran
// 7-14% slower at B 1 and 2 in every run (up to 13% faster at B 4 to 16).
// Both keep gather_qmv there.
// Past the tuned core count the row bound is 65536 scaled by cores / 40 and
// inclusive. On an 80-core M5 Ultra q8_0 groups of 1024 x 4096 took 65.0 us
// in split-K at 16 groups (16384 rows) against 140.4 in gather_qmv, 126.0
// against 250.9 at 32 groups, 246.9 against 559.4 at 64 and 489.4 against
// 1068.3 at 128. q6_k moved under 1% either way.
bool gather_qmv_splitk_on(bool q6, int K, size_t rows) {
  if (K < (q6 ? 1024 : 2048)) {
    return false;
  }
  if (gpu_core_count() > kq_tuned_cores) {
    return rows <= static_cast<size_t>(kq_fill_scaled(65536));
  }
  return rows < 16384;
}

// Gathered M=1 mat-vec through the split-K tile of q6_k or q8_0
// (kq_<codec>_gather_qmv_splitk): each batch entry runs the dense split-K
// mat-vec of its expert, so an entry's output matches quantized_matmul on
// that expert bit for bit. KQ_GATHER_SPLITK, read per call: 0 keeps
// gather_qmv, 1 takes split-K wherever the shape fits, unset follows
// gather_qmv_splitk_on. Returns false, dispatching nothing, when the codec,
// shape or pipeline does not fit.
bool gather_qmv_splitk(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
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
  const int lever = kq_env_flag("KQ_GATHER_SPLITK", -1);
  if (lever == 0 || (lever == -1 && !gather_qmv_splitk_on(q6, K, out.size()))) {
    return false;
  }
  const int B = out.size() / N;
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "gather_qmv_splitk_",
      kq_type_string(x.dtype()),
      "_gs_",
      group_size,
      "_b_",
      bits);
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
  const MTL::Size grid_dims(1, N / rps, B);
  const MTL::Size group_dims(32, kq_qmv_splitk_sgs(q6, K), 1);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(lhs_indices, c++);
  ce.set_input_array(rhs_indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  c = add_strides_and_shapes(ce, false, x, w, scales, c);
  add_gather_strides_and_shapes(ce, lhs_indices, rhs_indices, c);
  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// Gathered mat-vec with one thread a row (kq_q8_0_gather_qmv_rows): q8_0
// at a K under 256 that 32 divides, which the fast tile cannot run and the
// general tile runs with lanes idle. A per-head 128-wide projection (the
// embed_q of an absorbed MLA) of 64 heads by 512 rows took 9.6 us against
// 20.2 us on M5 Max, and 5.8 against 12.6 at 32 heads. Against gather_qmv the
// outputs differ only in float32 summation order. The kernel reads each
// weight once for up to kq_gather_rows_max_m activation rows, where
// gather_qmv runs a threadgroup a row. It runs at 1 to kq_gather_rows_max_m
// rows on every GPU: on an 80-core M5 Ultra the 64-head 512 x 192 embed_q
// of an absorbed MLA, over 78 layers, took 1.33 to 2.07 ms at 2 to 8 rows
// against 1.89 to 5.22 in gather_qmv (1.21 at one row), and with the
// 40-core launches, in a chain of one call, 0.36-0.67 of gather_qmv's time
// at 2 to 8 rows at 64 heads, 0.61-0.96 at 32 heads, and 0.21-0.47 at 96
// heads of 512 x 128.
// KQ_GATHER_ROWS, read per call: 0 keeps gather_qmv, 1 or unset takes the
// kernel at 1 to kq_gather_rows_max_m rows.
// Returns false, dispatching nothing, when the codec, shape or row count
// does not fit.
constexpr int kq_gather_rows_max_m = 8; // KQ_GATHER_ROWS_MAX_M in the kernel

bool gather_qmv_rows(
    const array& x,
    const array& w,
    const array& scales,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    Device& d,
    const Stream& s,
    const std::string& kquant_type) {
  if (kquant_type != "q8_0" || K % 32 != 0 || K >= qmv_fast_k_align() ||
      M < 1 || M > kq_gather_rows_max_m) {
    return false;
  }
  const int lever = kq_env_flag("KQ_GATHER_ROWS", -1);
  if (lever == 0) {
    return false;
  }
  const int B = out.size() / (static_cast<size_t>(N) * M);
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "gather_qmv_rows_",
      kq_type_string(x.dtype()),
      "_gs_",
      group_size,
      "_b_",
      bits);
  auto kernel = kq_get_kernel(d, kname);
  const MTL::Size grid_dims(1, (N + 63) / 64, B);
  const MTL::Size group_dims(32, 2, 1);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(lhs_indices, c++);
  ce.set_input_array(rhs_indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  c = add_strides_and_shapes(ce, false, x, w, scales, c);
  add_gather_strides_and_shapes(ce, lhs_indices, rhs_indices, c);
  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

// Sorted-rhs fast path (NAX variant, no biases): x rows are pre-sorted by
// expert (lhs_indices defaulted), so a single batched GEMM walks contiguous
// per-expert row blocks, switching the weight matrix per row-block from the
// sorted `indices`. M here is the TOTAL row count (x.size()/K), NOT
// x.shape(-2)==1. Unlike the other gather leaves this passes no index strides
// - it requires row-contiguous x / indices (the caller guards this) and bakes
// align_M/N/K into func consts 200/201/202.
void gather_qmm_rhs_nax(
    const array& x,
    const array& w,
    const array& scales,
    const array& indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int E,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os) {
  int bn = 64, bk = 64, wm = 2, wn = 2;
  // Each expert segment in a row tile pays a full-tile MMA K-loop (the
  // in-kernel simdgroup skip trims bands the segment misses), so at few
  // rows per expert the smaller tile roughly halves the redundant MMA for
  // a modest extra Ws dequant. Crossover measured on DSV4-Flash shapes.
  const int rows_per_expert = M / std::max(E, 1);
  int bm = rows_per_expert < 64 ? 32 : 64;
  // Tuning lever: force the NAX rhs tile height (32/64). Read live - only
  // reached on the sorted prefill path, so the getenv cost is negligible.
  if (const char* e = kq_getenv("KQ_GATHER_RHS_NAX_BM")) {
    int v = std::atoi(e);
    if (v == 32 || v == 64) {
      bm = v;
    }
  }
  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) +
          (transpose ? "gather_qmm_rhs_nax_nt_" : "gather_qmm_rhs_nax_nn_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_bk_",
      bk,
      "_wm_",
      wm,
      "_wn_",
      wn);

  mx::metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  std::string hash_name;
  hash_name.reserve(128);
  mx::concatenate(
      hash_name,
      kname,
      "_align_M_",
      align_M ? 't' : 'n',
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  auto kernel = kq_get_kernel_os(d, kname, hash_name, func_consts, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);

  int c = 0;
  ce.set_input_array(x, c++);
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(K, c++);
  kq_bind_out_scale(ce, os);

  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

// Sorted-rhs fast path, ALU (steel simdgroup-mma) variant for GPUs without
// NAX. Same contract as gather_qmm_rhs_nax (transpose-only, row-contiguous x
// and indices, M = total row count), but M/K alignment is handled dynamically
// in-kernel and only N alignment is baked into the kernel name; K must be a
// multiple of the 32-wide K tile, which every kquant block size guarantees.
// The row tile BM adapts to the batch's rows-per-expert (M/E): each expert
// segment in a tile pays a full-tile mma K-loop, so a BM much larger than a
// segment wastes most of every matmul, and a BM=64 tile at 16 rows/expert
// runs at ~25% utilization.
void gather_qmm_rhs(
    const array& x,
    const array& w,
    const array& scales,
    const array& indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    int E,
    Device& d,
    const Stream& s,
    const std::string& kquant_type,
    const KqOutScale& os) {
  int bn = 64, bk = 32, wm = 2, wn = 2;
  const int rows_per_expert = M / std::max(E, 1);
  int bm = rows_per_expert >= 384 ? 64 : (rows_per_expert >= 40 ? 32 : 16);
  // Tuning lever: force a tile height (16/32/64). Read live - only reached
  // on the sorted prefill path, so the getenv cost is negligible.
  if (const char* e = kq_getenv("KQ_GATHER_RHS_BM")) {
    int v = std::atoi(e);
    if (v == 16 || v == 32 || v == 64) {
      bm = v;
    }
  }
  bool aligned = (N % bn) == 0;

  std::string type_string = kq_type_string(x.dtype());
  std::string kname;
  kname.reserve(96);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type) + "gather_qmm_rhs_nt_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_bk_",
      bk,
      "_wm_",
      wm,
      "_wn_",
      wn,
      aligned ? "_alN_true" : "_alN_false");

  auto kernel = kq_get_kernel_os(d, kname, os);
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);

  int c = 0;
  ce.set_input_array(x, c++);
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(indices, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(M, c++);
  ce.set_bytes(N, c++);
  ce.set_bytes(K, c++);
  kq_bind_out_scale(ce, os);

  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

} // namespace

#endif // _METAL_

std::vector<mx::Shape> KQuantGatherQMM::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const auto& lhs_indices = inputs[3];
  const KQuantCodec* codec = codec_by_name(kquant_type_);
  int weights_per_row =
      (w.shape(-1) / codec->bytes_per_block) * codec->weights_per_block;
  int N = transpose_ ? w.shape(-2) : weights_per_row;
  auto shape = lhs_indices.shape();
  shape.push_back(x.shape(-2));
  shape.push_back(N);
  return {shape};
}

bool KQuantGatherQMM::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantGatherQMM&>(other);
  return kquant_type_ == o.kquant_type_ && group_size_ == o.group_size_ &&
      bits_ == o.bits_ && transpose_ == o.transpose_ &&
      left_sorted_ == o.left_sorted_ && right_sorted_ == o.right_sorted_ &&
      out_scale_mode_ == o.out_scale_mode_;
}

void KQuantGatherQMM::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  // inputs: x, w (uint8), scales placeholder (ignored), lhs_indices,
  // rhs_indices, and with an output scale, the scale. x / w
  // matrix-contiguous by the op; indices walked via elem_to_loc. One output
  // row [M, N] per lhs_indices element.
  const auto& x = inputs[0];
  const auto& w = inputs[1];
  const auto& lhs_indices = inputs[3];
  const auto& rhs_indices = inputs[4];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(lhs_indices);
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);
  std::optional<mx::array> os;
  if (out_scale_mode_ != 0) {
    os = mx::array::unsafe_weak_copy(inputs.back());
    encoder.set_input_array(*os);
  }
  encoder.dispatch([out = mx::array::unsafe_weak_copy(out),
                    x = mx::array::unsafe_weak_copy(x),
                    w = mx::array::unsafe_weak_copy(w),
                    lhs_indices = mx::array::unsafe_weak_copy(lhs_indices),
                    rhs_indices = mx::array::unsafe_weak_copy(rhs_indices),
                    os = std::move(os),
                    os_mode = out_scale_mode_,
                    transpose_ = transpose_,
                    kquant_type = kquant_type_]() mutable {
    int K = x.shape(-1);
    int M = x.shape(-2);
    int N = out.shape(-1);
    std::size_t w_els = static_cast<std::size_t>(w.shape(-1)) * w.shape(-2);
    const uint32_t* lhs_ptr = lhs_indices.data<uint32_t>();
    const uint32_t* rhs_ptr = rhs_indices.data<uint32_t>();
    int n_rows = static_cast<int>(lhs_indices.size());

    // Group the index entries by expert (w_idx) so each expert's wire bytes
    // are decoded ONCE per call instead of once per entry. In sorted MoE
    // prefill there is one entry per (token, expert) pair, so the naive
    // entry-at-a-time loop re-dequantizes every expert per token - the
    // dominant cost by far. Grouped, all of an expert's rows are packed into
    // one [Rg*M, K] activation block and run as a single qmm (which threads
    // internally and picks fused-GEMV or dequant-once+GEMM by row count).
    struct Entry {
      int i;
      int x_idx;
      int w_idx;
    };
    std::vector<Entry> entries(n_rows);
    for (int i = 0; i < n_rows; i++) {
      entries[i].i = i;
      entries[i].x_idx = static_cast<int>(lhs_ptr[mx::elem_to_loc(
          i, lhs_indices.shape(), lhs_indices.strides())]);
      entries[i].w_idx = static_cast<int>(rhs_ptr[mx::elem_to_loc(
          i, rhs_indices.shape(), rhs_indices.strides())]);
    }
    std::stable_sort(
        entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
          return a.w_idx < b.w_idx;
        });

    auto gather_loop = [&](auto* tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const std::size_t row_els = static_cast<std::size_t>(M) * K;
      const std::size_t out_row_els = static_cast<std::size_t>(M) * N;

      // Group boundaries [first, last) over the expert-sorted entries.
      std::vector<std::pair<std::size_t, std::size_t>> groups;
      {
        std::size_t ga = 0;
        while (ga < entries.size()) {
          std::size_t gb = ga;
          while (gb < entries.size() &&
                 entries[gb].w_idx == entries[ga].w_idx) {
            gb++;
          }
          groups.emplace_back(ga, gb);
          ga = gb;
        }
      }
      // The output scale of a group's expert.
      auto group_os = [&](std::size_t first) -> const float* {
        return os ? kq_out_scale_at_cpu(
                        os->data<float>(), os_mode, entries[first].w_idx, N)
                  : nullptr;
      };
      auto group_w = [&](std::size_t first) {
        // 64-bit expert offset. A stacked expert tensor can exceed 2^31 bytes
        // (a 256-expert q5_k down_proj is ~2.2 GB), and mx::elem_to_loc takes
        // an int first argument, so passing w_idx * w_els truncated the offset
        // to 32 bits and read out of bounds for expert indices past ~2^31 /
        // w_els. The op enforces only MATRIX-contiguity (rows packed within
        // each expert; the leading expert dim may be strided, e.g. a row
        // slice of a stacked wire), so the offset must decompose through w's
        // strides rather than assume dense w_idx * w_els packing.
        return w.data<uint8_t>() +
            elem_to_loc64(
                   static_cast<int64_t>(entries[first].w_idx) *
                       static_cast<int64_t>(w_els),
                   w.shape(),
                   w.strides());
      };

      // Decode-shape consolidation: when every per-expert group is small
      // enough for the fused GEMV, run the whole call as ONE parallel job
      // over all (expert, output-row) work items via kquant_qmm_cpu_batch.
      // The per-group qmm-call-per-expert path below would pay a thread-pool
      // wake/teardown per (expert, matrix) on ~MBs of work each - at MoE
      // decode that's the dominant dispatch overhead.
      // Per-group dedupe plan: duplicate (x_idx, w_idx) entries - the same
      // activation rows against the same expert - compute once and fan out
      // by memcpy at scatter time, so repeated expert indices save FLOPs as
      // well as weight traffic. Admission stays gated on the RAW entry
      // count (not the unique count): widening it would shift groups from
      // the dequant-once GEMM path onto the fused GEMV - a numerically
      // valid but different accumulation order that would break the
      // bit-stability of existing call shapes.
      struct GroupPlan {
        std::vector<int> uniq; // unique x_idx, first-seen order
        std::vector<int> slot; // per group entry -> index into uniq
      };
      std::vector<GroupPlan> plans;
      bool all_small = transpose_;
      if (all_small) {
        for (const auto& g : groups) {
          if ((g.second - g.first) * static_cast<std::size_t>(M) >
              static_cast<std::size_t>(kQmvFusedMaxM)) {
            all_small = false;
            break;
          }
        }
      }
      if (all_small) {
        plans.resize(groups.size());
        for (std::size_t gi = 0; gi < groups.size(); gi++) {
          const auto [ga, gb] = groups[gi];
          GroupPlan& plan = plans[gi];
          plan.slot.reserve(gb - ga);
          for (std::size_t r = ga; r < gb; r++) {
            const int xi = entries[r].x_idx;
            std::size_t u = 0;
            while (u < plan.uniq.size() && plan.uniq[u] != xi) {
              u++;
            }
            if (u == plan.uniq.size()) {
              plan.uniq.push_back(xi);
            }
            plan.slot.push_back(static_cast<int>(u));
          }
        }
      }
      if (all_small) {
        std::vector<KQmvTask<T>> tasks(groups.size());
        std::vector<std::vector<T>> xg_packs; // keep packed copies alive
        std::vector<std::vector<T>> og_packs;
        for (std::size_t gi = 0; gi < groups.size(); gi++) {
          const auto [ga, gb] = groups[gi];
          const std::size_t rg = gb - ga;
          const std::size_t ru = plans[gi].uniq.size();
          KQmvTask<T>& task = tasks[gi];
          task.w = group_w(ga);
          task.os = group_os(ga);
          task.os_mode = os_mode;
          task.m = static_cast<int>(ru) * M;
          if (rg == 1) {
            task.out =
                out.data<T>() + static_cast<std::size_t>(entries[ga].i) * M * N;
            task.x = x.data<T>() +
                elem_to_loc64(
                         static_cast<int64_t>(entries[ga].x_idx) * M * K,
                         x.shape(),
                         x.strides());
          } else if (ru == 1) {
            // One unique row: read x in place, fan the output out below.
            og_packs.emplace_back(out_row_els);
            task.x = x.data<T>() +
                elem_to_loc64(
                         static_cast<int64_t>(plans[gi].uniq[0]) * M * K,
                         x.shape(),
                         x.strides());
            task.out = og_packs.back().data();
          } else {
            xg_packs.emplace_back(ru * row_els);
            og_packs.emplace_back(ru * out_row_els);
            for (std::size_t u = 0; u < ru; u++) {
              std::memcpy(
                  xg_packs.back().data() + u * row_els,
                  x.data<T>() +
                      elem_to_loc64(
                          static_cast<int64_t>(plans[gi].uniq[u]) * M * K,
                          x.shape(),
                          x.strides()),
                  row_els * sizeof(T));
            }
            task.x = xg_packs.back().data();
            task.out = og_packs.back().data();
          }
        }
        kquant_qmm_cpu_batch<T>(
            tasks.data(), static_cast<int>(tasks.size()), N, K, kquant_type);
        // Scatter packed outputs to entry rows (duplicates share a slot).
        std::size_t pi = 0;
        for (std::size_t gi = 0; gi < groups.size(); gi++) {
          const auto [ga, gb] = groups[gi];
          const std::size_t rg = gb - ga;
          if (rg == 1) {
            continue;
          }
          for (std::size_t r = 0; r < rg; r++) {
            std::memcpy(
                out.data<T>() +
                    static_cast<std::size_t>(entries[ga + r].i) * M * N,
                og_packs[pi].data() +
                    static_cast<std::size_t>(plans[gi].slot[r]) * out_row_els,
                out_row_els * sizeof(T));
          }
          pi++;
        }
        return;
      }

      std::vector<T> xg;
      std::vector<T> og;
      for (const auto& [a, b] : groups) {
        const std::size_t rg = b - a;
        const uint8_t* wp = group_w(a);
        if (rg == 1) {
          // Single entry for this expert (the decode shape): no packing.
          kquant_qmm_cpu<T>(
              out.data<T>() + static_cast<std::size_t>(entries[a].i) * M * N,
              x.data<T>() +
                  elem_to_loc64(
                      static_cast<int64_t>(entries[a].x_idx) * M * K,
                      x.shape(),
                      x.strides()),
              wp,
              M,
              N,
              K,
              transpose_,
              kquant_type,
              group_os(a),
              os_mode);
        } else {
          xg.resize(rg * row_els);
          og.resize(rg * out_row_els);
          for (std::size_t r = 0; r < rg; r++) {
            std::memcpy(
                xg.data() + r * row_els,
                x.data<T>() +
                    elem_to_loc64(
                        static_cast<int64_t>(entries[a + r].x_idx) * M * K,
                        x.shape(),
                        x.strides()),
                row_els * sizeof(T));
          }
          kquant_qmm_cpu<T>(
              og.data(),
              xg.data(),
              wp,
              static_cast<int>(rg) * M,
              N,
              K,
              transpose_,
              kquant_type,
              group_os(a),
              os_mode);
          for (std::size_t r = 0; r < rg; r++) {
            std::memcpy(
                out.data<T>() +
                    static_cast<std::size_t>(entries[a + r].i) * M * N,
                og.data() + r * out_row_els,
                out_row_els * sizeof(T));
          }
        }
      }
    };
    auto dt = x.dtype();
    if (dt == mx::float32) {
      gather_loop(static_cast<float*>(nullptr));
    } else if (dt == mx::float16) {
      gather_loop(static_cast<mx::float16_t*>(nullptr));
    } else if (dt == mx::bfloat16) {
      gather_loop(static_cast<mx::bfloat16_t*>(nullptr));
    } else {
      throw std::runtime_error(
          "[mlx_kquant] gather_qmm: only float32/float16/bfloat16 inputs are "
          "supported.");
    }
  });
}

std::vector<mx::array> KQuantGatherQMM::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  // primals = {x, w (wire bytes), scales placeholder, lhs_indices,
  // rhs_indices[, out_scale]}. Only the gradient wrt x is defined: gather the
  // cotangent, times the output scale of each entry's expert, against the
  // experts with the transpose flipped, then scatter-add each
  // output row's gradient back onto its source x row via lhs_indices. When the
  // indices are sorted and there is one x row per output row, the gather alone
  // already lands the gradient in place. The quantized base is frozen (the LoRA
  // use case), so the weight/scale branches throw; the gradient wrt the indices
  // is undefined.
  std::vector<mx::array> vjps;
  const auto& x = primals[0];
  const auto& w = primals[1];
  const auto& scales = primals[2];
  const auto& lhs_indices = primals[3];
  const auto& rhs_indices = primals[4];
  const auto& cotan = cotangents[0];

  int M = cotan.shape(-2);
  int K = x.shape(-1);
  bool sorted = left_sorted_ || right_sorted_;
  bool no_broadcast =
      rhs_indices.size() * static_cast<size_t>(M) * static_cast<size_t>(K) ==
      x.size();

  for (auto arg : argnums) {
    if (arg == 0) {
      mx::array cot = cotan;
      if (out_scale_mode_ != 0) {
        mx::array sc = primals.back();
        if (out_scale_mode_ >= 3) {
          // One row of (E, 1) or (E, N) per entry, against its [M, N].
          sc = mx::expand_dims(mx::take(sc, rhs_indices, 0, stream()), -2);
        }
        cot = kq_out_scaled_cotangent(cot, sc, stream());
      }
      auto g = gather_qmm(
          cot,
          w,
          scales,
          kquant_type_,
          std::nullopt,
          rhs_indices,
          !transpose_,
          sorted,
          std::nullopt,
          stream());
      if (out_scale_mode_ != 0) {
        // A float16 x gets a bfloat16 cotangent, and its gradient back.
        g = mx::astype(g, x.dtype(), stream());
      }
      if (sorted && no_broadcast) {
        vjps.push_back(g);
      } else {
        vjps.push_back(mx::reshape(
            mx::scatter_add(
                mx::flatten(mx::zeros_like(x, stream()), 0, -3, stream()),
                lhs_indices,
                mx::expand_dims(g, -3, stream()),
                0,
                stream()),
            x.shape(),
            stream()));
      }
    } else if (arg == 1) {
      throw std::invalid_argument(
          "[mlx_kquant] gather_qmm vjp: no gradient wrt the quantized weights "
          "(the kquant base is frozen).");
    } else if (arg == 2) {
      throw std::invalid_argument(
          "[mlx_kquant] gather_qmm vjp: no gradient wrt scales.");
    } else if (arg == 5) {
      throw std::invalid_argument(
          "[mlx_kquant] gather_qmm vjp: no gradient wrt out_scale.");
    } else {
      throw std::invalid_argument(
          "[mlx_kquant] gather_qmm vjp: cannot compute the gradient wrt the "
          "indices.");
    }
  }
  return vjps;
}

#ifdef _METAL_

void KQuantGatherQMM::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];

  // inputs (made dense by the op):
  //   x (float), w (uint8), scales, lhs_indices (uint32), rhs_indices (uint32),
  //   and with an output scale, the scale last.
  // x has dense matrix rows, its batch dims at any stride where the rhs is
  // not sorted. It is bound from a 16-byte boundary, each batch stride a
  // multiple of 16 bytes.
  const mx::array x = inputs[0].flags().row_contiguous
      ? kq_x_aligned_gpu(inputs[0], s, "gather_qmm x")
      : kq_strides_aligned_gpu(inputs[0], s, "gather_qmm x");
  kq_check_weight_base(inputs[1], kquant_type_, "gather_qmm");
  mx::array w = inputs[1];
  if (!w.flags().row_contiguous && w.size() > 0) {
    const int align = kq_weight_base_align(kquant_type_);
    const int nd = static_cast<int>(w.ndim());
    for (int i = 0; i < nd - 2; ++i) {
      if (w.shape(i) > 1 && (w.strides(i) % align) != 0) {
        w = kq_dense_copy_gpu(w, s);
        break;
      }
    }
  }
  const auto& scales = inputs[2];
  const auto& lhs_indices = inputs[3];
  const auto& rhs_indices = inputs[4];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  KqOutScale os;
  if (out_scale_mode_ != 0) {
    os = {&inputs.back(), out_scale_mode_};
  }

  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;

  // Sorted-rhs fast path. When the expert
  // (rhs) indices are sorted and lhs was defaulted (right_sorted_), and the
  // batch is large enough to amortize a per-expert GEMM, route to a
  // gather_qmm_rhs kernel (NAX where available, steel-mma ALU otherwise)
  // instead of B separate gather_qmv vector-matmuls. We
  // additionally require x and the rhs indices to already be row-contiguous
  // with one x row per output row (x.size()/K == B): the op keeps broadcast
  // index strides for the strided leaves, whereas these kernels take no
  // strides. The SwitchGLU sort path satisfies all of this; any case that does
  // not falls through to the (correct, slower) gather_qmv / gather_qmm leaves
  // below. KQ_DISABLE_GATHER_RHS_ALU=1 kills only the ALU variant (A/B tool).
  bool kquant_rhs_nax_ok = kq_is_nax_available() && transpose_ &&
      (K % 64 == 0) && (x.dtype() != mx::float32) &&
      codec_has_nax(kquant_type_);
  static const bool rhs_alu_disabled =
      kq_getenv("KQ_DISABLE_GATHER_RHS_ALU") != nullptr;
  bool kquant_rhs_alu_ok = !rhs_alu_disabled && transpose_ && (K % 32 == 0);
  if (M == 1 && B >= 16 && right_sorted_ && (B / E >= 4) &&
      (kquant_rhs_nax_ok || kquant_rhs_alu_ok) && x.flags().row_contiguous &&
      w.flags().row_contiguous && rhs_indices.flags().row_contiguous &&
      (x.size() / K == static_cast<size_t>(B))) {
    if (kquant_rhs_nax_ok) {
      gather_qmm_rhs_nax(
          x,
          w,
          scales,
          rhs_indices,
          out,
          transpose_,
          group_size_,
          bits_,
          /*M=*/static_cast<int>(x.size() / K),
          N,
          K,
          E,
          d,
          s,
          kquant_type_,
          os);
    } else {
      gather_qmm_rhs(
          x,
          w,
          scales,
          rhs_indices,
          out,
          group_size_,
          bits_,
          /*M=*/static_cast<int>(x.size() / K),
          N,
          K,
          E,
          d,
          s,
          kquant_type_,
          os);
    }
    return;
  }

  if (!os &&
      kq_gather_rows_nax(
          x,
          w,
          scales,
          lhs_indices,
          rhs_indices,
          out,
          transpose_,
          M,
          N,
          K,
          B,
          d,
          s,
          kquant_type_)) {
    return;
  }

  if (M >= vector_limit) {
    gather_qmm(
        x,
        w,
        scales,
        lhs_indices,
        rhs_indices,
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

  if (transpose_) {
    if (!os &&
        ((M == 1 &&
          gather_qmv_splitk(
              x,
              w,
              scales,
              lhs_indices,
              rhs_indices,
              out,
              group_size_,
              bits_,
              N,
              K,
              d,
              s,
              kquant_type_)) ||
         gather_qmv_rows(
             x,
             w,
             scales,
             lhs_indices,
             rhs_indices,
             out,
             group_size_,
             bits_,
             M,
             N,
             K,
             d,
             s,
             kquant_type_))) {
      return;
    }
    gather_qmv(
        x,
        w,
        scales,
        lhs_indices,
        rhs_indices,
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

  // KQuant has no dedicated gather_qvm kernel; route through gather_qmm_n.
  gather_qmm(
      x,
      w,
      scales,
      lhs_indices,
      rhs_indices,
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
}

#else

void KQuantGatherQMM::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] gather_qmm has no GPU implementation.");
}

#endif // _METAL_

std::vector<mx::Shape> KQuantExpertTileMap::output_shapes(
    const std::vector<mx::array>& inputs) {
  int rows = inputs[0].shape(0);
  // Per expert: ceil(len / tile_rows) tiles = at most rows / tile_rows full
  // tiles overall plus one partial tile per present expert.
  int cap = std::max(rows / tile_rows_ + std::min(n_experts_, rows), 1);
  return {{cap, 3}, {1}};
}

bool KQuantExpertTileMap::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantExpertTileMap&>(other);
  return n_experts_ == o.n_experts_ && tile_rows_ == o.tile_rows_;
}

void KQuantExpertTileMap::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& indices = inputs[0];
  auto& map = outputs[0];
  auto& counts = outputs[1];
  map.set_data(mx::allocator::malloc(map.nbytes()));
  counts.set_data(mx::allocator::malloc(counts.nbytes()));

  const uint32_t* idx = indices.data<uint32_t>();
  uint32_t* mp = map.data<uint32_t>();
  uint32_t* cnt = counts.data<uint32_t>();
  const int rows = indices.shape(0);
  const int tr = tile_rows_;
  const uint32_t cap = static_cast<uint32_t>(map.shape(0));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(indices);
  encoder.set_output_array(map);
  encoder.set_output_array(counts);
  encoder.dispatch([idx, mp, cnt, rows, tr, cap]() {
    uint32_t n_tiles = 0;
    int r = 0;
    while (r < rows && n_tiles < cap) {
      const uint32_t e = idx[r];
      int end = r + 1;
      while (end < rows && idx[end] == e) {
        ++end;
      }
      for (int start = r; start < end && n_tiles < cap; start += tr) {
        const uint32_t len = static_cast<uint32_t>(std::min(tr, end - start));
        mp[3u * n_tiles] = e;
        mp[3u * n_tiles + 1u] = static_cast<uint32_t>(start);
        mp[3u * n_tiles + 2u] = len;
        ++n_tiles;
      }
      r = end;
    }
    cnt[0] = n_tiles;
  });
}

std::vector<mx::Shape> KQuantGatherQMMSeg::output_shapes(
    const std::vector<mx::array>& inputs) {
  const bool xmap = inputs.size() - (out_scale_mode_ != 0 ? 1 : 0) == 6;
  const int rows = xmap ? inputs[5].shape(0) : inputs[0].shape(0);
  return {{rows, inputs[1].shape(1)}};
}

bool KQuantGatherQMMSeg::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantGatherQMMSeg&>(other);
  return kquant_type_ == o.kquant_type_ && group_size_ == o.group_size_ &&
      bits_ == o.bits_ && tile_rows_ == o.tile_rows_ &&
      out_scale_mode_ == o.out_scale_mode_ && relu2_limit_ == o.relu2_limit_;
}

void KQuantGatherQMMSeg::eval_cpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] gather_qmm_seg has no CPU implementation.");
}

#ifdef _METAL_

void KQuantExpertTileMap::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  const auto& indices = inputs[0];
  auto& map = outputs[0];
  auto& counts = outputs[1];
  map.set_data(mx::allocator::malloc(map.nbytes()));
  counts.set_data(mx::allocator::malloc(counts.nbytes()));

  int rows = indices.shape(0);
  auto& ce = mx::metal::get_command_encoder(s);

  {
    auto kernel = kq_get_kernel(d, "kq_seg_zero_counts");
    ce.set_compute_pipeline_state(kernel);
    ce.set_output_array(counts, 0);
    ce.dispatch_threads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  }
  {
    auto kernel = kq_get_kernel(d, "kq_expert_tile_map");
    ce.set_compute_pipeline_state(kernel);
    int c = 0;
    ce.set_input_array(indices, c++);
    ce.set_output_array(map, c++);
    ce.set_output_array(counts, c++);
    ce.set_bytes(rows, c++);
    const uint32_t tile_rows = static_cast<uint32_t>(tile_rows_);
    ce.set_bytes(tile_rows, c++);
    int tg = 256;
    MTL::Size grid((rows + tg - 1) / tg, 1, 1);
    ce.dispatch_threadgroups(grid, MTL::Size(tg, 1, 1));
  }
}

// KQ_SEG_BK128: K tile of the NAX seg kernel, 128 where the codec has a
// pair or half-super-block loader and K % 128 == 0. Unset = q3_k, q4_k,
// q5_k and q6_k (the half loaders, faster on BK=128 at every tile and row
// count) plus pair codecs at tile_rows == 128, 1 = every codec with the
// kernel, 0 = off.
// KQ_SEG_GX: row tiles per grid-x group, 0 = the (column, tile) grid,
// unset = 32. Both read on every call.
static int kq_seg_bk(const std::string& t, int K, int tile_rows = 64) {
  if (K % 128 != 0 || !kq_nax_has_bk128(t)) {
    return 64;
  }
  const int lever = kq_env_flag("KQ_SEG_BK128", -1);
  if (lever >= 0) {
    return lever ? 128 : 64;
  }
  if (t == "q3_k" || t == "q4_k" || t == "q5_k" || t == "q6_k") {
    return 128;
  }
  // At BM=128 (8 simdgroups), pair loaders split lo/hi across SGs 0..3 and
  // 4..7 so all 8 simdgroups load in parallel with half the barriers.
  return tile_rows == 128 ? 128 : 64;
}

static int kq_seg_gx() {
  return kq_env_lever_from("KQ_SEG_GX", 32, 0);
}

int seg_tile_rows(
    int rows,
    int n_experts,
    int K,
    const std::string& kquant_type) {
  const int pinned = kq_env_choice("KQ_SEG_TILE_ROWS", {"64", "128"}, -1);
  if (pinned >= 0) {
    return pinned ? 128 : 64;
  }
  if (n_experts <= 0 || !kq_seg_nax_ok(kquant_type, K)) {
    return 64;
  }
  const bool fast_bm128_pair = K >= 1024 && K % 128 == 0 &&
      (kquant_type == "mxfp4" || kquant_type == "iq2_xxs" ||
       kquant_type == "iq2_xs" || kquant_type == "iq2_s" ||
       kquant_type == "iq3_xxs" || kquant_type == "iq3_s");
  // Large-expert MoEs (128+ experts) saturate the GPU even with 128-row
  // tiles at 64 rows/expert, avoiding the ~1.5x duplicate weight reads from
  // Poisson-skewed experts crossing 64 rows.
  const int floor = (fast_bm128_pair || (n_experts >= 128 && K >= 1024))
      ? 64
      : ((K >= 1024 || kq_seg_bk(kquant_type, K) == 128) ? 96 : 120);
  return int64_t(rows) >= int64_t(floor) * n_experts ? 128 : 64;
}

void KQuantGatherQMMSeg::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];

  // inputs are row-contiguous (ensured by the op): x [R, K] (float),
  // w [E, N, bpr] (uint8), scales, map [T, 3] (uint32), counts [1], with
  // a row map x_rows [R'] (uint32), x then being the unsorted rows, and
  // with an output scale, the scale last. x is bound from a 16-byte
  // boundary (kq_x_aligned_gpu).
  const mx::array x = kq_x_aligned_gpu(inputs[0], s, "gather_qmm_seg x");
  const auto& w = inputs[1];
  const auto& scales = inputs[2];
  const auto& map = inputs[3];
  const auto& counts = inputs[4];
  kq_check_weight_base(w, kquant_type_, "gather_qmm_seg");
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  KqOutScale os;
  if (out_scale_mode_ != 0) {
    os = {&inputs.back(), out_scale_mode_};
  }

  int K = x.shape(-1);
  int N = w.shape(1);

  constexpr int bn = 64;
  bool aligned = N % bn == 0;
  auto& ce = mx::metal::get_command_encoder(s);

  // NAX variant: one dequant + one MMA pass per expert-major tile (the
  // steel simdgroup-MMA kernel below is the pre-NAX fallback). The op only
  // passes a row map or relu2_limit_ >= 0 where kq_seg_nax_ok held.
  const bool xmap = inputs.size() - (os ? 1 : 0) == 6;
  if (xmap || relu2_limit_ >= 0.0f ||
      (kq_seg_nax_ok(kquant_type_, K) && x.dtype() != mx::float32)) {
    const bool align_N = aligned;
    const bool align_K = true;
    // A 128-row tile runs 4 x 2 simdgroups of 32 x 32, the 64-row tile 2 x 2.
    const int wm = tile_rows_ / 32;
    const int bk = kq_seg_bk(kquant_type_, K, tile_rows_);
    const int gx = kq_seg_gx();
    std::string nname;
    nname.reserve(96);
    mx::concatenate(
        nname,
        kq_kname_prefix(kquant_type_) + "gather_qmm_seg_nax_",
        kq_type_string(x.dtype()),
        "_gs_",
        group_size_,
        "_b_",
        bits_,
        "_bm_",
        tile_rows_,
        "_bn_64_bk_",
        bk,
        "_wm_",
        wm,
        "_wn_2");
    const bool relu2 = relu2_limit_ >= 0.0f;
    mx::metal::MTLFCList func_consts = {
        {&align_N, MTL::DataType::DataTypeBool, 201},
        {&align_K, MTL::DataType::DataTypeBool, 202},
        {&gx, MTL::DataType::DataTypeInt, 203},
        {&xmap, MTL::DataType::DataTypeBool, 204},
        {&relu2, MTL::DataType::DataTypeBool, 207},
    };
    std::string hash_name;
    hash_name.reserve(128);
    mx::concatenate(
        hash_name,
        nname,
        "_align_N_",
        align_N ? 't' : 'n',
        "_align_K_t_gx_",
        gx,
        xmap ? "_xm" : "",
        relu2 ? "_r2" : "");
    auto kernel = kq_get_kernel_os(d, nname, hash_name, func_consts, os);
    ce.set_compute_pipeline_state(kernel);
    int c = 0;
    ce.set_input_array(x, c++);
    ce.set_input_array(w, c++);
    ce.set_input_array(scales, c++);
    ce.set_input_array(map, c++);
    ce.set_input_array(counts, c++);
    ce.set_output_array(out, c++);
    ce.set_bytes(N, c++);
    ce.set_bytes(K, c++);
    if (xmap) {
      ce.set_input_array(inputs[5], 8);
    }
    if (relu2) {
      ce.set_bytes(relu2_limit_, 9);
    }
    kq_bind_out_scale(ce, os);
    MTL::Size group_dims(32, 2, wm);
    const int n_cols = (N + bn - 1) / bn;
    const int cap = map.shape(0);
    MTL::Size grid_dims = gx > 0
        ? MTL::Size(gx, ((cap + gx - 1) / gx) * n_cols, 1)
        : MTL::Size(n_cols, cap, 1);
    kq_log_dispatch(nname, x, out, grid_dims, group_dims);
    ce.dispatch_threadgroups(grid_dims, group_dims);
    return;
  }

  std::string kname;
  kname.reserve(96);
  mx::concatenate(
      kname,
      kq_kname_prefix(kquant_type_) + "gather_qmm_seg_t_",
      kq_type_string(x.dtype()),
      "_gs_",
      group_size_,
      "_b_",
      bits_,
      aligned ? "_alN_true" : "_alN_false");
  auto kernel = kq_get_kernel_os(d, kname, os);
  ce.set_compute_pipeline_state(kernel);
  int c = 0;
  ce.set_input_array(w, c++);
  ce.set_input_array(scales, c++);
  ce.set_input_array(x, c++);
  ce.set_input_array(map, c++);
  ce.set_input_array(counts, c++);
  ce.set_output_array(out, c++);
  ce.set_bytes(K, c++);
  ce.set_bytes(N, c++);
  kq_bind_out_scale(ce, os);
  // A 128-row map tile runs as two 64-row halves on grid z.
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims((N + bn - 1) / bn, map.shape(0), tile_rows_ / 64);
  kq_log_dispatch(kname, x, out, grid_dims, group_dims);
  ce.dispatch_threadgroups(grid_dims, group_dims);
}

#else

int seg_tile_rows(int, int, int, const std::string&) {
  // No seg kernel runs here, so only the pin picks 128.
  const int pinned = kq_env_choice("KQ_SEG_TILE_ROWS", {"64", "128"}, -1);
  return pinned > 0 ? 128 : 64;
}

void KQuantExpertTileMap::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] expert_tile_map has no GPU implementation.");
}

void KQuantGatherQMMSeg::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant] gather_qmm_seg has no GPU implementation.");
}

#endif // _METAL_

} // namespace mlx_kquant

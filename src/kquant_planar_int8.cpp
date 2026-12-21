// Planar INT8 ops: row-major int8 weights with separate per-channel or
// grouped float32/float16/bfloat16 scales.
//   planar_int8_dequantize     - int8 + scales -> float array
//   planar_int8_matmul         - dense linear (M=1 split-K, M=2..128 NAX W8A16,
//                                M>128 NAX W8A16/W8A8, non-NAX GPU & CPU)
//   planar_int8_glu_matmul     - dense gate+up+GLU (NAX W8A16 rows + W8A8)
//   planar_int8_moe_glu_gather - fused MoE gate+up+act (+ optional shared exp)
//   planar_int8_gather_qmv_mix - fused MoE down+score mix (+ optional shexp)
//   planar_int8_gather_seg     - prefill segmented MoE (NAX W8A8/W8A16 + ALU)
//   planar_int8_gather_seg_glu - fused prefill segmented gate+up+GLU (+ gather)
//   moe_pack_tiles             - single-pass MoE histogram, tile map + permute

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/types/half_types.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h"
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

constexpr int kKStep = 32;
constexpr int kMaxGroupLen = 133120;

#ifdef _METAL_
constexpr size_t kScaleStageBytes = 16384;
constexpr int kSwizzle = 2;

constexpr int kFcWsDtype = 430;
constexpr int kFcGrouped = 431;
constexpr int kFcK = 432;
constexpr int kFcGs = 433;
constexpr int kFcTgScales = 434;
constexpr int kFcHasShexp = 435;
constexpr int kFcSwDtype = 436;
constexpr int kFcSwGrouped = 437;
constexpr int kFcAct = 438;
constexpr int kFcHasShexpPre = 439;
constexpr int kFcAlignN = 440;
constexpr int kFcRowsNsg = 441;
constexpr int kFcRowsBm = 442;
constexpr int kFcNx = 443;
constexpr int kFcGluGrp = 444;
constexpr int kFcReluLimit = 445;
#endif

int scale_dtype_id(mx::Dtype d, const std::string& op, const char* arg) {
  if (d == mx::float32) {
    return 0;
  }
  if (d == mx::float16) {
    return 1;
  }
  if (d == mx::bfloat16) {
    return 2;
  }
  throw std::invalid_argument(
      op + arg + " must be float32, float16 or bfloat16.");
}

void check_act_dtype(mx::Dtype d, const std::string& op, const char* arg) {
  if (d != mx::bfloat16 && d != mx::float16 && d != mx::float32) {
    throw std::invalid_argument(
        op + arg + " must be bfloat16, float16 or float32.");
  }
}

int parse_activation(const std::string& act, const std::string& op) {
  if (act == "silu") {
    return 0;
  }
  if (act == "gelu_tanh") {
    return 1;
  }
  throw std::invalid_argument(
      op + "activation must be 'silu' or 'gelu_tanh', got '" + act + "'.");
}

int parse_matmul_mode(const std::string& mode, const std::string& op) {
  if (mode == "auto") {
    return 0;
  }
  if (mode == "w8a8") {
    return 1;
  }
  if (mode == "w8a16") {
    return 2;
  }
  if (mode == "qmv") {
    return 3;
  }
  throw std::invalid_argument(
      op + "mode must be 'auto', 'w8a8', 'w8a16' or 'qmv', got '" + mode +
      "'.");
}

int parse_seg_mode(const std::string& mode, const std::string& op) {
  if (mode == "auto") {
    return 0;
  }
  if (mode == "w8a8") {
    return 1;
  }
  if (mode == "w8a16") {
    return 2;
  }
  throw std::invalid_argument(
      op + "mode must be 'auto', 'w8a8' or 'w8a16', got '" + mode + "'.");
}

struct ScaleGeom {
  int G;
  int gs;
  bool grouped;
  int dtype_id;
};

// Validates w_scales against w8 [..., K] and returns (G, gs, grouped, dtype).
ScaleGeom check_scale_geom(
    const mx::array& w8,
    const mx::array& w_scales,
    bool require_kstep,
    const std::string& op,
    const char* arg) {
  const int did = scale_dtype_id(w_scales.dtype(), op, arg);
  const int K = w8.shape(-1);
  const int w_nd = w8.ndim();
  const int s_nd = w_scales.ndim();
  if (s_nd != w_nd - 1 && s_nd != w_nd) {
    std::ostringstream msg;
    msg << op << arg << " ndim must be " << (w_nd - 1) << " (per-channel) or "
        << w_nd << " (grouped), got shape " << w_scales.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  for (int i = 0; i < w_nd - 1; ++i) {
    if (w_scales.shape(i) != w8.shape(i)) {
      std::ostringstream msg;
      msg << op << arg << " leading shape " << w_scales.shape()
          << " does not match weight shape " << w8.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
  }
  const int G = s_nd == w_nd ? w_scales.shape(-1) : 1;
  if (G < 1 || K % G != 0) {
    std::ostringstream msg;
    msg << op << arg << " group count G=" << G
        << " must be >= 1 and divide K=" << K << ".";
    throw std::invalid_argument(msg.str());
  }
  const int gs = K / G;
  if (require_kstep && G > 1 &&
      (gs < kKStep || gs % kKStep != 0 || gs > kMaxGroupLen)) {
    std::ostringstream msg;
    msg << op << arg << " implied group_size=" << gs
        << " must be a multiple of 32 in [32, " << kMaxGroupLen << "].";
    throw std::invalid_argument(msg.str());
  }
  return ScaleGeom{G, gs, G > 1, did};
}

mx::Shape replace_last_dim(const mx::Shape& shape, int n) {
  mx::Shape out = shape;
  out.back() = n;
  return out;
}

bool kq_pi8_use_nax() {
#ifdef _METAL_
  const char* e = kq_getenv("KQ_DISABLE_NAX");
  if (e != nullptr && e[0] == '1') {
    return false;
  }
  return kq_is_nax_available();
#else
  return false;
#endif
}

// CPU element readers / writers supporting arbitrary strides.
inline int64_t cpu_loc(const mx::array& a, int64_t flat) {
  return a.flags().row_contiguous ? flat
                                  : elem_to_loc64(flat, a.shape(), a.strides());
}

inline float read_float_elem(const mx::array& a, int64_t flat) {
  const int64_t loc = cpu_loc(a, flat);
  if (a.dtype() == mx::float32) {
    return a.data<float>()[loc];
  }
  if (a.dtype() == mx::float16) {
    return static_cast<float>(a.data<mx::float16_t>()[loc]);
  }
  return static_cast<float>(a.data<mx::bfloat16_t>()[loc]);
}

inline int8_t read_i8_elem(const mx::array& a, int64_t flat) {
  return a.data<int8_t>()[cpu_loc(a, flat)];
}

inline uint32_t read_u32_elem(const mx::array& a, int64_t flat) {
  const int64_t loc = cpu_loc(a, flat);
  if (a.dtype() == mx::uint32) {
    return a.data<uint32_t>()[loc];
  }
  return static_cast<uint32_t>(a.data<int32_t>()[loc]);
}

inline void write_float_elem(mx::array& out, int64_t flat, float v) {
  if (out.dtype() == mx::float32) {
    out.data<float>()[flat] = v;
  } else if (out.dtype() == mx::float16) {
    out.data<mx::float16_t>()[flat] = static_cast<mx::float16_t>(v);
  } else {
    out.data<mx::bfloat16_t>()[flat] = static_cast<mx::bfloat16_t>(v);
  }
}

inline float cpu_act_glu(float g, float u, int act) {
  if (act == 1) {
    const float g3 = 0.044715f * g * g * g;
    const float t = std::tanh(0.7978845608028654f * (g + g3));
    return (0.5f * g * (1.0f + t)) * u;
  }
  const float sig = 1.0f / (1.0f + std::exp(-g));
  return (g * sig) * u;
}

inline float cpu_apply_relu2(float v, float limit) {
  if (limit < 0.0f) {
    return v;
  }
  if (limit > 0.0f) {
    const float x = std::clamp(v * (1.0f / limit), -20.0f, 20.0f);
    v = std::tanh(x) * limit;
  }
  v = std::max(v, 0.0f);
  return v * v;
}

#ifdef _METAL_

struct Pi8MMParams {
  int M;
  int N;
  int K;
  int G;
  int gs;
  int tiles_m;
};

struct Pi8SegParams {
  int N;
  int K;
  int G;
  int gs;
};

struct Pi8MoeGluParams {
  int T;
  int N;
  int K;
  int k_slots;
  int G;
  int gs;
  int sw_G;
  int sw_gs;
  int nt;
};

struct Pi8MixParams {
  int T;
  int N;
  int K;
  int k_slots;
  int h_slots;
  int score_stride;
  int G;
  int gs;
  int sw_G;
  int sw_gs;
  int nt;
};

// Quantize row-major aligned x [M, K] into temporary (x8 [M, K], xs [M, G])
// buffers attached to the active command encoder.
std::pair<mx::array, mx::array> encode_quantize_rows_tmp(
    const mx::array& x,
    int M,
    int K,
    int G,
    int gs,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  mx::array x8({M, K}, mx::int8, nullptr, {});
  mx::array xs({M, G}, mx::float32, nullptr, {});
  x8.set_data(mx::allocator::malloc(x8.nbytes()));
  xs.set_data(mx::allocator::malloc(xs.nbytes()));
  ce.add_temporary(x8);
  ce.add_temporary(xs);

  const bool vec = (K % 4 == 0) && (gs % 4 == 0);
  const int64_t units = static_cast<int64_t>(M) * G;
  if (units > (1LL << 27) - 8) {
    throw std::invalid_argument(
        "[mlx_kquant.planar_int8] quantization grid exceeds Metal dispatch limit.");
  }
  auto qk = kq_get_kernel(
      d,
      std::string("kq_int8_quantize_rows_") + (vec ? "vec_" : "") +
          kq_type_string(x.dtype()));
  ce.set_compute_pipeline_state(qk);
  ce.set_input_array(x, 0);
  ce.set_output_array(x8, 1);
  ce.set_output_array(xs, 2);
  ce.set_bytes(K, 3);
  ce.set_bytes(gs, 4);
  ce.set_bytes(G, 5);
  ce.set_bytes(units, 6);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>((units + 7) / 8), 1, 1),
      MTL::Size(256, 1, 1));
  return {x8, xs};
}

void dispatch_pi8_qmv_splitk(
    const mx::array& x,
    const mx::array& w8,
    const mx::array& ws,
    mx::array& out,
    int M,
    int N,
    int K,
    const ScaleGeom& sg,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce,
    float relu2_limit = -1.0f) {
  const std::string kname = "kq_pi8_qmv_splitk_" + kq_type_string(x.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  int act = relu2_limit >= 0.0f ? 2 : 0;
  float rl = relu2_limit >= 0.0f ? relu2_limit : 0.0f;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&act, MTL::DataType::DataTypeInt, kFcAct},
      {&rl, MTL::DataType::DataTypeFloat, kFcReluLimit}};
  std::string hname =
      kname + "_wd" + std::to_string(ws_dt) + (grouped ? "_g1" : "_g0");
  if (act == 2) {
    uint32_t bits = 0;
    std::memcpy(&bits, &rl, sizeof(bits));
    hname += "_a2_l" + std::to_string(bits);
  }
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  const int nsg = std::min(8, std::max(1, K / 256));
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(ws, 2);
  ce.set_output_array(out, 3);
  ce.set_bytes(N, 4);
  ce.set_bytes(K, 5);
  ce.set_bytes(sg.G, 6);
  ce.set_bytes(sg.gs, 7);
  ce.set_bytes(nsg, 8);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>((N + 1) / 2), static_cast<size_t>(M), 1),
      MTL::Size(32, static_cast<size_t>(nsg), 1));
}

// Coalesced 16-byte gather of quantized rows into encoder temporaries.
std::pair<mx::array, mx::array> encode_gather_qrows_tmp(
    const mx::array& x8_in,
    const mx::array& xs_in,
    const mx::array& x_rows,
    int in_rows,
    int out_rows,
    int K,
    int G,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  mx::array x8_out({out_rows, K}, mx::int8, nullptr, {});
  mx::array xs_out({out_rows, G}, mx::float32, nullptr, {});
  x8_out.set_data(mx::allocator::malloc(x8_out.nbytes()));
  xs_out.set_data(mx::allocator::malloc(xs_out.nbytes()));
  ce.add_temporary(x8_out);
  ce.add_temporary(xs_out);

  auto kernel = kq_get_kernel(d, "kq_pi8_gather_rows");
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x8_in, 0);
  ce.set_input_array(xs_in, 1);
  ce.set_input_array(x_rows, 2);
  ce.set_output_array(x8_out, 3);
  ce.set_output_array(xs_out, 4);
  ce.set_bytes(K, 5);
  ce.set_bytes(G, 6);
  ce.set_bytes(in_rows, 7);
  ce.set_bytes(out_rows, 8);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(out_rows), 1, 1), MTL::Size(128, 1, 1));
  return {x8_out, xs_out};
}

// Coalesced 16-byte gather of float/half rows into an encoder temporary.
mx::array encode_gather_t_rows_tmp(
    const mx::array& x_in,
    const mx::array& x_rows,
    int in_rows,
    int out_rows,
    int K,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  mx::array x_out({out_rows, K}, x_in.dtype(), nullptr, {});
  x_out.set_data(mx::allocator::malloc(x_out.nbytes()));
  ce.add_temporary(x_out);

  auto kernel =
      kq_get_kernel(d, "kq_pi8_gather_t_rows_" + kq_type_string(x_in.dtype()));
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x_in, 0);
  ce.set_input_array(x_rows, 1);
  ce.set_output_array(x_out, 2);
  ce.set_bytes(K, 3);
  ce.set_bytes(in_rows, 4);
  ce.set_bytes(out_rows, 5);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(out_rows), 1, 1), MTL::Size(128, 1, 1));
  return x_out;
}

// Dequantize (q8 [rows, K], float32 qs [rows, G]) into temporary float buffer.
mx::array encode_dequant_q8_tmp(
    const mx::array& q8,
    const mx::array& qs,
    int rows,
    int K,
    const ScaleGeom& sg,
    mx::Dtype out_dtype,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  mx::array x({rows, K}, out_dtype, nullptr, {});
  x.set_data(mx::allocator::malloc(x.nbytes()));
  ce.add_temporary(x);
  int q_ws_dt = 0; // float32 x_scales
  bool q_grouped = sg.grouped;
  const std::string qkname = "kq_pi8_dequant_" + kq_type_string(out_dtype);
  mx::metal::MTLFCList qfc = {
      {&q_ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&q_grouped, MTL::DataType::DataTypeBool, kFcGrouped}};
  const std::string qhname = qkname + "_wd0" + (q_grouped ? "_g1" : "_g0");
  ce.set_compute_pipeline_state(kq_get_kernel(d, qkname, qhname, qfc));
  ce.set_input_array(q8, 0);
  ce.set_input_array(qs, 1);
  ce.set_output_array(x, 2);
  ce.set_bytes(K, 3);
  ce.set_bytes(sg.G, 4);
  ce.set_bytes(sg.gs, 5);
  const int64_t r64 = rows;
  ce.set_bytes(r64, 6);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((K + 255) / 256), static_cast<size_t>(rows), 1),
      MTL::Size(64, 1, 1));
  return x;
}

// Elementwise out = act_glu(g, u) fallback kernel.
void encode_act_glu_elem(
    const mx::array& g,
    const mx::array& u,
    mx::array& out,
    int act,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  const int64_t total = static_cast<int64_t>(out.size());
  if (total <= 0) {
    return;
  }
  const std::string kname =
      "kq_pi8_act_glu_elem_" + kq_type_string(out.dtype());
  mx::metal::MTLFCList fc = {{&act, MTL::DataType::DataTypeInt, kFcAct}};
  const std::string hname = kname + "_a" + std::to_string(act);
  auto kernel = kq_get_kernel(d, kname, hname, fc);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(g, 0);
  ce.set_input_array(u, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(total, 3);
  const int64_t n4 = (total + 3) / 4;
  const int max_t =
      std::min(256, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()));
  ce.dispatch_threads(
      MTL::Size(static_cast<size_t>(n4), 1, 1),
      MTL::Size(static_cast<size_t>(std::min<int64_t>(n4, max_t)), 1, 1));
}

void dispatch_pi8_gemm_w8a8(
    const mx::array& x8,
    const mx::array& xs,
    const mx::array& w8,
    const mx::array& ws,
    mx::array& out,
    int M,
    int N,
    int K,
    const ScaleGeom& sg,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  int bm = 64;
  int bn = 128;
  int nsg = 8;
  std::string tile = "64x128";
  const int64_t min_128_tiles = std::max(40, gpu_core_count());
  if (!sg.grouped && M >= 128 && N >= 1024 &&
      static_cast<int64_t>((M + 127) / 128) *
              static_cast<int64_t>((N + 127) / 128) >=
          min_128_tiles) {
    bm = 128;
    bn = 128;
    nsg = 8;
    tile = "128x128";
  } else if (N <= 1024 && M <= 1024) {
    bm = 64;
    bn = 64;
    nsg = 4;
    tile = "64x64";
  }

  const std::string kname =
      "kq_pi8_gemm_w8a8_nax_" + tile + "_" + kq_type_string(out.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  int fc_k = K;
  int fc_gs = sg.gs;
  bool align_n = N % bn == 0;
  const size_t scale_bytes =
      grouped ? static_cast<size_t>(bm + bn) * sg.G * sizeof(float) : 0;
  bool tg_s = grouped && scale_bytes <= kScaleStageBytes;

  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&fc_k, MTL::DataType::DataTypeInt, kFcK},
      {&align_n, MTL::DataType::DataTypeBool, kFcAlignN}};
  std::string hname = kname + "_wd" + std::to_string(ws_dt) + "_k" +
      std::to_string(fc_k) + (align_n ? "_an1" : "_an0");
  if (tile != "128x128") {
    fc.push_back({&grouped, MTL::DataType::DataTypeBool, kFcGrouped});
    fc.push_back({&fc_gs, MTL::DataType::DataTypeInt, kFcGs});
    fc.push_back({&tg_s, MTL::DataType::DataTypeBool, kFcTgScales});
    hname += (grouped ? "_g" + std::to_string(fc_gs) : "_g0") +
        (tg_s ? "_tg1" : "_tg0");
  }
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  const int tiles_m = (M + bm - 1) / bm;
  const int tiles_n = (N + bn - 1) / bn;
  Pi8MMParams p{M, N, K, sg.G, sg.gs, tiles_m};
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x8, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(xs, 2);
  ce.set_input_array(ws, 3);
  ce.set_output_array(out, 4);
  ce.set_bytes(p, 5);
  ce.set_threadgroup_memory_length(
      tg_s ? ((scale_bytes + 15) / 16 * 16) : 16, 0);
  const int gy = (tiles_m + (1 << kSwizzle) - 1) >> kSwizzle;
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>(tiles_n << kSwizzle), static_cast<size_t>(gy), 1),
      MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
}

void dispatch_pi8_dense_non_w8a8(
    const mx::array& x,
    const mx::array& w8,
    const mx::array& ws,
    mx::array& out,
    int M,
    int N,
    int K,
    const ScaleGeom& sg,
    int mode,
    bool use_nax,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce,
    float relu2_limit = -1.0f) {
  const bool half_x = x.dtype() == mx::bfloat16 || x.dtype() == mx::float16;
  if (!use_nax || mode == 3 || (mode == 0 && M == 1) ||
      (mode == 0 && M <= 16 && !half_x) || (mode == 2 && !half_x) ||
      (!half_x && !sg.grouped && K > kMaxGroupLen)) {
    dispatch_pi8_qmv_splitk(x, w8, ws, out, M, N, K, sg, d, ce, relu2_limit);
    return;
  }
  if (half_x && M <= 128 && (mode == 0 || mode == 2)) {
    const std::string kname = "kq_pi8_rows_nax_" + kq_type_string(x.dtype());
    int ws_dt = sg.dtype_id;
    bool grouped = sg.grouped;
    int act = relu2_limit >= 0.0f ? 2 : 0;
    float rl = relu2_limit >= 0.0f ? relu2_limit : 0.0f;
    int rows_bm = M <= 8 ? 8 : (M <= 16 ? 16 : 32);
    const int tiles_m = (M + rows_bm - 1) / rows_bm;
    const int tiles_n = (N + 31) / 32;
    const int target_sgs = std::max(40, gpu_core_count()) * 12;
    int nsg = 4;
    while (nsg < 16 && tiles_m * tiles_n * nsg < target_sgs &&
           (grouped ? (sg.G >= nsg * 2) : (K / 32 >= nsg * 2))) {
      nsg *= 2;
    }
    auto get_rows_kernel = [&](int n_sg) {
      mx::metal::MTLFCList fc = {
          {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
          {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
          {&n_sg, MTL::DataType::DataTypeInt, kFcRowsNsg},
          {&rows_bm, MTL::DataType::DataTypeInt, kFcRowsBm},
          {&act, MTL::DataType::DataTypeInt, kFcAct},
          {&rl, MTL::DataType::DataTypeFloat, kFcReluLimit}};
      std::string hname = kname + "_wd" + std::to_string(ws_dt) +
          (grouped ? "_g1" : "_g0") + "_s" + std::to_string(n_sg) + "_r" +
          std::to_string(rows_bm);
      if (act == 2) {
        uint32_t bits = 0;
        std::memcpy(&bits, &rl, sizeof(bits));
        hname += "_a2_l" + std::to_string(bits);
      }
      return kq_get_kernel(d, kname, hname, fc);
    };
    auto kernel = get_rows_kernel(nsg);
    const int max_nsg = std::max(
        1, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()) / 32);
    if (nsg > max_nsg) {
      int clamped = 1;
      while (clamped * 2 <= max_nsg) {
        clamped *= 2;
      }
      nsg = clamped;
      kernel = get_rows_kernel(nsg);
    }
    Pi8MMParams p{M, N, K, sg.G, sg.gs, tiles_m};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(x, 0);
    ce.set_input_array(w8, 1);
    ce.set_input_array(ws, 2);
    ce.set_output_array(out, 3);
    ce.set_bytes(p, 4);
    ce.set_threadgroup_memory_length(
        static_cast<size_t>(nsg) * 256 * sizeof(float), 0);
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>(tiles_n), static_cast<size_t>(tiles_m), 1),
        MTL::Size(32, static_cast<size_t>(nsg), 1));
    return;
  }
  if (!half_x) {
    dispatch_pi8_qmv_splitk(x, w8, ws, out, M, N, K, sg, d, ce, relu2_limit);
    return;
  }
  // NAX W8A16 GEMM (64x64 NSG=4).
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  const std::string kname =
      "kq_pi8_gemm_w8a16_nax_" + kq_type_string(x.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  int fc_k = K;
  int fc_gs = sg.gs;
  bool align_n = N % kBN == 0;
  const size_t sb_bytes =
      grouped ? static_cast<size_t>(kBN) * sg.G * sizeof(float) : 0;
  bool tg_s = grouped && sb_bytes <= kScaleStageBytes;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&fc_k, MTL::DataType::DataTypeInt, kFcK},
      {&fc_gs, MTL::DataType::DataTypeInt, kFcGs},
      {&tg_s, MTL::DataType::DataTypeBool, kFcTgScales},
      {&align_n, MTL::DataType::DataTypeBool, kFcAlignN}};
  const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
      (grouped ? "_g" + std::to_string(fc_gs) : "_g0") + "_k" +
      std::to_string(fc_k) + (tg_s ? "_tg1" : "_tg0") +
      (align_n ? "_an1" : "_an0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  const int tiles_m = (M + kBM - 1) / kBM;
  const int tiles_n = (N + kBN - 1) / kBN;
  Pi8MMParams p{M, N, K, sg.G, sg.gs, tiles_m};
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(ws, 2);
  ce.set_output_array(out, 3);
  ce.set_bytes(p, 4);
  ce.set_threadgroup_memory_length(tg_s ? ((sb_bytes + 15) / 16 * 16) : 16, 0);
  const int gy = (tiles_m + (1 << kSwizzle) - 1) >> kSwizzle;
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>(tiles_n << kSwizzle), static_cast<size_t>(gy), 1),
      MTL::Size(128, 1, 1));
}

void dispatch_pi8_seg_w8a8(
    const mx::array& x8,
    const mx::array& xs,
    const mx::array& w8,
    const mx::array& ws,
    const mx::array& map,
    const mx::array& counts,
    mx::array& out,
    int N,
    int K,
    int max_tiles,
    int tile_rows,
    const ScaleGeom& sg,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  const int bm = tile_rows;
  const int bn = bm == 16 ? 64 : 128;
  const int nsg = bm == 64 ? 8 : 4;
  const std::string tile =
      bm == 16 ? "16x64" : (bm == 32 ? "32x128" : "64x128");
  const std::string kname =
      "kq_pi8_seg_w8a8_nax_" + tile + "_" + kq_type_string(out.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  int fc_k = K;
  int fc_gs = sg.gs;
  bool align_n = N % bn == 0;
  const size_t scale_bytes =
      grouped ? static_cast<size_t>(bm + bn) * sg.G * sizeof(float) : 0;
  bool tg_s = grouped && scale_bytes <= kScaleStageBytes;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&fc_k, MTL::DataType::DataTypeInt, kFcK},
      {&fc_gs, MTL::DataType::DataTypeInt, kFcGs},
      {&tg_s, MTL::DataType::DataTypeBool, kFcTgScales},
      {&align_n, MTL::DataType::DataTypeBool, kFcAlignN}};
  const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
      (grouped ? "_g" + std::to_string(fc_gs) : "_g0") + "_k" +
      std::to_string(fc_k) + (tg_s ? "_tg1" : "_tg0") +
      (align_n ? "_an1" : "_an0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  Pi8SegParams p{N, K, sg.G, sg.gs};
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x8, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(xs, 2);
  ce.set_input_array(ws, 3);
  ce.set_input_array(map, 4);
  ce.set_input_array(counts, 5);
  ce.set_output_array(out, 6);
  ce.set_bytes(p, 7);
  ce.set_threadgroup_memory_length(
      tg_s ? ((scale_bytes + 15) / 16 * 16) : 16, 0);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((N + bn - 1) / bn),
          static_cast<size_t>(max_tiles),
          1),
      MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
}

void dispatch_pi8_seg_w8a16(
    const mx::array& x,
    const mx::array& w8,
    const mx::array& ws,
    const mx::array& map,
    const mx::array& counts,
    mx::array& out,
    int N,
    int K,
    int max_tiles,
    int tile_rows,
    const ScaleGeom& sg,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  const int bm = tile_rows;
  const int bn = bm == 16 ? 64 : 128;
  const int nsg = bm == 64 ? 8 : 4;
  const std::string tile =
      bm == 16 ? "16x64" : (bm == 32 ? "32x128" : "64x128");
  const std::string kname =
      "kq_pi8_seg_w8a16_nax_" + tile + "_" + kq_type_string(x.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  int fc_k = K;
  int fc_gs = sg.gs;
  bool align_n = N % bn == 0;
  const size_t sb_bytes =
      grouped ? static_cast<size_t>(bn) * sg.G * sizeof(float) : 0;
  bool tg_s = grouped && sb_bytes <= kScaleStageBytes;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&fc_k, MTL::DataType::DataTypeInt, kFcK},
      {&fc_gs, MTL::DataType::DataTypeInt, kFcGs},
      {&tg_s, MTL::DataType::DataTypeBool, kFcTgScales},
      {&align_n, MTL::DataType::DataTypeBool, kFcAlignN}};
  const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
      (grouped ? "_g" + std::to_string(fc_gs) : "_g0") + "_k" +
      std::to_string(fc_k) + (tg_s ? "_tg1" : "_tg0") +
      (align_n ? "_an1" : "_an0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  Pi8SegParams p{N, K, sg.G, sg.gs};
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(ws, 2);
  ce.set_input_array(map, 3);
  ce.set_input_array(counts, 4);
  ce.set_output_array(out, 5);
  ce.set_bytes(p, 6);
  ce.set_threadgroup_memory_length(tg_s ? ((sb_bytes + 15) / 16 * 16) : 16, 0);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((N + bn - 1) / bn),
          static_cast<size_t>(max_tiles),
          1),
      MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
}

void dispatch_pi8_seg_alu(
    const mx::array& x,
    const mx::array& w8,
    const mx::array& ws,
    const mx::array& map,
    const mx::array& counts,
    mx::array& out,
    int N,
    int K,
    int max_tiles,
    const ScaleGeom& sg,
    mx::metal::Device& d,
    mx::metal::CommandEncoder& ce) {
  const std::string kname = "kq_pi8_seg_alu_" + kq_type_string(x.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped}};
  const std::string hname =
      kname + "_wd" + std::to_string(ws_dt) + (grouped ? "_g1" : "_g0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);
  Pi8SegParams p{N, K, sg.G, sg.gs};
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(w8, 1);
  ce.set_input_array(ws, 2);
  ce.set_input_array(map, 3);
  ce.set_input_array(counts, 4);
  ce.set_output_array(out, 5);
  ce.set_bytes(p, 6);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((N + 3) / 4), static_cast<size_t>(max_tiles), 1),
      MTL::Size(32, 2, 1));
}

#endif // _METAL_

} // namespace

// ===========================================================================
// 1. KQuantPlanarInt8Dequant
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8Dequant::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape()};
}

void KQuantPlanarInt8Dequant::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& w8 = inputs[0];
  const auto& ws = inputs[1];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int K = w8.shape(-1);
  const int64_t rows = static_cast<int64_t>(w8.size()) / K;
  const int G = ws.ndim() == w8.ndim() ? ws.shape(-1) : 1;
  const int gs = K / G;

  auto& enc = mx::cpu::get_command_encoder(stream());
  enc.set_input_array(w8);
  enc.set_input_array(ws);
  enc.set_output_array(out);
  enc.dispatch([w8, ws, out, rows, K, G, gs]() mutable {
    for (int64_t r = 0; r < rows; ++r) {
      if (G == 1) {
        const float sc = read_float_elem(ws, r);
        for (int c = 0; c < K; ++c) {
          const int64_t flat = r * K + c;
          write_float_elem(
              out, flat, static_cast<float>(read_i8_elem(w8, flat)) * sc);
        }
      } else {
        for (int g = 0; g < G; ++g) {
          const float sc = read_float_elem(ws, r * G + g);
          const int c0 = g * gs;
          for (int c = 0; c < gs; ++c) {
            const int64_t flat = r * K + c0 + c;
            write_float_elem(
                out, flat, static_cast<float>(read_i8_elem(w8, flat)) * sc);
          }
        }
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8Dequant::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const mx::array w8 =
      kq_x_aligned_gpu(inputs[0], s, "planar_int8_dequantize w8", 4);
  const mx::array ws = kq_row_major_gpu(inputs[1], s);
  const int K = w8.shape(-1);
  const int64_t rows = static_cast<int64_t>(w8.size()) / K;
  const ScaleGeom sg = check_scale_geom(
      w8, ws, false, "[mlx_kquant.planar_int8_dequantize] ", "w_scales");

  const std::string kname = "kq_pi8_dequant_" + kq_type_string(out.dtype());
  int ws_dt = sg.dtype_id;
  bool grouped = sg.grouped;
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped}};
  const std::string hname =
      kname + "_wd" + std::to_string(ws_dt) + (grouped ? "_g1" : "_g0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(w8, 0);
  ce.set_input_array(ws, 1);
  ce.set_output_array(out, 2);
  ce.set_bytes(K, 3);
  ce.set_bytes(sg.G, 4);
  ce.set_bytes(sg.gs, 5);
  ce.set_bytes(rows, 6);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((K + 255) / 256), static_cast<size_t>(rows), 1),
      MTL::Size(64, 1, 1));
}
#else
void KQuantPlanarInt8Dequant::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_dequantize] requires a Metal build.");
}
#endif

// ===========================================================================
// 2. KQuantPlanarInt8Matmul
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8Matmul::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {replace_last_dim(inputs[0].shape(), inputs[1].shape(0))};
}

void KQuantPlanarInt8Matmul::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& x = inputs[0];
  const auto& w8 = inputs[1];
  const auto& ws = inputs[2];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int K = w8.shape(1);
  const int N = w8.shape(0);
  const int64_t M = static_cast<int64_t>(x.size()) / K;
  const int G = ws.ndim() == 2 ? ws.shape(1) : 1;
  const int gs = K / G;

  auto& enc = mx::cpu::get_command_encoder(stream());
  enc.set_input_array(x);
  enc.set_input_array(w8);
  enc.set_input_array(ws);
  enc.set_output_array(out);
  const float relu2_limit = relu2_limit_;
  enc.dispatch([x, w8, ws, out, M, N, K, G, gs, relu2_limit]() mutable {
    std::vector<float> xv(K);
    for (int64_t m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        xv[k] = read_float_elem(x, m * K + k);
      }
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        if (G == 1) {
          for (int k = 0; k < K; ++k) {
            acc += xv[k] *
                static_cast<float>(read_i8_elem(w8, int64_t(n) * K + k));
          }
          acc *= read_float_elem(ws, n);
        } else {
          for (int g = 0; g < G; ++g) {
            float gacc = 0.0f;
            const int k0 = g * gs;
            for (int k = 0; k < gs; ++k) {
              gacc += xv[k0 + k] *
                  static_cast<float>(read_i8_elem(w8, int64_t(n) * K + k0 + k));
            }
            acc += gacc * read_float_elem(ws, int64_t(n) * G + g);
          }
        }
        write_float_elem(out, m * N + n, cpu_apply_relu2(acc, relu2_limit));
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8Matmul::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const mx::array x =
      kq_x_aligned_gpu(inputs[0], s, "planar_int8_matmul x", 16);
  const mx::array w8 =
      kq_x_aligned_gpu(inputs[1], s, "planar_int8_matmul w8", 16);
  const mx::array ws = kq_row_major_gpu(inputs[2], s);

  const int K = w8.shape(1);
  const int N = w8.shape(0);
  const int M = static_cast<int>(x.size() / K);
  const ScaleGeom sg = check_scale_geom(
      w8, ws, true, "[mlx_kquant.planar_int8_matmul] ", "w_scales");
  auto& ce = mx::metal::get_command_encoder(s);

  const bool use_nax = kq_pi8_use_nax();
  const bool half_x = x.dtype() == mx::bfloat16 || x.dtype() == mx::float16;
  const bool can_w8a8 = sg.grouped || K <= kMaxGroupLen;
  const int rows_max_m = (N <= 1024 || K <= 512) ? 128 : 64;
  const bool want_w8a8 = relu2_limit_ < 0.0f && use_nax && can_w8a8 &&
      (mode_ == 1 || (mode_ == 0 && (M > rows_max_m || (!half_x && M > 16))));

  if (!want_w8a8) {
    dispatch_pi8_dense_non_w8a8(
        x, w8, ws, out, M, N, K, sg, mode_, use_nax, d, ce, relu2_limit_);
    return;
  }
  auto [x8, xs] = encode_quantize_rows_tmp(x, M, K, sg.G, sg.gs, d, ce);
  dispatch_pi8_gemm_w8a8(x8, xs, w8, ws, out, M, N, K, sg, d, ce);
}
#else
void KQuantPlanarInt8Matmul::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_matmul] requires a Metal build.");
}
#endif

// ===========================================================================
// 3. KQuantPlanarInt8MoeGlu
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8MoeGlu::output_shapes(
    const std::vector<mx::array>& inputs) {
  const int T = inputs[0].shape(0);
  const int k = inputs[5].shape(1);
  const int N = inputs[1].shape(1);
  return {{T, k + (has_shexp_ ? 1 : 0), N}};
}

void KQuantPlanarInt8MoeGlu::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& x = inputs[0];
  const auto& wg = inputs[1];
  const auto& sg = inputs[2];
  const auto& wu = inputs[3];
  const auto& su = inputs[4];
  const auto& idx = inputs[5];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int T = x.shape(0);
  const int K = x.shape(1);
  const int N = wg.shape(1);
  const int k_slots = idx.shape(1);
  const int out_slots = k_slots + (has_shexp_ ? 1 : 0);
  const int G = sg.ndim() == 3 ? sg.shape(2) : 1;
  const int gs = K / G;

  const bool has_shexp = has_shexp_;
  const int act = activation_;
  std::optional<mx::array> swg, ssg, swu, ssu;
  int sw_G = 1;
  int sw_gs = K;
  if (has_shexp) {
    swg = inputs[6];
    ssg = inputs[7];
    swu = inputs[8];
    ssu = inputs[9];
    sw_G = ssg->ndim() == 2 ? ssg->shape(1) : 1;
    sw_gs = K / sw_G;
  }

  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& inp : inputs) {
    enc.set_input_array(inp);
  }
  enc.set_output_array(out);
  enc.dispatch([x,
                wg,
                sg,
                wu,
                su,
                idx,
                swg,
                ssg,
                swu,
                ssu,
                out,
                T,
                K,
                N,
                k_slots,
                out_slots,
                G,
                gs,
                sw_G,
                sw_gs,
                has_shexp,
                act]() mutable {
    std::vector<float> xv(K);
    for (int t = 0; t < T; ++t) {
      for (int c = 0; c < K; ++c) {
        xv[c] = read_float_elem(x, int64_t(t) * K + c);
      }
      for (int s = 0; s < k_slots; ++s) {
        const uint32_t e = read_u32_elem(idx, int64_t(t) * k_slots + s);
        for (int n = 0; n < N; ++n) {
          const int64_t w_row = int64_t(e) * N + n;
          float gv = 0.0f;
          float uv = 0.0f;
          if (G == 1) {
            for (int c = 0; c < K; ++c) {
              const int64_t off = w_row * K + c;
              gv += xv[c] * static_cast<float>(read_i8_elem(wg, off));
              uv += xv[c] * static_cast<float>(read_i8_elem(wu, off));
            }
            gv *= read_float_elem(sg, w_row);
            uv *= read_float_elem(su, w_row);
          } else {
            for (int g = 0; g < G; ++g) {
              float dg = 0.0f;
              float du = 0.0f;
              const int c0 = g * gs;
              for (int c = 0; c < gs; ++c) {
                const int64_t off = w_row * K + c0 + c;
                dg += xv[c0 + c] * static_cast<float>(read_i8_elem(wg, off));
                du += xv[c0 + c] * static_cast<float>(read_i8_elem(wu, off));
              }
              gv += dg * read_float_elem(sg, w_row * G + g);
              uv += du * read_float_elem(su, w_row * G + g);
            }
          }
          write_float_elem(
              out,
              (int64_t(t) * out_slots + s) * N + n,
              cpu_act_glu(gv, uv, act));
        }
      }
      if (has_shexp) {
        for (int n = 0; n < N; ++n) {
          float gv = 0.0f;
          float uv = 0.0f;
          if (sw_G == 1) {
            for (int c = 0; c < K; ++c) {
              const int64_t off = int64_t(n) * K + c;
              gv += xv[c] * static_cast<float>(read_i8_elem(*swg, off));
              uv += xv[c] * static_cast<float>(read_i8_elem(*swu, off));
            }
            gv *= read_float_elem(*ssg, n);
            uv *= read_float_elem(*ssu, n);
          } else {
            for (int g = 0; g < sw_G; ++g) {
              float dg = 0.0f;
              float du = 0.0f;
              const int c0 = g * sw_gs;
              for (int c = 0; c < sw_gs; ++c) {
                const int64_t off = int64_t(n) * K + c0 + c;
                dg += xv[c0 + c] * static_cast<float>(read_i8_elem(*swg, off));
                du += xv[c0 + c] * static_cast<float>(read_i8_elem(*swu, off));
              }
              gv += dg * read_float_elem(*ssg, int64_t(n) * sw_G + g);
              uv += du * read_float_elem(*ssu, int64_t(n) * sw_G + g);
            }
          }
          write_float_elem(
              out,
              (int64_t(t) * out_slots + k_slots) * N + n,
              cpu_act_glu(gv, uv, act));
        }
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8MoeGlu::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const mx::array x =
      kq_x_aligned_gpu(inputs[0], s, "planar_int8_moe_glu_gather x", 16);
  const mx::array wg =
      kq_x_aligned_gpu(inputs[1], s, "planar_int8_moe_glu_gather w_gate", 16);
  const mx::array sg = kq_row_major_gpu(inputs[2], s);
  const mx::array wu =
      kq_x_aligned_gpu(inputs[3], s, "planar_int8_moe_glu_gather w_up", 16);
  const mx::array su = kq_row_major_gpu(inputs[4], s);
  const mx::array idx = kq_row_major_gpu(inputs[5], s);

  const int T = x.shape(0);
  const int K = x.shape(1);
  const int N = wg.shape(1);
  const int k_slots = idx.shape(1);
  const ScaleGeom sgeom = check_scale_geom(
      wg, sg, true, "[mlx_kquant.planar_int8_moe_glu_gather] ", "s_gate");

  int ws_dt = sgeom.dtype_id;
  bool grouped = sgeom.grouped;
  bool has_shexp = has_shexp_;
  int sw_dt = 0;
  bool sw_grouped = false;
  int act = activation_;
  int sw_G = 1;
  int sw_gs = K;

  std::optional<mx::array> swg, ssg, swu, ssu;
  if (has_shexp) {
    swg = kq_x_aligned_gpu(
        inputs[6], s, "planar_int8_moe_glu_gather sw_gate", 16);
    ssg = kq_row_major_gpu(inputs[7], s);
    swu =
        kq_x_aligned_gpu(inputs[8], s, "planar_int8_moe_glu_gather sw_up", 16);
    ssu = kq_row_major_gpu(inputs[9], s);
    const ScaleGeom swgeom = check_scale_geom(
        *swg,
        *ssg,
        true,
        "[mlx_kquant.planar_int8_moe_glu_gather] ",
        "ss_gate");
    sw_dt = swgeom.dtype_id;
    sw_grouped = swgeom.grouped;
    sw_G = swgeom.G;
    sw_gs = swgeom.gs;
  }

  const int total_slots = k_slots + (has_shexp ? 1 : 0);
  const int64_t out_rows =
      static_cast<int64_t>(N) * static_cast<int64_t>(total_slots) * T;
  const int64_t nx16_fill = std::max<int64_t>(
      8192, static_cast<int64_t>(gpu_core_count()) * 8192 / 40);
  int nx = T == 1 ? 32 : ((K >= 1536 && (out_rows / 8) < nx16_fill) ? 16 : 8);
  const int nx_env = kq_env_lever_from("KQ_PI8_GLU_NX", 0, 0);
  if (nx_env == 4 || nx_env == 8 || nx_env == 16 || nx_env == 32) {
    nx = nx_env;
  }
  bool glu_grp = T >= 5 && T <= 64;
  const int nt = std::max(1, kq_env_lever_from("KQ_PI8_GLU_NT", 1, 1));
  const std::string kname = "kq_pi8_moe_glu_" + kq_type_string(x.dtype());
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&has_shexp, MTL::DataType::DataTypeBool, kFcHasShexp},
      {&sw_dt, MTL::DataType::DataTypeInt, kFcSwDtype},
      {&sw_grouped, MTL::DataType::DataTypeBool, kFcSwGrouped},
      {&act, MTL::DataType::DataTypeInt, kFcAct},
      {&nx, MTL::DataType::DataTypeInt, kFcNx},
      {&glu_grp, MTL::DataType::DataTypeBool, kFcGluGrp}};
  const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
      (grouped ? "_g1" : "_g0") + (has_shexp ? "_sx1" : "_sx0") + "_sd" +
      std::to_string(sw_dt) + (sw_grouped ? "_sg1" : "_sg0") + "_a" +
      std::to_string(act) + "_nx" + std::to_string(nx) +
      (glu_grp ? "_gr1" : "_gr0");
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  Pi8MoeGluParams p{T, N, K, k_slots, sgeom.G, sgeom.gs, sw_G, sw_gs, nt};
  auto& ce = mx::metal::get_command_encoder(s);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(x, 0);
  ce.set_input_array(wg, 1);
  ce.set_input_array(sg, 2);
  ce.set_input_array(wu, 3);
  ce.set_input_array(su, 4);
  ce.set_input_array(idx, 5);
  ce.set_output_array(out, 6);
  ce.set_bytes(p, 7);
  if (has_shexp) {
    ce.set_input_array(*swg, 8);
    ce.set_input_array(*ssg, 9);
    ce.set_input_array(*swu, 10);
    ce.set_input_array(*ssu, 11);
  }
  const int rows_per_tg = 64 / nx;
  const int total_tiles = (N + rows_per_tg - 1) / rows_per_tg;
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((total_tiles + nt - 1) / nt),
          static_cast<size_t>(total_slots),
          static_cast<size_t>(T)),
      MTL::Size(32, 2, 1));
}
#else
void KQuantPlanarInt8MoeGlu::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_moe_glu_gather] requires a Metal build.");
}
#endif

// ===========================================================================
// 4. KQuantPlanarInt8GatherMix
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8GatherMix::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {{inputs[0].shape(0), inputs[1].shape(1)}};
}

void KQuantPlanarInt8GatherMix::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& h = inputs[0];
  const auto& wd = inputs[1];
  const auto& sd = inputs[2];
  const auto& idx = inputs[3];
  const auto& scores = inputs[4];
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int T = h.shape(0);
  const int h_slots = h.shape(1);
  const int K = h.shape(2);
  const int N = wd.shape(1);
  const int k_slots = idx.shape(1);
  const int score_stride = scores.shape(1);
  const int G = sd.ndim() == 3 ? sd.shape(2) : 1;
  const int gs = K / G;

  const bool has_shexp = has_shexp_;
  const bool has_shexp_pre = has_shexp_pre_;
  std::optional<mx::array> swd, ssd, sp;
  int sw_G = 1;
  int sw_gs = K;
  size_t next = 5;
  if (has_shexp) {
    swd = inputs[next++];
    ssd = inputs[next++];
    sw_G = ssd->ndim() == 2 ? ssd->shape(1) : 1;
    sw_gs = K / sw_G;
  }
  if (has_shexp_pre) {
    sp = inputs[next++];
  }

  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& inp : inputs) {
    enc.set_input_array(inp);
  }
  enc.set_output_array(out);
  enc.dispatch([h,
                wd,
                sd,
                idx,
                scores,
                swd,
                ssd,
                sp,
                out,
                T,
                h_slots,
                K,
                N,
                k_slots,
                score_stride,
                G,
                gs,
                sw_G,
                sw_gs,
                has_shexp,
                has_shexp_pre]() mutable {
    std::vector<float> hv(K);
    for (int t = 0; t < T; ++t) {
      std::vector<float> acc(N, 0.0f);
      for (int s = 0; s < k_slots; ++s) {
        const uint32_t e = read_u32_elem(idx, int64_t(t) * k_slots + s);
        const float sc = read_float_elem(scores, int64_t(t) * score_stride + s);
        const int64_t h_base = (int64_t(t) * h_slots + s) * K;
        for (int c = 0; c < K; ++c) {
          hv[c] = read_float_elem(h, h_base + c);
        }
        for (int n = 0; n < N; ++n) {
          const int64_t w_row = int64_t(e) * N + n;
          float dot = 0.0f;
          if (G == 1) {
            for (int c = 0; c < K; ++c) {
              dot +=
                  hv[c] * static_cast<float>(read_i8_elem(wd, w_row * K + c));
            }
            dot *= read_float_elem(sd, w_row);
          } else {
            for (int g = 0; g < G; ++g) {
              float dg = 0.0f;
              const int c0 = g * gs;
              for (int c = 0; c < gs; ++c) {
                dg += hv[c0 + c] *
                    static_cast<float>(read_i8_elem(wd, w_row * K + c0 + c));
              }
              dot += dg * read_float_elem(sd, w_row * G + g);
            }
          }
          acc[n] += dot * sc;
        }
      }
      if (has_shexp) {
        const float sc = score_stride > k_slots
            ? read_float_elem(scores, int64_t(t) * score_stride + k_slots)
            : 1.0f;
        const int64_t h_base = (int64_t(t) * h_slots + k_slots) * K;
        for (int c = 0; c < K; ++c) {
          hv[c] = read_float_elem(h, h_base + c);
        }
        for (int n = 0; n < N; ++n) {
          float dot = 0.0f;
          if (sw_G == 1) {
            for (int c = 0; c < K; ++c) {
              dot += hv[c] *
                  static_cast<float>(read_i8_elem(*swd, int64_t(n) * K + c));
            }
            dot *= read_float_elem(*ssd, n);
          } else {
            for (int g = 0; g < sw_G; ++g) {
              float dg = 0.0f;
              const int c0 = g * sw_gs;
              for (int c = 0; c < sw_gs; ++c) {
                dg += hv[c0 + c] *
                    static_cast<float>(
                          read_i8_elem(*swd, int64_t(n) * K + c0 + c));
              }
              dot += dg * read_float_elem(*ssd, int64_t(n) * sw_G + g);
            }
          }
          acc[n] += dot * sc;
        }
      }
      for (int n = 0; n < N; ++n) {
        float v = acc[n];
        if (has_shexp_pre) {
          v += read_float_elem(*sp, int64_t(t) * N + n);
        }
        write_float_elem(out, int64_t(t) * N + n, v);
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8GatherMix::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const mx::array h =
      kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_qmv_mix h", 16);
  const mx::array wd =
      kq_x_aligned_gpu(inputs[1], s, "planar_int8_gather_qmv_mix w_down", 16);
  const mx::array sd = kq_row_major_gpu(inputs[2], s);
  const mx::array idx = kq_row_major_gpu(inputs[3], s);
  const mx::array scores = kq_row_major_gpu(inputs[4], s);

  const int T = h.shape(0);
  const int h_slots = h.shape(1);
  const int K = h.shape(2);
  const int N = wd.shape(1);
  const int k_slots = idx.shape(1);
  const int score_stride = scores.shape(1);
  const ScaleGeom sgeom = check_scale_geom(
      wd, sd, true, "[mlx_kquant.planar_int8_gather_qmv_mix] ", "s_down");

  int ws_dt = sgeom.dtype_id;
  bool grouped = sgeom.grouped;
  bool has_shexp = has_shexp_;
  bool has_shexp_pre = has_shexp_pre_;
  int sw_dt = 0;
  bool sw_grouped = false;
  int sw_G = 1;
  int sw_gs = K;

  std::optional<mx::array> swd, ssd, sp;
  size_t next = 5;
  if (has_shexp) {
    swd = kq_x_aligned_gpu(
        inputs[next++], s, "planar_int8_gather_qmv_mix sw_down", 16);
    ssd = kq_row_major_gpu(inputs[next++], s);
    const ScaleGeom swgeom = check_scale_geom(
        *swd,
        *ssd,
        true,
        "[mlx_kquant.planar_int8_gather_qmv_mix] ",
        "ss_down");
    sw_dt = swgeom.dtype_id;
    sw_grouped = swgeom.grouped;
    sw_G = swgeom.G;
    sw_gs = swgeom.gs;
  }
  if (has_shexp_pre) {
    sp = kq_row_major_gpu(inputs[next++], s);
  }

  const int nt = std::max(1, kq_env_lever_from("KQ_PI8_DN_NT", 1, 1));
  Pi8MixParams p{
      T,
      N,
      K,
      k_slots,
      h_slots,
      score_stride,
      sgeom.G,
      sgeom.gs,
      sw_G,
      sw_gs,
      nt};
  auto& ce = mx::metal::get_command_encoder(s);

  // Grouped expert-deduped down for T = 5..64 shares each active expert weight
  // load across tokens hitting the same expert (16-way dedup chunks).
  const int grp_min_t = kq_env_lever_from("KQ_PI8_GRP_MIN_T", 5, 2);
  if (T >= grp_min_t && T <= 64) {
    const int part_slots = k_slots + (has_shexp ? 1 : 0);
    mx::array part({T, part_slots, N}, mx::float32, nullptr, {});
    part.set_data(mx::allocator::malloc(part.nbytes()));
    ce.add_temporary(part);

    int nx = 8;
    const int nx_env = kq_env_lever_from("KQ_PI8_DN_NX", 0, 0);
    if (nx_env == 4 || nx_env == 8 || nx_env == 16 || nx_env == 32) {
      nx = nx_env;
    }
    const std::string gkname =
        "kq_pi8_gather_qmv_grp_" + kq_type_string(h.dtype());
    mx::metal::MTLFCList gfc = {
        {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
        {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
        {&has_shexp, MTL::DataType::DataTypeBool, kFcHasShexp},
        {&sw_dt, MTL::DataType::DataTypeInt, kFcSwDtype},
        {&sw_grouped, MTL::DataType::DataTypeBool, kFcSwGrouped},
        {&nx, MTL::DataType::DataTypeInt, kFcNx}};
    const std::string ghname = gkname + "_wd" + std::to_string(ws_dt) +
        (grouped ? "_g1" : "_g0") + (has_shexp ? "_sx1" : "_sx0") + "_sd" +
        std::to_string(sw_dt) + (sw_grouped ? "_sg1" : "_sg0") + "_nx" +
        std::to_string(nx);
    auto gkernel = kq_get_kernel(d, gkname, ghname, gfc);

    ce.set_compute_pipeline_state(gkernel);
    ce.set_input_array(h, 0);
    ce.set_input_array(wd, 1);
    ce.set_input_array(sd, 2);
    ce.set_input_array(idx, 3);
    ce.set_output_array(part, 4);
    ce.set_bytes(p, 5);
    if (has_shexp) {
      ce.set_input_array(*swd, 6);
      ce.set_input_array(*ssd, 7);
    }
    const int rows_per_tg = 64 / nx;
    const int total_tiles = (N + rows_per_tg - 1) / rows_per_tg;
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>((total_tiles + nt - 1) / nt),
            static_cast<size_t>(part_slots),
            static_cast<size_t>(T)),
        MTL::Size(32, 2, 1));

    const std::string skname =
        "kq_pi8_mix_grp_sum_" + kq_type_string(h.dtype());
    mx::metal::MTLFCList sfc = {
        {&has_shexp, MTL::DataType::DataTypeBool, kFcHasShexp},
        {&has_shexp_pre, MTL::DataType::DataTypeBool, kFcHasShexpPre}};
    const std::string shname = skname + (has_shexp ? "_sx1" : "_sx0") +
        (has_shexp_pre ? "_sp1" : "_sp0");
    auto skernel = kq_get_kernel(d, skname, shname, sfc);

    ce.set_compute_pipeline_state(skernel);
    ce.set_input_array(part, 0);
    ce.set_input_array(scores, 1);
    ce.set_output_array(out, 2);
    ce.set_bytes(p, 3);
    if (has_shexp_pre) {
      ce.set_input_array(*sp, 4);
    }
    const int n4 = (N + 3) / 4;
    const int max_t = std::min(
        256, static_cast<int>(skernel->maxTotalThreadsPerThreadgroup()));
    ce.dispatch_threads(
        MTL::Size(static_cast<size_t>(n4), 1, static_cast<size_t>(T)),
        MTL::Size(static_cast<size_t>(std::min(n4, max_t)), 1, 1));
    return;
  }

  // nx=32 -> fine (2 rows/TG, 32 lanes/row); nx=8 -> coarse (8 rows/TG,
  // 4 rows/SG sharing h loads, matching kq_q8_0_gather_qmv_mix).
  const int64_t coarse_tgs = static_cast<int64_t>((N + 7) / 8) * T;
  int nx = coarse_tgs < 512 ? 32 : 8;
  const std::string kname =
      "kq_pi8_gather_qmv_mix_" + kq_type_string(h.dtype());
  mx::metal::MTLFCList fc = {
      {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
      {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
      {&has_shexp, MTL::DataType::DataTypeBool, kFcHasShexp},
      {&sw_dt, MTL::DataType::DataTypeInt, kFcSwDtype},
      {&sw_grouped, MTL::DataType::DataTypeBool, kFcSwGrouped},
      {&has_shexp_pre, MTL::DataType::DataTypeBool, kFcHasShexpPre},
      {&nx, MTL::DataType::DataTypeInt, kFcNx}};
  const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
      (grouped ? "_g1" : "_g0") + (has_shexp ? "_sx1" : "_sx0") + "_sd" +
      std::to_string(sw_dt) + (sw_grouped ? "_sg1" : "_sg0") +
      (has_shexp_pre ? "_sp1" : "_sp0") + "_nx" + std::to_string(nx);
  auto kernel = kq_get_kernel(d, kname, hname, fc);

  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(h, 0);
  ce.set_input_array(wd, 1);
  ce.set_input_array(sd, 2);
  ce.set_input_array(idx, 3);
  ce.set_input_array(scores, 4);
  ce.set_output_array(out, 5);
  ce.set_bytes(p, 6);
  if (has_shexp) {
    ce.set_input_array(*swd, 7);
    ce.set_input_array(*ssd, 8);
  }
  if (has_shexp_pre) {
    ce.set_input_array(*sp, 9);
  }
  const int rows_per_tg = (nx == 8) ? 8 : (64 / nx);
  ce.dispatch_threadgroups(
      MTL::Size(
          static_cast<size_t>((N + rows_per_tg - 1) / rows_per_tg),
          static_cast<size_t>(T),
          1),
      MTL::Size(32, 2, 1));
}
#else
void KQuantPlanarInt8GatherMix::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_gather_qmv_mix] requires a Metal build.");
}
#endif

// ===========================================================================
// 5. KQuantPlanarInt8GatherSeg
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8GatherSeg::output_shapes(
    const std::vector<mx::array>& inputs) {
  const int rows = inputs[0].shape(0);
  const int w_idx = has_x8_ ? 2 : 1;
  return {{rows, inputs[w_idx].shape(1)}};
}

void KQuantPlanarInt8GatherSeg::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const bool has_x8 = has_x8_;
  const auto& x = inputs[0];
  const mx::array xs = has_x8 ? inputs[1] : inputs[0];
  const auto& w8 = inputs[has_x8 ? 2 : 1];
  const auto& ws = inputs[has_x8 ? 3 : 2];
  const auto& map = inputs[has_x8 ? 4 : 3];
  const auto& counts = inputs[has_x8 ? 5 : 4];

  const int N = w8.shape(1);
  const int K = w8.shape(2);
  const int G = ws.ndim() == 3 ? ws.shape(2) : 1;
  const int gs = K / G;

  const int rows = x.shape(0);
  const int E = w8.shape(0);
  const int max_tiles = map.shape(0);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& inp : inputs) {
    enc.set_input_array(inp);
  }
  enc.set_output_array(out);
  enc.dispatch([x,
                xs,
                w8,
                ws,
                map,
                counts,
                out,
                rows,
                E,
                max_tiles,
                N,
                K,
                G,
                gs,
                has_x8]() mutable {
    const uint32_t n_tiles =
        std::min(read_u32_elem(counts, 0), static_cast<uint32_t>(max_tiles));
    std::vector<float> xv(K);
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
      const uint32_t e = read_u32_elem(map, int64_t(ti) * 3);
      const int row0 =
          static_cast<int>(read_u32_elem(map, int64_t(ti) * 3 + 1));
      const int raw_rows =
          static_cast<int>(read_u32_elem(map, int64_t(ti) * 3 + 2));
      if (e >= static_cast<uint32_t>(E) || row0 < 0 || row0 >= rows ||
          raw_rows <= 0) {
        continue;
      }
      const int num_rows = std::min(raw_rows, rows - row0);
      for (int r = 0; r < num_rows; ++r) {
        const int row = row0 + r;
        if (!has_x8) {
          for (int k = 0; k < K; ++k) {
            xv[k] = read_float_elem(x, int64_t(row) * K + k);
          }
          for (int n = 0; n < N; ++n) {
            const int64_t w_row = int64_t(e) * N + n;
            float acc = 0.0f;
            if (G == 1) {
              for (int k = 0; k < K; ++k) {
                acc +=
                    xv[k] * static_cast<float>(read_i8_elem(w8, w_row * K + k));
              }
              acc *= read_float_elem(ws, w_row);
            } else {
              for (int g = 0; g < G; ++g) {
                float dg = 0.0f;
                const int k0 = g * gs;
                for (int k = 0; k < gs; ++k) {
                  dg += xv[k0 + k] *
                      static_cast<float>(read_i8_elem(w8, w_row * K + k0 + k));
                }
                acc += dg * read_float_elem(ws, w_row * G + g);
              }
            }
            write_float_elem(out, int64_t(row) * N + n, acc);
          }
        } else {
          for (int n = 0; n < N; ++n) {
            const int64_t w_row = int64_t(e) * N + n;
            float acc = 0.0f;
            if (G == 1) {
              int64_t isum = 0;
              for (int k = 0; k < K; ++k) {
                isum += static_cast<int64_t>(
                            read_i8_elem(x, int64_t(row) * K + k)) *
                    static_cast<int64_t>(read_i8_elem(w8, w_row * K + k));
              }
              acc = static_cast<float>(isum) * read_float_elem(xs, row) *
                  read_float_elem(ws, w_row);
            } else {
              for (int g = 0; g < G; ++g) {
                int32_t isum = 0;
                const int k0 = g * gs;
                for (int k = 0; k < gs; ++k) {
                  isum += static_cast<int32_t>(
                              read_i8_elem(x, int64_t(row) * K + k0 + k)) *
                      static_cast<int32_t>(
                              read_i8_elem(w8, w_row * K + k0 + k));
                }
                acc += static_cast<float>(isum) *
                    read_float_elem(xs, int64_t(row) * G + g) *
                    read_float_elem(ws, w_row * G + g);
              }
            }
            write_float_elem(out, int64_t(row) * N + n, acc);
          }
        }
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8GatherSeg::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int w_idx = has_x8_ ? 2 : 1;
  const mx::array w8 =
      kq_x_aligned_gpu(inputs[w_idx], s, "planar_int8_gather_seg w8", 16);
  const mx::array ws = kq_row_major_gpu(inputs[w_idx + 1], s);
  const mx::array map = kq_row_major_gpu(inputs[w_idx + 2], s);
  const mx::array counts = kq_row_major_gpu(inputs[w_idx + 3], s);

  const int rows = inputs[0].shape(0);
  const int N = w8.shape(1);
  const int K = w8.shape(2);
  const int max_tiles = map.shape(0);
  const ScaleGeom sg = check_scale_geom(
      w8, ws, true, "[mlx_kquant.planar_int8_gather_seg] ", "w_scales");
  auto& ce = mx::metal::get_command_encoder(s);

  const bool use_nax = kq_pi8_use_nax();
  const bool half_out =
      out.dtype() == mx::bfloat16 || out.dtype() == mx::float16;
  const bool can_w8a8 = sg.grouped || K <= kMaxGroupLen;
  const bool want_w8a8 = can_w8a8 &&
      (has_x8_ || mode_ == 1 ||
       (mode_ == 0 &&
        (!half_out || (rows >= 4096 && (rows >= 8192 || K >= 1024)))));

  // ALU fallback for non-NAX GPUs, float32 outputs when W8A8 is declined
  // (NAX W8A16 segmented kernels are instantiated for half dtypes only), or
  // pre-quantized int8 inputs when W8A8 is declined (e.g. ungrouped K > max).
  if (!use_nax || (!want_w8a8 && (!half_out || has_x8_))) {
    mx::array x = inputs[0];
    if (has_x8_) {
      const mx::array q8 =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg x8", 4);
      const mx::array qs = kq_row_major_gpu(inputs[1], s);
      x = encode_dequant_q8_tmp(q8, qs, rows, K, sg, out.dtype(), d, ce);
    } else {
      x = kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg x", 16);
    }
    dispatch_pi8_seg_alu(
        x, w8, ws, map, counts, out, N, K, max_tiles, sg, d, ce);
    return;
  }

  if (want_w8a8) {
    mx::array x8 = inputs[0];
    mx::array xs = has_x8_ ? inputs[1] : inputs[0];
    if (has_x8_) {
      x8 = kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg x8", 16);
      xs = kq_row_major_gpu(inputs[1], s);
    } else {
      const mx::array x =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg x", 16);
      auto qpair = encode_quantize_rows_tmp(x, rows, K, sg.G, sg.gs, d, ce);
      x8 = qpair.first;
      xs = qpair.second;
    }
    dispatch_pi8_seg_w8a8(
        x8,
        xs,
        w8,
        ws,
        map,
        counts,
        out,
        N,
        K,
        max_tiles,
        tile_rows_,
        sg,
        d,
        ce);
    return;
  }

  // NAX W8A16 segmented MoE.
  const mx::array x =
      kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg x", 16);
  dispatch_pi8_seg_w8a16(
      x, w8, ws, map, counts, out, N, K, max_tiles, tile_rows_, sg, d, ce);
}
#else
void KQuantPlanarInt8GatherSeg::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_gather_seg] requires a Metal build.");
}
#endif

// ===========================================================================
// 6. KQuantPlanarInt8GluMatmul
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8GluMatmul::output_shapes(
    const std::vector<mx::array>& inputs) {
  const int w_idx = has_x8_ ? 2 : 1;
  return {replace_last_dim(inputs[0].shape(), inputs[w_idx].shape(0))};
}

void KQuantPlanarInt8GluMatmul::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const bool has_x8 = has_x8_;
  const int act = activation_;
  const auto& x = inputs[0];
  const mx::array xs = has_x8 ? inputs[1] : inputs[0];
  const auto& wg = inputs[has_x8 ? 2 : 1];
  const auto& sg = inputs[has_x8 ? 3 : 2];
  const auto& wu = inputs[has_x8 ? 4 : 3];
  const auto& su = inputs[has_x8 ? 5 : 4];
  const int N = wg.shape(0);
  const int K = wg.shape(1);
  const int64_t M = static_cast<int64_t>(x.size()) / K;
  const int G = sg.ndim() == 2 ? sg.shape(1) : 1;
  const int gs = K / G;

  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& inp : inputs) {
    enc.set_input_array(inp);
  }
  enc.set_output_array(out);
  enc.dispatch(
      [x, xs, wg, sg, wu, su, out, M, N, K, G, gs, has_x8, act]() mutable {
        std::vector<float> xv(K);
        for (int64_t m = 0; m < M; ++m) {
          if (!has_x8) {
            for (int k = 0; k < K; ++k) {
              xv[k] = read_float_elem(x, m * K + k);
            }
          }
          for (int n = 0; n < N; ++n) {
            float gv = 0.0f;
            float uv = 0.0f;
            if (!has_x8) {
              if (G == 1) {
                for (int k = 0; k < K; ++k) {
                  const int64_t off = int64_t(n) * K + k;
                  gv += xv[k] * static_cast<float>(read_i8_elem(wg, off));
                  uv += xv[k] * static_cast<float>(read_i8_elem(wu, off));
                }
                gv *= read_float_elem(sg, n);
                uv *= read_float_elem(su, n);
              } else {
                for (int g = 0; g < G; ++g) {
                  float dg = 0.0f;
                  float du = 0.0f;
                  const int k0 = g * gs;
                  for (int k = 0; k < gs; ++k) {
                    const int64_t off = int64_t(n) * K + k0 + k;
                    dg +=
                        xv[k0 + k] * static_cast<float>(read_i8_elem(wg, off));
                    du +=
                        xv[k0 + k] * static_cast<float>(read_i8_elem(wu, off));
                  }
                  gv += dg * read_float_elem(sg, int64_t(n) * G + g);
                  uv += du * read_float_elem(su, int64_t(n) * G + g);
                }
              }
            } else if (G == 1) {
              int64_t ig = 0;
              int64_t iu = 0;
              for (int k = 0; k < K; ++k) {
                const int64_t xq =
                    static_cast<int64_t>(read_i8_elem(x, m * K + k));
                const int64_t off = int64_t(n) * K + k;
                ig += xq * static_cast<int64_t>(read_i8_elem(wg, off));
                iu += xq * static_cast<int64_t>(read_i8_elem(wu, off));
              }
              const float sx = read_float_elem(xs, m);
              gv = static_cast<float>(ig) * sx * read_float_elem(sg, n);
              uv = static_cast<float>(iu) * sx * read_float_elem(su, n);
            } else {
              for (int g = 0; g < G; ++g) {
                int32_t ig = 0;
                int32_t iu = 0;
                const int k0 = g * gs;
                for (int k = 0; k < gs; ++k) {
                  const int32_t xq =
                      static_cast<int32_t>(read_i8_elem(x, m * K + k0 + k));
                  const int64_t off = int64_t(n) * K + k0 + k;
                  ig += xq * static_cast<int32_t>(read_i8_elem(wg, off));
                  iu += xq * static_cast<int32_t>(read_i8_elem(wu, off));
                }
                const float sx = read_float_elem(xs, m * G + g);
                gv += static_cast<float>(ig) * sx *
                    read_float_elem(sg, int64_t(n) * G + g);
                uv += static_cast<float>(iu) * sx *
                    read_float_elem(su, int64_t(n) * G + g);
              }
            }
            write_float_elem(out, m * N + n, cpu_act_glu(gv, uv, act));
          }
        }
      });
}

#ifdef _METAL_
void KQuantPlanarInt8GluMatmul::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int w_idx = has_x8_ ? 2 : 1;
  const mx::array wg =
      kq_x_aligned_gpu(inputs[w_idx], s, "planar_int8_glu_matmul w_gate", 16);
  const mx::array sg_arr = kq_row_major_gpu(inputs[w_idx + 1], s);
  const mx::array wu =
      kq_x_aligned_gpu(inputs[w_idx + 2], s, "planar_int8_glu_matmul w_up", 16);
  const mx::array su_arr = kq_row_major_gpu(inputs[w_idx + 3], s);

  const int N = wg.shape(0);
  const int K = wg.shape(1);
  const int M = static_cast<int>(inputs[0].size() / K);
  const ScaleGeom sgeom = check_scale_geom(
      wg, sg_arr, true, "[mlx_kquant.planar_int8_glu_matmul] ", "s_gate");
  auto& ce = mx::metal::get_command_encoder(s);

  const bool use_nax = kq_pi8_use_nax();
  const bool half_out =
      out.dtype() == mx::bfloat16 || out.dtype() == mx::float16;
  const bool can_w8a8 = sgeom.grouped || K <= kMaxGroupLen;
  const int glu_rows_max_m = N <= 1024 ? 128 : 64;
  const bool want_w8a8 = use_nax && can_w8a8 &&
      ((has_x8_ && (mode_ == 0 || mode_ == 1)) || mode_ == 1 ||
       (mode_ == 0 && (M > glu_rows_max_m || (!half_out && M > 16))));

  // Small-M fused NAX W8A16 gate + up + GLU (no activation quant pass,
  // BN=32 + split-K for full GPU occupancy on narrow N such as shared experts).
  if (use_nax && half_out && !has_x8_ && !want_w8a8 && M >= 2 && M <= 128 &&
      (mode_ == 0 || mode_ == 2)) {
    const mx::array x =
        kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x", 16);
    const std::string kname =
        "kq_pi8_glu_rows_nax_" + kq_type_string(x.dtype());
    int ws_dt = sgeom.dtype_id;
    bool grouped = sgeom.grouped;
    int act = activation_;
    int rows_bm = M <= 8 ? 8 : 16;
    const int tiles_m = (M + rows_bm - 1) / rows_bm;
    const int tiles_n = (N + 31) / 32;
    const int target_sgs = std::max(40, gpu_core_count()) * 12;
    int nsg = 4;
    while (nsg < 16 && tiles_m * tiles_n * nsg < target_sgs &&
           (grouped ? (sgeom.G >= nsg * 2) : (K / 32 >= nsg * 2))) {
      nsg *= 2;
    }
    auto get_glu_rows_kernel = [&](int n_sg) {
      mx::metal::MTLFCList fc = {
          {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
          {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
          {&act, MTL::DataType::DataTypeInt, kFcAct},
          {&n_sg, MTL::DataType::DataTypeInt, kFcRowsNsg},
          {&rows_bm, MTL::DataType::DataTypeInt, kFcRowsBm}};
      const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
          (grouped ? "_g1" : "_g0") + "_a" + std::to_string(act) + "_s" +
          std::to_string(n_sg) + "_r" + std::to_string(rows_bm);
      return kq_get_kernel(d, kname, hname, fc);
    };
    auto kernel = get_glu_rows_kernel(nsg);
    const int max_nsg = std::max(
        1, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()) / 32);
    if (nsg > max_nsg) {
      int clamped = 1;
      while (clamped * 2 <= max_nsg) {
        clamped *= 2;
      }
      nsg = clamped;
      kernel = get_glu_rows_kernel(nsg);
    }
    Pi8MMParams p{M, N, K, sgeom.G, sgeom.gs, tiles_m};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(x, 0);
    ce.set_input_array(wg, 1);
    ce.set_input_array(sg_arr, 2);
    ce.set_input_array(wu, 3);
    ce.set_input_array(su_arr, 4);
    ce.set_output_array(out, 5);
    ce.set_bytes(p, 6);
    ce.set_threadgroup_memory_length(
        static_cast<size_t>(nsg) * 256 * sizeof(float), 0);
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>(tiles_n), static_cast<size_t>(tiles_m), 1),
        MTL::Size(32, static_cast<size_t>(nsg), 1));
    return;
  }

  // Fast path: per-channel (G == 1) fused NAX W8A8 gate + up + GLU.
  if (want_w8a8 && !sgeom.grouped) {
    mx::array q8 = inputs[0];
    mx::array qs = has_x8_ ? inputs[1] : inputs[0];
    if (has_x8_) {
      q8 = kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x8", 16);
      qs = kq_row_major_gpu(inputs[1], s);
    } else {
      const mx::array x =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x", 16);
      auto qpair = encode_quantize_rows_tmp(x, M, K, 1, K, d, ce);
      q8 = qpair.first;
      qs = qpair.second;
    }
    const bool use_64 = N <= 512 || (N <= 1024 && M <= 1024);
    const int bm = 64;
    const int bn = use_64 ? 64 : 128;
    const int nsg = use_64 ? 4 : 8;
    const std::string tile = use_64 ? "64x64" : "64x128";
    const std::string kname =
        "kq_pi8_gemm_glu_w8a8_nax_" + tile + "_" + kq_type_string(out.dtype());
    int ws_dt = sgeom.dtype_id;
    int fc_k = K;
    bool align_n = N % bn == 0;
    int act = activation_;
    mx::metal::MTLFCList fc = {
        {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
        {&fc_k, MTL::DataType::DataTypeInt, kFcK},
        {&align_n, MTL::DataType::DataTypeBool, kFcAlignN},
        {&act, MTL::DataType::DataTypeInt, kFcAct}};
    const std::string hname = kname + "_wd" + std::to_string(ws_dt) + "_k" +
        std::to_string(fc_k) + (align_n ? "_an1" : "_an0") + "_a" +
        std::to_string(act);
    auto kernel = kq_get_kernel(d, kname, hname, fc);

    const int tiles_m = (M + bm - 1) / bm;
    const int tiles_n = (N + bn - 1) / bn;
    Pi8MMParams p{M, N, K, 1, K, tiles_m};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q8, 0);
    ce.set_input_array(wg, 1);
    ce.set_input_array(wu, 2);
    ce.set_input_array(qs, 3);
    ce.set_input_array(sg_arr, 4);
    ce.set_input_array(su_arr, 5);
    ce.set_output_array(out, 6);
    ce.set_bytes(p, 7);
    const int gy = (tiles_m + (1 << kSwizzle) - 1) >> kSwizzle;
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>(tiles_n << kSwizzle),
            static_cast<size_t>(gy),
            1),
        MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
    return;
  }

  // Fallback: compute gate and up into temporaries, then fuse GLU elementwise.
  mx::array g_tmp(out.shape(), out.dtype(), nullptr, {});
  mx::array u_tmp(out.shape(), out.dtype(), nullptr, {});
  g_tmp.set_data(mx::allocator::malloc(g_tmp.nbytes()));
  u_tmp.set_data(mx::allocator::malloc(u_tmp.nbytes()));
  ce.add_temporary(g_tmp);
  ce.add_temporary(u_tmp);

  if (want_w8a8) {
    mx::array q8 = inputs[0];
    mx::array qs = has_x8_ ? inputs[1] : inputs[0];
    if (has_x8_) {
      q8 = kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x8", 16);
      qs = kq_row_major_gpu(inputs[1], s);
    } else {
      const mx::array x =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x", 16);
      auto qpair = encode_quantize_rows_tmp(x, M, K, sgeom.G, sgeom.gs, d, ce);
      q8 = qpair.first;
      qs = qpair.second;
    }
    dispatch_pi8_gemm_w8a8(q8, qs, wg, sg_arr, g_tmp, M, N, K, sgeom, d, ce);
    dispatch_pi8_gemm_w8a8(q8, qs, wu, su_arr, u_tmp, M, N, K, sgeom, d, ce);
  } else {
    mx::array xf = inputs[0];
    if (has_x8_) {
      const mx::array q8 =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x8", 4);
      const mx::array qs = kq_row_major_gpu(inputs[1], s);
      xf = encode_dequant_q8_tmp(q8, qs, M, K, sgeom, out.dtype(), d, ce);
    } else {
      xf = kq_x_aligned_gpu(inputs[0], s, "planar_int8_glu_matmul x", 16);
    }
    dispatch_pi8_dense_non_w8a8(
        xf, wg, sg_arr, g_tmp, M, N, K, sgeom, mode_, use_nax, d, ce);
    dispatch_pi8_dense_non_w8a8(
        xf, wu, su_arr, u_tmp, M, N, K, sgeom, mode_, use_nax, d, ce);
  }
  encode_act_glu_elem(g_tmp, u_tmp, out, activation_, d, ce);
}
#else
void KQuantPlanarInt8GluMatmul::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_glu_matmul] requires a Metal build.");
}
#endif

// ===========================================================================
// 7. KQuantPlanarInt8GatherSegGlu
// ===========================================================================

std::vector<mx::Shape> KQuantPlanarInt8GatherSegGlu::output_shapes(
    const std::vector<mx::array>& inputs) {
  const int rows = has_x_rows_ ? inputs.back().shape(0) : inputs[0].shape(0);
  const int w_idx = has_x8_ ? 2 : 1;
  return {{rows, inputs[w_idx].shape(1)}};
}

void KQuantPlanarInt8GatherSegGlu::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const bool has_x8 = has_x8_;
  const bool has_x_rows = has_x_rows_;
  const int act = activation_;
  const auto& x = inputs[0];
  const mx::array xs = has_x8 ? inputs[1] : inputs[0];
  const int w_idx = has_x8 ? 2 : 1;
  const auto& wg = inputs[w_idx];
  const auto& sg = inputs[w_idx + 1];
  const auto& wu = inputs[w_idx + 2];
  const auto& su = inputs[w_idx + 3];
  const auto& map = inputs[w_idx + 4];
  const auto& counts = inputs[w_idx + 5];
  const mx::array x_rows = has_x_rows ? inputs[w_idx + 6] : counts;

  const int E = wg.shape(0);
  const int N = wg.shape(1);
  const int K = wg.shape(2);
  const int G = sg.ndim() == 3 ? sg.shape(2) : 1;
  const int gs = K / G;
  const int in_rows = x.shape(0);
  const int out_rows = out.shape(0);
  if (has_x_rows && in_rows <= 0) {
    throw std::invalid_argument(
        "[mlx_kquant.planar_int8_gather_seg_glu] x_rows is non-empty but "
        "source rows are empty.");
  }
  const int max_tiles = map.shape(0);

  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& inp : inputs) {
    enc.set_input_array(inp);
  }
  enc.set_output_array(out);
  enc.dispatch([x,
                xs,
                wg,
                sg,
                wu,
                su,
                map,
                counts,
                x_rows,
                out,
                in_rows,
                out_rows,
                E,
                max_tiles,
                N,
                K,
                G,
                gs,
                has_x8,
                has_x_rows,
                act]() mutable {
    const uint32_t n_tiles =
        std::min(read_u32_elem(counts, 0), static_cast<uint32_t>(max_tiles));
    std::vector<float> xv(K);
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
      const uint32_t e = read_u32_elem(map, int64_t(ti) * 3);
      const int row0 =
          static_cast<int>(read_u32_elem(map, int64_t(ti) * 3 + 1));
      const int raw_rows =
          static_cast<int>(read_u32_elem(map, int64_t(ti) * 3 + 2));
      if (e >= static_cast<uint32_t>(E) || row0 < 0 || row0 >= out_rows ||
          raw_rows <= 0) {
        continue;
      }
      const int num_rows = std::min(raw_rows, out_rows - row0);
      for (int r = 0; r < num_rows; ++r) {
        const int row = row0 + r;
        const int src = has_x_rows ? static_cast<int>(std::min(
                                         read_u32_elem(x_rows, row),
                                         static_cast<uint32_t>(in_rows - 1)))
                                   : row;
        if (!has_x8) {
          for (int k = 0; k < K; ++k) {
            xv[k] = read_float_elem(x, int64_t(src) * K + k);
          }
          for (int n = 0; n < N; ++n) {
            const int64_t w_row = int64_t(e) * N + n;
            float gv = 0.0f;
            float uv = 0.0f;
            if (G == 1) {
              for (int k = 0; k < K; ++k) {
                const int64_t off = w_row * K + k;
                gv += xv[k] * static_cast<float>(read_i8_elem(wg, off));
                uv += xv[k] * static_cast<float>(read_i8_elem(wu, off));
              }
              gv *= read_float_elem(sg, w_row);
              uv *= read_float_elem(su, w_row);
            } else {
              for (int g = 0; g < G; ++g) {
                float dg = 0.0f;
                float du = 0.0f;
                const int k0 = g * gs;
                for (int k = 0; k < gs; ++k) {
                  const int64_t off = w_row * K + k0 + k;
                  dg += xv[k0 + k] * static_cast<float>(read_i8_elem(wg, off));
                  du += xv[k0 + k] * static_cast<float>(read_i8_elem(wu, off));
                }
                gv += dg * read_float_elem(sg, w_row * G + g);
                uv += du * read_float_elem(su, w_row * G + g);
              }
            }
            write_float_elem(
                out, int64_t(row) * N + n, cpu_act_glu(gv, uv, act));
          }
        } else {
          for (int n = 0; n < N; ++n) {
            const int64_t w_row = int64_t(e) * N + n;
            float gv = 0.0f;
            float uv = 0.0f;
            if (G == 1) {
              int64_t ig = 0;
              int64_t iu = 0;
              for (int k = 0; k < K; ++k) {
                const int64_t xq =
                    static_cast<int64_t>(read_i8_elem(x, int64_t(src) * K + k));
                const int64_t off = w_row * K + k;
                ig += xq * static_cast<int64_t>(read_i8_elem(wg, off));
                iu += xq * static_cast<int64_t>(read_i8_elem(wu, off));
              }
              const float sx = read_float_elem(xs, src);
              gv = static_cast<float>(ig) * sx * read_float_elem(sg, w_row);
              uv = static_cast<float>(iu) * sx * read_float_elem(su, w_row);
            } else {
              for (int g = 0; g < G; ++g) {
                int32_t ig = 0;
                int32_t iu = 0;
                const int k0 = g * gs;
                for (int k = 0; k < gs; ++k) {
                  const int32_t xq = static_cast<int32_t>(
                      read_i8_elem(x, int64_t(src) * K + k0 + k));
                  const int64_t off = w_row * K + k0 + k;
                  ig += xq * static_cast<int32_t>(read_i8_elem(wg, off));
                  iu += xq * static_cast<int32_t>(read_i8_elem(wu, off));
                }
                const float sx = read_float_elem(xs, int64_t(src) * G + g);
                gv += static_cast<float>(ig) * sx *
                    read_float_elem(sg, w_row * G + g);
                uv += static_cast<float>(iu) * sx *
                    read_float_elem(su, w_row * G + g);
              }
            }
            write_float_elem(
                out, int64_t(row) * N + n, cpu_act_glu(gv, uv, act));
          }
        }
      }
    }
  });
}

#ifdef _METAL_
void KQuantPlanarInt8GatherSegGlu::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& out = outputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }
  const int w_idx = has_x8_ ? 2 : 1;
  const mx::array wg = kq_x_aligned_gpu(
      inputs[w_idx], s, "planar_int8_gather_seg_glu w_gate", 16);
  const mx::array sg_arr = kq_row_major_gpu(inputs[w_idx + 1], s);
  const mx::array wu = kq_x_aligned_gpu(
      inputs[w_idx + 2], s, "planar_int8_gather_seg_glu w_up", 16);
  const mx::array su_arr = kq_row_major_gpu(inputs[w_idx + 3], s);
  const mx::array map = kq_row_major_gpu(inputs[w_idx + 4], s);
  const mx::array counts = kq_row_major_gpu(inputs[w_idx + 5], s);
  std::optional<mx::array> x_rows_arr;
  if (has_x_rows_) {
    x_rows_arr.emplace(kq_row_major_gpu(inputs[w_idx + 6], s));
  }

  const int in_rows = inputs[0].shape(0);
  const int rows = out.shape(0);
  if (has_x_rows_ && in_rows <= 0) {
    throw std::invalid_argument(
        "[mlx_kquant.planar_int8_gather_seg_glu] x_rows is non-empty but "
        "source rows are empty.");
  }
  const int N = wg.shape(1);
  const int K = wg.shape(2);
  const int max_tiles = map.shape(0);
  const ScaleGeom sgeom = check_scale_geom(
      wg, sg_arr, true, "[mlx_kquant.planar_int8_gather_seg_glu] ", "s_gate");
  auto& ce = mx::metal::get_command_encoder(s);

  const bool use_nax = kq_pi8_use_nax();
  const bool half_out =
      out.dtype() == mx::bfloat16 || out.dtype() == mx::float16;
  const bool can_w8a8 = sgeom.grouped || K <= kMaxGroupLen;
  const bool want_w8a8 = can_w8a8 &&
      (has_x8_ || mode_ == 1 ||
       (mode_ == 0 &&
        (!half_out || (rows >= 4096 && (rows >= 8192 || K >= 1024)))));

  auto prepare_q8 = [&]() -> std::pair<mx::array, mx::array> {
    if (has_x8_) {
      const mx::array q8_src =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg_glu x8", 16);
      const mx::array qs_src = kq_row_major_gpu(inputs[1], s);
      if (has_x_rows_) {
        return encode_gather_qrows_tmp(
            q8_src, qs_src, *x_rows_arr, in_rows, rows, K, sgeom.G, d, ce);
      }
      return {q8_src, qs_src};
    }
    const mx::array x_src =
        kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg_glu x", 16);
    auto [q8_src, qs_src] =
        encode_quantize_rows_tmp(x_src, in_rows, K, sgeom.G, sgeom.gs, d, ce);
    if (has_x_rows_) {
      return encode_gather_qrows_tmp(
          q8_src, qs_src, *x_rows_arr, in_rows, rows, K, sgeom.G, d, ce);
    }
    return {q8_src, qs_src};
  };

  // Fast path 1: per-channel (G == 1) fused NAX W8A8 segmented gate+up+GLU.
  if (use_nax && want_w8a8 && !sgeom.grouped) {
    auto [q8, qs] = prepare_q8();
    const int bm = tile_rows_;
    constexpr int bn = 64;
    constexpr int nsg = 4;
    const std::string tile =
        bm == 16 ? "16x64" : (bm == 32 ? "32x64" : "64x64");
    const std::string kname =
        "kq_pi8_seg_glu_w8a8_nax_" + tile + "_" + kq_type_string(out.dtype());
    int ws_dt = sgeom.dtype_id;
    int fc_k = K;
    bool align_n = N % bn == 0;
    int act = activation_;
    mx::metal::MTLFCList fc = {
        {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
        {&fc_k, MTL::DataType::DataTypeInt, kFcK},
        {&align_n, MTL::DataType::DataTypeBool, kFcAlignN},
        {&act, MTL::DataType::DataTypeInt, kFcAct}};
    const std::string hname = kname + "_wd" + std::to_string(ws_dt) + "_k" +
        std::to_string(fc_k) + (align_n ? "_an1" : "_an0") + "_a" +
        std::to_string(act);
    auto kernel = kq_get_kernel(d, kname, hname, fc);

    Pi8SegParams p{N, K, 1, K};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(q8, 0);
    ce.set_input_array(wg, 1);
    ce.set_input_array(wu, 2);
    ce.set_input_array(qs, 3);
    ce.set_input_array(sg_arr, 4);
    ce.set_input_array(su_arr, 5);
    ce.set_input_array(map, 6);
    ce.set_input_array(counts, 7);
    ce.set_output_array(out, 8);
    ce.set_bytes(p, 9);
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>((N + bn - 1) / bn),
            static_cast<size_t>(max_tiles),
            1),
        MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
    return;
  }

  // Fast path 2: fused NAX W8A16 segmented gate+up+GLU (per-channel and
  // grouped, tile_rows 16 or 32) without quantizing activations.
  if (use_nax && half_out && !want_w8a8 && !has_x8_ &&
      (tile_rows_ == 16 || tile_rows_ == 32)) {
    const mx::array x_src =
        kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg_glu x", 16);
    const mx::array xf = has_x_rows_
        ? encode_gather_t_rows_tmp(x_src, *x_rows_arr, in_rows, rows, K, d, ce)
        : x_src;
    constexpr int bn = 64;
    constexpr int nsg = 4;
    const std::string tile = tile_rows_ == 16 ? "16x64" : "32x64";
    const std::string kname =
        "kq_pi8_seg_glu_w8a16_nax_" + tile + "_" + kq_type_string(xf.dtype());
    int ws_dt = sgeom.dtype_id;
    bool grouped = sgeom.grouped;
    int fc_k = K;
    int fc_gs = sgeom.gs;
    bool align_n = N % bn == 0;
    int act = activation_;
    mx::metal::MTLFCList fc = {
        {&ws_dt, MTL::DataType::DataTypeInt, kFcWsDtype},
        {&grouped, MTL::DataType::DataTypeBool, kFcGrouped},
        {&fc_k, MTL::DataType::DataTypeInt, kFcK},
        {&fc_gs, MTL::DataType::DataTypeInt, kFcGs},
        {&align_n, MTL::DataType::DataTypeBool, kFcAlignN},
        {&act, MTL::DataType::DataTypeInt, kFcAct}};
    const std::string hname = kname + "_wd" + std::to_string(ws_dt) +
        (grouped ? "_g" + std::to_string(fc_gs) : "_g0") + "_k" +
        std::to_string(fc_k) + (align_n ? "_an1" : "_an0") + "_a" +
        std::to_string(act);
    auto kernel = kq_get_kernel(d, kname, hname, fc);

    Pi8SegParams p{N, K, sgeom.G, sgeom.gs};
    ce.set_compute_pipeline_state(kernel);
    ce.set_input_array(xf, 0);
    ce.set_input_array(wg, 1);
    ce.set_input_array(wu, 2);
    ce.set_input_array(sg_arr, 3);
    ce.set_input_array(su_arr, 4);
    ce.set_input_array(map, 5);
    ce.set_input_array(counts, 6);
    ce.set_output_array(out, 7);
    ce.set_bytes(p, 8);
    ce.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>((N + bn - 1) / bn),
            static_cast<size_t>(max_tiles),
            1),
        MTL::Size(static_cast<size_t>(nsg * 32), 1, 1));
    return;
  }

  // Fallback: compute gate and up into temporaries, then fuse GLU elementwise.
  mx::array g_tmp({rows, N}, out.dtype(), nullptr, {});
  mx::array u_tmp({rows, N}, out.dtype(), nullptr, {});
  g_tmp.set_data(mx::allocator::malloc(g_tmp.nbytes()));
  u_tmp.set_data(mx::allocator::malloc(u_tmp.nbytes()));
  ce.add_temporary(g_tmp);
  ce.add_temporary(u_tmp);

  if (use_nax && want_w8a8) {
    auto [q8, qs] = prepare_q8();
    dispatch_pi8_seg_w8a8(
        q8,
        qs,
        wg,
        sg_arr,
        map,
        counts,
        g_tmp,
        N,
        K,
        max_tiles,
        tile_rows_,
        sgeom,
        d,
        ce);
    dispatch_pi8_seg_w8a8(
        q8,
        qs,
        wu,
        su_arr,
        map,
        counts,
        u_tmp,
        N,
        K,
        max_tiles,
        tile_rows_,
        sgeom,
        d,
        ce);
  } else {
    mx::array xf = inputs[0];
    if (has_x8_) {
      auto [q8, qs] = prepare_q8();
      xf = encode_dequant_q8_tmp(q8, qs, rows, K, sgeom, out.dtype(), d, ce);
    } else {
      const mx::array x_src =
          kq_x_aligned_gpu(inputs[0], s, "planar_int8_gather_seg_glu x", 16);
      xf = has_x_rows_ ? encode_gather_t_rows_tmp(
                             x_src, *x_rows_arr, in_rows, rows, K, d, ce)
                       : x_src;
    }
    if (!use_nax || !half_out || has_x8_) {
      dispatch_pi8_seg_alu(
          xf, wg, sg_arr, map, counts, g_tmp, N, K, max_tiles, sgeom, d, ce);
      dispatch_pi8_seg_alu(
          xf, wu, su_arr, map, counts, u_tmp, N, K, max_tiles, sgeom, d, ce);
    } else {
      dispatch_pi8_seg_w8a16(
          xf,
          wg,
          sg_arr,
          map,
          counts,
          g_tmp,
          N,
          K,
          max_tiles,
          tile_rows_,
          sgeom,
          d,
          ce);
      dispatch_pi8_seg_w8a16(
          xf,
          wu,
          su_arr,
          map,
          counts,
          u_tmp,
          N,
          K,
          max_tiles,
          tile_rows_,
          sgeom,
          d,
          ce);
    }
  }
  encode_act_glu_elem(g_tmp, u_tmp, out, activation_, d, ce);
}
#else
void KQuantPlanarInt8GatherSegGlu::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.planar_int8_gather_seg_glu] requires a Metal build.");
}
#endif

// ===========================================================================
// 8. KQuantMoePackTiles
// ===========================================================================

namespace {

int moe_pack_max_tiles(int P, int n_experts, int tile_rows) {
  if (P <= 0) {
    return 1;
  }
  const int m = std::min(P, n_experts);
  return m + (P - m) / tile_rows;
}

} // namespace

std::vector<mx::Shape> KQuantMoePackTiles::output_shapes(
    const std::vector<mx::array>& inputs) {
  const int64_t P64 =
      static_cast<int64_t>(inputs[0].shape(0)) * inputs[0].shape(1);
  if (P64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "[mlx_kquant.moe_pack_tiles] indices element count exceeds int32.");
  }
  const int P = static_cast<int>(P64);
  const int cap = moe_pack_max_tiles(P, n_experts_, tile_rows_);
  return {{cap, 3}, {1}, {P}, {P}};
}

void KQuantMoePackTiles::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& indices = inputs[0];
  auto& map = outputs[0];
  auto& counts = outputs[1];
  auto& x_rows = outputs[2];
  auto& inv_order = outputs[3];
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const int T = indices.shape(0);
  const int k_slots = indices.shape(1);
  const int64_t P64 = static_cast<int64_t>(T) * k_slots;
  if (P64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "[mlx_kquant.moe_pack_tiles] indices element count exceeds int32.");
  }
  const int P = static_cast<int>(P64);
  const int E = n_experts_;
  const int tr = tile_rows_;

  auto& enc = mx::cpu::get_command_encoder(stream());
  enc.set_input_array(indices);
  for (auto& out : outputs) {
    enc.set_output_array(out);
  }
  enc.dispatch(
      [indices, map, counts, x_rows, inv_order, P, k_slots, E, tr]() mutable {
        uint32_t* mp = map.data<uint32_t>();
        uint32_t* cnt = counts.data<uint32_t>();
        if (P == 0) {
          cnt[0] = 0;
          return;
        }
        uint32_t* xr = x_rows.data<uint32_t>();
        uint32_t* inv = inv_order.data<uint32_t>();
        std::vector<uint32_t> hist(static_cast<size_t>(E), 0u);
        for (int i = 0; i < P; ++i) {
          const uint32_t e =
              std::min(read_u32_elem(indices, i), static_cast<uint32_t>(E - 1));
          ++hist[e];
        }
        std::vector<uint32_t> cursor(static_cast<size_t>(E), 0u);
        uint32_t row_acc = 0;
        uint32_t tile_acc = 0;
        for (int e = 0; e < E; ++e) {
          const uint32_t c = hist[e];
          cursor[e] = row_acc;
          for (uint32_t off = 0; off < c; off += static_cast<uint32_t>(tr)) {
            const uint32_t len = std::min(static_cast<uint32_t>(tr), c - off);
            const size_t base = static_cast<size_t>(tile_acc) * 3;
            mp[base] = static_cast<uint32_t>(e);
            mp[base + 1] = row_acc + off;
            mp[base + 2] = len;
            ++tile_acc;
          }
          row_acc += c;
        }
        cnt[0] = tile_acc;
        for (int i = 0; i < P; ++i) {
          const uint32_t e =
              std::min(read_u32_elem(indices, i), static_cast<uint32_t>(E - 1));
          const uint32_t dst = cursor[e]++;
          xr[dst] = static_cast<uint32_t>(i / k_slots);
          inv[i] = dst;
        }
      });
}

#ifdef _METAL_
void KQuantMoePackTiles::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto& map = outputs[0];
  auto& counts = outputs[1];
  auto& x_rows = outputs[2];
  auto& inv_order = outputs[3];
  for (auto& out : outputs) {
    out.set_data(mx::allocator::malloc(out.nbytes()));
  }
  const int T = inputs[0].shape(0);
  const int k_slots = inputs[0].shape(1);
  const int64_t P64 = static_cast<int64_t>(T) * k_slots;
  if (P64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "[mlx_kquant.moe_pack_tiles] indices element count exceeds int32.");
  }
  const int P = static_cast<int>(P64);
  auto& ce = mx::metal::get_command_encoder(s);
  if (P == 0) {
    auto zero = kq_get_kernel(d, "kq_seg_zero_counts");
    ce.set_compute_pipeline_state(zero);
    ce.set_output_array(counts, 0);
    ce.dispatch_threads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    return;
  }
  if (n_experts_ > 512) {
    throw std::invalid_argument(
        "[mlx_kquant.moe_pack_tiles] GPU primitive requires n_experts <= 512.");
  }
  const mx::array idx = kq_row_major_gpu(inputs[0], s);
  auto kernel = kq_get_kernel(d, "kq_moe_pack_tiles");
  if (kernel->maxTotalThreadsPerThreadgroup() < 256) {
    throw std::runtime_error(
        "[mlx_kquant.moe_pack_tiles] GPU threadgroup width below 256.");
  }
  const uint32_t tr = static_cast<uint32_t>(tile_rows_);
  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(idx, 0);
  ce.set_output_array(map, 1);
  ce.set_output_array(counts, 2);
  ce.set_output_array(x_rows, 3);
  ce.set_output_array(inv_order, 4);
  ce.set_bytes(P, 5);
  ce.set_bytes(k_slots, 6);
  ce.set_bytes(n_experts_, 7);
  ce.set_bytes(tr, 8);
  ce.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
}
#else
void KQuantMoePackTiles::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.moe_pack_tiles] requires a Metal build.");
}
#endif

// ===========================================================================
// Public factory functions
// ===========================================================================

mx::array planar_int8_dequantize(
    mx::array w8,
    mx::array w_scales,
    mx::Dtype dtype,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_dequantize] ";
  auto s = mx::to_stream(s_);
  if (w8.ndim() < 1 || w8.dtype() != mx::int8 || w8.shape(-1) < 1) {
    throw std::invalid_argument(
        op + "w8 must be int8 with at least 1 dim and K >= 1.");
  }
  check_act_dtype(dtype, op, "dtype");
  check_scale_geom(w8, w_scales, false, op, "w_scales");
  auto shape = w8.shape();
  return mx::array(
      std::move(shape),
      dtype,
      std::make_shared<KQuantPlanarInt8Dequant>(s, dtype),
      {std::move(w8), std::move(w_scales)});
}

mx::array planar_int8_matmul(
    mx::array x,
    mx::array w8,
    mx::array w_scales,
    const std::string& mode,
    mx::StreamOrDevice s_,
    std::optional<float> relu2_limit) {
  const std::string op = "[mlx_kquant.planar_int8_matmul] ";
  auto s = mx::to_stream(s_);
  if (x.ndim() < 1) {
    throw std::invalid_argument(op + "x must have at least 1 dim.");
  }
  check_act_dtype(x.dtype(), op, "x");
  if (w8.ndim() != 2 || w8.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w8 must be int8 [N, K].");
  }
  const int K = w8.shape(1);
  if (K < kKStep || K % kKStep != 0) {
    throw std::invalid_argument(
        op + "K (last dim of w8) must be a positive multiple of 32.");
  }
  if (x.shape(-1) != K) {
    throw std::invalid_argument(op + "x's last dim must equal w8's K.");
  }
  const ScaleGeom sg = check_scale_geom(w8, w_scales, true, op, "w_scales");
  const int mode_id = parse_matmul_mode(mode, op);
  float rl = -1.0f;
  if (relu2_limit.has_value()) {
    rl = *relu2_limit;
    if (!std::isfinite(rl) || rl < 0.0f ||
        (rl > 0.0f && !std::isfinite(1.0f / rl))) {
      throw std::invalid_argument(
          op + "relu2_limit must be finite, >= 0, and non-subnormal, or None.");
    }
    if (rl == 0.0f) {
      rl = 0.0f;
    }
  }

  const int64_t M = static_cast<int64_t>(x.size()) / K;
  auto apply_mlx_relu2 = [&](mx::array y) {
    if (rl < 0.0f) {
      return y;
    }
    mx::array yf = mx::astype(y, mx::float32, s);
    if (rl > 0.0f) {
      yf = mx::multiply(
          mx::tanh(mx::multiply(yf, mx::array(1.0f / rl, mx::float32), s), s),
          mx::array(rl, mx::float32),
          s);
    }
    yf = mx::maximum(yf, mx::array(0.0f, mx::float32), s);
    return mx::astype(mx::multiply(yf, yf, s), y.dtype(), s);
  };

  // On non-NAX GPUs, large-M matmul dequantizes into x.dtype and runs MLX's
  // Steel GEMM (unless explicit qmv mode was requested).
  if (s.device == mx::Device::gpu && !kq_pi8_use_nax() && mode_id != 3 &&
      M > 4) {
    auto w_deq = planar_int8_dequantize(w8, w_scales, x.dtype(), s);
    return apply_mlx_relu2(mx::matmul(x, mx::swapaxes(w_deq, -1, -2, s), s));
  }

  // On NAX GPUs, keep W8A8 prefill fast when M > rows_max_m (or mode == w8a8)
  // and apply relu2 via MLX ops after the GEMM.
  const bool use_nax = kq_pi8_use_nax();
  const bool half_x = x.dtype() == mx::bfloat16 || x.dtype() == mx::float16;
  const bool can_w8a8 = sg.grouped || K <= kMaxGroupLen;
  const int rows_max_m = (w8.shape(0) <= 1024 || K <= 512) ? 128 : 64;
  const bool want_w8a8 = s.device == mx::Device::gpu && use_nax && can_w8a8 &&
      (mode_id == 1 ||
       (mode_id == 0 && (M > rows_max_m || (!half_x && M > 16))));
  const bool non_w8a8_handles_relu2 = !use_nax || !half_x || mode_id == 3 ||
      ((mode_id == 0 || mode_id == 2) && M <= 128);
  const bool prim_handles_relu2 = rl >= 0.0f && !want_w8a8 &&
      (s.device == mx::Device::cpu || non_w8a8_handles_relu2);

  auto shape = replace_last_dim(x.shape(), w8.shape(0));
  auto dtype = x.dtype();
  auto out = mx::array(
      std::move(shape),
      dtype,
      std::make_shared<KQuantPlanarInt8Matmul>(
          s, mode_id, prim_handles_relu2 ? rl : -1.0f),
      {std::move(x), std::move(w8), std::move(w_scales)});
  if (rl >= 0.0f && !prim_handles_relu2) {
    return apply_mlx_relu2(std::move(out));
  }
  return out;
}

mx::array planar_int8_moe_glu_gather(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    mx::array indices,
    const std::string& activation,
    const std::optional<mx::array>& sw_gate,
    const std::optional<mx::array>& ss_gate,
    const std::optional<mx::array>& sw_up,
    const std::optional<mx::array>& ss_up,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_moe_glu_gather] ";
  auto s = mx::to_stream(s_);
  if (x.ndim() != 2) {
    throw std::invalid_argument(op + "x must be 2-D [T, K].");
  }
  check_act_dtype(x.dtype(), op, "x");
  if (w_gate.ndim() != 3 || w_gate.dtype() != mx::int8 || w_up.ndim() != 3 ||
      w_up.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w_gate and w_up must be int8 [E, N, K].");
  }
  if (w_gate.shape() != w_up.shape()) {
    throw std::invalid_argument(op + "w_gate and w_up shapes must match.");
  }
  const int K = w_gate.shape(2);
  const int N = w_gate.shape(1);
  if (K < kKStep || K % kKStep != 0 || x.shape(1) != K) {
    throw std::invalid_argument(
        op + "K must be a positive multiple of 32 matching x.shape(1).");
  }
  const ScaleGeom sg_g = check_scale_geom(w_gate, s_gate, true, op, "s_gate");
  const ScaleGeom sg_u = check_scale_geom(w_up, s_up, true, op, "s_up");
  if (sg_g.G != sg_u.G || sg_g.dtype_id != sg_u.dtype_id) {
    throw std::invalid_argument(
        op + "s_gate and s_up must have the same group count and dtype.");
  }
  if (indices.ndim() != 2 ||
      (indices.dtype() != mx::uint32 && indices.dtype() != mx::int32) ||
      indices.shape(0) != x.shape(0)) {
    throw std::invalid_argument(
        op + "indices must be uint32 or int32 [T, k] matching x.shape(0).");
  }
  const int act = parse_activation(activation, op);

  const int n_sh = (sw_gate.has_value() ? 1 : 0) +
      (ss_gate.has_value() ? 1 : 0) + (sw_up.has_value() ? 1 : 0) +
      (ss_up.has_value() ? 1 : 0);
  if (n_sh != 0 && n_sh != 4) {
    throw std::invalid_argument(
        op +
        "sw_gate, ss_gate, sw_up and ss_up must either all be provided or all "
        "be None.");
  }
  const bool has_shexp = n_sh == 4;
  if (has_shexp) {
    if (sw_gate->ndim() != 2 || sw_gate->dtype() != mx::int8 ||
        sw_up->ndim() != 2 || sw_up->dtype() != mx::int8 ||
        sw_gate->shape(0) != N || sw_gate->shape(1) != K ||
        sw_up->shape(0) != N || sw_up->shape(1) != K) {
      throw std::invalid_argument(
          op +
          "sw_gate and sw_up must be int8 [N, K] matching routed experts.");
    }
    const ScaleGeom ssg_g =
        check_scale_geom(*sw_gate, *ss_gate, true, op, "ss_gate");
    const ScaleGeom ssg_u = check_scale_geom(*sw_up, *ss_up, true, op, "ss_up");
    if (ssg_g.G != ssg_u.G || ssg_g.dtype_id != ssg_u.dtype_id) {
      throw std::invalid_argument(
          op + "ss_gate and ss_up must have the same group count and dtype.");
    }
  }

  if (indices.dtype() != mx::uint32) {
    indices = mx::astype(indices, mx::uint32, s);
  }
  const int T = x.shape(0);
  const int k = indices.shape(1);
  auto dtype = x.dtype();
  std::vector<mx::array> inputs = {
      std::move(x),
      std::move(w_gate),
      std::move(s_gate),
      std::move(w_up),
      std::move(s_up),
      std::move(indices)};
  if (has_shexp) {
    inputs.push_back(*sw_gate);
    inputs.push_back(*ss_gate);
    inputs.push_back(*sw_up);
    inputs.push_back(*ss_up);
  }
  return mx::array(
      {T, k + (has_shexp ? 1 : 0), N},
      dtype,
      std::make_shared<KQuantPlanarInt8MoeGlu>(s, act, has_shexp),
      std::move(inputs));
}

mx::array planar_int8_gather_qmv_mix(
    mx::array h,
    mx::array w_down,
    mx::array s_down,
    mx::array indices,
    mx::array scores,
    const std::optional<mx::array>& sw_down,
    const std::optional<mx::array>& ss_down,
    const std::optional<mx::array>& shexp_pre,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_gather_qmv_mix] ";
  auto s = mx::to_stream(s_);
  if (h.ndim() != 3) {
    throw std::invalid_argument(op + "h must be 3-D [T, S, K].");
  }
  check_act_dtype(h.dtype(), op, "h");
  if (w_down.ndim() != 3 || w_down.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w_down must be int8 [E, N, K].");
  }
  const int T = h.shape(0);
  const int h_slots = h.shape(1);
  const int K = w_down.shape(2);
  const int N = w_down.shape(1);
  if (K < kKStep || K % kKStep != 0 || h.shape(2) != K) {
    throw std::invalid_argument(
        op + "K must be a positive multiple of 32 matching h.shape(2).");
  }
  check_scale_geom(w_down, s_down, true, op, "s_down");

  if (indices.ndim() != 2 ||
      (indices.dtype() != mx::uint32 && indices.dtype() != mx::int32) ||
      indices.shape(0) != T) {
    throw std::invalid_argument(
        op + "indices must be uint32 or int32 [T, k] matching h.shape(0).");
  }
  const int k = indices.shape(1);
  const bool has_shexp = sw_down.has_value() || ss_down.has_value();
  if (sw_down.has_value() != ss_down.has_value()) {
    throw std::invalid_argument(
        op + "sw_down and ss_down must both be provided or both be None.");
  }
  const bool has_shexp_pre = shexp_pre.has_value();
  if (has_shexp && has_shexp_pre) {
    throw std::invalid_argument(
        op + "pass either (sw_down, ss_down) or shexp_pre, not both.");
  }
  if (has_shexp) {
    if (h_slots < k + 1) {
      throw std::invalid_argument(
          op + "h.shape(1) must be at least k + 1 when sw_down is given.");
    }
    if (sw_down->ndim() != 2 || sw_down->dtype() != mx::int8 ||
        sw_down->shape(0) != N || sw_down->shape(1) != K) {
      throw std::invalid_argument(
          op + "sw_down must be int8 [N, K] matching w_down.");
    }
    check_scale_geom(*sw_down, *ss_down, true, op, "ss_down");
  } else if (h_slots < k) {
    throw std::invalid_argument(op + "h.shape(1) must be at least k.");
  }
  if (has_shexp_pre) {
    if (shexp_pre->ndim() != 2 || shexp_pre->shape(0) != T ||
        shexp_pre->shape(1) != N || shexp_pre->dtype() != h.dtype()) {
      throw std::invalid_argument(
          op + "shexp_pre must have shape [T, N] and match h.dtype.");
    }
  }
  if (scores.ndim() != 2 || scores.shape(0) != T ||
      (scores.shape(1) != k && !(has_shexp && scores.shape(1) == k + 1))) {
    throw std::invalid_argument(
        op + "scores must have shape [T, k] (or [T, k + 1] with sw_down).");
  }
  if (indices.dtype() != mx::uint32) {
    indices = mx::astype(indices, mx::uint32, s);
  }
  if (scores.dtype() != mx::float32) {
    scores = mx::astype(scores, mx::float32, s);
  }

  auto dtype = h.dtype();
  std::vector<mx::array> inputs = {
      std::move(h),
      std::move(w_down),
      std::move(s_down),
      std::move(indices),
      std::move(scores)};
  if (has_shexp) {
    inputs.push_back(*sw_down);
    inputs.push_back(*ss_down);
  }
  if (has_shexp_pre) {
    inputs.push_back(*shexp_pre);
  }
  return mx::array(
      {T, N},
      dtype,
      std::make_shared<KQuantPlanarInt8GatherMix>(s, has_shexp, has_shexp_pre),
      std::move(inputs));
}

mx::array planar_int8_gather_seg(
    mx::array x,
    mx::array w8,
    mx::array w_scales,
    mx::array map,
    mx::array counts,
    int tile_rows,
    const std::optional<mx::array>& x_rows,
    const std::optional<mx::array>& x8,
    const std::optional<mx::array>& x_scales,
    const std::string& mode,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_gather_seg] ";
  auto s = mx::to_stream(s_);
  if (x.ndim() != 2) {
    throw std::invalid_argument(op + "x must be 2-D [rows, K].");
  }
  check_act_dtype(x.dtype(), op, "x");
  if (w8.ndim() != 3 || w8.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w8 must be int8 [E, N, K].");
  }
  const int N = w8.shape(1);
  const int K = w8.shape(2);
  if (K < kKStep || K % kKStep != 0 || x.shape(1) != K) {
    throw std::invalid_argument(
        op + "K must be a positive multiple of 32 matching x.shape(1).");
  }
  const ScaleGeom sg = check_scale_geom(w8, w_scales, true, op, "w_scales");
  if (map.ndim() != 2 || map.shape(1) != 3 || map.dtype() != mx::uint32 ||
      map.shape(0) < 1) {
    throw std::invalid_argument(op + "map must be uint32 [n_tiles >= 1, 3].");
  }
  if (counts.ndim() != 1 || counts.shape(0) < 1 ||
      counts.dtype() != mx::uint32) {
    throw std::invalid_argument(op + "counts must be uint32 [>= 1].");
  }
  if (tile_rows != 16 && tile_rows != 32 && tile_rows != 64) {
    throw std::invalid_argument(op + "tile_rows must be 16, 32 or 64.");
  }
  const int mode_id = parse_seg_mode(mode, op);
  if (x8.has_value() != x_scales.has_value()) {
    throw std::invalid_argument(
        op + "x8 and x_scales must both be provided or both be None.");
  }
  const bool has_x8_in = x8.has_value();
  if (has_x8_in) {
    if (x8->ndim() != 2 || x8->dtype() != mx::int8 || x8->shape(1) != K) {
      throw std::invalid_argument(op + "x8 must be int8 [rows, K].");
    }
    if (x_scales->ndim() != 2 || x_scales->dtype() != mx::float32 ||
        x_scales->shape(0) != x8->shape(0) || x_scales->shape(1) != sg.G) {
      throw std::invalid_argument(
          op + "x_scales must be float32 [x8.shape(0), G].");
    }
  }
  if (x_rows.has_value()) {
    if (x_rows->ndim() != 1 ||
        (x_rows->dtype() != mx::uint32 && x_rows->dtype() != mx::int32)) {
      throw std::invalid_argument(op + "x_rows must be 1-D uint32 or int32.");
    }
  }

  const mx::Dtype out_dtype = x.dtype();
  const bool use_nax = s.device == mx::Device::gpu && kq_pi8_use_nax();
  const int rows = x_rows.has_value() ? x_rows->shape(0)
                                      : (has_x8_in ? x8->shape(0) : x.shape(0));
  const bool half_out = out_dtype == mx::bfloat16 || out_dtype == mx::float16;

  // When x_rows is provided and NAX W8A8 is selected without pre-quantized x8,
  // quantize the unique rows of x once before gathering to avoid redundant
  // quantization across repeated expert slots.
  if (has_x8_in) {
    mx::array q8 = *x8;
    mx::array qs = *x_scales;
    if (x_rows.has_value()) {
      q8 = mx::take(q8, *x_rows, 0, s);
      qs = mx::take(qs, *x_rows, 0, s);
    }
    if (s.device == mx::Device::gpu &&
        (!use_nax || (!sg.grouped && K > kMaxGroupLen))) {
      // Non-NAX GPU or ungrouped K past int32 W8A8 range: dequantize x8 rows
      // and run the float segmented path (W8A16 on NAX, ALU otherwise).
      mx::array xf = planar_int8_dequantize(q8, qs, out_dtype, s);
      const int out_rows = xf.shape(0);
      return mx::array(
          {out_rows, N},
          out_dtype,
          std::make_shared<KQuantPlanarInt8GatherSeg>(
              s, tile_rows, mode_id, false, out_dtype),
          {std::move(xf),
           std::move(w8),
           std::move(w_scales),
           std::move(map),
           std::move(counts)});
    }
    const int out_rows = q8.shape(0);
    return mx::array(
        {out_rows, N},
        out_dtype,
        std::make_shared<KQuantPlanarInt8GatherSeg>(
            s, tile_rows, 1, true, out_dtype),
        {std::move(q8),
         std::move(qs),
         std::move(w8),
         std::move(w_scales),
         std::move(map),
         std::move(counts)});
  }

  if (x_rows.has_value()) {
    const bool want_w8a8 = use_nax &&
        (mode_id == 1 ||
         (mode_id == 0 &&
          (!half_out || (rows >= 4096 && (rows >= 8192 || K >= 1024))))) &&
        (sg.grouped || K <= kMaxGroupLen);
    if (want_w8a8 && x.shape(0) < rows) {
      auto gs_opt = sg.grouped ? std::optional<int>(sg.gs) : std::nullopt;
      auto [q8_u, qs_u] = int8_quantize_rows(x, gs_opt, s);
      mx::array q8 = mx::take(q8_u, *x_rows, 0, s);
      mx::array qs = mx::take(qs_u, *x_rows, 0, s);
      return mx::array(
          {rows, N},
          out_dtype,
          std::make_shared<KQuantPlanarInt8GatherSeg>(
              s, tile_rows, 1, true, out_dtype),
          {std::move(q8),
           std::move(qs),
           std::move(w8),
           std::move(w_scales),
           std::move(map),
           std::move(counts)});
    }
    x = mx::take(x, *x_rows, 0, s);
  }

  const int out_rows = x.shape(0);
  return mx::array(
      {out_rows, N},
      out_dtype,
      std::make_shared<KQuantPlanarInt8GatherSeg>(
          s, tile_rows, mode_id, false, out_dtype),
      {std::move(x),
       std::move(w8),
       std::move(w_scales),
       std::move(map),
       std::move(counts)});
}

mx::array planar_int8_glu_matmul(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    const std::string& activation,
    const std::optional<mx::array>& x8,
    const std::optional<mx::array>& x_scales,
    const std::string& mode,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_glu_matmul] ";
  auto s = mx::to_stream(s_);
  if (x.ndim() < 1) {
    throw std::invalid_argument(op + "x must have at least 1 dim.");
  }
  check_act_dtype(x.dtype(), op, "x");
  if (w_gate.ndim() != 2 || w_gate.dtype() != mx::int8 || w_up.ndim() != 2 ||
      w_up.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w_gate and w_up must be int8 [N, K].");
  }
  if (w_gate.shape() != w_up.shape()) {
    throw std::invalid_argument(op + "w_gate and w_up shapes must match.");
  }
  const int N = w_gate.shape(0);
  const int K = w_gate.shape(1);
  if (K < kKStep || K % kKStep != 0 || x.shape(-1) != K) {
    throw std::invalid_argument(
        op + "K must be a positive multiple of 32 matching x's last dim.");
  }
  const ScaleGeom sg_g = check_scale_geom(w_gate, s_gate, true, op, "s_gate");
  const ScaleGeom sg_u = check_scale_geom(w_up, s_up, true, op, "s_up");
  if (sg_g.G != sg_u.G || sg_g.dtype_id != sg_u.dtype_id) {
    throw std::invalid_argument(
        op + "s_gate and s_up must have the same group count and dtype.");
  }
  const int act = parse_activation(activation, op);
  const int mode_id = parse_matmul_mode(mode, op);
  if (x8.has_value() != x_scales.has_value()) {
    throw std::invalid_argument(
        op + "x8 and x_scales must both be provided or both be None.");
  }
  const bool has_x8_in = x8.has_value();
  if (has_x8_in) {
    if (x8->dtype() != mx::int8 || x8->shape() != x.shape()) {
      throw std::invalid_argument(
          op + "x8 must be int8 with the same shape as x.");
    }
    if (x_scales->dtype() != mx::float32 ||
        x_scales->shape() != replace_last_dim(x.shape(), sg_g.G)) {
      throw std::invalid_argument(
          op + "x_scales must be float32 matching x's leading shape and G.");
    }
  }

  const mx::Dtype out_dtype = x.dtype();
  const int64_t M = static_cast<int64_t>(x.size()) / K;
  if (s.device == mx::Device::gpu && !kq_pi8_use_nax() && mode_id != 3 &&
      M > 4) {
    mx::array xf =
        has_x8_in ? planar_int8_dequantize(*x8, *x_scales, out_dtype, s) : x;
    auto wg_d = planar_int8_dequantize(w_gate, s_gate, out_dtype, s);
    auto wu_d = planar_int8_dequantize(w_up, s_up, out_dtype, s);
    auto g = mx::matmul(xf, mx::swapaxes(wg_d, -1, -2, s), s);
    auto u = mx::matmul(xf, mx::swapaxes(wu_d, -1, -2, s), s);
    auto gf = mx::astype(g, mx::float32, s);
    auto uf = mx::astype(u, mx::float32, s);
    mx::array y = act == 1
        ? mx::multiply(
              mx::multiply(
                  mx::multiply(mx::array(0.5f), gf, s),
                  mx::add(
                      mx::array(1.0f),
                      mx::tanh(
                          mx::multiply(
                              mx::array(0.7978845608028654f),
                              mx::add(
                                  gf,
                                  mx::multiply(
                                      mx::array(0.044715f),
                                      mx::multiply(
                                          mx::multiply(gf, gf, s), gf, s),
                                      s),
                                  s),
                              s),
                          s),
                      s),
                  s),
              uf,
              s)
        : mx::multiply(mx::multiply(gf, mx::sigmoid(gf, s), s), uf, s);
    return mx::astype(y, out_dtype, s);
  }

  auto shape = replace_last_dim(x.shape(), N);
  if (has_x8_in) {
    return mx::array(
        std::move(shape),
        out_dtype,
        std::make_shared<KQuantPlanarInt8GluMatmul>(
            s, act, mode_id, true, out_dtype),
        {*x8,
         *x_scales,
         std::move(w_gate),
         std::move(s_gate),
         std::move(w_up),
         std::move(s_up)});
  }
  return mx::array(
      std::move(shape),
      out_dtype,
      std::make_shared<KQuantPlanarInt8GluMatmul>(
          s, act, mode_id, false, out_dtype),
      {std::move(x),
       std::move(w_gate),
       std::move(s_gate),
       std::move(w_up),
       std::move(s_up)});
}

mx::array planar_int8_gather_seg_glu(
    mx::array x,
    mx::array w_gate,
    mx::array s_gate,
    mx::array w_up,
    mx::array s_up,
    mx::array map,
    mx::array counts,
    int tile_rows,
    const std::string& activation,
    const std::optional<mx::array>& x_rows,
    const std::optional<mx::array>& x8,
    const std::optional<mx::array>& x_scales,
    const std::string& mode,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.planar_int8_gather_seg_glu] ";
  auto s = mx::to_stream(s_);
  if (x.ndim() != 2) {
    throw std::invalid_argument(op + "x must be 2-D [rows, K].");
  }
  check_act_dtype(x.dtype(), op, "x");
  if (w_gate.ndim() != 3 || w_gate.dtype() != mx::int8 || w_up.ndim() != 3 ||
      w_up.dtype() != mx::int8) {
    throw std::invalid_argument(op + "w_gate and w_up must be int8 [E, N, K].");
  }
  if (w_gate.shape() != w_up.shape()) {
    throw std::invalid_argument(op + "w_gate and w_up shapes must match.");
  }
  const int N = w_gate.shape(1);
  const int K = w_gate.shape(2);
  if (K < kKStep || K % kKStep != 0 || x.shape(1) != K) {
    throw std::invalid_argument(
        op + "K must be a positive multiple of 32 matching x.shape(1).");
  }
  const ScaleGeom sg_g = check_scale_geom(w_gate, s_gate, true, op, "s_gate");
  const ScaleGeom sg_u = check_scale_geom(w_up, s_up, true, op, "s_up");
  if (sg_g.G != sg_u.G || sg_g.dtype_id != sg_u.dtype_id) {
    throw std::invalid_argument(
        op + "s_gate and s_up must have the same group count and dtype.");
  }
  if (map.ndim() != 2 || map.shape(1) != 3 || map.dtype() != mx::uint32 ||
      map.shape(0) < 1) {
    throw std::invalid_argument(op + "map must be uint32 [n_tiles >= 1, 3].");
  }
  if (counts.ndim() != 1 || counts.shape(0) < 1 ||
      counts.dtype() != mx::uint32) {
    throw std::invalid_argument(op + "counts must be uint32 [>= 1].");
  }
  if (tile_rows != 16 && tile_rows != 32 && tile_rows != 64) {
    throw std::invalid_argument(op + "tile_rows must be 16, 32 or 64.");
  }
  const int act = parse_activation(activation, op);
  const int mode_id = parse_seg_mode(mode, op);
  if (x8.has_value() != x_scales.has_value()) {
    throw std::invalid_argument(
        op + "x8 and x_scales must both be provided or both be None.");
  }
  const bool has_x8_in = x8.has_value();
  if (has_x8_in) {
    if (x8->ndim() != 2 || x8->dtype() != mx::int8 || x8->shape(1) != K) {
      throw std::invalid_argument(op + "x8 must be int8 [rows, K].");
    }
    if (x_scales->ndim() != 2 || x_scales->dtype() != mx::float32 ||
        x_scales->shape(0) != x8->shape(0) || x_scales->shape(1) != sg_g.G) {
      throw std::invalid_argument(
          op + "x_scales must be float32 [x8.shape(0), G].");
    }
  }
  const bool has_x_rows_in = x_rows.has_value();
  if (has_x_rows_in) {
    if (x_rows->ndim() != 1 ||
        (x_rows->dtype() != mx::uint32 && x_rows->dtype() != mx::int32)) {
      throw std::invalid_argument(op + "x_rows must be 1-D uint32 or int32.");
    }
    const int src_rows = has_x8_in ? x8->shape(0) : x.shape(0);
    if (x_rows->shape(0) > 0 && src_rows == 0) {
      throw std::invalid_argument(
          op + "x_rows is non-empty but source rows are empty.");
    }
  }

  const mx::Dtype out_dtype = x.dtype();
  const int rows = has_x_rows_in ? x_rows->shape(0)
                                 : (has_x8_in ? x8->shape(0) : x.shape(0));
  const bool use_nax = s.device == mx::Device::gpu && kq_pi8_use_nax();
  const bool half_out = out_dtype == mx::bfloat16 || out_dtype == mx::float16;

  if (has_x8_in) {
    std::vector<mx::array> inps = {
        *x8,
        *x_scales,
        std::move(w_gate),
        std::move(s_gate),
        std::move(w_up),
        std::move(s_up),
        std::move(map),
        std::move(counts)};
    if (has_x_rows_in) {
      mx::array xr = x_rows->dtype() == mx::uint32
          ? *x_rows
          : mx::astype(*x_rows, mx::uint32, s);
      inps.push_back(std::move(xr));
    }
    return mx::array(
        {rows, N},
        out_dtype,
        std::make_shared<KQuantPlanarInt8GatherSegGlu>(
            s, tile_rows, act, 1, true, has_x_rows_in, out_dtype),
        std::move(inps));
  }

  const bool want_w8a8 = use_nax && (sg_g.grouped || K <= kMaxGroupLen) &&
      (mode_id == 1 ||
       (mode_id == 0 &&
        (!half_out || (rows >= 4096 && (rows >= 8192 || K >= 1024)))));

  if (has_x_rows_in) {
    if (!want_w8a8 || x.shape(0) <= rows) {
      mx::array xr = x_rows->dtype() == mx::uint32
          ? *x_rows
          : mx::astype(*x_rows, mx::uint32, s);
      return mx::array(
          {rows, N},
          out_dtype,
          std::make_shared<KQuantPlanarInt8GatherSegGlu>(
              s, tile_rows, act, mode_id, false, true, out_dtype),
          {std::move(x),
           std::move(w_gate),
           std::move(s_gate),
           std::move(w_up),
           std::move(s_up),
           std::move(map),
           std::move(counts),
           std::move(xr)});
    }
    x = mx::take(x, *x_rows, 0, s);
  }

  const int out_rows = x.shape(0);
  return mx::array(
      {out_rows, N},
      out_dtype,
      std::make_shared<KQuantPlanarInt8GatherSegGlu>(
          s, tile_rows, act, mode_id, false, false, out_dtype),
      {std::move(x),
       std::move(w_gate),
       std::move(s_gate),
       std::move(w_up),
       std::move(s_up),
       std::move(map),
       std::move(counts)});
}

std::vector<mx::array> moe_pack_tiles(
    mx::array indices,
    int n_experts,
    int tile_rows,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.moe_pack_tiles] ";
  auto s = mx::to_stream(s_);
  if (indices.ndim() != 2 ||
      (indices.dtype() != mx::uint32 && indices.dtype() != mx::int32)) {
    throw std::invalid_argument(
        op + "indices must be 2-D uint32 or int32 [T, k].");
  }
  if (n_experts < 1) {
    throw std::invalid_argument(op + "n_experts must be positive.");
  }
  if (tile_rows != 16 && tile_rows != 32 && tile_rows != 64 &&
      tile_rows != 128) {
    throw std::invalid_argument(op + "tile_rows must be 16, 32, 64 or 128.");
  }
  const int64_t P64 = static_cast<int64_t>(indices.shape(0)) * indices.shape(1);
  if (P64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(op + "indices element count exceeds int32.");
  }
  const int P = static_cast<int>(P64);
  if (indices.dtype() != mx::uint32) {
    indices = mx::astype(indices, mx::uint32, s);
  }
  if (s.device == mx::Device::gpu && n_experts > 512 && P > 0) {
    const int k_slots = indices.shape(1);
    auto flat = mx::reshape(indices, {P}, s);
    auto clamped = mx::minimum(
        flat, mx::array(static_cast<uint32_t>(n_experts - 1), mx::uint32), s);
    auto order = mx::argsort(clamped, 0, s);
    auto sorted_e = mx::take(clamped, order, 0, s);
    auto tc = expert_tile_map(sorted_e, n_experts, tile_rows, s);
    auto x_rows = mx::astype(
        mx::floor_divide(order, mx::array(k_slots, order.dtype()), s),
        mx::uint32,
        s);
    auto inv_order = mx::astype(mx::argsort(order, 0, s), mx::uint32, s);
    return {tc[0], tc[1], x_rows, inv_order};
  }
  const int cap = moe_pack_max_tiles(P, n_experts, tile_rows);
  std::vector<mx::Shape> shapes = {{cap, 3}, {1}, {P}, {P}};
  std::vector<mx::Dtype> dtypes = {
      mx::uint32, mx::uint32, mx::uint32, mx::uint32};
  return mx::array::make_arrays(
      std::move(shapes),
      dtypes,
      std::make_shared<KQuantMoePackTiles>(s, n_experts, tile_rows),
      {std::move(indices)});
}

} // namespace mlx_kquant

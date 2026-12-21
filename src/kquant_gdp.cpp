// KQuantGdpChunk: chunkwise WY 3-Householder Gated DeltaProduct (GDP) prefill
// primitive (DK = 128, DV = 64, R = 3). See kq_gdp_chunk_nax.h.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h"
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

constexpr int kGdpDk = 128;
constexpr int kGdpDv = 64;
constexpr int kGdpR = 3;
constexpr int kGdpKw = 4;
constexpr int kGdpNs = 3;
constexpr int kGdpCTok = 21;
constexpr int kGdpCStep = 64;
constexpr int kGdpCQt = 32;

inline uint64_t align_up_16(uint64_t v) {
  return (v + 15ull) & ~15ull;
}

template <typename T>
inline float gdp_read(const mx::array& a, int64_t idx) {
  return static_cast<float>(a.data<T>()[idx]);
}

template <typename T>
inline void gdp_write(mx::array& a, int64_t idx, float v) {
  a.data<T>()[idx] = static_cast<T>(v);
}

template <typename T>
void gdp_chunk_cpu_impl(
    const mx::array& xq,
    const mx::array& xk,
    const mx::array& xv,
    const mx::array& conv_in,
    const mx::array& conv_w,
    const mx::array& alpha,
    const mx::array& dt_bias,
    const mx::array& ssm_a,
    const mx::array& b_logit,
    const mx::array& gate,
    const mx::array& state_in,
    const mx::array& ssm_norm,
    mx::array& y,
    mx::array& conv_out,
    mx::array& state_out,
    float decay_min,
    float q_scale,
    float l2_eps,
    float norm_eps) {
  const int B = xq.shape(0);
  const int T_len = xq.shape(1);
  const int H = alpha.shape(2);
  const int64_t Cq = int64_t(H) * kGdpDk;
  const int64_t Ck = int64_t(kGdpR) * H * kGdpDk;
  const int64_t Cv = int64_t(kGdpR) * H * kGdpDv;
  const int64_t Call = Cq + Ck + Cv;
  const int64_t HDv = int64_t(H) * kGdpDv;

  auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
  auto sigmoid = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };

  std::vector<float> S(kGdpDv * kGdpDk);
  std::vector<float> qn(kGdpDk);
  std::vector<float> kn(kGdpDk);
  std::vector<float> vn(kGdpDv);
  std::vector<float> ov(kGdpDv);

  for (int b = 0; b < B; b++) {
    const int64_t b_tok = int64_t(b) * T_len;
    const int64_t cb_off = int64_t(b) * kGdpNs * Call;

    for (int h = 0; h < H; h++) {
      const int64_t bh = int64_t(b) * H + h;
      const int64_t st_off = bh * kGdpDv * kGdpDk;
      for (int i = 0; i < kGdpDv * kGdpDk; i++) {
        S[i] = state_in.data<float>()[st_off + i];
      }
      const float dt_b = dt_bias.data<float>()[h];
      const float sa = ssm_a.data<float>()[h];

      for (int t = 0; t < T_len; t++) {
        const int64_t tok = b_tok + t;
        float qss = 0.0f;
        for (int dk = 0; dk < kGdpDk; dk++) {
          const int64_t cq = int64_t(h) * kGdpDk + dk;
          float aq = 0.0f;
          for (int j = 0; j < kGdpKw; j++) {
            const int m = t - kGdpNs + j;
            const float vq = m < 0
                ? gdp_read<T>(conv_in, cb_off + int64_t(kGdpNs + m) * Call + cq)
                : gdp_read<T>(xq, (b_tok + m) * Cq + cq);
            aq += gdp_read<T>(conv_w, cq * kGdpKw + j) * vq;
          }
          aq = silu(aq);
          qn[dk] = aq;
          qss += aq * aq;
        }
        const float qf = q_scale / std::sqrt(qss + l2_eps);
        for (int dk = 0; dk < kGdpDk; dk++) {
          qn[dk] *= qf;
        }

        const float av = gdp_read<T>(alpha, tok * H + h) + dt_b;
        const float sp = av > 20.0f ? av : std::log1p(std::exp(av));
        float lg = sp * sa;
        if (decay_min < 0.0f) {
          lg = std::clamp(lg, decay_min, 0.0f);
        }
        const float decay = std::exp(lg);
        for (int i = 0; i < kGdpDv * kGdpDk; i++) {
          S[i] *= decay;
        }

        for (int u = 0; u < kGdpR; u++) {
          float kss = 0.0f;
          for (int dk = 0; dk < kGdpDk; dk++) {
            const int64_t ck_loc = (int64_t(u) * H + h) * kGdpDk + dk;
            const int64_t ck_all = Cq + ck_loc;
            float ak = 0.0f;
            for (int j = 0; j < kGdpKw; j++) {
              const int m = t - kGdpNs + j;
              const float vk = m < 0
                  ? gdp_read<T>(
                        conv_in, cb_off + int64_t(kGdpNs + m) * Call + ck_all)
                  : gdp_read<T>(xk, (b_tok + m) * Ck + ck_loc);
              ak += gdp_read<T>(conv_w, ck_all * kGdpKw + j) * vk;
            }
            ak = silu(ak);
            kn[dk] = ak;
            kss += ak * ak;
          }
          const float kf = 1.0f / std::sqrt(kss + l2_eps);
          for (int dk = 0; dk < kGdpDk; dk++) {
            kn[dk] *= kf;
          }

          for (int dv = 0; dv < kGdpDv; dv++) {
            const int64_t cv_loc = (int64_t(u) * H + h) * kGdpDv + dv;
            const int64_t cv_all = Cq + Ck + cv_loc;
            float vv = 0.0f;
            for (int j = 0; j < kGdpKw; j++) {
              const int m = t - kGdpNs + j;
              const float vr = m < 0
                  ? gdp_read<T>(
                        conv_in, cb_off + int64_t(kGdpNs + m) * Call + cv_all)
                  : gdp_read<T>(xv, (b_tok + m) * Cv + cv_loc);
              vv += gdp_read<T>(conv_w, cv_all * kGdpKw + j) * vr;
            }
            vn[dv] = silu(vv);
          }

          const float beta =
              sigmoid(gdp_read<T>(b_logit, (tok * kGdpR + u) * H + h));
          for (int dv = 0; dv < kGdpDv; dv++) {
            float dot = 0.0f;
            float* srow = &S[dv * kGdpDk];
            for (int dk = 0; dk < kGdpDk; dk++) {
              dot += srow[dk] * kn[dk];
            }
            const float delta = beta * (vn[dv] - dot);
            for (int dk = 0; dk < kGdpDk; dk++) {
              srow[dk] += delta * kn[dk];
            }
          }
        }

        const int64_t out_base = tok * HDv + int64_t(h) * kGdpDv;
        float oss = 0.0f;
        for (int dv = 0; dv < kGdpDv; dv++) {
          float dot = 0.0f;
          const float* srow = &S[dv * kGdpDk];
          for (int dk = 0; dk < kGdpDk; dk++) {
            dot += srow[dk] * qn[dk];
          }
          const float gv = silu(gdp_read<T>(gate, out_base + dv));
          const float val = dot * gv;
          ov[dv] = val;
          oss += val * val;
        }
        const float inv = 1.0f / std::sqrt(oss / float(kGdpDv) + norm_eps);
        for (int dv = 0; dv < kGdpDv; dv++) {
          gdp_write<T>(
              y,
              out_base + dv,
              ov[dv] * inv * gdp_read<T>(ssm_norm, int64_t(h) * kGdpDv + dv));
        }
      }

      for (int i = 0; i < kGdpDv * kGdpDk; i++) {
        state_out.data<float>()[st_off + i] = S[i];
      }

      for (int slot = 0; slot < kGdpNs; slot++) {
        const int src_t = T_len - kGdpNs + slot;
        const int64_t dst_row = cb_off + int64_t(slot) * Call;
        for (int dk = 0; dk < kGdpDk; dk++) {
          const int64_t cq = int64_t(h) * kGdpDk + dk;
          if (src_t < 0) {
            const int64_t cs = cb_off + int64_t(kGdpNs + src_t) * Call;
            gdp_write<T>(conv_out, dst_row + cq, gdp_read<T>(conv_in, cs + cq));
            for (int u = 0; u < kGdpR; u++) {
              const int64_t ck = Cq + (int64_t(u) * H + h) * kGdpDk + dk;
              gdp_write<T>(
                  conv_out, dst_row + ck, gdp_read<T>(conv_in, cs + ck));
            }
          } else {
            const int64_t tok = b_tok + src_t;
            gdp_write<T>(
                conv_out, dst_row + cq, gdp_read<T>(xq, tok * Cq + cq));
            for (int u = 0; u < kGdpR; u++) {
              const int64_t ck_loc = (int64_t(u) * H + h) * kGdpDk + dk;
              gdp_write<T>(
                  conv_out,
                  dst_row + Cq + ck_loc,
                  gdp_read<T>(xk, tok * Ck + ck_loc));
            }
          }
        }
        for (int u = 0; u < kGdpR; u++) {
          for (int dv = 0; dv < kGdpDv; dv++) {
            const int64_t cv_loc = (int64_t(u) * H + h) * kGdpDv + dv;
            const int64_t cv_all = Cq + Ck + cv_loc;
            if (src_t < 0) {
              const int64_t cs = cb_off + int64_t(kGdpNs + src_t) * Call;
              gdp_write<T>(
                  conv_out,
                  dst_row + cv_all,
                  gdp_read<T>(conv_in, cs + cv_all));
            } else {
              const int64_t tok = b_tok + src_t;
              gdp_write<T>(
                  conv_out,
                  dst_row + cv_all,
                  gdp_read<T>(xv, tok * Cv + cv_loc));
            }
          }
        }
      }
    }
  }
}

} // namespace

bool KQuantGdpChunk::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantGdpChunk&>(other);
  return decay_min_ == o.decay_min_ && q_scale_ == o.q_scale_ &&
      l2_eps_ == o.l2_eps_ && norm_eps_ == o.norm_eps_;
}

std::vector<mx::Shape> KQuantGdpChunk::output_shapes(
    const std::vector<mx::array>& inputs) {
  const auto& xq = inputs[0];
  const auto& conv_in = inputs[3];
  const auto& alpha = inputs[5];
  const auto& state_in = inputs[10];
  const int B = xq.shape(0);
  const int T = xq.shape(1);
  const int H = alpha.shape(2);
  return {
      {B, T, H, kGdpDv},
      conv_in.shape(),
      state_in.shape(),
  };
}

void KQuantGdpChunk::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& y = outputs[0];
  auto& conv_out = outputs[1];
  auto& state_out = outputs[2];
  y.set_data(mx::allocator::malloc(y.nbytes()));
  conv_out.set_data(mx::allocator::malloc(conv_out.nbytes()));
  state_out.set_data(mx::allocator::malloc(state_out.nbytes()));

  auto& encoder = mx::cpu::get_command_encoder(stream());
  std::vector<mx::array> ins_w;
  ins_w.reserve(inputs.size());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
    ins_w.push_back(mx::array::unsafe_weak_copy(in));
  }
  encoder.set_output_array(y);
  encoder.set_output_array(conv_out);
  encoder.set_output_array(state_out);

  auto y_w = mx::array::unsafe_weak_copy(y);
  auto co_w = mx::array::unsafe_weak_copy(conv_out);
  auto so_w = mx::array::unsafe_weak_copy(state_out);
  const float decay_min = decay_min_;
  const float q_scale = q_scale_;
  const float l2_eps = l2_eps_;
  const float norm_eps = norm_eps_;

  encoder.dispatch([ins = std::move(ins_w),
                    y_w = std::move(y_w),
                    co_w = std::move(co_w),
                    so_w = std::move(so_w),
                    decay_min,
                    q_scale,
                    l2_eps,
                    norm_eps]() mutable {
    const auto dt = ins[0].dtype();
    if (dt == mx::bfloat16) {
      gdp_chunk_cpu_impl<mx::bfloat16_t>(
          ins[0],
          ins[1],
          ins[2],
          ins[3],
          ins[4],
          ins[5],
          ins[6],
          ins[7],
          ins[8],
          ins[9],
          ins[10],
          ins[11],
          y_w,
          co_w,
          so_w,
          decay_min,
          q_scale,
          l2_eps,
          norm_eps);
    } else if (dt == mx::float16) {
      gdp_chunk_cpu_impl<mx::float16_t>(
          ins[0],
          ins[1],
          ins[2],
          ins[3],
          ins[4],
          ins[5],
          ins[6],
          ins[7],
          ins[8],
          ins[9],
          ins[10],
          ins[11],
          y_w,
          co_w,
          so_w,
          decay_min,
          q_scale,
          l2_eps,
          norm_eps);
    } else if (dt == mx::float32) {
      gdp_chunk_cpu_impl<float>(
          ins[0],
          ins[1],
          ins[2],
          ins[3],
          ins[4],
          ins[5],
          ins[6],
          ins[7],
          ins[8],
          ins[9],
          ins[10],
          ins[11],
          y_w,
          co_w,
          so_w,
          decay_min,
          q_scale,
          l2_eps,
          norm_eps);
    } else {
      throw std::runtime_error(
          "[mlx_kquant.gdp_chunk_nax] unsupported dtype on CPU path.");
    }
  });
}

#ifdef _METAL_

void KQuantGdpChunk::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  if (!kq_is_nax_available()) {
    throw std::runtime_error(
        "[mlx_kquant.gdp_chunk_nax] requires tensor-op (NAX) hardware; "
        "check mlx_kquant.nax_available().");
  }
  const auto dt = inputs[0].dtype();
  if (dt != mx::bfloat16 && dt != mx::float16) {
    throw std::runtime_error(
        "[mlx_kquant.gdp_chunk_nax] Metal kernel requires bfloat16 or float16.");
  }

  const mx::array xq = kq_x_aligned_gpu(inputs[0], s, "gdp_chunk_nax xq", 8);
  const mx::array xk = kq_x_aligned_gpu(inputs[1], s, "gdp_chunk_nax xk", 8);
  const mx::array xv = kq_x_aligned_gpu(inputs[2], s, "gdp_chunk_nax xv", 8);
  const mx::array conv_in =
      kq_x_aligned_gpu(inputs[3], s, "gdp_chunk_nax conv_in", 8);
  const mx::array conv_w =
      kq_x_aligned_gpu(inputs[4], s, "gdp_chunk_nax conv_w", 8);
  const mx::array alpha =
      kq_x_aligned_gpu(inputs[5], s, "gdp_chunk_nax alpha", 4);
  const mx::array dt_bias =
      kq_x_aligned_gpu(inputs[6], s, "gdp_chunk_nax dt_bias", 4);
  const mx::array ssm_a =
      kq_x_aligned_gpu(inputs[7], s, "gdp_chunk_nax ssm_a", 4);
  const mx::array b_logit =
      kq_x_aligned_gpu(inputs[8], s, "gdp_chunk_nax b_logit", 4);
  const mx::array gate =
      kq_x_aligned_gpu(inputs[9], s, "gdp_chunk_nax gate", 8);
  const mx::array state_in =
      kq_x_aligned_gpu(inputs[10], s, "gdp_chunk_nax state_in", 16);
  const mx::array ssm_norm =
      kq_x_aligned_gpu(inputs[11], s, "gdp_chunk_nax ssm_norm", 4);

  auto& y = outputs[0];
  auto& conv_out = outputs[1];
  auto& state_out = outputs[2];
  y.set_data(mx::allocator::malloc(y.nbytes()));
  conv_out.set_data(mx::allocator::malloc(conv_out.nbytes()));
  state_out.set_data(mx::allocator::malloc(state_out.nbytes()));

  const int B = xq.shape(0);
  const int T = xq.shape(1);
  const int H = alpha.shape(2);
  const int NC = (T + kGdpCTok - 1) / kGdpCTok;
  if (B <= 0 || T <= 0 || H <= 0) {
    return;
  }

  struct {
    int B;
    int T;
    int H;
    int NC;
    int q_stride;
    int k_stride;
    int v_stride;
    int c_all;
    float decay_min;
    float q_scale;
    float l2_eps;
    float norm_eps;
    uint64_t off_q;
    uint64_t off_k;
    uint64_t off_v;
    uint64_t off_w;
    uint64_t off_u;
    uint64_t off_kdt;
    uint64_t off_m;
    uint64_t off_lg;
    uint64_t off_bt;
    uint64_t off_gend;
  } args{};
  args.B = B;
  args.T = T;
  args.H = H;
  args.NC = NC;
  args.q_stride = H * kGdpDk;
  args.k_stride = kGdpR * H * kGdpDk;
  args.v_stride = kGdpR * H * kGdpDv;
  args.c_all = args.q_stride + args.k_stride + args.v_stride;
  args.decay_min = decay_min_;
  args.q_scale = q_scale_;
  args.l2_eps = l2_eps_;
  args.norm_eps = norm_eps_;

  const uint64_t BH = uint64_t(B) * uint64_t(H);
  const uint64_t q_pad = uint64_t(NC) * kGdpCQt;
  const uint64_t k_pad = uint64_t(NC) * kGdpCStep;
  uint64_t off = 0;
  auto alloc_off = [&](uint64_t bytes) -> uint64_t {
    uint64_t cur = off;
    off = align_up_16(off + bytes);
    return cur;
  };
  args.off_q = alloc_off(BH * q_pad * kGdpDk * 2ull);
  args.off_k = alloc_off(BH * k_pad * kGdpDk * 2ull);
  args.off_v = alloc_off(BH * k_pad * kGdpDv * 2ull);
  args.off_w = alloc_off(BH * k_pad * kGdpDk * 2ull);
  args.off_u = alloc_off(BH * k_pad * kGdpDv * 2ull);
  args.off_kdt = alloc_off(BH * uint64_t(NC) * kGdpDk * kGdpCStep * 2ull);
  args.off_m = alloc_off(BH * uint64_t(NC) * kGdpCQt * kGdpCStep * 2ull);
  args.off_lg = alloc_off(BH * k_pad * 4ull);
  args.off_bt = alloc_off(BH * k_pad * 4ull);
  args.off_gend = alloc_off(BH * uint64_t(NC) * 4ull);

  if (off > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "[mlx_kquant.gdp_chunk_nax] scratch buffer exceeds INT32_MAX bytes; "
        "chunk T into smaller segments.");
  }
  mx::array scr({static_cast<int>(off)}, mx::uint8, nullptr, {});
  scr.set_data(mx::allocator::malloc(scr.nbytes()));

  const std::string tstr = kq_type_string(dt);
  auto k_qkv = kq_get_kernel(d, "kq_gdp_chunk_qkv_" + tstr);
  auto k_wy = kq_get_kernel(d, "kq_gdp_chunk_wy");
  auto k_rec = kq_get_kernel(d, "kq_gdp_chunk_recur_nax_" + tstr);
  auto k_norm = kq_get_kernel(d, "kq_gdp_out_norm_" + tstr);
  if (k_qkv->maxTotalThreadsPerThreadgroup() < 128 ||
      k_wy->maxTotalThreadsPerThreadgroup() < 128 ||
      k_rec->maxTotalThreadsPerThreadgroup() < 128 ||
      k_norm->maxTotalThreadsPerThreadgroup() < 32) {
    throw std::runtime_error(
        "[mlx_kquant.gdp_chunk_nax] pipeline max threads below requirement.");
  }

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(scr);

  // Stage 1: conv1d + silu + L2 norm + decay/beta.
  ce.set_compute_pipeline_state(k_qkv);
  ce.set_input_array(xq, 0);
  ce.set_input_array(xk, 1);
  ce.set_input_array(xv, 2);
  ce.set_input_array(conv_in, 3);
  ce.set_input_array(conv_w, 4);
  ce.set_input_array(alpha, 5);
  ce.set_input_array(dt_bias, 6);
  ce.set_input_array(ssm_a, 7);
  ce.set_input_array(b_logit, 8);
  ce.set_output_array(scr, 9);
  ce.set_bytes(args, 10);
  ce.dispatch_threadgroups(MTL::Size(H, NC, B), MTL::Size(128, 1, 1));

  // Stage 2: WY prep + block-16/32 inversion.
  ce.set_compute_pipeline_state(k_wy);
  ce.set_input_array(scr, 0);
  ce.set_output_array(scr, 0);
  ce.set_bytes(args, 1);
  ce.dispatch_threadgroups(MTL::Size(H, NC, B), MTL::Size(128, 1, 1));

  // Stage 3: Chunkwise recurrence + SiLU gate directly into y + conv tail.
  ce.set_compute_pipeline_state(k_rec);
  ce.set_input_array(xq, 0);
  ce.set_input_array(xk, 1);
  ce.set_input_array(xv, 2);
  ce.set_input_array(conv_in, 3);
  ce.set_input_array(gate, 4);
  ce.set_input_array(scr, 5);
  ce.set_input_array(state_in, 6);
  ce.set_output_array(y, 7);
  ce.set_output_array(conv_out, 8);
  ce.set_output_array(state_out, 9);
  ce.set_bytes(args, 10);
  ce.dispatch_threadgroups(MTL::Size(2, H, B), MTL::Size(128, 1, 1));

  // Stage 4: In-place per-head RMSNorm over DV = 64 scaled by ssm_norm.
  const size_t max_sg =
      std::max<size_t>(1, k_norm->maxTotalThreadsPerThreadgroup() / 32);
  const size_t nsg = std::min<size_t>({static_cast<size_t>(H), 8, max_sg});
  ce.set_compute_pipeline_state(k_norm);
  ce.set_input_array(y, 0);
  ce.set_output_array(y, 0);
  ce.set_input_array(ssm_norm, 1);
  ce.set_bytes(args, 2);
  ce.dispatch_threadgroups(MTL::Size(T, B, 1), MTL::Size(32, nsg, 1));
}

#else // !_METAL_

void KQuantGdpChunk::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.gdp_chunk_nax] requires a Metal build.");
}

#endif // _METAL_

std::vector<mx::array> gdp_chunk_nax(
    mx::array xq,
    mx::array xk,
    mx::array xv,
    mx::array conv_in,
    mx::array conv_w,
    mx::array alpha,
    mx::array dt_bias,
    mx::array ssm_a,
    mx::array b_logit,
    mx::array gate,
    mx::array state_in,
    mx::array ssm_norm,
    float decay_min,
    float q_scale,
    float l2_eps,
    float norm_eps,
    mx::StreamOrDevice s_) {
  const std::string op = "[mlx_kquant.gdp_chunk_nax]";
  if (xq.ndim() != 3 || xk.ndim() != 3 || xv.ndim() != 3 || alpha.ndim() != 3 ||
      b_logit.ndim() != 3 || gate.ndim() != 3) {
    throw std::invalid_argument(
        op + " xq, xk, xv, alpha, b_logit, gate must be 3-D [B, T, ...].");
  }
  const int B = xq.shape(0);
  const int T = xq.shape(1);
  const int H = alpha.shape(2);
  const int Cq = H * kGdpDk;
  const int Ck = kGdpR * H * kGdpDk;
  const int Cv = kGdpR * H * kGdpDv;
  const int Call = Cq + Ck + Cv;
  const int HDv = H * kGdpDv;
  if (B <= 0 || T <= 0 || H <= 0) {
    throw std::invalid_argument(op + " B, T, H must be positive.");
  }
  if (xq.shape(2) != Cq || xk.shape(0) != B || xk.shape(1) != T ||
      xk.shape(2) != Ck || xv.shape(0) != B || xv.shape(1) != T ||
      xv.shape(2) != Cv || alpha.shape(0) != B || alpha.shape(1) != T ||
      b_logit.shape(0) != B || b_logit.shape(1) != T ||
      b_logit.shape(2) != kGdpR * H || gate.shape(0) != B ||
      gate.shape(1) != T || gate.shape(2) != HDv) {
    throw std::invalid_argument(
        op + " mismatched projection shapes for DK=128, DV=64, R=3.");
  }
  if (conv_in.ndim() != 3 || conv_in.shape(0) != B ||
      conv_in.shape(1) != kGdpNs || conv_in.shape(2) != Call ||
      conv_w.ndim() != 2 || conv_w.shape(0) != Call ||
      conv_w.shape(1) != kGdpKw) {
    throw std::invalid_argument(
        op + " expected conv_in [B, 3, c_all] and conv_w [c_all, 4].");
  }
  if (dt_bias.ndim() != 1 || dt_bias.shape(0) != H || ssm_a.ndim() != 1 ||
      ssm_a.shape(0) != H || ssm_norm.ndim() != 1 || ssm_norm.shape(0) != HDv ||
      state_in.ndim() != 4 || state_in.shape(0) != B ||
      state_in.shape(1) != H || state_in.shape(2) != kGdpDv ||
      state_in.shape(3) != kGdpDk) {
    throw std::invalid_argument(
        op +
        " expected dt_bias/ssm_a [H], ssm_norm [H*64], state_in [B,H,64,128].");
  }
  auto dt = xq.dtype();
  if (dt != mx::bfloat16 && dt != mx::float16 && dt != mx::float32) {
    throw std::invalid_argument(
        op + " xq dtype must be bfloat16, float16, or float32.");
  }
  if (!std::isfinite(decay_min) || !std::isfinite(q_scale) ||
      !std::isfinite(l2_eps) || !std::isfinite(norm_eps) || l2_eps <= 0.0f ||
      norm_eps <= 0.0f) {
    throw std::invalid_argument(
        op +
        " decay_min and q_scale must be finite; l2_eps and norm_eps must be "
        "finite and positive.");
  }

  auto s = mx::to_stream(s_);
  auto cast_c = [&](const mx::array& a, mx::Dtype target) {
    return mx::contiguous(mx::astype(a, target, s), false, s);
  };
  std::vector<mx::array> ins = {
      cast_c(xq, dt),
      cast_c(xk, dt),
      cast_c(xv, dt),
      cast_c(conv_in, dt),
      cast_c(conv_w, dt),
      cast_c(alpha, dt),
      cast_c(dt_bias, mx::float32),
      cast_c(ssm_a, mx::float32),
      cast_c(b_logit, dt),
      cast_c(gate, dt),
      cast_c(state_in, mx::float32),
      cast_c(ssm_norm, dt),
  };
  return mx::array::make_arrays(
      {{B, T, H, kGdpDv}, {B, kGdpNs, Call}, {B, H, kGdpDv, kGdpDk}},
      {dt, dt, mx::float32},
      std::make_shared<KQuantGdpChunk>(s, decay_min, q_scale, l2_eps, norm_eps),
      std::move(ins));
}

} // namespace mlx_kquant

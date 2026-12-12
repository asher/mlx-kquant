// Chunked GDN (scalar per-head gated delta rule) prefill ops.
//
// The Metal path runs the three-stage chunk-parallel NAX WY kernels in
// kq_gdn_chunk_nax.h (prep, inter-chunk state scan with 8 TGs/head, and
// parallel output over 32-token chunks); the CPU path is the
// token-sequential recurrence in fp32.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kquant.h"
#include "kquant_internal.h"

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "kquant_metal_internal.h"
#include "mlx/backend/metal/device.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

namespace {

constexpr int kGdnDim = 128;

float gdn_logaddexp_cpu(float x, float y) {
  if (std::isnan(x) || std::isnan(y)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float inf = std::numeric_limits<float>::infinity();
  const float maxval = std::max(x, y);
  const float minval = std::min(x, y);
  return (minval == -inf || maxval == inf)
      ? maxval
      : (maxval + std::log1p(std::exp(minval - maxval)));
}

template <typename T>
float gdn_sigmoid_cpu(T x) {
  const float xf = static_cast<float>(x);
  const float y = 1.0f / (1.0f + std::exp(std::abs(xf)));
  return static_cast<float>(static_cast<T>(xf < 0.0f ? y : 1.0f - y));
}

template <typename T>
void gdn_chunk_cpu_impl(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& gate,
    const mx::array& beta,
    const mx::array& state,
    mx::array& y,
    mx::array& state_out,
    bool gated,
    bool tiled,
    bool out_gated,
    float norm_eps,
    const float* alog,
    const float* dtb,
    const T* zp,
    const T* wtp) {
  const int B = q.shape(0);
  const int Tlen = q.shape(1);
  const int Hk = q.shape(2);
  const int Hv = v.shape(2);
  const int D = q.shape(3);
  const T* qp = q.data<T>();
  const T* kp = k.data<T>();
  const T* vp = v.data<T>();
  const float* lgp = gated ? nullptr : gate.data<float>();
  const T* bap = gated ? gate.data<T>() : nullptr;
  const float* bp = gated ? nullptr : beta.data<float>();
  const float* sp = state.data<float>();
  T* yp = y.data<T>();
  float* so = state_out.data<float>();
  std::vector<float> S(static_cast<size_t>(D) * D);
  std::vector<float> kk(D), qq(D);
  for (int b = 0; b < B; ++b) {
    for (int hv = 0; hv < Hv; ++hv) {
      const int hk = tiled ? (hv % Hk) : (hv / (Hv / Hk));
      const size_t sbase = (static_cast<size_t>(b) * Hv + hv) * D * D;
      for (size_t i = 0; i < S.size(); ++i) {
        S[i] = sp[sbase + i];
      }
      const float a_neg = gated ? -std::exp(alog[hv]) : 0.0f;
      const float dt_h = gated ? dtb[hv] : 0.0f;
      for (int t = 0; t < Tlen; ++t) {
        const size_t k_off =
            ((static_cast<size_t>(b) * Tlen + t) * Hk + hk) * D;
        const size_t v_row = (static_cast<size_t>(b) * Tlen + t) * Hv + hv;
        const size_t v_off = v_row * D;
        for (int d = 0; d < D; ++d) {
          kk[d] = static_cast<float>(kp[k_off + d]);
          qq[d] = static_cast<float>(qp[k_off + d]);
        }
        float gt = 1.0f;
        float bt = 0.0f;
        if (gated) {
          const size_t bi = (static_cast<size_t>(b) * Tlen + t) *
              (2 * static_cast<size_t>(Hv));
          const float av = static_cast<float>(bap[bi + Hv + hv]);
          gt = std::exp(a_neg * gdn_logaddexp_cpu(av + dt_h, 0.0f));
          bt = gdn_sigmoid_cpu<T>(bap[bi + hv]);
        } else {
          gt = std::exp(lgp[v_row]);
          bt = bp[v_row];
        }
        for (int dv = 0; dv < D; ++dv) {
          float* s = S.data() + static_cast<size_t>(dv) * D;
          float kv = 0.0f;
          for (int d = 0; d < D; ++d) {
            s[d] *= gt;
            kv += s[d] * kk[d];
          }
          const float delta = (static_cast<float>(vp[v_off + dv]) - kv) * bt;
          float o = 0.0f;
          for (int d = 0; d < D; ++d) {
            s[d] += kk[d] * delta;
            o += s[d] * qq[d];
          }
          yp[v_off + dv] = static_cast<T>(o);
        }
        if (out_gated) {
          float acc = 0.0f;
          for (int dv = 0; dv < D; ++dv) {
            const float xi = static_cast<float>(yp[v_off + dv]);
            acc += xi * xi;
          }
          const float inv = 1.0f / std::sqrt(acc / float(D) + norm_eps);
          for (int dv = 0; dv < D; ++dv) {
            const T n = static_cast<T>(
                static_cast<float>(wtp[dv]) *
                static_cast<float>(
                    static_cast<T>(static_cast<float>(yp[v_off + dv]) * inv)));
            const float sg = gdn_sigmoid_cpu<T>(zp[v_off + dv]);
            yp[v_off + dv] = static_cast<T>(static_cast<float>(n) * sg);
          }
        }
      }
      for (size_t i = 0; i < S.size(); ++i) {
        so[sbase + i] = S[i];
      }
    }
  }
}

} // namespace

void KQuantGdnChunk::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& y = outputs[0];
  auto& so = outputs[1];
  y.set_data(mx::allocator::malloc(y.nbytes()));
  so.set_data(mx::allocator::malloc(so.nbytes()));
  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    encoder.set_input_array(in);
  }
  encoder.set_output_array(y);
  encoder.set_output_array(so);
  const bool gated = gated_;
  const bool tiled = tiled_;
  const bool out_gated = out_gated_;
  const float norm_eps = norm_eps_;
  auto alog_a = gated ? inputs[6] : inputs[3];
  auto dtb_a = gated ? inputs[7] : inputs[3];
  const size_t z_idx = gated ? 8 : 6;
  auto z_a = out_gated ? inputs[z_idx] : inputs[2];
  auto wt_a = out_gated ? inputs[z_idx + 1] : inputs[2];
  encoder.dispatch([q = mx::array::unsafe_weak_copy(inputs[0]),
                    k = mx::array::unsafe_weak_copy(inputs[1]),
                    v = mx::array::unsafe_weak_copy(inputs[2]),
                    gate = mx::array::unsafe_weak_copy(inputs[3]),
                    beta = mx::array::unsafe_weak_copy(inputs[4]),
                    state = mx::array::unsafe_weak_copy(inputs[5]),
                    alog_a = mx::array::unsafe_weak_copy(alog_a),
                    dtb_a = mx::array::unsafe_weak_copy(dtb_a),
                    z_a = mx::array::unsafe_weak_copy(z_a),
                    wt_a = mx::array::unsafe_weak_copy(wt_a),
                    y = mx::array::unsafe_weak_copy(y),
                    so = mx::array::unsafe_weak_copy(so),
                    gated,
                    tiled,
                    out_gated,
                    norm_eps]() mutable {
    const float* alog = gated ? alog_a.data<float>() : nullptr;
    const float* dtb = gated ? dtb_a.data<float>() : nullptr;
    switch (q.dtype()) {
      case mx::float16:
        gdn_chunk_cpu_impl<mx::float16_t>(
            q,
            k,
            v,
            gate,
            beta,
            state,
            y,
            so,
            gated,
            tiled,
            out_gated,
            norm_eps,
            alog,
            dtb,
            out_gated ? z_a.data<mx::float16_t>() : nullptr,
            out_gated ? wt_a.data<mx::float16_t>() : nullptr);
        break;
      case mx::bfloat16:
        gdn_chunk_cpu_impl<mx::bfloat16_t>(
            q,
            k,
            v,
            gate,
            beta,
            state,
            y,
            so,
            gated,
            tiled,
            out_gated,
            norm_eps,
            alog,
            dtb,
            out_gated ? z_a.data<mx::bfloat16_t>() : nullptr,
            out_gated ? wt_a.data<mx::bfloat16_t>() : nullptr);
        break;
      case mx::float32:
        gdn_chunk_cpu_impl<float>(
            q,
            k,
            v,
            gate,
            beta,
            state,
            y,
            so,
            gated,
            tiled,
            out_gated,
            norm_eps,
            alog,
            dtb,
            out_gated ? z_a.data<float>() : nullptr,
            out_gated ? wt_a.data<float>() : nullptr);
        break;
      default:
        throw std::runtime_error(
            "[mlx_kquant.gdn_chunk] unsupported dtype on the CPU path.");
    }
  });
}

#ifdef _METAL_

void KQuantGdnChunk::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  if (!kq_is_nax_available()) {
    throw std::runtime_error(
        "[mlx_kquant.gdn_chunk] requires tensor-op (NAX) hardware; check "
        "mlx_kquant.nax_available() and use the sequential kernel elsewhere.");
  }
  if (inputs[0].dtype() != mx::float16 && inputs[0].dtype() != mx::bfloat16) {
    throw std::runtime_error(
        "[mlx_kquant.gdn_chunk] the Metal kernel takes float16 or bfloat16 "
        "q, k and v.");
  }
  auto& y = outputs[0];
  auto& so = outputs[1];
  y.set_data(mx::allocator::malloc(y.nbytes()));
  so.set_data(mx::allocator::malloc(so.nbytes()));

  const mx::array q = kq_x_aligned_gpu(inputs[0], s, "gdn_chunk q", 8);
  const mx::array k = kq_x_aligned_gpu(inputs[1], s, "gdn_chunk k", 8);
  const mx::array v = kq_x_aligned_gpu(inputs[2], s, "gdn_chunk v", 8);
  const mx::array state = kq_x_aligned_gpu(inputs[5], s, "gdn_chunk state", 16);
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int Hk = q.shape(2);
  const int Hv = v.shape(2);

  const size_t z_idx = gated_ ? 8 : 6;
  const mx::array z_in =
      out_gated_ ? kq_x_aligned_gpu(inputs[z_idx], s, "gdn_chunk z", 8) : v;
  const mx::array wt_in = out_gated_
      ? kq_x_aligned_gpu(inputs[z_idx + 1], s, "gdn_chunk norm_weight", 8)
      : v;

  const std::string tstr = kq_type_string(q.dtype());
  const int kChunk = 32;
  const char* dk_env = kq_getenv("KQ_GDN_STATE_DK_SG");
  int dk_sg =
      dk_env ? std::atoi(dk_env) : (T <= kChunk ? 1 : (B * Hv <= 48 ? 4 : 2));
  if (dk_sg != 1 && dk_sg != 2 && dk_sg != 4) {
    dk_sg = 1;
  }
  const std::string kprep_name =
      "kq_gdn_chunk_prep_nax_" + std::string(gated_ ? "gates_" : "") + tstr;
  const std::string kstate_base = "kq_gdn_chunk_state_nax_" + tstr;
  std::string kstate_name = (dk_sg == 1)
      ? kstate_base
      : ("kq_gdn_chunk_state_dk" + std::to_string(dk_sg) + "_nax_" + tstr);
  const std::string kout_name = "kq_gdn_chunk_out_nax_" + tstr;
  bool og_fc = out_gated_;
  mx::metal::MTLFCList out_fc = {
      {&og_fc, MTL::DataType::DataTypeBool, 451},
  };
  auto kprep = kq_get_kernel(d, kprep_name);
  auto kstate = kq_get_kernel(d, kstate_name);
  size_t state_tg = static_cast<size_t>(dk_sg) * 32;
  if (dk_sg > 1 && kstate->maxTotalThreadsPerThreadgroup() < state_tg) {
    dk_sg = 1;
    state_tg = 32;
    kstate = kq_get_kernel(d, kstate_base);
  }
  auto kout = kq_get_kernel(
      d, kout_name, kout_name + (out_gated_ ? "_gated" : "_plain"), out_fc);
  if (kprep->maxTotalThreadsPerThreadgroup() < 128 ||
      kstate->maxTotalThreadsPerThreadgroup() < state_tg ||
      kout->maxTotalThreadsPerThreadgroup() < 128) {
    throw std::runtime_error(
        "[mlx_kquant.gdn_chunk] pipeline max threads below requirement.");
  }

  const int NC = (T + kChunk - 1) / kChunk;
  const int total_chunks = B * Hv * NC;
  const int tiled_i = tiled_ ? 1 : 0;

  mx::array w_buf({total_chunks, kChunk, kGdnDim}, mx::bfloat16, nullptr, {});
  mx::array u_buf({total_chunks, kGdnDim, kChunk}, mx::bfloat16, nullptr, {});
  mx::array o_inter({total_chunks, kGdnDim, kChunk}, mx::bfloat16, nullptr, {});
  mx::array p_buf({total_chunks, kChunk, kChunk}, mx::float32, nullptr, {});
  mx::array gam_buf({total_chunks, kChunk}, mx::float32, nullptr, {});
  w_buf.set_data(mx::allocator::malloc(w_buf.nbytes()));
  u_buf.set_data(mx::allocator::malloc(u_buf.nbytes()));
  o_inter.set_data(mx::allocator::malloc(o_inter.nbytes()));
  p_buf.set_data(mx::allocator::malloc(p_buf.nbytes()));
  gam_buf.set_data(mx::allocator::malloc(gam_buf.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(w_buf);
  ce.add_temporary(u_buf);
  ce.add_temporary(o_inter);
  ce.add_temporary(p_buf);
  ce.add_temporary(gam_buf);

  // Stage 1: per-chunk parallel WY prep.
  ce.set_compute_pipeline_state(kprep);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(v, 2);
  ce.set_input_array(inputs[3], 3);
  ce.set_input_array(inputs[4], 4);
  ce.set_input_array(gated_ ? inputs[6] : inputs[4], 5);
  ce.set_input_array(gated_ ? inputs[7] : inputs[5], 6);
  ce.set_output_array(w_buf, 7);
  ce.set_output_array(u_buf, 8);
  ce.set_output_array(p_buf, 9);
  ce.set_output_array(gam_buf, 10);
  ce.set_bytes(T, 11);
  ce.set_bytes(Hk, 12);
  ce.set_bytes(Hv, 13);
  ce.set_bytes(NC, 14);
  ce.set_bytes(tiled_i, 15);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(total_chunks), 1, 1), MTL::Size(128, 1, 1));

  // Stage 2: inter-chunk state recurrence (dk1/dk2/dk4, in-place u_buf).
  ce.set_compute_pipeline_state(kstate);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(w_buf, 2);
  ce.set_input_array(u_buf, 3);
  ce.set_output_array(u_buf, 3);
  ce.set_input_array(gam_buf, 4);
  ce.set_input_array(state, 5);
  ce.set_output_array(o_inter, 6);
  ce.set_output_array(so, 7);
  ce.set_bytes(T, 8);
  ce.set_bytes(Hk, 9);
  ce.set_bytes(Hv, 10);
  ce.set_bytes(NC, 11);
  ce.set_bytes(tiled_i, 12);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(B) * Hv * 8, 1, 1),
      MTL::Size(state_tg, 1, 1));

  // Stage 3: per-chunk parallel output O = O_inter + P U (optional fused gate).
  ce.set_compute_pipeline_state(kout);
  ce.set_input_array(u_buf, 0);
  ce.set_input_array(o_inter, 1);
  ce.set_input_array(p_buf, 2);
  ce.set_output_array(y, 3);
  ce.set_bytes(T, 4);
  ce.set_bytes(Hv, 5);
  ce.set_bytes(NC, 6);
  if (out_gated_) {
    ce.set_input_array(z_in, 7);
    ce.set_input_array(wt_in, 8);
    ce.set_bytes(norm_eps_, 9);
  }
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(total_chunks), 1, 1), MTL::Size(128, 1, 1));
}

#else // !_METAL_

void KQuantGdnChunk::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[mlx_kquant.gdn_chunk] requires a Metal build.");
}

#endif

std::vector<mx::Shape> KQuantGdnChunk::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[2].shape(), inputs[5].shape()};
}

bool KQuantGdnChunk::is_equivalent(const mx::Primitive& other) const {
  const auto& o = static_cast<const KQuantGdnChunk&>(other);
  return gated_ == o.gated_ && tiled_ == o.tiled_ &&
      out_gated_ == o.out_gated_ && norm_eps_ == o.norm_eps_;
}

namespace {

std::vector<mx::array> gdn_chunk_impl(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array gate,
    mx::array beta,
    mx::array state,
    bool gated,
    bool tiled,
    mx::array a_log,
    mx::array dt_bias,
    std::optional<mx::array> z,
    std::optional<mx::array> norm_weight,
    float norm_eps,
    mx::Stream s) {
  const char* op =
      gated ? "[mlx_kquant.gdn_chunk_gates]" : "[mlx_kquant.gdn_chunk]";
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    throw std::invalid_argument(
        std::string(op) + " q, k and v must be 4-D [B, T, H, 128].");
  }
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int Hk = q.shape(2);
  const int D = q.shape(3);
  const int Hv = v.shape(2);
  if (D != kGdnDim || v.shape(3) != kGdnDim) {
    throw std::invalid_argument(
        std::string(op) + " only head_dim 128 is supported.");
  }
  if (k.shape() != q.shape()) {
    throw std::invalid_argument(
        std::string(op) + " q and k must share one shape.");
  }
  if (v.shape(0) != B || v.shape(1) != T || Hk <= 0 || Hv <= 0 ||
      Hv % Hk != 0) {
    throw std::invalid_argument(
        std::string(op) +
        " v must be [B, T, Hv, 128] with Hv a positive multiple of Hk.");
  }
  if (state.ndim() != 4 || state.shape(0) != B || state.shape(1) != Hv ||
      state.shape(2) != D || state.shape(3) != D) {
    throw std::invalid_argument(
        std::string(op) + " state must be [B, Hv, 128, 128].");
  }
  auto dt = q.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16 && dt != mx::float32) {
    throw std::invalid_argument(
        std::string(op) + " q must be float16, bfloat16 or float32.");
  }
  if (k.dtype() != dt || v.dtype() != dt) {
    throw std::invalid_argument(
        std::string(op) + " q, k and v must share a dtype.");
  }
  if (gated) {
    if (gate.ndim() != 3 || gate.shape(0) != B || gate.shape(1) != T ||
        gate.shape(2) != 2 * Hv) {
      throw std::invalid_argument(
          std::string(op) + " ba must be [B, T, 2 * Hv].");
    }
    if (gate.dtype() != dt) {
      throw std::invalid_argument(
          std::string(op) + " ba must share the q dtype.");
    }
    if (a_log.ndim() != 1 || a_log.shape(0) != Hv) {
      throw std::invalid_argument(std::string(op) + " a_log must be [Hv].");
    }
    if (dt_bias.ndim() != 1 || dt_bias.shape(0) != Hv) {
      throw std::invalid_argument(std::string(op) + " dt_bias must be [Hv].");
    }
  } else {
    if (gate.ndim() != 3 || gate.shape(0) != B || gate.shape(1) != T ||
        gate.shape(2) != Hv) {
      throw std::invalid_argument(
          std::string(op) + " log_g must be [B, T, Hv].");
    }
    if (beta.ndim() != 3 || beta.shape(0) != B || beta.shape(1) != T ||
        beta.shape(2) != Hv) {
      throw std::invalid_argument(
          std::string(op) + " beta must be [B, T, Hv].");
    }
  }
  if (B < 1 || T < 1) {
    throw std::invalid_argument(std::string(op) + " B and T must be positive.");
  }
  const bool out_gated = z.has_value() || norm_weight.has_value();
  if (out_gated) {
    if (!z.has_value() || !norm_weight.has_value()) {
      throw std::invalid_argument(
          std::string(op) +
          " z and norm_weight must both be provided for fused output gating.");
    }
    if (z->shape() != v.shape() || z->dtype() != dt) {
      throw std::invalid_argument(
          std::string(op) + " z must match v's shape and dtype.");
    }
    if (norm_weight->ndim() != 1 || norm_weight->shape(0) != kGdnDim ||
        norm_weight->dtype() != dt) {
      throw std::invalid_argument(
          std::string(op) + " norm_weight must be [128] matching q's dtype.");
    }
  }

  auto q_c = mx::contiguous(q, false, s);
  auto k_c = mx::contiguous(k, false, s);
  auto v_c = mx::contiguous(v, false, s);
  auto state_c = mx::contiguous(mx::astype(state, mx::float32, s), false, s);
  std::vector<mx::array> ins;
  if (gated) {
    auto ba_c = mx::contiguous(gate, false, s);
    auto alog_c = mx::contiguous(mx::astype(a_log, mx::float32, s), false, s);
    auto dtb_c = mx::contiguous(mx::astype(dt_bias, mx::float32, s), false, s);
    ins = {q_c, k_c, v_c, ba_c, alog_c, state_c, alog_c, dtb_c};
  } else {
    auto lg_c = mx::contiguous(mx::astype(gate, mx::float32, s), false, s);
    auto beta_c = mx::contiguous(mx::astype(beta, mx::float32, s), false, s);
    ins = {q_c, k_c, v_c, lg_c, beta_c, state_c};
  }
  if (out_gated) {
    ins.push_back(mx::contiguous(*z, false, s));
    ins.push_back(mx::contiguous(*norm_weight, false, s));
  }

  auto prim =
      std::make_shared<KQuantGdnChunk>(s, gated, tiled, out_gated, norm_eps);
  auto outs = mx::array::make_arrays(
      {v_c.shape(), state_c.shape()}, {dt, mx::float32}, prim, ins);
  return {outs[0], outs[1]};
}

} // namespace

std::vector<mx::array> gdn_chunk(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array log_g,
    mx::array beta,
    mx::array state,
    bool tiled,
    std::optional<mx::array> z,
    std::optional<mx::array> norm_weight,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  return gdn_chunk_impl(
      q,
      k,
      v,
      log_g,
      beta,
      state,
      false,
      tiled,
      log_g,
      log_g,
      std::move(z),
      std::move(norm_weight),
      norm_eps,
      s);
}

std::vector<mx::array> gdn_chunk_gates(
    mx::array q,
    mx::array k,
    mx::array v,
    mx::array ba,
    mx::array a_log,
    mx::array dt_bias,
    mx::array state,
    bool tiled,
    std::optional<mx::array> z,
    std::optional<mx::array> norm_weight,
    float norm_eps,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  return gdn_chunk_impl(
      q,
      k,
      v,
      ba,
      a_log,
      state,
      true,
      tiled,
      a_log,
      dt_bias,
      std::move(z),
      std::move(norm_weight),
      norm_eps,
      s);
}

namespace {

inline float gdn_read_f(const mx::array& a, int64_t idx) {
  const int64_t loc = a.flags().row_contiguous
      ? idx
      : elem_to_loc64(idx, a.shape(), a.strides());
  switch (a.dtype()) {
    case mx::float32:
      return a.data<float>()[loc];
    case mx::bfloat16:
      return static_cast<float>(a.data<mx::bfloat16_t>()[loc]);
    case mx::float16:
      return static_cast<float>(a.data<mx::float16_t>()[loc]);
    default:
      return 0.0f;
  }
}

inline void gdn_write_f(mx::array& a, int64_t idx, float v) {
  switch (a.dtype()) {
    case mx::float32:
      a.data<float>()[idx] = v;
      break;
    case mx::bfloat16:
      a.data<mx::bfloat16_t>()[idx] = mx::bfloat16_t(v);
      break;
    case mx::float16:
      a.data<mx::float16_t>()[idx] = mx::float16_t(v);
      break;
    default:
      break;
  }
}

inline float gdn_round_in(mx::Dtype dt, float v) {
  if (dt == mx::bfloat16) {
    return static_cast<float>(mx::bfloat16_t(v));
  }
  if (dt == mx::float16) {
    return static_cast<float>(mx::float16_t(v));
  }
  return v;
}

inline float
gdn_q8_0_dot(const uint8_t* wr, const mx::array& x_in, int64_t x_off, int XK) {
  float res = 0.0f;
  const int nblk = XK / 32;
  for (int blk = 0; blk < nblk; ++blk) {
    const uint8_t* bp = wr + static_cast<size_t>(blk) * 34;
    mx::float16_t dh;
    std::memcpy(&dh, bp, sizeof(dh));
    const float d = static_cast<float>(dh);
    const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2);
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) {
      acc += gdn_read_f(x_in, x_off + blk * 32 + j) * static_cast<float>(qp[j]);
    }
    res += d * acc;
  }
  return res;
}

inline bool gdn_arrays_exact_same(const mx::array& a, const mx::array& b) {
  return a.buffer().ptr() == b.buffer().ptr() && a.offset() == b.offset() &&
      a.dtype() == b.dtype() && a.shape() == b.shape() &&
      a.strides() == b.strides();
}

inline std::pair<int64_t, int64_t> gdn_array_byte_span(const mx::array& a) {
  const int64_t item = static_cast<int64_t>(a.itemsize());
  const int64_t base = static_cast<int64_t>(a.offset());
  if (a.size() == 0) {
    return {base, base};
  }
  int64_t lo = 0;
  int64_t hi = 0;
  for (int i = 0; i < a.ndim(); ++i) {
    const int64_t d = static_cast<int64_t>(a.shape(i));
    if (d <= 1) {
      continue;
    }
    const int64_t span = (d - 1) * static_cast<int64_t>(a.strides()[i]);
    if (span < 0) {
      lo += span;
    } else {
      hi += span;
    }
  }
  return {base + lo * item, base + (hi + 1) * item};
}

inline bool gdn_arrays_disjoint(const mx::array& a, const mx::array& b) {
  if (a.buffer().ptr() != b.buffer().ptr() || a.size() == 0 || b.size() == 0) {
    return true;
  }
  const auto [a0, a1] = gdn_array_byte_span(a);
  const auto [b0, b1] = gdn_array_byte_span(b);
  return a1 <= b0 || b1 <= a0;
}

} // namespace

void KQuantGdnDecodeSlotted::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  const auto& conv_in = inputs[0];
  const auto& conv_out_buf = inputs[1];
  const auto& state_pool = inputs[8];
  const auto& state_out_buf = inputs[14];
  auto& y = outputs[0];
  auto& state_out = outputs[1];
  auto& conv_out = outputs[2];

  y.set_data(mx::allocator::malloc(y.nbytes()));
  const bool same_st = gdn_arrays_exact_same(state_pool, state_out_buf);
  const bool disjoint_st =
      !same_st && gdn_arrays_disjoint(state_pool, state_out_buf);
  const bool st_shared = (same_st && state_pool.flags().row_contiguous) ||
      (disjoint_st && state_out_buf.flags().row_contiguous);
  if (st_shared) {
    state_out.copy_shared_buffer(same_st ? state_pool : state_out_buf);
  } else {
    state_out.set_data(mx::allocator::malloc(state_out.nbytes()));
  }
  const bool co_shared = conv_out_buf.flags().row_contiguous &&
      gdn_arrays_disjoint(conv_in, conv_out_buf);
  if (co_shared) {
    conv_out.copy_shared_buffer(conv_out_buf);
  } else {
    conv_out.set_data(mx::allocator::malloc(conv_out.nbytes()));
  }

  auto& encoder = mx::cpu::get_command_encoder(stream());
  for (const auto& a : inputs) {
    encoder.set_input_array(a);
  }
  encoder.set_output_array(y);
  encoder.set_output_array(state_out);
  encoder.set_output_array(conv_out);

  const int Hk = Hk_;
  const int Hv = Hv_;
  const int Dk = Dk_;
  const int Dv = Dv_;
  const int K_size = K_size_;
  const bool tiled = tiled_;
  const bool gate_sigmoid = gate_sigmoid_;
  const bool qkvz_packed = qkvz_packed_;
  const int ba_fold = ba_fold_;
  const float norm_eps = norm_eps_;

  encoder.dispatch([conv_in = mx::array::unsafe_weak_copy(inputs[0]),
                    conv_out_buf = mx::array::unsafe_weak_copy(inputs[1]),
                    qkv = mx::array::unsafe_weak_copy(inputs[2]),
                    conv_w = mx::array::unsafe_weak_copy(inputs[3]),
                    a_arr = mx::array::unsafe_weak_copy(inputs[4]),
                    b_arr = mx::array::unsafe_weak_copy(inputs[5]),
                    a_log = mx::array::unsafe_weak_copy(inputs[6]),
                    dt_bias = mx::array::unsafe_weak_copy(inputs[7]),
                    state_pool = mx::array::unsafe_weak_copy(inputs[8]),
                    z_arr = mx::array::unsafe_weak_copy(inputs[9]),
                    norm_w = mx::array::unsafe_weak_copy(inputs[10]),
                    slots = mx::array::unsafe_weak_copy(inputs[11]),
                    ba_in = mx::array::unsafe_weak_copy(inputs[12]),
                    x_in = mx::array::unsafe_weak_copy(inputs[13]),
                    state_out_buf = mx::array::unsafe_weak_copy(inputs[14]),
                    y = mx::array::unsafe_weak_copy(y),
                    state_out = mx::array::unsafe_weak_copy(state_out),
                    conv_out = mx::array::unsafe_weak_copy(conv_out),
                    same_st,
                    st_shared,
                    co_shared,
                    Hk,
                    Hv,
                    Dk,
                    Dv,
                    K_size,
                    tiled,
                    gate_sigmoid,
                    qkvz_packed,
                    ba_fold,
                    norm_eps]() mutable {
    if (!st_shared) {
      const auto& src_copy = same_st ? state_pool : state_out_buf;
      const size_t item = state_out.itemsize();
      char* op = state_out.data<char>();
      const char* ip = src_copy.data<char>();
      for (int64_t i = 0; i < static_cast<int64_t>(src_copy.size()); ++i) {
        const int64_t loc =
            elem_to_loc64(i, src_copy.shape(), src_copy.strides());
        std::memcpy(op + i * item, ip + loc * item, item);
      }
    }
    if (!co_shared) {
      const size_t item = conv_out.itemsize();
      char* op = conv_out.data<char>();
      const char* ip = conv_out_buf.data<char>();
      for (int64_t i = 0; i < static_cast<int64_t>(conv_out_buf.size()); ++i) {
        const int64_t loc =
            elem_to_loc64(i, conv_out_buf.shape(), conv_out_buf.strides());
        std::memcpy(op + i * item, ip + loc * item, item);
      }
    }
    const int B = static_cast<int>(qkv.shape(0));
    const int cap = static_cast<int>(state_out.shape(0));
    const int key_dim = Hk * Dk;
    const int value_dim = Hv * Dv;
    const int conv_dim = 2 * key_dim + value_dim;
    const int64_t qkv_stride = qkvz_packed ? (conv_dim + value_dim) : conv_dim;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    const mx::Dtype in_dt = qkv.dtype();
    const int XK = (ba_fold > 0) ? static_cast<int>(x_in.shape(-1)) : 0;
    std::vector<uint8_t> ba_contig_buf;
    if (ba_fold == 2 && !ba_in.flags().row_contiguous) {
      ba_contig_buf.resize(ba_in.size());
      const uint8_t* raw = ba_in.data<uint8_t>();
      for (int64_t i = 0; i < static_cast<int64_t>(ba_in.size()); ++i) {
        ba_contig_buf[i] =
            raw[elem_to_loc64(i, ba_in.shape(), ba_in.strides())];
      }
    }
    const uint8_t* ba_q8_ptr =
        ba_contig_buf.empty() ? ba_in.data<uint8_t>() : ba_contig_buf.data();

    std::vector<float> qv(Dk), kv(Dk), vv(Dv), ov(Dv);
    for (int b = 0; b < B; ++b) {
      const int64_t sloc = slots.flags().row_contiguous
          ? static_cast<int64_t>(b)
          : elem_to_loc64(b, slots.shape(), slots.strides());
      const int slot = slots.data<int32_t>()[sloc];
      if (slot < 0 || slot >= cap) {
        for (int hv = 0; hv < Hv; ++hv) {
          const int64_t n_out = static_cast<int64_t>(b) * Hv + hv;
          for (int dv = 0; dv < Dv; ++dv) {
            gdn_write_f(y, n_out * Dv + dv, 0.0f);
          }
        }
        continue;
      }
      const int64_t cs_base =
          static_cast<int64_t>(slot) * (K_size - 1) * conv_dim;
      const int64_t cq_base = static_cast<int64_t>(b) * qkv_stride;
      auto ci_at = [&](int w, int ch) -> float {
        return (w < K_size - 1)
            ? gdn_read_f(
                  conv_in, cs_base + static_cast<int64_t>(w) * conv_dim + ch)
            : gdn_read_f(qkv, cq_base + ch);
      };
      for (int ch = 0; ch < conv_dim; ++ch) {
        for (int w = 0; w + 1 < K_size; ++w) {
          gdn_write_f(
              conv_out,
              cs_base + static_cast<int64_t>(w) * conv_dim + ch,
              ci_at(w + 1, ch));
        }
      }
      for (int hv = 0; hv < Hv; ++hv) {
        const int hk = tiled ? (hv % Hk) : (hv / (Hv / Hk));
        float qsq = 0.0f, ksq = 0.0f;
        for (int dk = 0; dk < Dk; ++dk) {
          const int qch = hk * Dk + dk;
          const int kch = key_dim + qch;
          float qa = 0.0f, ka = 0.0f;
          for (int w = 0; w < K_size; ++w) {
            qa += ci_at(w, qch) * gdn_read_f(conv_w, w * conv_dim + qch);
            ka += ci_at(w, kch) * gdn_read_f(conv_w, w * conv_dim + kch);
          }
          qa = gdn_round_in(in_dt, qa);
          ka = gdn_round_in(in_dt, ka);
          const float qs = qa / (1.0f + std::exp(-qa));
          const float ks = ka / (1.0f + std::exp(-ka));
          qv[dk] = qs;
          kv[dk] = ks;
          qsq += qs * qs;
          ksq += ks * ks;
        }
        const float qsc = inv_scale * inv_scale / std::sqrt(qsq / Dk + 1e-6f);
        const float ksc = inv_scale / std::sqrt(ksq / Dk + 1e-6f);
        for (int dk = 0; dk < Dk; ++dk) {
          qv[dk] *= qsc;
          kv[dk] *= ksc;
        }
        for (int dv = 0; dv < Dv; ++dv) {
          const int vch = 2 * key_dim + hv * Dv + dv;
          float va = 0.0f;
          for (int w = 0; w < K_size; ++w) {
            va += ci_at(w, vch) * gdn_read_f(conv_w, w * conv_dim + vch);
          }
          va = gdn_round_in(in_dt, va);
          vv[dv] = va / (1.0f + std::exp(-va));
        }

        float bv = 0.0f, av = 0.0f;
        if (ba_fold == 2) {
          const int row_bytes = (XK / 32) * 34;
          const uint8_t* bw = ba_q8_ptr + static_cast<size_t>(hv) * row_bytes;
          const uint8_t* aw =
              ba_q8_ptr + static_cast<size_t>(Hv + hv) * row_bytes;
          bv = gdn_round_in(in_dt, gdn_q8_0_dot(bw, x_in, int64_t(b) * XK, XK));
          av = gdn_round_in(in_dt, gdn_q8_0_dot(aw, x_in, int64_t(b) * XK, XK));
        } else if (ba_fold == 1) {
          float sb = 0.0f, sa = 0.0f;
          const int64_t xoff = static_cast<int64_t>(b) * XK;
          const int64_t boff = static_cast<int64_t>(hv) * XK;
          const int64_t aoff = static_cast<int64_t>(Hv + hv) * XK;
          for (int k = 0; k < XK; ++k) {
            const float xv = gdn_read_f(x_in, xoff + k);
            sb += gdn_read_f(ba_in, boff + k) * xv;
            sa += gdn_read_f(ba_in, aoff + k) * xv;
          }
          bv = (x_in.dtype() == mx::float32) ? sb : gdn_round_in(in_dt, sb);
          av = (x_in.dtype() == mx::float32) ? sa : gdn_round_in(in_dt, sa);
        } else {
          const int64_t idx = static_cast<int64_t>(b) * Hv + hv;
          bv = gdn_read_f(b_arr, idx);
          av = gdn_read_f(a_arr, idx);
        }
        const float ab = av + gdn_read_f(dt_bias, hv);
        const float sp_v = (ab > 20.0f) ? ab : std::log1p(std::exp(ab));
        const float g = std::exp(-std::exp(gdn_read_f(a_log, hv)) * sp_v);
        const float beta = 1.0f / (1.0f + std::exp(-bv));

        const int64_t n_slot = static_cast<int64_t>(slot) * Hv + hv;
        const auto& state_src =
            (same_st && !st_shared) ? state_out : state_pool;
        std::vector<float> srow(Dk);
        float tot = 0.0f;
        for (int dv = 0; dv < Dv; ++dv) {
          const int64_t row_off = (n_slot * Dv + dv) * Dk;
          float kv_mem = 0.0f;
          for (int dk = 0; dk < Dk; ++dk) {
            const float sv = gdn_read_f(state_src, row_off + dk) * g;
            srow[dk] = sv;
            kv_mem += sv * kv[dk];
          }
          const float delta = (vv[dv] - kv_mem) * beta;
          float o = 0.0f;
          for (int dk = 0; dk < Dk; ++dk) {
            const float sv = srow[dk] + kv[dk] * delta;
            gdn_write_f(state_out, row_off + dk, sv);
            o += sv * qv[dk];
          }
          ov[dv] = o;
          tot += o * o;
        }
        const float rms_denom = 1.0f / std::sqrt(tot / Dv + norm_eps);
        const int64_t n_out = static_cast<int64_t>(b) * Hv + hv;
        for (int dv = 0; dv < Dv; ++dv) {
          const float xn = ov[dv] * rms_denom * gdn_read_f(norm_w, dv);
          const float zv = qkvz_packed
              ? gdn_read_f(qkv, cq_base + conv_dim + hv * Dv + dv)
              : gdn_read_f(z_arr, n_out * Dv + dv);
          const float sig = 1.0f / (1.0f + std::exp(-zv));
          const float gate = gate_sigmoid ? sig : zv * sig;
          gdn_write_f(y, n_out * Dv + dv, gate * xn);
        }
      }
    }
  });
}

#ifdef _METAL_

void KQuantGdnDecodeSlotted::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  const auto& conv_in_raw = inputs[0];
  const auto& conv_out_buf = inputs[1];
  const auto& qkv_raw = inputs[2];
  const auto& conv_w_raw = inputs[3];
  const auto& a_raw = inputs[4];
  const auto& b_raw = inputs[5];
  const auto& a_log_raw = inputs[6];
  const auto& dt_bias_raw = inputs[7];
  const auto& state_pool_raw = inputs[8];
  const auto& z_raw = inputs[9];
  const auto& norm_w_raw = inputs[10];
  const auto& slots_raw = inputs[11];
  const auto& ba_raw = inputs[12];
  const auto& x_raw = inputs[13];
  const auto& state_out_buf = inputs[14];

  auto& y = outputs[0];
  auto& state_out = outputs[1];
  auto& conv_out = outputs[2];
  y.set_data(mx::allocator::malloc(y.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  auto ensure_contig = [&](const mx::array& a, size_t align = 1) -> mx::array {
    const bool aligned = align <= 1 || (a.offset() % align == 0);
    if (a.size() == 0 || (a.flags().row_contiguous && aligned)) {
      return a;
    }
    mx::array tmp(a.shape(), a.dtype(), nullptr, {});
    kq_dense_copy_into_gpu(a, tmp, s);
    ce.add_temporary(tmp);
    return tmp;
  };

  const bool st_f32 = state_out.dtype() == mx::float32;
  const size_t st_align = (st_f32 && Dk_ == 128) ? 16 : 1;
  const bool same_st = gdn_arrays_exact_same(state_pool_raw, state_out_buf);
  const bool disjoint_st =
      !same_st && gdn_arrays_disjoint(state_pool_raw, state_out_buf);
  const bool st_in_aligned = (state_pool_raw.offset() % st_align) == 0;
  const bool st_out_aligned = (state_out_buf.offset() % st_align) == 0;

  mx::array state_in = state_pool_raw;
  if (same_st) {
    if (state_pool_raw.flags().row_contiguous && st_in_aligned) {
      state_out.copy_shared_buffer(state_pool_raw);
    } else {
      kq_dense_copy_into_gpu(state_pool_raw, state_out, s);
      state_in = state_out;
    }
  } else {
    if (disjoint_st && state_out_buf.flags().row_contiguous && st_out_aligned) {
      state_out.copy_shared_buffer(state_out_buf);
    } else {
      kq_dense_copy_into_gpu(state_out_buf, state_out, s);
    }
    state_in = ensure_contig(state_pool_raw, st_align);
  }
  if (conv_out_buf.flags().row_contiguous &&
      gdn_arrays_disjoint(conv_in_raw, conv_out_buf)) {
    conv_out.copy_shared_buffer(conv_out_buf);
  } else {
    kq_dense_copy_into_gpu(conv_out_buf, conv_out, s);
  }

  const mx::array conv_in = ensure_contig(conv_in_raw);
  const mx::array qkv = ensure_contig(qkv_raw);
  const mx::array conv_w = ensure_contig(conv_w_raw);
  const mx::array a_in = (ba_fold_ == 0) ? ensure_contig(a_raw) : qkv;
  const mx::array b_in = (ba_fold_ == 0) ? ensure_contig(b_raw) : qkv;
  const mx::array a_log = ensure_contig(a_log_raw);
  const mx::array dt_bias = ensure_contig(dt_bias_raw);
  const mx::array z_in = qkvz_packed_ ? qkv : ensure_contig(z_raw);
  const mx::array norm_w = ensure_contig(norm_w_raw);
  const mx::array slots = ensure_contig(slots_raw);
  const mx::array ba_in = (ba_fold_ > 0) ? ensure_contig(ba_raw) : qkv;
  const mx::array x_in = (ba_fold_ > 0) ? ensure_contig(x_raw) : qkv;

  const bool x_f32 = (ba_fold_ == 0) ? (a_in.dtype() == mx::float32)
                                     : (x_in.dtype() == mx::float32);
  const bool nw_f32 = norm_w.dtype() == mx::float32;
  const std::string base =
      "kq_gdn_decode_slotted_" + kq_type_string(qkv.dtype());
  int sg_use = sg_;
  auto fetch_kernel = [&](int sg_try) {
    bool fc_tiled = tiled_;
    bool fc_sig = gate_sigmoid_;
    bool fc_packed = qkvz_packed_;
    int fc_ba = ba_fold_;
    bool fc_st = st_f32;
    bool fc_xf = x_f32;
    bool fc_nw = nw_f32;
    int fc_dk = Dk_;
    int fc_dv = Dv_;
    int fc_ks = K_size_;
    int fc_sg = sg_try;
    int fc_ng = ng_;
    int fc_hk = Hk_;
    int fc_hv = Hv_;
    mx::metal::MTLFCList fcs = {
        {&fc_tiled, MTL::DataType::DataTypeBool, 452},
        {&fc_sig, MTL::DataType::DataTypeBool, 453},
        {&fc_packed, MTL::DataType::DataTypeBool, 454},
        {&fc_ba, MTL::DataType::DataTypeInt, 455},
        {&fc_st, MTL::DataType::DataTypeBool, 456},
        {&fc_xf, MTL::DataType::DataTypeBool, 457},
        {&fc_nw, MTL::DataType::DataTypeBool, 458},
        {&fc_dk, MTL::DataType::DataTypeInt, 459},
        {&fc_dv, MTL::DataType::DataTypeInt, 460},
        {&fc_ks, MTL::DataType::DataTypeInt, 461},
        {&fc_sg, MTL::DataType::DataTypeInt, 462},
        {&fc_ng, MTL::DataType::DataTypeInt, 463},
        {&fc_hk, MTL::DataType::DataTypeInt, 464},
        {&fc_hv, MTL::DataType::DataTypeInt, 465},
    };
    const std::string cache_key = base + "_t" + std::to_string(int(tiled_)) +
        "_s" + std::to_string(int(gate_sigmoid_)) + "_p" +
        std::to_string(int(qkvz_packed_)) + "_b" + std::to_string(ba_fold_) +
        "_f" + std::to_string(int(st_f32)) + "_x" + std::to_string(int(x_f32)) +
        "_n" + std::to_string(int(nw_f32)) + "_dk" + std::to_string(Dk_) +
        "_dv" + std::to_string(Dv_) + "_k" + std::to_string(K_size_) + "_sg" +
        std::to_string(sg_try) + "_ng" + std::to_string(ng_) + "_hk" +
        std::to_string(Hk_) + "_hv" + std::to_string(Hv_);
    return kq_get_kernel(d, base, cache_key, fcs);
  };
  MTL::ComputePipelineState* kernel = nullptr;
  while (true) {
    kernel = fetch_kernel(sg_use);
    const int max_sg = std::max(
        1, static_cast<int>(kernel->maxTotalThreadsPerThreadgroup() / 32));
    if (sg_use <= max_sg || sg_use == 1) {
      break;
    }
    int next_sg = std::min(sg_use - 1, max_sg);
    while (next_sg > 1 && Dv_ % next_sg != 0) {
      --next_sg;
    }
    sg_use = next_sg;
  }

  const int B = static_cast<int>(qkv.shape(0));
  const int cap = static_cast<int>(state_out.shape(0));
  const int XK = (ba_fold_ > 0) ? static_cast<int>(x_in.shape(-1)) : 0;
  struct {
    int B;
    int cap;
    int Hk;
    int Hv;
    int XK;
    float norm_eps;
  } args{B, cap, Hk_, Hv_, XK, norm_eps_};

  ce.set_compute_pipeline_state(kernel);
  ce.set_input_array(conv_in, 0);
  ce.set_input_array(qkv, 1);
  ce.set_input_array(conv_w, 2);
  ce.set_input_array(a_in, 3);
  ce.set_input_array(b_in, 4);
  ce.set_input_array(a_log, 5);
  ce.set_input_array(dt_bias, 6);
  ce.set_input_array(state_in, 7);
  ce.set_input_array(z_in, 8);
  ce.set_input_array(norm_w, 9);
  ce.set_input_array(slots, 10);
  ce.set_input_array(ba_in, 11);
  ce.set_input_array(x_in, 12);
  ce.set_output_array(y, 13);
  ce.set_output_array(conv_out, 14);
  ce.set_output_array(state_out, 15);
  ce.set_bytes(args, 16);
  ce.dispatch_threadgroups(
      MTL::Size(1, static_cast<size_t>(Hv_), static_cast<size_t>(B)),
      MTL::Size(32, static_cast<size_t>(sg_use), 1));
}

#else // !_METAL_

void KQuantGdnDecodeSlotted::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error(
      "[mlx_kquant.gdn_decode_slotted] GPU eval requires a Metal build.");
}

#endif // _METAL_

std::vector<mx::array> gdn_decode_slotted(
    mx::array conv_in,
    mx::array conv_out_buf,
    mx::array qkv,
    mx::array conv_weight,
    mx::array a,
    mx::array b,
    mx::array a_log,
    mx::array dt_bias,
    mx::array state_pool,
    mx::array z,
    mx::array norm_weight,
    mx::array slots,
    mx::array ba_in,
    mx::array x_in,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    int K_size,
    int sg,
    int ng,
    bool tiled,
    bool gate_sigmoid,
    bool qkvz_packed,
    int ba_fold,
    float norm_eps,
    std::optional<mx::array> state_out_buf,
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  const std::string op = "[mlx_kquant.gdn_decode_slotted]";
  if (qkv.dtype() != mx::bfloat16 && qkv.dtype() != mx::float16) {
    throw std::invalid_argument(op + " qkv must be bfloat16 or float16.");
  }
  if (conv_in.dtype() != qkv.dtype() || conv_out_buf.dtype() != qkv.dtype()) {
    throw std::invalid_argument(
        op + " conv_in and conv_out_buf must match qkv dtype.");
  }
  if (Dk <= 0 || Dk > 128 || Dk % 32 != 0 || Dv <= 0 || Dv > 128 || Hv <= 0 ||
      Hk <= 0 || Hv % Hk != 0 || K_size < 2) {
    throw std::invalid_argument(op + " unsupported head or conv geometry.");
  }
  if (sg <= 0 || sg > 32 || Dv % sg != 0 || ng <= 0 || ng > 32 ||
      Dv % ng != 0) {
    throw std::invalid_argument(
        op + " sg and ng must divide Dv with 1 <= sg, ng <= 32.");
  }
  const int conv_dim = 2 * Hk * Dk + Hv * Dv;
  if (qkv.ndim() != 3 || qkv.shape(0) <= 0 || qkv.shape(1) != 1 ||
      qkv.shape(2) != (qkvz_packed ? (conv_dim + Hv * Dv) : conv_dim)) {
    throw std::invalid_argument(op + " bad qkv shape.");
  }
  if (state_pool.ndim() != 4 || state_pool.shape(0) <= 0 ||
      state_pool.shape(1) != Hv || state_pool.shape(2) != Dv ||
      state_pool.shape(3) != Dk ||
      (state_pool.dtype() != mx::float32 &&
       state_pool.dtype() != qkv.dtype())) {
    throw std::invalid_argument(op + " bad state_pool shape or dtype.");
  }
  const int B = static_cast<int>(qkv.shape(0));
  const int cap = static_cast<int>(state_pool.shape(0));
  if (conv_in.ndim() != 3 || conv_in.shape(0) != cap ||
      conv_in.shape(1) != K_size - 1 || conv_in.shape(2) != conv_dim ||
      conv_out_buf.shape() != conv_in.shape()) {
    throw std::invalid_argument(op + " bad conv pool shape.");
  }
  if (slots.ndim() != 1 || slots.dtype() != mx::int32 || slots.shape(0) != B) {
    throw std::invalid_argument(op + " slots must be int32 [B].");
  }
  if (conv_weight.dtype() != mx::float32 || a_log.dtype() != mx::float32 ||
      dt_bias.dtype() != mx::float32) {
    throw std::invalid_argument(
        op + " conv_weight, a_log and dt_bias must be float32.");
  }
  if (conv_weight.ndim() != 2 || conv_weight.shape(0) != K_size ||
      conv_weight.shape(1) != conv_dim || a_log.ndim() != 1 ||
      a_log.shape(0) != Hv || dt_bias.ndim() != 1 || dt_bias.shape(0) != Hv) {
    throw std::invalid_argument(
        op + " bad conv_weight, a_log, or dt_bias shape.");
  }
  if (norm_weight.dtype() != qkv.dtype() &&
      norm_weight.dtype() != mx::float32) {
    throw std::invalid_argument(
        op + " norm_weight must match qkv dtype or be float32.");
  }
  if (norm_weight.ndim() != 1 || norm_weight.shape(0) != Dv) {
    throw std::invalid_argument(op + " norm_weight must have shape [Dv].");
  }
  if (!qkvz_packed &&
      (z.dtype() != qkv.dtype() ||
       z.size() != static_cast<size_t>(B) * Hv * Dv)) {
    throw std::invalid_argument(
        op + " z must match qkv dtype and have B * Hv * Dv elements.");
  }
  if (ba_fold < 0 || ba_fold > 2) {
    throw std::invalid_argument(op + " ba_fold must be 0, 1 or 2.");
  }
  if (ba_fold == 2) {
    if (x_in.ndim() < 2 || x_in.shape(0) != B || x_in.shape(-1) <= 0 ||
        x_in.shape(-1) % 128 != 0 || x_in.dtype() != qkv.dtype() ||
        x_in.size() != static_cast<size_t>(B) * x_in.shape(-1) ||
        ba_in.dtype() != mx::uint8 ||
        ba_in.size() !=
            static_cast<size_t>(2) * Hv * (x_in.shape(-1) / 32) * 34) {
      throw std::invalid_argument(
          op +
          " ba_fold=2 needs q8_0 uint8 ba_in and InT x_in with K % 128 == 0.");
    }
  } else if (ba_fold == 1) {
    if (x_in.ndim() < 2 || x_in.shape(0) != B || x_in.shape(-1) <= 0 ||
        (x_in.dtype() != qkv.dtype() && x_in.dtype() != mx::float32) ||
        x_in.size() != static_cast<size_t>(B) * x_in.shape(-1) ||
        ba_in.dtype() != qkv.dtype() ||
        ba_in.size() != static_cast<size_t>(2) * Hv * x_in.shape(-1)) {
      throw std::invalid_argument(
          op + " ba_fold=1 needs InT ba_in and InT/float32 x_in.");
    }
  } else {
    if (a.dtype() != b.dtype() ||
        (a.dtype() != qkv.dtype() && a.dtype() != mx::float32) ||
        a.size() != static_cast<size_t>(B) * Hv ||
        b.size() != static_cast<size_t>(B) * Hv) {
      throw std::invalid_argument(
          op + " ba_fold=0 needs matching InT/float32 a and b of size B * Hv.");
    }
  }
  mx::array st_out_in =
      state_out_buf.has_value() ? std::move(*state_out_buf) : state_pool;
  if (st_out_in.shape() != state_pool.shape() ||
      st_out_in.dtype() != state_pool.dtype()) {
    throw std::invalid_argument(
        op + " state_out_buf must match state_pool shape and dtype.");
  }

  mx::Shape y_shape = {B, 1, Hv, Dv};
  mx::Shape st_shape = state_pool.shape();
  mx::Shape co_shape = conv_out_buf.shape();
  mx::Dtype y_dt = qkv.dtype();
  mx::Dtype st_dt = state_pool.dtype();
  mx::Dtype co_dt = conv_out_buf.dtype();

  std::vector<mx::array> inputs = {
      std::move(conv_in),
      std::move(conv_out_buf),
      std::move(qkv),
      std::move(conv_weight),
      std::move(a),
      std::move(b),
      std::move(a_log),
      std::move(dt_bias),
      std::move(state_pool),
      std::move(z),
      std::move(norm_weight),
      std::move(slots),
      std::move(ba_in),
      std::move(x_in),
      std::move(st_out_in)};
  return mx::array::make_arrays(
      {std::move(y_shape), std::move(st_shape), std::move(co_shape)},
      {y_dt, st_dt, co_dt},
      std::make_shared<KQuantGdnDecodeSlotted>(
          s,
          Hk,
          Hv,
          Dk,
          Dv,
          K_size,
          sg,
          ng,
          tiled,
          gate_sigmoid,
          qkvz_packed,
          ba_fold,
          norm_eps),
      std::move(inputs));
}

} // namespace mlx_kquant

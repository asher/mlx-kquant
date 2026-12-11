// Chunked GDN (scalar per-head gated delta rule) prefill ops.
//
// The Metal path runs the three-stage chunk-parallel NAX WY kernels in
// kq_gdn_chunk_nax.h (prep, inter-chunk state scan with 8 TGs/head, and
// parallel output over 32-token chunks); the CPU path is the
// token-sequential recurrence in fp32.

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    const float* alog,
    const float* dtb) {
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
  auto alog_a = gated ? inputs[6] : inputs[3];
  auto dtb_a = gated ? inputs[7] : inputs[3];
  encoder.dispatch([q = mx::array::unsafe_weak_copy(inputs[0]),
                    k = mx::array::unsafe_weak_copy(inputs[1]),
                    v = mx::array::unsafe_weak_copy(inputs[2]),
                    gate = mx::array::unsafe_weak_copy(inputs[3]),
                    beta = mx::array::unsafe_weak_copy(inputs[4]),
                    state = mx::array::unsafe_weak_copy(inputs[5]),
                    alog_a = mx::array::unsafe_weak_copy(alog_a),
                    dtb_a = mx::array::unsafe_weak_copy(dtb_a),
                    y = mx::array::unsafe_weak_copy(y),
                    so = mx::array::unsafe_weak_copy(so),
                    gated,
                    tiled]() mutable {
    const float* alog = gated ? alog_a.data<float>() : nullptr;
    const float* dtb = gated ? dtb_a.data<float>() : nullptr;
    switch (q.dtype()) {
      case mx::float16:
        gdn_chunk_cpu_impl<mx::float16_t>(
            q, k, v, gate, beta, state, y, so, gated, tiled, alog, dtb);
        break;
      case mx::bfloat16:
        gdn_chunk_cpu_impl<mx::bfloat16_t>(
            q, k, v, gate, beta, state, y, so, gated, tiled, alog, dtb);
        break;
      case mx::float32:
        gdn_chunk_cpu_impl<float>(
            q, k, v, gate, beta, state, y, so, gated, tiled, alog, dtb);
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

  const std::string tstr = kq_type_string(q.dtype());
  const std::string kprep_name =
      std::string("kq_gdn_chunk_prep_nax_") + (gated_ ? "gates_" : "") + tstr;
  const std::string kstate_name = "kq_gdn_chunk_state_nax_" + tstr;
  const std::string kout_name = "kq_gdn_chunk_out_nax_" + tstr;
  auto kprep = kq_get_kernel(d, kprep_name);
  auto kstate = kq_get_kernel(d, kstate_name);
  auto kout = kq_get_kernel(d, kout_name);
  if (kprep->maxTotalThreadsPerThreadgroup() < 128 ||
      kstate->maxTotalThreadsPerThreadgroup() < 32 ||
      kout->maxTotalThreadsPerThreadgroup() < 128) {
    throw std::runtime_error(
        "[mlx_kquant.gdn_chunk] pipeline max threads below requirement.");
  }

  constexpr int kChunk = 32;
  const int NC = (T + kChunk - 1) / kChunk;
  const int total_chunks = B * Hv * NC;
  const int tiled_i = tiled_ ? 1 : 0;

  mx::array w_buf({total_chunks, kChunk, kGdnDim}, mx::bfloat16, nullptr, {});
  mx::array u_buf({total_chunks, kGdnDim, kChunk}, mx::bfloat16, nullptr, {});
  mx::array u_out({total_chunks, kGdnDim, kChunk}, mx::bfloat16, nullptr, {});
  mx::array o_inter({total_chunks, kGdnDim, kChunk}, mx::bfloat16, nullptr, {});
  mx::array p_buf({total_chunks, kChunk, kChunk}, mx::float32, nullptr, {});
  mx::array gam_buf({total_chunks, kChunk}, mx::float32, nullptr, {});
  w_buf.set_data(mx::allocator::malloc(w_buf.nbytes()));
  u_buf.set_data(mx::allocator::malloc(u_buf.nbytes()));
  u_out.set_data(mx::allocator::malloc(u_out.nbytes()));
  o_inter.set_data(mx::allocator::malloc(o_inter.nbytes()));
  p_buf.set_data(mx::allocator::malloc(p_buf.nbytes()));
  gam_buf.set_data(mx::allocator::malloc(gam_buf.nbytes()));

  auto& ce = mx::metal::get_command_encoder(s);
  ce.add_temporary(w_buf);
  ce.add_temporary(u_buf);
  ce.add_temporary(u_out);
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

  // Stage 2: inter-chunk state recurrence (1 simdgroup/TG, 8 TGs/head).
  ce.set_compute_pipeline_state(kstate);
  ce.set_input_array(q, 0);
  ce.set_input_array(k, 1);
  ce.set_input_array(w_buf, 2);
  ce.set_input_array(u_buf, 3);
  ce.set_input_array(gam_buf, 4);
  ce.set_input_array(state, 5);
  ce.set_output_array(u_out, 6);
  ce.set_output_array(o_inter, 7);
  ce.set_output_array(so, 8);
  ce.set_bytes(T, 9);
  ce.set_bytes(Hk, 10);
  ce.set_bytes(Hv, 11);
  ce.set_bytes(NC, 12);
  ce.set_bytes(tiled_i, 13);
  ce.dispatch_threadgroups(
      MTL::Size(static_cast<size_t>(B) * Hv * 8, 1, 1), MTL::Size(32, 1, 1));

  // Stage 3: per-chunk parallel output O = O_inter + P U.
  ce.set_compute_pipeline_state(kout);
  ce.set_input_array(u_out, 0);
  ce.set_input_array(o_inter, 1);
  ce.set_input_array(p_buf, 2);
  ce.set_output_array(y, 3);
  ce.set_bytes(T, 4);
  ce.set_bytes(Hv, 5);
  ce.set_bytes(NC, 6);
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
  return gated_ == o.gated_ && tiled_ == o.tiled_;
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

  auto prim = std::make_shared<KQuantGdnChunk>(s, gated, tiled);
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
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  return gdn_chunk_impl(
      q, k, v, log_g, beta, state, false, tiled, log_g, log_g, s);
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
    mx::StreamOrDevice s_) {
  auto s = mx::to_stream(s_);
  return gdn_chunk_impl(
      q, k, v, ba, a_log, state, true, tiled, a_log, dt_bias, s);
}

} // namespace mlx_kquant

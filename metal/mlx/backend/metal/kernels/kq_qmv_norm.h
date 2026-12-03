// Copyright (c) 2026 Asher Feldman
// Portions copyright (c) 2024 Apple Inc. (mlx rms_single_row, MIT).
//
// Split-K q8_0 mat-vec of one row with an RMSNorm epilogue:
//   out = rms_norm(x @ W^T, nw, eps)
// with the bits of quantized_matmul (kq_q8_0_qmv_splitk) then
// mx.fast.rms_norm. Each threadgroup runs kq_q8_0_qmv_splitk_impl's sums
// for its rps rows and stores them rounded to the activation type, as that
// kernel stores them. It then arrives at a device counter; the threadgroup
// whose arrival completes the count reads the whole row back and norms it
// as mlx's rms_single_row does: four values a lane, a simdgroup a run of
// 128, the simdgroup sums through threadgroup memory and a second
// simd_sum, its simdgroups taking the runs in turn. The row goes between
// threadgroups through a coherent(device) pointer and fences at device
// scope, the pattern of kq_hc_front_expand_collapse (kq_hc_glue.h). The
// counter is zero on entry (the host clears a fresh one per dispatch).
// With norm_only set, threadgroup tid.y norms row tid.y of y, in place
// (the host ran quantized_matmul's own route into y).
// Needs N % rps == 0, K % 256 == 0 and N <= 4096.
#pragma once

#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/kq_x16.h"

using namespace metal;

// kq_q8_0_qmv_splitk_impl's sums for the rps rows of threadgroup tid.y, x
// read as kq_x16, stored rounded into y. True in the threadgroup that
// arrives last.
template <typename T, int rps, int nsg>
METAL_FUNC bool kq_q8_0_qmv_splitk_arrive(
    const device uint8_t* w,
    const device T* x,
    device coherent(device) ushort* y,
    device atomic_uint* arrive,
    const int in_vec_size,
    threadgroup float* red,
    threadgroup uint* last_flag,
    uint3 tid,
    uint3 tgs,
    uint simd_gid,
    uint simd_lid,
    uint sgs) {
  typedef float U;
  constexpr int group = 32;
  constexpr int block_bytes = 34;
  constexpr int q_offset = 2;
  constexpr int step = 8 * group;
  thread U result[rps] = {0};
  const int row_bytes = in_vec_size * block_bytes / group;
  const int out_row = tid.y * rps;
  const int lane_k = simd_lid * 8;
  const int quarter = simd_lid % 4;
  const device uint8_t* w0 = w + static_cast<int64_t>(out_row) * row_bytes +
      (simd_lid / 4) * block_bytes;

  for (int k = int(simd_gid) * step; k < in_vec_size; k += nsg * step) {
    thread float xs[8];
    kq_ld8(x + k + lane_k, xs);
    const U x0 = xs[0], x1 = xs[1], x2 = xs[2], x3 = xs[3];
    const U x4 = xs[4], x5 = xs[5], x6 = xs[6], x7 = xs[7];
    const int boff = (k / group) * block_bytes;
#pragma unroll
    for (int row = 0; row < rps; row++) {
      const device uint8_t* b = w0 + row * row_bytes + boff;
      const U d = U(*(const device half*)b);
      const device ushort* q =
          (const device ushort*)(b + q_offset + quarter * 8);
      const float2 q0 = float2(as_type<char2>(q[0]));
      const float2 q1 = float2(as_type<char2>(q[1]));
      const float2 q2 = float2(as_type<char2>(q[2]));
      const float2 q3 = float2(as_type<char2>(q[3]));
      const U p = q0.x * x0 + q0.y * x1 + q1.x * x2 + q1.y * x3 + q2.x * x4 +
          q2.y * x5 + q3.x * x6 + q3.y * x7;
      result[row] += d * p;
    }
  }

#pragma unroll
  for (int row = 0; row < rps; row++) {
    const U s = simd_sum(result[row]);
    if (simd_lid == 0) {
      red[simd_gid * rps + row] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid < uint(rps)) {
    const int used = min(min(int(sgs), nsg), in_vec_size / step);
    U t = U(0);
    for (int g = 0; g < used; g++) {
      t += red[g * rps + simd_lid];
    }
    y[out_row + simd_lid] = kq_x16_bits(t);
  }

  // Publish the row's share, then arrive. A seq_cst fence is a release and
  // an acquire fence (MSL spec 6.16.3). The barrier orders the stores
  // before the arriving thread, which fences before its fetch_add; the
  // last threadgroup's fences after it, and the barrier carries that to
  // the other threads before they read.
  threadgroup_barrier(mem_flags::mem_device);
  if (simd_gid == 0 && simd_lid == 0) {
    atomic_thread_fence(
        mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(arrive, 1u, memory_order_relaxed);
    const uint last = (prev == tgs.y - 1) ? 1u : 0u;
    if (last != 0u) {
      atomic_thread_fence(
          mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    last_flag[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return last_flag[0] != 0u;
}

template <typename T, int rps, int nsg>
[[kernel, max_total_threads_per_threadgroup(32 * nsg)]] void
kq_q8_0_qmv_splitk_norm(
    const device uint8_t* w [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device T* nw [[buffer(2)]],
    device coherent(device) ushort* y [[buffer(3)]],
    device atomic_uint* arrive [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant float& eps [[buffer(7)]],
    const constant int& norm_only [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float red[nsg * rps];
  threadgroup float local_sums[32];
  threadgroup float local_inv_mean[1];
  // An array, which one thread writes before the barrier that precedes
  // every read: as a scalar the compiler sees the paths that skip it.
  threadgroup uint last_flag[1];

  if (norm_only == 0 &&
      !kq_q8_0_qmv_splitk_arrive<T, rps, nsg>(
          w,
          x,
          y,
          arrive,
          in_vec_size,
          red,
          last_flag,
          tid,
          tgs,
          simd_gid,
          simd_lid,
          sgs)) {
    return;
  }

  // rms_single_row over the out_vec_size values of the row.
  const uint D = uint(out_vec_size);
  const int64_t base = norm_only != 0 ? int64_t(tid.y) * D : 0;
  const uint runs = (D + 127) / 128;
  if (simd_gid == 0) {
    local_sums[simd_lid] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = simd_gid; g < runs; g += sgs) {
    const uint at = g * 128 + simd_lid * 4;
    const bool whole = at + 4 <= D;
    float acc = 0;
    for (int i = 0; i < 4; i++) {
      if (whole || (at + i) < D) {
        float xi = kq_x16_float(y[base + at + i]);
        acc += xi * xi;
      }
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) {
      local_sums[g] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    float acc = simd_sum(local_sums[simd_lid]);
    if (simd_lid == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // w * T(x * inv) in T: the product of two 16-bit values is exact in
  // float, so one rounding of it is T's multiply.
  for (uint i = simd_gid * 32 + simd_lid; i < D; i += sgs * 32) {
    const float xn = kq_x16_float(
        kq_x16_bits(kq_x16_float(y[base + i]) * local_inv_mean[0]));
    y[base + i] = kq_x16_bits(float(nw[i]) * xn);
  }
}

// Copyright (c) 2026 Asher Feldman
// Portions copyright (c) 2024 Apple Inc. (mlx rms_single_row, MIT).
//
// RMSNorm epilogue of a q8_0 matmul over 2 to 8 rows of x:
//   out = rms_norm(x @ W^T, nw, eps)
// with the bits of quantized_matmul then mx.fast.rms_norm. Under function
// constant 46 (kq_rms_epi) the row-class kernel kq_q8_0_rows stores its
// output through a coherent(device) pointer, rounded as the plain kernel
// rounds it, and each threadgroup arrives at a device counter;
// the threadgroup whose arrival completes the count norms the M rows in
// place, each as mlx's rms_single_row norms a row. The rows go between
// threadgroups as in kq_qmv_norm.h: coherent 16-bit cells (raw bits, see
// kq_hc_glue.h on coherent bfloat vectors), seq_cst fences at device
// scope, and a counter that is zero on entry, which the last threadgroup
// to arrive returns to zero.
#pragma once

#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

constant bool kq_rms_epi_fc [[function_constant(46)]];
constant bool kq_rms_epi =
    is_function_constant_defined(kq_rms_epi_fc) && kq_rms_epi_fc;

// clang-format off
typedef device coherent(device) ushort* kq_rms_cptr;
// clang-format on

// Stores v at y[i], or its bits at yc[i] under kq_rms_epi.
template <typename T>
METAL_FUNC void kq_rms_store(device T* y, kq_rms_cptr yc, int64_t i, T v) {
  if constexpr (sizeof(T) == 2) {
    if (kq_rms_epi) {
      yc[i] = as_type<ushort>(v);
      return;
    }
  }
  y[i] = v;
}

// Publishes the threadgroup's stores, then arrives. True in the threadgroup
// whose arrival is the n-th. A seq_cst fence is a release and an acquire
// fence (MSL spec 6.16.3). The first barrier also lets every thread finish
// with threadgroup memory before thread 0 writes flag.
METAL_FUNC bool kq_rms_arrive(
    device atomic_uint* arrive,
    uint n,
    threadgroup uint* flag,
    uint simd_gid,
    uint simd_lid) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid == 0) {
    atomic_thread_fence(
        mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(arrive, 1u, memory_order_relaxed);
    const uint last = (prev == n - 1) ? 1u : 0u;
    if (last != 0u) {
      atomic_thread_fence(
          mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      // Every threadgroup has arrived and none reads the counter again:
      // it goes back to zero for the next dispatch that binds it.
      atomic_store_explicit(arrive, 0u, memory_order_relaxed);
    }
    flag[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return flag[0] != 0u;
}

// rms_single_row over each of the M rows of n values at y, in place, one
// row at a time: four values a lane, a simdgroup a run of 128, the run sums
// through threadgroup memory and a second simd_sum, the sgs simdgroups
// taking the runs in turn. scratch holds 41 floats (32 run sums, 8 inverse
// means, the flag of kq_rms_arrive after them).
template <typename T>
METAL_FUNC void kq_rms_rows(
    kq_rms_cptr y,
    const device T* nw,
    const int M,
    const int n,
    const float eps,
    threadgroup float* scratch,
    uint simd_gid,
    uint simd_lid,
    uint sgs) {
  const uint D = uint(n);
  const uint runs = (D + 127) / 128;
  threadgroup float* local_sums = scratch;
  threadgroup float* inv = scratch + 32;
  for (int m = 0; m < M; m++) {
    const kq_rms_cptr yr = y + static_cast<int64_t>(m) * D;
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
          const float xi = float(as_type<T>(yr[at + i]));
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
      const float acc = simd_sum(local_sums[simd_lid]);
      if (simd_lid == 0) {
        inv[m] = metal::precise::rsqrt(acc / D + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // w * T(x * inv), as rms_single_row writes it.
  const uint total = uint(M) * D;
  for (uint i = simd_gid * 32 + simd_lid; i < total; i += sgs * 32) {
    const uint m = i / D;
    const uint c = i - m * D;
    const T xn = static_cast<T>(float(as_type<T>(y[i])) * inv[m]);
    y[i] = as_type<ushort>(static_cast<T>(nw[c] * xn));
  }
}

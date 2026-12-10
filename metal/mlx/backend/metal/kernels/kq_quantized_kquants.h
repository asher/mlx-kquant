// K-quant (ggml "K") GGUF block formats: 256-weight superblocks (Q2_K..Q6_K).
// Block geometry + decode math derives from ggml (llama.cpp, MIT); the qmv/qmm
// kernel structure is adapted from MLX (MIT). See mlx_kquant/licenses/.
// Included from kq_quantized.h after the shared machinery; not standalone.
// Q4_K: 144 bytes/256 weights. [fp16 d][fp16 dmin][scales[12]][qs[128]].
// w[i] = d * sub_scale * q4 - dmin * sub_min. Nibble-packed, low=even sb.

// Chunk decode of the q2_k, q4_k and q5_k Ext traits (the
// kq_q*_k_deq_chunk16 helpers): true forms four codes per 32-bit word,
// false keeps the per-byte loop. Both give the same weights. The constant
// has no default, so a function that inlines the decode builds only with a
// value: the host reads which functions declare it and specializes those
// (kq_get_kernel).
constant bool kq_kquant_word [[function_constant(370)]];

MLX_MTL_CONST int KQ_Q4_K_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_Q4_K_BLOCK_BYTES = 144;
MLX_MTL_CONST int KQ_Q4_K_D_OFFSET = 0;
MLX_MTL_CONST int KQ_Q4_K_DMIN_OFFSET = 2;
MLX_MTL_CONST int KQ_Q4_K_SCALES_OFFSET = 4;
MLX_MTL_CONST int KQ_Q4_K_QS_OFFSET = 16;

inline float kq_q4_k_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q4_K_D_OFFSET));
}
inline float kq_q4_k_dmin(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q4_K_DMIN_OFFSET));
}
inline const device uint8_t* kq_q4_k_scales12_ptr(
    const device uint8_t* block_addr) {
  return block_addr + KQ_Q4_K_SCALES_OFFSET;
}
inline const device uint8_t* kq_q4_k_qs_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q4_K_QS_OFFSET;
}

template <typename T>
METAL_FUNC void kq_q4_k_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_Q4_K_SUPERBLOCK;
  const int within_sb_total = gid - sb_id * KQ_Q4_K_SUPERBLOCK;
  const int sub_block = within_sb_total / 32;
  const int within_sb = within_sb_total - sub_block * 32;
  const int pair = sub_block / 2;
  const bool is_high = (sub_block & 1) != 0;
  const int qs_byte_idx = pair * 32 + within_sb;

  const device uint8_t* sb_addr =
      w + static_cast<int64_t>(sb_id) * KQ_Q4_K_BLOCK_BYTES;
  const float d = kq_q4_k_d(sb_addr);
  const float dmin = kq_q4_k_dmin(sb_addr);
  uint8_t sc6, mn6;
  kq_get_scale_min_k4(sub_block, kq_q4_k_scales12_ptr(sb_addr), sc6, mn6);

  const uint8_t byte = kq_q4_k_qs_ptr(sb_addr)[qs_byte_idx];
  const uint8_t q4 = is_high ? (byte >> 4) : (byte & 0x0F);
  out[gid] = T(d * float(sc6) * float(q4) - dmin * float(mn6));
}

// results_per_simdgroup default 2 (vs 4 for flat codecs): super-block scale
// unpacking needs more registers.
// kVM of 2 to 4 (kRows only) dots the activation rows kq_x1 to kq_x3
// against the same weights, decoding each weight once; each row's sums are
// the one-row form's.
// kHalf (kRows, kVM 1, rows of at most two superblocks, where lanes 16 to
// 31 take no superblock): one simdgroup takes the tile's two simdgroups'
// rows, lanes 0 to 15 the first's and lanes 16 to 31 the second's on the
// lane map of lane % 16, and writes 2 * results_per_simdgroup sums. The
// upper rows' partials move to lanes 0 to 15 before their simd_sum, so
// every row's simd_sum sees the vector of the one-row form: the same sums.
template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 2,
    bool kRows = false,
    int kVM = 1,
    bool kHalf = false>
METAL_FUNC void kq_q4_k_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr,
    const device T* kq_x1 = nullptr,
    const device T* kq_x2 = nullptr,
    const device T* kq_x3 = nullptr) {
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");
  static_assert(
      kVM == 1 || (kVM >= 2 && kVM <= 4 && kRows), "more rows need kRows");
  static_assert(!kHalf || (kRows && kVM == 1), "kHalf returns one row's sums");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;
  constexpr uint16_t kmask1 = 0x3f3f;
  constexpr uint16_t kmask2 = 0x0f0f;
  constexpr uint16_t kmask3 = 0xc0c0;

  typedef float U;
  thread U yl[kVM][16];
  thread U yh[kVM][16];
  thread U result[kVM][results_per_simdgroup];
#pragma unroll
  for (int v = 0; v < kVM; v++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[v][row] = U(0);
    }
  }

  const uint lane = kHalf ? simd_lid % 16 : simd_lid;
  const int ix = lane / 8;
  const int it = lane % 8;
  const int iq = it / 4;
  const int ir = it % 4;

  const int row_bytes = in_vec_size * KQ_Q4_K_BLOCK_BYTES / KQ_Q4_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      (kHalf ? simd_lid / 16 : simd_gid) * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q4_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q4_K_SUPERBLOCK + 64 * iq + 8 * ir;
    U sumy[kVM][4];
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      const device T* xv =
          (v == 0       ? x
               : v == 1 ? kq_x1
               : v == 2 ? kq_x2
                        : kq_x3);
      sumy[v][0] = sumy[v][1] = sumy[v][2] = sumy[v][3] = U(0);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        yl[v][i + 0] = U(xv[x_base + i + 0]);
        sumy[v][0] += yl[v][i + 0];
        yl[v][i + 8] = U(xv[x_base + i + 32]);
        sumy[v][1] += yl[v][i + 8];
        yh[v][i + 0] = U(xv[x_base + i + 128]);
        sumy[v][2] += yh[v][i + 0];
        yh[v][i + 8] = U(xv[x_base + i + 160]);
        sumy[v][3] += yh[v][i + 8];
      }
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q4_K_BLOCK_BYTES;

      const device uint16_t* sc16_src =
          reinterpret_cast<const device uint16_t*>(
              kq_q4_k_scales12_ptr(sb_addr)) +
          iq;
      uint16_t sc16[4];
      sc16[0] = sc16_src[0] & kmask1;
      sc16[1] = sc16_src[2] & kmask1;
      sc16[2] = ((sc16_src[4] >> 0) & kmask2) | ((sc16_src[0] & kmask3) >> 2);
      sc16[3] = ((sc16_src[4] >> 4) & kmask2) | ((sc16_src[2] & kmask3) >> 2);
      thread const uint8_t* sc8 = reinterpret_cast<thread const uint8_t*>(sc16);

      const device uint16_t* q1 =
          reinterpret_cast<const device uint16_t*>(kq_q4_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;
      const device uint16_t* q2 = q1 + 32;

      U acc1[kVM][4];
      U acc2[kVM][4];
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        acc1[v][0] = acc1[v][1] = acc1[v][2] = acc1[v][3] = U(0);
        acc2[v][0] = acc2[v][1] = acc2[v][2] = acc2[v][3] = U(0);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t q1i = q1[i];
        const uint16_t q2i = q2[i];
        const U a0 = U(q1i & 0x000F);
        const U a1 = U(q1i & 0x0F00);
        const U a2 = U(q1i & 0x00F0);
        const U a3 = U(q1i & 0xF000);
        const U b0 = U(q2i & 0x000F);
        const U b1 = U(q2i & 0x0F00);
        const U b2 = U(q2i & 0x00F0);
        const U b3 = U(q2i & 0xF000);
#pragma unroll
        for (int v = 0; v < kVM; v++) {
          acc1[v][0] += yl[v][2 * i + 0] * a0;
          acc1[v][1] += yl[v][2 * i + 1] * a1;
          acc1[v][2] += yl[v][2 * i + 8] * a2;
          acc1[v][3] += yl[v][2 * i + 9] * a3;
          acc2[v][0] += yh[v][2 * i + 0] * b0;
          acc2[v][1] += yh[v][2 * i + 1] * b1;
          acc2[v][2] += yh[v][2 * i + 8] * b2;
          acc2[v][3] += yh[v][2 * i + 9] * b3;
        }
      }

      const U d = U(kq_q4_k_d(sb_addr));
      const U dmin = U(kq_q4_k_dmin(sb_addr));
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        result[v][row] += d *
                ((acc1[v][0] + acc1[v][1] * (U(1) / U(256))) * U(sc8[0]) +
                 (acc1[v][2] + acc1[v][3] * (U(1) / U(256))) * U(sc8[1]) *
                     (U(1) / U(16)) +
                 (acc2[v][0] + acc2[v][1] * (U(1) / U(256))) * U(sc8[4]) +
                 (acc2[v][2] + acc2[v][3] * (U(1) / U(256))) * U(sc8[5]) *
                     (U(1) / U(16))) -
            dmin *
                (sumy[v][0] * U(sc8[2]) + sumy[v][1] * U(sc8[3]) +
                 sumy[v][2] * U(sc8[6]) + sumy[v][3] * U(sc8[7]));
      }
    }
  }

  if constexpr (kHalf) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      const U up = simd_shuffle_down(result[0][row], ushort(16));
      kq_rows[row] = simd_sum(simd_lid < 16 ? result[0][row] : U(0));
      kq_rows[results_per_simdgroup + row] =
          simd_sum(simd_lid < 16 ? up : U(0));
    }
    return;
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      result[v][row] = simd_sum(result[v][row]);
      if constexpr (kRows) {
        kq_rows[v * results_per_simdgroup + row] = result[v][row];
      } else if (simd_lid == 0) {
        y[out_row + row] = static_cast<T>(result[v][row]);
      }
    }
  }
}

// Verify-shaped qmv (see kq_q6_k_verify_qmv_impl). The masked weight values and
// scale bytes are unpacked once per output row; the m-loop rebuilds yl/yh + the
// dot and the dmin*sumy offset, so the dominant per-row weight read is
// amortized while the math stays bit-for-bit the qmv_fast path (d and the
// per-sub-block q-scale are applied in the same place, not folded into the
// cached weights). Non-batched only.
template <typename T, int group_size, int bits>
METAL_FUNC void kq_q4_k_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");

  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 2;
  constexpr int sb_stride = 4;
  constexpr uint16_t kmask1 = 0x3f3f;
  constexpr uint16_t kmask2 = 0x0f0f;
  constexpr uint16_t kmask3 = 0xc0c0;
  constexpr int MAX_VM = 8;

  typedef float U;
  // Masked weight values per yl/yh position, cached once per output row (NOT
  // folded with d/sc, so the m-loop math matches qmv_fast bit-for-bit).
  thread U wm1[16];
  thread U wm2[16];
  thread U yl[16];
  thread U yh[16];
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int ix = simd_lid / 8;
  const int it = simd_lid % 8;
  const int iq = it / 4;
  const int ir = it % 4;

  const int row_bytes = in_vec_size * KQ_Q4_K_BLOCK_BYTES / KQ_Q4_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q4_K_SUPERBLOCK;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q4_K_SUPERBLOCK + 64 * iq + 8 * ir;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q4_K_BLOCK_BYTES;

      // --- unpack this output row's masked weights + scales once ---
      const device uint16_t* sc16_src =
          reinterpret_cast<const device uint16_t*>(
              kq_q4_k_scales12_ptr(sb_addr)) +
          iq;
      uint16_t sc16[4];
      sc16[0] = sc16_src[0] & kmask1;
      sc16[1] = sc16_src[2] & kmask1;
      sc16[2] = ((sc16_src[4] >> 0) & kmask2) | ((sc16_src[0] & kmask3) >> 2);
      sc16[3] = ((sc16_src[4] >> 4) & kmask2) | ((sc16_src[2] & kmask3) >> 2);
      thread const uint8_t* sc8 = reinterpret_cast<thread const uint8_t*>(sc16);

      const device uint16_t* q1 =
          reinterpret_cast<const device uint16_t*>(kq_q4_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;
      const device uint16_t* q2 = q1 + 32;

      const U d = U(kq_q4_k_d(sb_addr));
      const U dmin = U(kq_q4_k_dmin(sb_addr));
      const U scl0 = U(sc8[0]);
      const U scl1 = U(sc8[1]);
      const U scl4 = U(sc8[4]);
      const U scl5 = U(sc8[5]);
      const U sch2 = U(sc8[2]);
      const U sch3 = U(sc8[3]);
      const U sch6 = U(sc8[6]);
      const U sch7 = U(sc8[7]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t q1i = q1[i];
        const uint16_t q2i = q2[i];
        wm1[2 * i + 0] = U(q1i & 0x000F);
        wm1[2 * i + 1] = U(q1i & 0x0F00);
        wm1[2 * i + 8] = U(q1i & 0x00F0);
        wm1[2 * i + 9] = U(q1i & 0xF000);
        wm2[2 * i + 0] = U(q2i & 0x000F);
        wm2[2 * i + 1] = U(q2i & 0x0F00);
        wm2[2 * i + 8] = U(q2i & 0x00F0);
        wm2[2 * i + 9] = U(q2i & 0xF000);
      }

      // --- per activation row: rebuild yl/yh + dot + dmin*sumy offset ---
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
        U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 8; i++) {
          yl[i + 0] = U(xm[i + 0]);
          sumy[0] += yl[i + 0];
          yl[i + 8] = U(xm[i + 32]);
          sumy[1] += yl[i + 8];
          yh[i + 0] = U(xm[i + 128]);
          sumy[2] += yh[i + 0];
          yh[i + 8] = U(xm[i + 160]);
          sumy[3] += yh[i + 8];
        }

        U acc1[4] = {U(0), U(0), U(0), U(0)};
        U acc2[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          acc1[0] += yl[2 * i + 0] * wm1[2 * i + 0];
          acc1[1] += yl[2 * i + 1] * wm1[2 * i + 1];
          acc1[2] += yl[2 * i + 8] * wm1[2 * i + 8];
          acc1[3] += yl[2 * i + 9] * wm1[2 * i + 9];
          acc2[0] += yh[2 * i + 0] * wm2[2 * i + 0];
          acc2[1] += yh[2 * i + 1] * wm2[2 * i + 1];
          acc2[2] += yh[2 * i + 8] * wm2[2 * i + 8];
          acc2[3] += yh[2 * i + 9] * wm2[2 * i + 9];
        }

        result[m][row] += d *
                ((acc1[0] + acc1[1] * (U(1) / U(256))) * scl0 +
                 (acc1[2] + acc1[3] * (U(1) / U(256))) * scl1 * (U(1) / U(16)) +
                 (acc2[0] + acc2[1] * (U(1) / U(256))) * scl4 +
                 (acc2[2] + acc2[3] * (U(1) / U(256))) * scl5 *
                     (U(1) / U(16))) -
            dmin *
                (sumy[0] * sch2 + sumy[1] * sch3 + sumy[2] * sch6 +
                 sumy[3] * sch7);
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_q4_k_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");

  constexpr int num_simdgroups = 2;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * SIMD_SIZE;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q4_K_BLOCK_BYTES / KQ_Q4_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int lane_k_offset = simd_lid * values_per_thread;
  const int sub_block = simd_lid / 4;
  const int within_sb = (simd_lid % 4) * values_per_thread;
  const int pair = sub_block / 2;
  const bool is_high = (sub_block & 1) != 0;
  const int qs_byte_idx = pair * 32 + within_sb;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int k = 0; k < in_vec_size; k += block_size) {
    load_vector<T, U, values_per_thread>(x + k + lane_k_offset, x_thread);

    U partial_x = 0;
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) {
      partial_x += x_thread[i];
    }

    const int sb_id = k / KQ_Q4_K_SUPERBLOCK;
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = min(out_row + row, out_vec_size - 1);
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes +
          sb_id * KQ_Q4_K_BLOCK_BYTES;

      const U d = U(kq_q4_k_d(sb_addr));
      const U dmin = U(kq_q4_k_dmin(sb_addr));
      uint8_t sc6, mn6;
      kq_get_scale_min_k4(sub_block, kq_q4_k_scales12_ptr(sb_addr), sc6, mn6);
      const U eff_scale = d * U(sc6);
      const U eff_min = dmin * U(mn6);

      const device uint8_t* qs = kq_q4_k_qs_ptr(sb_addr) + qs_byte_idx;
      U partial_q = 0;
#pragma unroll
      for (int i = 0; i < values_per_thread; i++) {
        const uint8_t q4 = is_high ? (qs[i] >> 4) : (qs[i] & 0x0F);
        partial_q += x_thread[i] * U(q4);
      }
      result[row] += eff_scale * partial_q - eff_min * partial_x;
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ4_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q4_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q4_K_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;

  static_assert(
      BCOLS == sub_block_size,
      "Q4_K loader requires BCOLS == 32 (one sub-block per K-tile).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_sub_block_idx;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short sub_block_idx;
  struct Cache {
    T vals[n_reads];
  };
  metal::conditional_t<reduction_dim == 1, Cache, kq_empty> cached;

  KqQ4_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_sub_block_idx(
            reduction_dim == 0 ? (col_in_block / sub_block_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        sub_block_idx(0) {}

  void load_unsafe() thread {
    if constexpr (reduction_dim == 1) {
      if (sub_block_idx & 1) {
#pragma unroll
        for (short i = 0; i < n_reads; i++) {
          dst[i] = cached.vals[i];
        }
        return;
      }
    }

    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;

    const float d = float(*(const device half*)(src + KQ_Q4_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q4_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q4_K_SCALES_OFFSET;

    uint8_t sc6, mn6;
    kq_get_scale_min_k4(sb, scales12, sc6, mn6);
    const float eff_scale = d * float(sc6);
    const float eff_min = dmin * float(mn6);

    const short pair = sb / 2;
    const device uint8_t* qs = src + KQ_Q4_K_QS_OFFSET + pair * 32 + bj;

    static_assert(
        n_reads == 8 || n_reads == 16,
        "Q4_K ALU vector load supports n_reads=8 (uint2) or 16 (uint4).");
    uint8_t qs_b[n_reads];
    if constexpr (n_reads == 8) {
      const uint2 qs_v = *reinterpret_cast<const device uint2*>(qs);
      *reinterpret_cast<thread uint2*>(&qs_b[0]) = qs_v;
    } else {
      const uint4 qs_v = *reinterpret_cast<const device uint4*>(qs);
      *reinterpret_cast<thread uint4*>(&qs_b[0]) = qs_v;
    }

    if constexpr (reduction_dim == 1) {
      uint8_t sc6_hi, mn6_hi;
      kq_get_scale_min_k4(sb + 1, scales12, sc6_hi, mn6_hi);
      const float eff_scale_hi = d * float(sc6_hi);
      const float eff_min_hi = dmin * float(mn6_hi);

#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const uint8_t b = qs_b[i];
        const uint8_t q4_lo = b & 0x0F;
        const uint8_t q4_hi = b >> 4;
        dst[i] = T(eff_scale * float(q4_lo) - eff_min);
        cached.vals[i] = T(eff_scale_hi * float(q4_hi) - eff_min_hi);
      }
    } else {
      const bool is_high = (sb & 1) != 0;
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const uint8_t q4 = is_high ? (qs_b[i] >> 4) : (qs_b[i] & 0x0F);
        dst[i] = T(eff_scale * float(q4) - eff_min);
      }
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      sub_block_idx++;
      if (sub_block_idx == sub_blocks_per_block) {
        sub_block_idx = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q4_k_qmm_t(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ4_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

// small_bm selects the M<=16 (16) and M<=8 (8) tiles: the BM=32 tile
// spends half of its MMA issues on row padding at M<=16 and three
// quarters at M<=8. BM=8 runs one simdgroup along M and four along N.
template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q4_k_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ4_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_qmm_n(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ4_KBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q4_k_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for the
// same N. Dispatched (non-batched, N even) when the default tiling leaves
// the GPU short of threadgroups at decode-size N. Bit-exact vs the default
// variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q4_k_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q4_k_verify_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q4_k_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q4_k_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q4_k_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q4_k_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q4_k_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q4_K_SUPERBLOCK, "Q4_K kernel requires group_size=256");
  static_assert(bits == 4, "Q4_K kernel requires bits=4");
  kq_q4_k_dequantize_impl<T>(w, out, num_weights, gid);
}

// q4_k flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) + the
// per-codec chunk dequant below. Direct port of ggml-metal dequantize_q4_K (16
// contiguous weights of chunk il, natural order [il*16, il*16+16)).
inline void kq_q4_k_deq_chunk16a(
    const device uint8_t* block,
    short il,
    thread float4x4& reg,
    thread float& dl,
    thread float& ml) {
  if (kq_kquant_word) {
    const uint4 qs = *(const device uint4*)(kq_q4_k_qs_ptr(block) +
                                            32 * (il / 4) + 16 * (il & 1));
    const uchar2 sc = kq_get_scale_min_k4_just2(
        (il / 4) * 2, (il & 3) / 2, kq_q4_k_scales12_ptr(block));
    dl = kq_q4_k_d(block) * float(sc[0]);
    ml = kq_q4_k_dmin(block) * float(sc[1]);
    const uint4 c = (qs >> ((il & 2) ? 4u : 0u)) & 0x0F0F0F0Fu;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] = float4(as_type<uchar4>(c[i]));
    }
    return;
  }
  const device uint8_t* q =
      kq_q4_k_qs_ptr(block) + (il / 4) * 32 + 16 * (il & 1);
  const uchar2 sc = kq_get_scale_min_k4_just2(
      (il / 4) * 2, (il & 3) / 2, kq_q4_k_scales12_ptr(block));
  dl = kq_q4_k_d(block) * float(sc[0]);
  ml = kq_q4_k_dmin(block) * float(sc[1]);
  const uint shift = (il & 2) ? 4u : 0u;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    reg[i / 4][i % 4] = float((q[i] >> shift) & 0x0F);
  }
}

inline void kq_q4_k_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  if (kq_kquant_word) {
    const uint4 qs = *(const device uint4*)(kq_q4_k_qs_ptr(block) +
                                            32 * (il / 4) + 16 * (il & 1));
    const uchar2 sc = kq_get_scale_min_k4_just2(
        (il / 4) * 2, (il & 3) / 2, kq_q4_k_scales12_ptr(block));
    const float dl = kq_q4_k_d(block) * float(sc[0]);
    const float ml = kq_q4_k_dmin(block) * float(sc[1]);
    const uint4 c = (qs >> ((il & 2) ? 4u : 0u)) & 0x0F0F0F0Fu;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] = dl * float4(as_type<uchar4>(c[i])) - ml;
    }
    return;
  }
  float dl, ml;
  kq_q4_k_deq_chunk16a(block, il, reg, dl, ml);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    reg[i] = dl * reg[i] - ml;
  }
}

struct KqQ4_KExt {
  MLX_MTL_CONST int superblock = KQ_Q4_K_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_Q4_K_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q4_k_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtAffine<KqQ4_KExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC void deq_chunk16a(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& dl,
      thread float& ml) {
    kq_q4_k_deq_chunk16a(block, il, reg, dl, ml);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q4_k_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ4_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// Q5_K: 176 bytes/256 weights. [fp16 d][fp16
// dmin][scales[12]][qh[32]][qs[128]]. q5 = q4 | (high_bit<<4); w[i] = d *
// sub_scale * q5 - dmin * sub_min.

MLX_MTL_CONST int KQ_Q5_K_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_Q5_K_BLOCK_BYTES = 176;
MLX_MTL_CONST int KQ_Q5_K_D_OFFSET = 0;
MLX_MTL_CONST int KQ_Q5_K_DMIN_OFFSET = 2;
MLX_MTL_CONST int KQ_Q5_K_SCALES_OFFSET = 4;
MLX_MTL_CONST int KQ_Q5_K_QH_OFFSET = 16;
MLX_MTL_CONST int KQ_Q5_K_QS_OFFSET = 48;

inline float kq_q5_k_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q5_K_D_OFFSET));
}
inline float kq_q5_k_dmin(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q5_K_DMIN_OFFSET));
}
inline const device uint8_t* kq_q5_k_scales12_ptr(
    const device uint8_t* block_addr) {
  return block_addr + KQ_Q5_K_SCALES_OFFSET;
}
inline const device uint8_t* kq_q5_k_qh_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q5_K_QH_OFFSET;
}
inline const device uint8_t* kq_q5_k_qs_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q5_K_QS_OFFSET;
}

template <typename T>
METAL_FUNC void kq_q5_k_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_Q5_K_SUPERBLOCK;
  const int within_sb_total = gid - sb_id * KQ_Q5_K_SUPERBLOCK;
  const int sub_block = within_sb_total / 32;
  const int within_sb = within_sb_total - sub_block * 32;
  const int pair = sub_block / 2;
  const bool is_high = (sub_block & 1) != 0;
  const int qs_byte_idx = pair * 32 + within_sb;

  const device uint8_t* sb_addr =
      w + static_cast<int64_t>(sb_id) * KQ_Q5_K_BLOCK_BYTES;
  const float d = kq_q5_k_d(sb_addr);
  const float dmin = kq_q5_k_dmin(sb_addr);
  uint8_t sc6, mn6;
  kq_get_scale_min_k4(sub_block, kq_q5_k_scales12_ptr(sb_addr), sc6, mn6);

  const uint8_t qs_byte = kq_q5_k_qs_ptr(sb_addr)[qs_byte_idx];
  const uint8_t q4 = is_high ? (qs_byte >> 4) : (qs_byte & 0x0F);
  const uint8_t qh_byte = kq_q5_k_qh_ptr(sb_addr)[within_sb];
  const uint8_t high_bit = (qh_byte >> sub_block) & 1u;
  const uint8_t q5 = q4 | (high_bit << 4);
  out[gid] = T(d * float(sc6) * float(q5) - dmin * float(mn6));
}

template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 2,
    bool kRows = false,
    bool kHalf = false>
METAL_FUNC void kq_q5_k_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr) {
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");
  static_assert(!kHalf || kRows, "kHalf returns one row's sums");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;
  constexpr uint16_t kmask1 = 0x3f3f;
  constexpr uint16_t kmask2 = 0x0f0f;
  constexpr uint16_t kmask3 = 0xc0c0;

  typedef float U;
  thread U yl[16];
  thread U yh[16];
  thread U result[results_per_simdgroup] = {0};

  const uint half_hi = (simd_lid >> 1) & 1u;
  const int tid_lane = simd_lid / 4;
  const int ix = kHalf ? int(simd_lid & 1u) : int(simd_lid % 4);
  const int iq = tid_lane / 4;
  const int ir = tid_lane % 4;

  const uint8_t hm1 = uint8_t(1u << (2 * iq));
  const uint8_t hm2 = uint8_t(hm1 << 1);
  const uint8_t hm3 = uint8_t(hm1 << 4);
  const uint8_t hm4 = uint8_t(hm2 << 4);

  const int row_bytes = in_vec_size * KQ_Q5_K_BLOCK_BYTES / KQ_Q5_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      (kHalf ? half_hi : simd_gid) * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q5_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q5_K_SUPERBLOCK + 64 * iq + 8 * ir;
    U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      yl[i + 0] = U(x[x_base + i + 0]);
      sumy[0] += yl[i + 0];
      yl[i + 8] = U(x[x_base + i + 32]);
      sumy[1] += yl[i + 8];
      yh[i + 0] = U(x[x_base + i + 128]);
      sumy[2] += yh[i + 0];
      yh[i + 8] = U(x[x_base + i + 160]);
      sumy[3] += yh[i + 8];
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_K_BLOCK_BYTES;

      const device uint16_t* sc16_src =
          reinterpret_cast<const device uint16_t*>(
              kq_q5_k_scales12_ptr(sb_addr)) +
          iq;
      uint16_t sc16[4];
      sc16[0] = sc16_src[0] & kmask1;
      sc16[1] = sc16_src[2] & kmask1;
      sc16[2] = ((sc16_src[4] >> 0) & kmask2) | ((sc16_src[0] & kmask3) >> 2);
      sc16[3] = ((sc16_src[4] >> 4) & kmask2) | ((sc16_src[2] & kmask3) >> 2);
      thread const uint8_t* sc8 = reinterpret_cast<thread const uint8_t*>(sc16);

      const device uint16_t* q1 =
          reinterpret_cast<const device uint16_t*>(kq_q5_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;
      const device uint16_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q5_k_qh_ptr(sb_addr) + 8 * ir;

      U acc1[4] = {U(0), U(0), U(0), U(0)};
      U acc2[4] = {U(0), U(0), U(0), U(0)};
      U accH[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t q1i = q1[i];
        const uint16_t q2i = q2[i];
        const uint8_t h0 = qh[2 * i + 0];
        const uint8_t h1 = qh[2 * i + 1];
        acc1[0] += yl[2 * i + 0] * U(q1i & 0x000F);
        acc1[1] += yl[2 * i + 1] * U(q1i & 0x0F00);
        acc1[2] += yl[2 * i + 8] * U(q1i & 0x00F0);
        acc1[3] += yl[2 * i + 9] * U(q1i & 0xF000);
        acc2[0] += yh[2 * i + 0] * U(q2i & 0x000F);
        acc2[1] += yh[2 * i + 1] * U(q2i & 0x0F00);
        acc2[2] += yh[2 * i + 8] * U(q2i & 0x00F0);
        acc2[3] += yh[2 * i + 9] * U(q2i & 0xF000);
        accH[0] += ((h0 & hm1) ? yl[2 * i + 0] : U(0)) +
            ((h1 & hm1) ? yl[2 * i + 1] : U(0));
        accH[1] += ((h0 & hm2) ? yl[2 * i + 8] : U(0)) +
            ((h1 & hm2) ? yl[2 * i + 9] : U(0));
        accH[2] += ((h0 & hm3) ? yh[2 * i + 0] : U(0)) +
            ((h1 & hm3) ? yh[2 * i + 1] : U(0));
        accH[3] += ((h0 & hm4) ? yh[2 * i + 8] : U(0)) +
            ((h1 & hm4) ? yh[2 * i + 9] : U(0));
      }

      const U d = U(kq_q5_k_d(sb_addr));
      const U dmin = U(kq_q5_k_dmin(sb_addr));
      result[row] += d *
              (U(sc8[0]) *
                   ((acc1[0] + acc1[1] * (U(1) / U(256))) + U(16) * accH[0]) +
               U(sc8[1]) *
                   ((acc1[2] + acc1[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                    U(16) * accH[1]) +
               U(sc8[4]) *
                   ((acc2[0] + acc2[1] * (U(1) / U(256))) + U(16) * accH[2]) +
               U(sc8[5]) *
                   ((acc2[2] + acc2[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                    U(16) * accH[3])) -
          dmin *
              (sumy[0] * U(sc8[2]) + sumy[1] * U(sc8[3]) + sumy[2] * U(sc8[6]) +
               sumy[3] * U(sc8[7]));
    }
  }

  if constexpr (kHalf) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      const U up = simd_shuffle_down(result[row], ushort(2));
      kq_rows[row] = simd_sum(half_hi == 0 ? result[row] : U(0));
      kq_rows[results_per_simdgroup + row] = simd_sum(half_hi == 0 ? up : U(0));
    }
    return;
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if constexpr (kRows) {
      kq_rows[row] = result[row];
    } else if (simd_lid == 0) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

// Verify-shaped qmv (see kq_q4_k_verify_qmv_impl). The masked low nibbles, the
// 5th-bit (qh) selectors, and the scale bytes are cached once per output row;
// the m-loop rebuilds yl/yh + the acc1/acc2/accH dot and the dmin*sumy offset,
// so the dominant per-row weight read is amortized while the math stays
// bit-for-bit the qmv_fast path (d and the per-sub-block q-scale are applied in
// the same place, not folded into the cached weights). Non-batched only.
template <typename T, int group_size, int bits>
METAL_FUNC void kq_q5_k_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");

  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 2;
  constexpr int sb_stride = 4;
  constexpr uint16_t kmask1 = 0x3f3f;
  constexpr uint16_t kmask2 = 0x0f0f;
  constexpr uint16_t kmask3 = 0xc0c0;
  constexpr int MAX_VM = 8;

  typedef float U;
  // Cached once per output row: masked low nibbles + per-position 5th-bit flags
  // (the qh selectors), NOT folded with d/sc so the m-loop matches qmv_fast.
  thread U wm1[16];
  thread U wm2[16];
  thread bool wh1[16];
  thread bool wh2[16];
  thread U yl[16];
  thread U yh[16];
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int tid_lane = simd_lid / 4;
  const int ix = simd_lid % 4;
  const int iq = tid_lane / 4;
  const int ir = tid_lane % 4;

  const uint8_t hm1 = uint8_t(1u << (2 * iq));
  const uint8_t hm2 = uint8_t(hm1 << 1);
  const uint8_t hm3 = uint8_t(hm1 << 4);
  const uint8_t hm4 = uint8_t(hm2 << 4);

  const int row_bytes = in_vec_size * KQ_Q5_K_BLOCK_BYTES / KQ_Q5_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q5_K_SUPERBLOCK;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q5_K_SUPERBLOCK + 64 * iq + 8 * ir;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_K_BLOCK_BYTES;

      // --- unpack this output row's masked weights + qh flags + scales once
      // ---
      const device uint16_t* sc16_src =
          reinterpret_cast<const device uint16_t*>(
              kq_q5_k_scales12_ptr(sb_addr)) +
          iq;
      uint16_t sc16[4];
      sc16[0] = sc16_src[0] & kmask1;
      sc16[1] = sc16_src[2] & kmask1;
      sc16[2] = ((sc16_src[4] >> 0) & kmask2) | ((sc16_src[0] & kmask3) >> 2);
      sc16[3] = ((sc16_src[4] >> 4) & kmask2) | ((sc16_src[2] & kmask3) >> 2);
      thread const uint8_t* sc8 = reinterpret_cast<thread const uint8_t*>(sc16);

      const device uint16_t* q1 =
          reinterpret_cast<const device uint16_t*>(kq_q5_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;
      const device uint16_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q5_k_qh_ptr(sb_addr) + 8 * ir;

      const U d = U(kq_q5_k_d(sb_addr));
      const U dmin = U(kq_q5_k_dmin(sb_addr));
      const U scl0 = U(sc8[0]);
      const U scl1 = U(sc8[1]);
      const U scl4 = U(sc8[4]);
      const U scl5 = U(sc8[5]);
      const U sch2 = U(sc8[2]);
      const U sch3 = U(sc8[3]);
      const U sch6 = U(sc8[6]);
      const U sch7 = U(sc8[7]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t q1i = q1[i];
        const uint16_t q2i = q2[i];
        const uint8_t h0 = qh[2 * i + 0];
        const uint8_t h1 = qh[2 * i + 1];
        wm1[2 * i + 0] = U(q1i & 0x000F);
        wm1[2 * i + 1] = U(q1i & 0x0F00);
        wm1[2 * i + 8] = U(q1i & 0x00F0);
        wm1[2 * i + 9] = U(q1i & 0xF000);
        wm2[2 * i + 0] = U(q2i & 0x000F);
        wm2[2 * i + 1] = U(q2i & 0x0F00);
        wm2[2 * i + 8] = U(q2i & 0x00F0);
        wm2[2 * i + 9] = U(q2i & 0xF000);
        wh1[2 * i + 0] = (h0 & hm1) != 0;
        wh1[2 * i + 1] = (h1 & hm1) != 0;
        wh1[2 * i + 8] = (h0 & hm2) != 0;
        wh1[2 * i + 9] = (h1 & hm2) != 0;
        wh2[2 * i + 0] = (h0 & hm3) != 0;
        wh2[2 * i + 1] = (h1 & hm3) != 0;
        wh2[2 * i + 8] = (h0 & hm4) != 0;
        wh2[2 * i + 9] = (h1 & hm4) != 0;
      }

      // --- per activation row: rebuild yl/yh + dot + dmin*sumy offset ---
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
        U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 8; i++) {
          yl[i + 0] = U(xm[i + 0]);
          sumy[0] += yl[i + 0];
          yl[i + 8] = U(xm[i + 32]);
          sumy[1] += yl[i + 8];
          yh[i + 0] = U(xm[i + 128]);
          sumy[2] += yh[i + 0];
          yh[i + 8] = U(xm[i + 160]);
          sumy[3] += yh[i + 8];
        }

        U acc1[4] = {U(0), U(0), U(0), U(0)};
        U acc2[4] = {U(0), U(0), U(0), U(0)};
        U accH[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          acc1[0] += yl[2 * i + 0] * wm1[2 * i + 0];
          acc1[1] += yl[2 * i + 1] * wm1[2 * i + 1];
          acc1[2] += yl[2 * i + 8] * wm1[2 * i + 8];
          acc1[3] += yl[2 * i + 9] * wm1[2 * i + 9];
          acc2[0] += yh[2 * i + 0] * wm2[2 * i + 0];
          acc2[1] += yh[2 * i + 1] * wm2[2 * i + 1];
          acc2[2] += yh[2 * i + 8] * wm2[2 * i + 8];
          acc2[3] += yh[2 * i + 9] * wm2[2 * i + 9];
          accH[0] += (wh1[2 * i + 0] ? yl[2 * i + 0] : U(0)) +
              (wh1[2 * i + 1] ? yl[2 * i + 1] : U(0));
          accH[1] += (wh1[2 * i + 8] ? yl[2 * i + 8] : U(0)) +
              (wh1[2 * i + 9] ? yl[2 * i + 9] : U(0));
          accH[2] += (wh2[2 * i + 0] ? yh[2 * i + 0] : U(0)) +
              (wh2[2 * i + 1] ? yh[2 * i + 1] : U(0));
          accH[3] += (wh2[2 * i + 8] ? yh[2 * i + 8] : U(0)) +
              (wh2[2 * i + 9] ? yh[2 * i + 9] : U(0));
        }

        result[m][row] += d *
                (scl0 *
                     ((acc1[0] + acc1[1] * (U(1) / U(256))) + U(16) * accH[0]) +
                 scl1 *
                     ((acc1[2] + acc1[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                      U(16) * accH[1]) +
                 scl4 *
                     ((acc2[0] + acc2[1] * (U(1) / U(256))) + U(16) * accH[2]) +
                 scl5 *
                     ((acc2[2] + acc2[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                      U(16) * accH[3])) -
            dmin *
                (sumy[0] * sch2 + sumy[1] * sch3 + sumy[2] * sch6 +
                 sumy[3] * sch7);
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_q5_k_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;
  constexpr uint16_t kmask1 = 0x3f3f;
  constexpr uint16_t kmask2 = 0x0f0f;
  constexpr uint16_t kmask3 = 0xc0c0;

  typedef float U;
  thread U yl[16];
  thread U yh[16];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q5_K_BLOCK_BYTES / KQ_Q5_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int tid_lane = simd_lid / 4;
  const int ix = simd_lid % 4;
  const int iq = tid_lane / 4;
  const int ir = tid_lane % 4;

  const uint8_t hm1 = uint8_t(1u << (2 * iq));
  const uint8_t hm2 = uint8_t(hm1 << 1);
  const uint8_t hm3 = uint8_t(hm1 << 4);
  const uint8_t hm4 = uint8_t(hm2 << 4);

  const int nb = in_vec_size / KQ_Q5_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q5_K_SUPERBLOCK + 64 * iq + 8 * ir;
    U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      yl[i + 0] = U(x[x_base + i + 0]);
      sumy[0] += yl[i + 0];
      yl[i + 8] = U(x[x_base + i + 32]);
      sumy[1] += yl[i + 8];
      yh[i + 0] = U(x[x_base + i + 128]);
      sumy[2] += yh[i + 0];
      yh[i + 8] = U(x[x_base + i + 160]);
      sumy[3] += yh[i + 8];
    }

    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = min(out_row + row, out_vec_size - 1);
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q5_K_BLOCK_BYTES;

      const device uint16_t* sc16_src =
          reinterpret_cast<const device uint16_t*>(
              kq_q5_k_scales12_ptr(sb_addr)) +
          iq;
      uint16_t sc16[4];
      sc16[0] = sc16_src[0] & kmask1;
      sc16[1] = sc16_src[2] & kmask1;
      sc16[2] = ((sc16_src[4] >> 0) & kmask2) | ((sc16_src[0] & kmask3) >> 2);
      sc16[3] = ((sc16_src[4] >> 4) & kmask2) | ((sc16_src[2] & kmask3) >> 2);
      thread const uint8_t* sc8 = reinterpret_cast<thread const uint8_t*>(sc16);

      const device uint16_t* q1 =
          reinterpret_cast<const device uint16_t*>(kq_q5_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;
      const device uint16_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q5_k_qh_ptr(sb_addr) + 8 * ir;

      U acc1[4] = {U(0), U(0), U(0), U(0)};
      U acc2[4] = {U(0), U(0), U(0), U(0)};
      U accH[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint16_t q1i = q1[i];
        const uint16_t q2i = q2[i];
        const uint8_t h0 = qh[2 * i + 0];
        const uint8_t h1 = qh[2 * i + 1];
        acc1[0] += yl[2 * i + 0] * U(q1i & 0x000F);
        acc1[1] += yl[2 * i + 1] * U(q1i & 0x0F00);
        acc1[2] += yl[2 * i + 8] * U(q1i & 0x00F0);
        acc1[3] += yl[2 * i + 9] * U(q1i & 0xF000);
        acc2[0] += yh[2 * i + 0] * U(q2i & 0x000F);
        acc2[1] += yh[2 * i + 1] * U(q2i & 0x0F00);
        acc2[2] += yh[2 * i + 8] * U(q2i & 0x00F0);
        acc2[3] += yh[2 * i + 9] * U(q2i & 0xF000);
        accH[0] += ((h0 & hm1) ? yl[2 * i + 0] : U(0)) +
            ((h1 & hm1) ? yl[2 * i + 1] : U(0));
        accH[1] += ((h0 & hm2) ? yl[2 * i + 8] : U(0)) +
            ((h1 & hm2) ? yl[2 * i + 9] : U(0));
        accH[2] += ((h0 & hm3) ? yh[2 * i + 0] : U(0)) +
            ((h1 & hm3) ? yh[2 * i + 1] : U(0));
        accH[3] += ((h0 & hm4) ? yh[2 * i + 8] : U(0)) +
            ((h1 & hm4) ? yh[2 * i + 9] : U(0));
      }

      const U d = U(kq_q5_k_d(sb_addr));
      const U dmin = U(kq_q5_k_dmin(sb_addr));
      result[row] += d *
              (U(sc8[0]) *
                   ((acc1[0] + acc1[1] * (U(1) / U(256))) + U(16) * accH[0]) +
               U(sc8[1]) *
                   ((acc1[2] + acc1[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                    U(16) * accH[1]) +
               U(sc8[4]) *
                   ((acc2[0] + acc2[1] * (U(1) / U(256))) + U(16) * accH[2]) +
               U(sc8[5]) *
                   ((acc2[2] + acc2[3] * (U(1) / U(256))) * (U(1) / U(16)) +
                    U(16) * accH[3])) -
          dmin *
              (sumy[0] * U(sc8[2]) + sumy[1] * U(sc8[3]) + sumy[2] * U(sc8[6]) +
               sumy[3] * U(sc8[7]));
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ5_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q5_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q5_K_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;

  static_assert(
      BCOLS == sub_block_size,
      "Q5_K loader requires BCOLS == 32 (one sub-block per K-tile).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_sub_block_idx;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short sub_block_idx;
  struct Cache {
    T vals[n_reads];
    uint8_t qh[n_reads];
  };
  metal::conditional_t<reduction_dim == 1, Cache, kq_empty> cached;

  KqQ5_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_sub_block_idx(
            reduction_dim == 0 ? (col_in_block / sub_block_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        sub_block_idx(0) {}

  void load_unsafe() thread {
    if constexpr (reduction_dim == 1) {
      if (sub_block_idx & 1) {
#pragma unroll
        for (short i = 0; i < n_reads; i++) {
          dst[i] = cached.vals[i];
        }
        return;
      }
    }

    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;

    const float d = float(*(const device half*)(src + KQ_Q5_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q5_K_DMIN_OFFSET));
    const device uint8_t* scales12 = src + KQ_Q5_K_SCALES_OFFSET;

    uint8_t sc6, mn6;
    kq_get_scale_min_k4(sb, scales12, sc6, mn6);
    const float eff_scale = d * float(sc6);
    const float eff_min = dmin * float(mn6);

    const short pair = sb / 2;
    const device uint8_t* qs = src + KQ_Q5_K_QS_OFFSET + pair * 32 + bj;
    const device uint8_t* qh = src + KQ_Q5_K_QH_OFFSET + bj;

    static_assert(
        n_reads == 8 || n_reads == 16,
        "Q5_K ALU vector load supports n_reads=8 (uint2) or 16 (uint4).");
    uint8_t qs_b[n_reads];
    if constexpr (n_reads == 8) {
      const uint2 qs_v = *reinterpret_cast<const device uint2*>(qs);
      *reinterpret_cast<thread uint2*>(&qs_b[0]) = qs_v;
    } else {
      const uint4 qs_v = *reinterpret_cast<const device uint4*>(qs);
      *reinterpret_cast<thread uint4*>(&qs_b[0]) = qs_v;
    }

    if constexpr (reduction_dim == 1) {
      uint8_t sc6_hi, mn6_hi;
      kq_get_scale_min_k4(sb + 1, scales12, sc6_hi, mn6_hi);
      const float eff_scale_hi = d * float(sc6_hi);
      const float eff_min_hi = dmin * float(mn6_hi);

      if (sub_block_idx == 0) {
        if constexpr (n_reads == 8) {
          const uint2 qh_v = *reinterpret_cast<const device uint2*>(qh);
          *reinterpret_cast<thread uint2*>(&cached.qh[0]) = qh_v;
        } else {
          const uint4 qh_v = *reinterpret_cast<const device uint4*>(qh);
          *reinterpret_cast<thread uint4*>(&cached.qh[0]) = qh_v;
        }
      }

#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const uint8_t b = qs_b[i];
        const uint8_t h = cached.qh[i];
        const uint8_t q4_lo = b & 0x0F;
        const uint8_t q4_hi = b >> 4;
        const uint8_t hi_lo = (h >> sb) & 1u;
        const uint8_t hi_hi = (h >> (sb + 1)) & 1u;
        const uint8_t q5_lo = q4_lo | (hi_lo << 4);
        const uint8_t q5_hi = q4_hi | (hi_hi << 4);
        dst[i] = T(eff_scale * float(q5_lo) - eff_min);
        cached.vals[i] = T(eff_scale_hi * float(q5_hi) - eff_min_hi);
      }
    } else {
      uint8_t qh_b[n_reads];
      if constexpr (n_reads == 8) {
        const uint2 qh_v = *reinterpret_cast<const device uint2*>(qh);
        *reinterpret_cast<thread uint2*>(&qh_b[0]) = qh_v;
      } else {
        const uint4 qh_v = *reinterpret_cast<const device uint4*>(qh);
        *reinterpret_cast<thread uint4*>(&qh_b[0]) = qh_v;
      }
      const bool is_high = (sb & 1) != 0;
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const uint8_t q4 = is_high ? (qs_b[i] >> 4) : (qs_b[i] & 0x0F);
        const uint8_t hi = (qh_b[i] >> sb) & 1u;
        const uint8_t q5 = q4 | (hi << 4);
        dst[i] = T(eff_scale * float(q5) - eff_min);
      }
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      sub_block_idx++;
      if (sub_block_idx == sub_blocks_per_block) {
        sub_block_idx = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q5_k_qmm_t(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ5_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q5_k_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ5_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_qmm_n(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ5_KBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q5_k_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for the
// same N. Dispatched (non-batched, N even) when the default tiling leaves
// the GPU short of threadgroups at decode-size N. Bit-exact vs the default
// variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_k_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_k_verify_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q5_k_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q5_k_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q5_k_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q5_k_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q5_k_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q5_K_SUPERBLOCK, "Q5_K kernel requires group_size=256");
  static_assert(bits == 5, "Q5_K kernel requires bits=5");
  kq_q5_k_dequantize_impl<T>(w, out, num_weights, gid);
}

// q5_k flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) + the
// per-codec chunk dequant below. Direct port of ggml-metal dequantize_q5_K (16
// contiguous weights of chunk il, natural order [il*16, il*16+16)). The 5th bit
// (qh) is added in as qh_val before the dl scale, matching ggml.
inline void kq_q5_k_deq_chunk16a(
    const device uint8_t* block,
    short il,
    thread float4x4& reg,
    thread float& dl,
    thread float& ml) {
  if (kq_kquant_word) {
    const uint4 qs = *(const device uint4*)(kq_q5_k_qs_ptr(block) +
                                            32 * (il / 4) + 16 * (il & 1));
    const uint4 qh =
        *(const device uint4*)(kq_q5_k_qh_ptr(block) + 16 * (il & 1));
    const uchar2 sc = kq_get_scale_min_k4_just2(
        (il / 4) * 2, (il & 3) / 2, kq_q5_k_scales12_ptr(block));
    dl = kq_q5_k_d(block) * float(sc[0]);
    ml = kq_q5_k_dmin(block) * float(sc[1]);
    const uint4 c = ((qs >> ((il & 2) ? 4u : 0u)) & 0x0F0F0F0Fu) |
        (((qh >> uint(il / 2)) & 0x01010101u) << 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] = float4(as_type<uchar4>(c[i]));
    }
    return;
  }
  const device uint8_t* q =
      kq_q5_k_qs_ptr(block) + 32 * (il / 4) + 16 * (il & 1);
  const device uint8_t* qh = kq_q5_k_qh_ptr(block) + 16 * (il & 1);
  const uchar2 sc = kq_get_scale_min_k4_just2(
      (il / 4) * 2, (il & 3) / 2, kq_q5_k_scales12_ptr(block));
  dl = kq_q5_k_d(block) * float(sc[0]);
  ml = kq_q5_k_dmin(block) * float(sc[1]);
  const uint shift = (il & 2) ? 4u : 0u;
  const uint8_t ul = 1 << (il / 2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    reg[i / 4][i % 4] =
        float(((q[i] >> shift) & 0x0F) + ((qh[i] & ul) ? 16 : 0));
  }
}

inline void kq_q5_k_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  if (kq_kquant_word) {
    const uint4 qs = *(const device uint4*)(kq_q5_k_qs_ptr(block) +
                                            32 * (il / 4) + 16 * (il & 1));
    const uint4 qh =
        *(const device uint4*)(kq_q5_k_qh_ptr(block) + 16 * (il & 1));
    const uchar2 sc = kq_get_scale_min_k4_just2(
        (il / 4) * 2, (il & 3) / 2, kq_q5_k_scales12_ptr(block));
    const float dl = kq_q5_k_d(block) * float(sc[0]);
    const float ml = kq_q5_k_dmin(block) * float(sc[1]);
    const uint4 c = ((qs >> ((il & 2) ? 4u : 0u)) & 0x0F0F0F0Fu) |
        (((qh >> uint(il / 2)) & 0x01010101u) << 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] = dl * float4(as_type<uchar4>(c[i])) - ml;
    }
    return;
  }
  float dl, ml;
  kq_q5_k_deq_chunk16a(block, il, reg, dl, ml);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    reg[i] = dl * reg[i] - ml;
  }
}

struct KqQ5_KExt {
  MLX_MTL_CONST int superblock = KQ_Q5_K_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_Q5_K_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q5_k_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtAffine<KqQ5_KExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC void deq_chunk16a(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& dl,
      thread float& ml) {
    kq_q5_k_deq_chunk16a(block, il, reg, dl, ml);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q5_k_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ5_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// Q6_K: 210 bytes/256 weights. REVERSED field order: [ql[128]][qh[64]][int8
// scales[16]][fp16 d]. q6 = (low4 | (high2<<4)) - 32; w[i] = d * sc * q6.

MLX_MTL_CONST int KQ_Q6_K_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_Q6_K_BLOCK_BYTES = 210;
MLX_MTL_CONST int KQ_Q6_K_QL_OFFSET = 0;
MLX_MTL_CONST int KQ_Q6_K_QH_OFFSET = 128;
MLX_MTL_CONST int KQ_Q6_K_SCALES_OFFSET = 192;
MLX_MTL_CONST int KQ_Q6_K_D_OFFSET = 208;

inline float kq_q6_k_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q6_K_D_OFFSET));
}
inline const device uint8_t* kq_q6_k_ql_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q6_K_QL_OFFSET;
}
inline const device uint8_t* kq_q6_k_qh_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q6_K_QH_OFFSET;
}
inline const device int8_t* kq_q6_k_scales_ptr(
    const device uint8_t* block_addr) {
  return (const device int8_t*)(block_addr + KQ_Q6_K_SCALES_OFFSET);
}

template <typename T>
METAL_FUNC void kq_q6_k_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_Q6_K_SUPERBLOCK;
  const int within_sb = gid - sb_id * KQ_Q6_K_SUPERBLOCK;

  const int half_idx = within_sb / 128;
  const int within_half = within_sb - half_idx * 128;
  const int quadrant = within_half / 32;
  const int l = within_half - quadrant * 32;

  const device uint8_t* sb_addr =
      w + static_cast<int64_t>(sb_id) * KQ_Q6_K_BLOCK_BYTES;
  const float d = kq_q6_k_d(sb_addr);
  const device uint8_t* ql = kq_q6_k_ql_ptr(sb_addr) + half_idx * 64;
  const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + half_idx * 32;
  const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + half_idx * 8;

  const int ql_idx = (quadrant & 1) * 32 + l;
  const bool is_high_nibble = (quadrant >= 2);
  const uint8_t low4 = is_high_nibble ? (uint8_t)(ql[ql_idx] >> 4)
                                      : (uint8_t)(ql[ql_idx] & 0x0F);
  const uint8_t high2 = (uint8_t)((qh[l] >> (quadrant * 2)) & 0x03);
  const int8_t q6 = (int8_t)(low4 | (high2 << 4)) - (int8_t)32;
  const int is_off = l / 16;
  const int8_t scale_i8 = sc[is_off + 2 * quadrant];
  out[gid] = T(d * float(scale_i8) * float(q6));
}

template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 4,
    bool kRows = false>
METAL_FUNC void kq_q6_k_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 2;

  typedef float U;
  thread U yl[16];
  thread U result[results_per_simdgroup] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int row_bytes = in_vec_size * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q6_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      yl[4 * l + 0] = U(x[x_base + l + 0]);
      yl[4 * l + 1] = U(x[x_base + l + 32]);
      yl[4 * l + 2] = U(x[x_base + l + 64]);
      yl[4 * l + 3] = U(x[x_base + l + 96]);
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;

      const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
      const device uint8_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
      const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

      U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int l = 0; l < 4; l++) {
        const uint8_t q1l = q1[l];
        const uint8_t q2l = q2[l];
        const uint8_t qhl = qh[l];
        const int8_t v0 =
            int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
        const int8_t v1 =
            int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
        const int8_t v2 = int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
        const int8_t v3 = int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
        sums[0] += yl[4 * l + 0] * U(v0);
        sums[1] += yl[4 * l + 1] * U(v1);
        sums[2] += yl[4 * l + 2] * U(v2);
        sums[3] += yl[4 * l + 3] * U(v3);
      }

      const U d = U(kq_q6_k_d(sb_addr));
      result[row] += d *
          (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
           sums[3] * U(sc[6]));
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if constexpr (kRows) {
      kq_rows[row] = result[row];
    } else if (simd_lid == 0) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

// Tile of kq_q6_k_qmv_splitk. The host copy is kq_q6_k_splitk_rps/nsg in
// src/kquant_metal_internal.h.
MLX_MTL_CONST int KQ_Q6_K_SPLITK_RPS = 4;
MLX_MTL_CONST int KQ_Q6_K_SPLITK_NSG = 8;

// Row width K of kq_q6_k_qmv_splitk. A function constant, so each width gets
// its own pipeline with the superblock count and row stride folded.
constant int kq_q6_k_splitk_k [[function_constant(340)]];

// 32-bit word from a 2-byte-aligned address (Q6_K rows are 210 bytes).
inline uint kq_q6_k_ld32(const device uint8_t* p) {
  const device ushort* h = (const device ushort*)p;
  return uint(h[0]) | (uint(h[1]) << 16);
}

// Split-K M=1 mat-vec. The nsg simdgroups of a threadgroup share rps rows
// and stride the superblocks by 2 * nsg, so each superblock's activation
// prep serves rps rows while the grid keeps N / rps threadgroups. Each
// thread assembles four codes at a time from 32-bit words and pre-scales
// the activation for byte b of a word by 2^(-8 * b), so a weight costs one
// AND, one convert and one FMA. The -32 offset folds into one FMA per scale
// group. Partial sums reduce through `red` (nsg * rps floats). Below 15
// superblocks the simdgroups past the last pair hold no work: the host
// dispatches only the first (nb + 1) / 2. The sum reads the partials of the
// simdgroups that launched and hold a pair, so it never reads an unwritten
// slot and the output does not depend on the count dispatched. Needs
// N % rps == 0.
template <typename T, int rps, int nsg>
METAL_FUNC void kq_q6_k_qmv_splitk_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const int in_vec_size,
    threadgroup float* red,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    uint sgs) {
  typedef float U;
  thread U ys[16];
  thread U ysum[4];
  thread U result[rps] = {0};

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int row_bytes = in_vec_size * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int out_row = tid.y * rps;
  const int nb = in_vec_size / KQ_Q6_K_SUPERBLOCK;

  for (int ib = 2 * int(simd_gid) + ix; ib < nb; ib += 2 * nsg) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
    ysum[0] = ysum[1] = ysum[2] = ysum[3] = U(0);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const U f = l == 0 ? U(1)
          : l == 1       ? U(1.0f / 256)
          : l == 2       ? U(1.0f / 65536)
                         : U(1.0f / 16777216);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U v = U(x[x_base + l + 32 * j]);
        ysum[j] += v;
        ys[4 * j + l] = v * f;
      }
    }

#pragma unroll
    for (int row = 0; row < rps; row++) {
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(out_row + row) * row_bytes +
          ib * KQ_Q6_K_BLOCK_BYTES;
      const device uint8_t* ql = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
      const uint q1 = kq_q6_k_ld32(ql);
      const uint q2 = kq_q6_k_ld32(ql + 32);
      const uint qh = kq_q6_k_ld32(kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0);
      const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

      uint v[4];
      v[0] = (q1 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
      v[1] = (q2 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
      v[2] = ((q1 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
      v[3] = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
      U s[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        s[j] = U(v[j] & 0xFFu) * ys[4 * j + 0] +
            U(v[j] & 0xFF00u) * ys[4 * j + 1] +
            U(v[j] & 0xFF0000u) * ys[4 * j + 2] +
            U(v[j] & 0xFF000000u) * ys[4 * j + 3] - U(32) * ysum[j];
      }

      const U d = U(kq_q6_k_d(sb_addr));
      result[row] += d *
          (s[0] * U(sc[0]) + s[1] * U(sc[2]) + s[2] * U(sc[4]) +
           s[3] * U(sc[6]));
    }
  }

  for (int row = 0; row < rps; row++) {
    const U s = simd_sum(result[row]);
    if (simd_lid == 0) {
      red[simd_gid * rps + row] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid < uint(rps)) {
    // K is a function constant, so the pair count folds and the sum over it
    // unrolls. A sum bounded by sgs at run time took 1-2% longer, so sgs
    // only selects the shorter sum when fewer simdgroups launched than hold
    // pairs.
    const int used = min(nsg, (nb + 1) / 2);
    U t = U(0);
    if (int(sgs) >= used) {
      for (int g = 0; g < used; g++) {
        t += red[g * rps + simd_lid];
      }
    } else {
      for (int g = 0; g < int(sgs); g++) {
        t += red[g * rps + simd_lid];
      }
    }
    y[out_row + simd_lid] = static_cast<T>(t);
  }
}

// Verify-shaped qmv. The per-row qmv (kq_q6_k_qmv_fast) puts M on grid_dims.x,
// so each of the M rows runs its own threadgroup that independently re-reads
// the weight tile - at M=4..8 that is 4-8x the weight traffic for the same
// answer. This kernel instead runs ONE threadgroup per N-tile (grid_dims.x =
// 1), reads each weight super-block ONCE, and dots it against ALL `vm`
// activation rows, so the (dominant) weight read is amortized across the rows.
// For the small-M verify / batched-decode regime (M = 2..MAX_VM) this recovers
// the bandwidth the per-row qmv leaves on the table. Non-batched (B == 1) only;
// x is row-contiguous [vm, in_vec_size], y is [vm, out_vec_size]. Math per
// (row, m) is identical to kq_q6_k_qmv_fast_impl with x = row m, so results are
// bit-for-bit the same.
//
// results_per_simdgroup is templated (see kq_q8_0_verify_qmv_impl): the default
// (4) packs 8 output rows per threadgroup; a finer value (1 -> 2 rows/tg)
// multiplies the threadgroup count for the same N, restoring GPU occupancy when
// each row's weight is small enough to stay L2-resident (so amortizing the
// weight read saves little DRAM traffic and the lost occupancy isn't repaid).
// Bit-exact across values: each output row's per-lane K-fold + simd_sum is
// identical regardless of how rows are partitioned across threadgroups.
template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void kq_q6_k_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 2;
  constexpr int MAX_VM = 8;

  typedef float U;
  // Dequantized weights for the current output row, grouped as 4 float4 (wv[c]
  // holds v_c at l=0..3) so the per-row dot reads them vectorized. Dequantized
  // ONCE and reused across all vm activation rows.
  thread float4 wv[4];
  // One accumulator per (row in this output tile, activation row m).
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int row_bytes = in_vec_size * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q6_K_SUPERBLOCK;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;

      const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
      const device uint8_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
      const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;
      const U d = U(kq_q6_k_d(sb_addr));

      // Dequantize this output row's 16 weights ONCE into registers, grouped so
      // wv[c] = (v_c at l=0..3) for a vectorized per-row dot.
#pragma unroll
      for (int l = 0; l < 4; l++) {
        const uint8_t q1l = q1[l];
        const uint8_t q2l = q2[l];
        const uint8_t qhl = qh[l];
        wv[0][l] = U(int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32));
        wv[1][l] = U(int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32));
        wv[2][l] = U(int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32));
        wv[3][l] = U(int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32));
      }
      const U sc0 = U(sc[0]);
      const U sc1 = U(sc[2]);
      const U sc2 = U(sc[4]);
      const U sc3 = U(sc[6]);

      // Dot the dequantized weight against each activation row. The four
      // contiguous activation float4s (xm[32c .. 32c+3]) are loaded vectorized;
      // the weight dequant above happens once. Accumulation order matches
      // kq_q6_k_qmv_fast_impl exactly, so results stay bit-for-bit identical.
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
        const float4 x0 = float4(*(const device vec<T, 4>*)(xm + 0));
        const float4 x1 = float4(*(const device vec<T, 4>*)(xm + 32));
        const float4 x2 = float4(*(const device vec<T, 4>*)(xm + 64));
        const float4 x3 = float4(*(const device vec<T, 4>*)(xm + 96));
        const U sums0 = dot(x0, wv[0]);
        const U sums1 = dot(x1, wv[1]);
        const U sums2 = dot(x2, wv[2]);
        const U sums3 = dot(x3, wv[3]);
        result[m][row] +=
            d * (sums0 * sc0 + sums1 * sc1 + sums2 * sc2 + sums3 * sc3);
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void kq_q6_k_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 2;

  typedef float U;
  thread U yl[16];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q6_K_BLOCK_BYTES / KQ_Q6_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int tid_lane = simd_lid / 2;
  const int ix = simd_lid % 2;
  const int ip = tid_lane / 8;
  const int il = tid_lane % 8;
  const int l0 = 4 * il;
  const int is = 8 * ip + l0 / 16;

  const int nb = in_vec_size / KQ_Q6_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q6_K_SUPERBLOCK + 128 * ip + l0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      yl[4 * l + 0] = U(x[x_base + l + 0]);
      yl[4 * l + 1] = U(x[x_base + l + 32]);
      yl[4 * l + 2] = U(x[x_base + l + 64]);
      yl[4 * l + 3] = U(x[x_base + l + 96]);
    }

    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = min(out_row + row, out_vec_size - 1);
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q6_K_BLOCK_BYTES;

      const device uint8_t* q1 = kq_q6_k_ql_ptr(sb_addr) + 64 * ip + l0;
      const device uint8_t* q2 = q1 + 32;
      const device uint8_t* qh = kq_q6_k_qh_ptr(sb_addr) + 32 * ip + l0;
      const device int8_t* sc = kq_q6_k_scales_ptr(sb_addr) + is;

      U sums[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int l = 0; l < 4; l++) {
        const uint8_t q1l = q1[l];
        const uint8_t q2l = q2[l];
        const uint8_t qhl = qh[l];
        const int8_t v0 =
            int8_t((q1l & 0x0F) | ((qhl & 0x03) << 4)) - int8_t(32);
        const int8_t v1 =
            int8_t((q2l & 0x0F) | ((qhl & 0x0C) << 2)) - int8_t(32);
        const int8_t v2 = int8_t((q1l >> 4) | ((qhl & 0x30) << 0)) - int8_t(32);
        const int8_t v3 = int8_t((q2l >> 4) | ((qhl & 0xC0) >> 2)) - int8_t(32);
        sums[0] += yl[4 * l + 0] * U(v0);
        sums[1] += yl[4 * l + 1] * U(v1);
        sums[2] += yl[4 * l + 2] * U(v2);
        sums[3] += yl[4 * l + 3] * U(v3);
      }

      const U d = U(kq_q6_k_d(sb_addr));
      result[row] += d *
          (sums[0] * U(sc[0]) + sums[1] * U(sc[2]) + sums[2] * U(sc[4]) +
           sums[3] * U(sc[6]));
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ6_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q6_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q6_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(
      BCOLS == k_tile_size,
      "Q6_K loader requires BCOLS == 32 (one K-tile per iteration).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt;
  // Unlike q2_k/q3_k, q6_k keeps its decoded-quadrant register cache: it is
  // only 3-deep (vs their 7) and the two-stream ql/qh nibble decode is heavy
  // enough that stateless re-decode is slower.
  struct Caches {
    T q1[n_reads];
    T q2[n_reads];
    T q3[n_reads];
  };
  metal::conditional_t<reduction_dim == 1, Caches, kq_empty> cached;

  KqQ6_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt(0) {}

  void load_unsafe() thread {
    if constexpr (reduction_dim == 1) {
      const short q = kt & 3;
      if (q == 1) {
#pragma unroll
        for (short i = 0; i < n_reads; i++)
          dst[i] = cached.q1[i];
        return;
      }
      if (q == 2) {
#pragma unroll
        for (short i = 0; i < n_reads; i++)
          dst[i] = cached.q2[i];
        return;
      }
      if (q == 3) {
#pragma unroll
        for (short i = 0; i < n_reads; i++)
          dst[i] = cached.q3[i];
        return;
      }
      const short half_idx = kt / 4;
      const short scale_off = (bj >= 16) ? 1 : 0;
      const float d = float(*(const device half*)(src + KQ_Q6_K_D_OFFSET));
      const device int8_t* scales =
          (const device int8_t*)(src + KQ_Q6_K_SCALES_OFFSET);
      const float es0 = d * float(scales[(kt + 0) * 2 + scale_off]);
      const float es1 = d * float(scales[(kt + 1) * 2 + scale_off]);
      const float es2 = d * float(scales[(kt + 2) * 2 + scale_off]);
      const float es3 = d * float(scales[(kt + 3) * 2 + scale_off]);

      const device uint8_t* ql_a =
          src + KQ_Q6_K_QL_OFFSET + half_idx * 64 + bj; // q=0 lo, q=2 hi
      const device uint8_t* ql_b =
          src + KQ_Q6_K_QL_OFFSET + half_idx * 64 + 32 + bj; // q=1 lo, q=3 hi
      const device uint8_t* qh = src + KQ_Q6_K_QH_OFFSET + half_idx * 32 + bj;

#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        const uint8_t a = ql_a[i];
        const uint8_t b = ql_b[i];
        const uint8_t h = qh[i];
        const int8_t q6_0 =
            (int8_t)((a & 0x0F) | ((h & 0x03) << 4)) - (int8_t)32;
        const int8_t q6_1 =
            (int8_t)((b & 0x0F) | (((h >> 2) & 0x03) << 4)) - (int8_t)32;
        const int8_t q6_2 =
            (int8_t)((a >> 4) | (((h >> 4) & 0x03) << 4)) - (int8_t)32;
        const int8_t q6_3 =
            (int8_t)((b >> 4) | (((h >> 6) & 0x03) << 4)) - (int8_t)32;
        dst[i] = T(es0 * float(q6_0));
        cached.q1[i] = T(es1 * float(q6_1));
        cached.q2[i] = T(es2 * float(q6_2));
        cached.q3[i] = T(es3 * float(q6_3));
      }
      return;
    }

    const short kt_use = fixed_kt;
    const short half_idx = kt_use / 4;
    const short quadrant = kt_use - half_idx * 4;
    const bool is_high_nibble = (quadrant >= 2);
    const short qh_shift = quadrant * 2;
    const short scale_idx = kt_use * 2 + (bj >= 16 ? 1 : 0);

    const float d = float(*(const device half*)(src + KQ_Q6_K_D_OFFSET));
    const int8_t scale_i8 =
        ((const device int8_t*)(src + KQ_Q6_K_SCALES_OFFSET))[scale_idx];
    const float eff_scale = d * float(scale_i8);

    const device uint8_t* ql_base =
        src + KQ_Q6_K_QL_OFFSET + half_idx * 64 + (quadrant & 1) * 32 + bj;
    const device uint8_t* qh_base =
        src + KQ_Q6_K_QH_OFFSET + half_idx * 32 + bj;

#pragma unroll
    for (short i = 0; i < n_reads; i++) {
      const uint8_t low4 =
          is_high_nibble ? (ql_base[i] >> 4) : (ql_base[i] & 0x0F);
      const uint8_t high2 = (uint8_t)((qh_base[i] >> qh_shift) & 0x03);
      const int8_t q6 = (int8_t)(low4 | (high2 << 4)) - (int8_t)32;
      dst[i] = T(eff_scale * float(q6));
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt++;
      if (kt == k_tiles_per_block) {
        kt = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q6_k_qmm_t(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ6_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q6_k_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ6_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmm_n(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ6_KBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q6_k_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 8 in the default), quadrupling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q6_k_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Split-K M=1 qmv (see kq_q6_k_qmv_splitk_impl) with KQ_Q6_K_SPLITK_RPS
// output rows per threadgroup of KQ_Q6_K_SPLITK_NSG simdgroups. Dispatched
// non-batched with M == 1. `batched` only fits the instantiate macro.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmv_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& /* in_vec_size, see kq_q6_k_splitk_k */,
    const constant int& /* out_vec_size */,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint sgs [[simdgroups_per_threadgroup]]) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");
  threadgroup float red[KQ_Q6_K_SPLITK_NSG * KQ_Q6_K_SPLITK_RPS];
  kq_q6_k_qmv_splitk_impl<T, KQ_Q6_K_SPLITK_RPS, KQ_Q6_K_SPLITK_NSG>(
      w, x, y, kq_q6_k_splitk_k, red, tid, simd_gid, simd_lid, sgs);
}

// `batched` is carried only so this reuses the instantiate_kquant_batched
// macro; the verify path is dispatched non-batched (B == 1) so the offset
// adjust is a no-op and is omitted.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q6_k_verify_qmv_impl<T, group_size, bits, 4>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

// Finer-tiled variant: 1 result per simdgroup -> 2 output rows per threadgroup
// (vs 8 in the default), quadrupling the threadgroup count for the same N. Used
// when occupancy is the bottleneck (small per-row weight that stays
// L2-resident). Bit-exact vs the default variant and vs per-row qmv.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_verify_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q6_k_verify_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

// ---------------------------------------------------------------------------
// q6_k flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) + the
// per-codec chunk dequant below.

// Dequantize the 16 contiguous weights of chunk `il` (in [0,15]) of a q6_k
// super-block into a float4x4 (natural element order il*16 .. il*16+15),
// returning the hoisted chunk scale d_all * sc in scale. Direct port of
// ggml-metal dequantize_q6_K.
inline void kq_q6_k_deq_chunk16s(
    const device uint8_t* block,
    short il,
    thread float4x4& reg,
    thread float& scale) {
  const float d_all = kq_q6_k_d(block);
  const device uint16_t* ql = (const device uint16_t*)kq_q6_k_ql_ptr(block);
  const device uint16_t* qh = (const device uint16_t*)kq_q6_k_qh_ptr(block);
  const device int8_t* scales = kq_q6_k_scales_ptr(block);

  ql = ql + 32 * (il / 8) + 16 * ((il / 2) & 1) + 8 * (il & 1);
  qh = qh + 16 * (il / 8) + 8 * (il & 1);
  scale = d_all * float(scales[(il % 2) + 2 * (il / 2)]);
  il = (il / 2) & 3;

  const uint32_t kmask1 = il > 1 ? (il > 2 ? 0xC0C0C0C0 : 0x30303030)
                                 : (il > 0 ? 0x0C0C0C0C : 0x03030303);
  const uint32_t kmask2 = il > 1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
  const uint8_t shr_h = il > 2 ? 2 : 0;
  const uint8_t shl_h = il > 1 ? 0 : (il > 0 ? 2 : 4);
  const uint8_t shr_l = il > 1 ? 4 : 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t low = (ql[2 * i] | ((uint32_t)ql[2 * i + 1] << 16)) & kmask2;
    const uint32_t high =
        (qh[2 * i] | ((uint32_t)qh[2 * i + 1] << 16)) & kmask1;
    const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
    reg[i] = float4(as_type<uchar4>(q)) - 32.0f;
  }
}

inline void kq_q6_k_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  float sc;
  kq_q6_k_deq_chunk16s(block, il, reg, sc);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    reg[i] *= sc;
  }
}

struct KqQ6_KExt {
  MLX_MTL_CONST int superblock = KQ_Q6_K_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_Q6_K_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q6_k_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqQ6_KExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    kq_q6_k_deq_chunk16s(block, il, reg, scale);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q6_k_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ6_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

template <typename T, short r1ptg, short nsg, short nxpsg, short nr0>
[[kernel]] void kq_q6_k_mv_ext_nr(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_nr_impl<T, KqQ6_KExt, r1ptg, nsg, nxpsg, nr0>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q6_k_mv_ext_sb(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_sb_impl<T, KqQ6_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q6_k_mv_ext_hd(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_hd_impl<T, KqQ6_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q6_k_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q6_k_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q6_k_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q6_k_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q6_k_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q6_K_SUPERBLOCK, "Q6_K kernel requires group_size=256");
  static_assert(bits == 6, "Q6_K kernel requires bits=6");
  kq_q6_k_dequantize_impl<T>(w, out, num_weights, gid);
}

// Q3_K: 110 bytes/256 weights. [hmask[32]][qs[64]][scales[12]][fp16 d].
// q3 = q2 - h; hmask SET means h=0, CLEAR means h=4.
// w[i] = d * (scale - 32) * q3. Symmetric.

MLX_MTL_CONST int KQ_Q3_K_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_Q3_K_BLOCK_BYTES = 110;
MLX_MTL_CONST int KQ_Q3_K_HMASK_OFFSET = 0;
MLX_MTL_CONST int KQ_Q3_K_QS_OFFSET = 32;
MLX_MTL_CONST int KQ_Q3_K_SCALES_OFFSET = 96;
MLX_MTL_CONST int KQ_Q3_K_D_OFFSET = 108;

inline float kq_q3_k_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q3_K_D_OFFSET));
}
inline const device uint8_t* kq_q3_k_hmask_ptr(
    const device uint8_t* block_addr) {
  return block_addr + KQ_Q3_K_HMASK_OFFSET;
}
inline const device uint8_t* kq_q3_k_qs_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q3_K_QS_OFFSET;
}
inline const device uint8_t* kq_q3_k_scales12_ptr(
    const device uint8_t* block_addr) {
  return block_addr + KQ_Q3_K_SCALES_OFFSET;
}

inline uint8_t kq_q3_k_unpack_scale(int j, const device uint8_t* q12) {
  const int quad = j / 4;
  const int byte = j & 3;
  const uint8_t low4 = (q12[(quad & 1) * 4 + byte] >> ((quad >> 1) * 4)) & 0x0F;
  const uint8_t high2 = (q12[8 + byte] >> (quad * 2)) & 0x03;
  return (uint8_t)(low4 | (high2 << 4));
}

template <typename T>
METAL_FUNC void kq_q3_k_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_Q3_K_SUPERBLOCK;
  const int within_sb = gid - sb_id * KQ_Q3_K_SUPERBLOCK;

  const int outer_half = within_sb / 128;
  const int within_outer = within_sb - outer_half * 128;
  const int shift_idx = within_outer / 32;
  const int within_shift = within_outer - shift_idx * 32;

  const device uint8_t* sb_addr =
      w + static_cast<int64_t>(sb_id) * KQ_Q3_K_BLOCK_BYTES;
  const float d = kq_q3_k_d(sb_addr);
  const int scale_idx = within_sb / 16;
  const uint8_t sc_unsigned =
      kq_q3_k_unpack_scale(scale_idx, kq_q3_k_scales12_ptr(sb_addr));
  const float eff_scale = d * float((int)sc_unsigned - 32);

  const uint8_t qs_byte =
      kq_q3_k_qs_ptr(sb_addr)[outer_half * 32 + within_shift];
  const uint8_t q2 = (qs_byte >> (shift_idx * 2)) & 0x03;
  const int hmask_bit = outer_half * 4 + shift_idx;
  const uint8_t hmask_byte = kq_q3_k_hmask_ptr(sb_addr)[within_shift];
  const bool hbit_set = ((hmask_byte >> hmask_bit) & 1) != 0;
  const int q3 = (int)q2 - (hbit_set ? 0 : 4);
  out[gid] = T(eff_scale * float(q3));
}

// One superblock of one row in the Q3_K qmv_fast loop: adds the lane's
// share of the block's dot with yl to sum1 and sum2.
METAL_FUNC void kq_q3_k_fast_block(
    const device uint8_t* sb_addr,
    thread const float* yl,
    int q_offset_bytes,
    int l0,
    int il,
    uint16_t s_shift1,
    uint16_t s_shift2,
    ushort4 hm,
    ushort4 qm,
    float v1,
    float v2,
    thread float& sum1,
    thread float& sum2) {
  typedef float U;
  const device uint16_t* q = reinterpret_cast<const device uint16_t*>(
      kq_q3_k_qs_ptr(sb_addr) + q_offset_bytes);
  const device uint16_t* h =
      reinterpret_cast<const device uint16_t*>(kq_q3_k_hmask_ptr(sb_addr) + l0);
  const device uint16_t* a =
      reinterpret_cast<const device uint16_t*>(kq_q3_k_scales12_ptr(sb_addr));

  uint32_t scales32, aux32;
  thread uint16_t* scales16 = reinterpret_cast<thread uint16_t*>(&scales32);
  thread const int8_t* scales =
      reinterpret_cast<thread const int8_t*>(&scales32);

  scales16[0] = a[4];
  scales16[1] = a[5];
  aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030u;
  scales16[0] = a[il + 0];
  scales16[1] = a[il + 1];
  scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0fu) | aux32;

  const U d_all = U(kq_q3_k_d(sb_addr));

  U s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
#pragma unroll
  for (int l = 0; l < 8; l += 2) {
    const uint16_t qs = q[l / 2];
    s1 += yl[l + 0] * U(qs & qm[0]);
    s2 += yl[l + 1] * U(qs & qm[1]);
    s3 += ((h[l / 2] & hm[0]) ? U(0) : yl[l + 0]) +
        ((h[l / 2] & hm[1]) ? U(0) : yl[l + 1]);
    s4 += yl[l + 16] * U(qs & qm[2]);
    s5 += yl[l + 17] * U(qs & qm[3]);
    s6 += ((h[l / 2] & hm[2]) ? U(0) : yl[l + 16]) +
        ((h[l / 2] & hm[3]) ? U(0) : yl[l + 17]);
  }
  U d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
  U d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
  sum1 += d1 * U(int(scales[0]) - 32);
  sum2 += d2 * U(int(scales[2]) - 32);

  s1 = s2 = s3 = s4 = s5 = s6 = U(0);
#pragma unroll
  for (int l = 0; l < 8; l += 2) {
    const uint16_t qs = q[l / 2 + 8];
    s1 += yl[l + 8] * U(qs & qm[0]);
    s2 += yl[l + 9] * U(qs & qm[1]);
    s3 += ((h[l / 2 + 8] & hm[0]) ? U(0) : yl[l + 8]) +
        ((h[l / 2 + 8] & hm[1]) ? U(0) : yl[l + 9]);
    s4 += yl[l + 24] * U(qs & qm[2]);
    s5 += yl[l + 25] * U(qs & qm[3]);
    s6 += ((h[l / 2 + 8] & hm[2]) ? U(0) : yl[l + 24]) +
        ((h[l / 2 + 8] & hm[3]) ? U(0) : yl[l + 25]);
  }
  d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
  d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
  sum1 += d1 * U(int(scales[1]) - 32);
  sum2 += d2 * U(int(scales[3]) - 32);
}

// kVM of 2 to 4 (kRows only) dots the activation rows kq_x1 to kq_x3
// against the same weights; each row's sums are the one-row form's.
template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 2,
    bool kRows = false,
    int kVM = 1>
METAL_FUNC void kq_q3_k_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr,
    const device T* kq_x1 = nullptr,
    const device T* kq_x2 = nullptr,
    const device T* kq_x3 = nullptr) {
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");
  static_assert(
      kVM == 1 || (kVM >= 2 && kVM <= 4 && kRows), "more rows need kRows");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;

  const ushort4 mm_table[4] = {
      {0x0001, 0x0100, 0x0002, 0x0200},
      {0x0004, 0x0400, 0x0008, 0x0800},
      {0x0010, 0x1000, 0x0020, 0x2000},
      {0x0040, 0x4000, 0x0080, 0x8000},
  };
  const ushort4 qm_table[2] = {
      {0x0003, 0x0300, 0x000c, 0x0c00},
      {0x0030, 0x3000, 0x00c0, 0xc000},
  };

  typedef float U;
  thread U yl[kVM][32];
  thread U sumf1[kVM][results_per_simdgroup];
  thread U sumf2[kVM][results_per_simdgroup];
#pragma unroll
  for (int v = 0; v < kVM; v++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      sumf1[v][row] = U(0);
      sumf2[v][row] = U(0);
    }
  }

  const int tid_lane = simd_lid / 4;
  const int ix = simd_lid % 4;
  const int ip = tid_lane / 4;
  const int il = 2 * ((tid_lane % 4) / 2);
  const int ir = tid_lane % 2;
  const int l0 = 8 * ir;
  const int tid_group = 2 * ip + il / 2;

  const ushort4 hm = mm_table[tid_group];
  const ushort4 qm = qm_table[il / 2];
  const int shift = 2 * il;
  const U v1 = (il == 0) ? U(4) : U(64);
  const U v2 = U(4) * v1;
  const uint16_t s_shift1 = uint16_t(4 * ip);
  const uint16_t s_shift2 = uint16_t(s_shift1 + il);

  const int row_bytes = in_vec_size * KQ_Q3_K_BLOCK_BYTES / KQ_Q3_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int q_offset_bytes = 32 * ip + l0;
  const int y_offset = 128 * ip + 32 * il + l0;
  const int nb = in_vec_size / KQ_Q3_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  // A lane takes every 4th superblock of a row. Where 4 does not divide the
  // row's superblocks (a 1536-wide row has 6), the lanes split the
  // simdgroup's (row, superblock) pairs instead, so no lane runs more than
  // one pair past another.
  if (nb % sb_stride == 0) {
    for (int ib = ix; ib < nb; ib += sb_stride) {
      const int x_base = ib * KQ_Q3_K_SUPERBLOCK + y_offset;
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        const device T* xv =
            (v == 0       ? x
                 : v == 1 ? kq_x1
                 : v == 2 ? kq_x2
                          : kq_x3);
#pragma unroll
        for (int l = 0; l < 8; l++) {
          yl[v][l + 0] = U(xv[x_base + l + 0]);
          yl[v][l + 8] = U(xv[x_base + l + 16]);
          yl[v][l + 16] = U(xv[x_base + l + 32]);
          yl[v][l + 24] = U(xv[x_base + l + 48]);
        }
      }
      for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
        for (int v = 0; v < kVM; v++) {
          kq_q3_k_fast_block(
              w + static_cast<int64_t>(out_row + row) * row_bytes +
                  ib * KQ_Q3_K_BLOCK_BYTES,
              yl[v],
              q_offset_bytes,
              l0,
              il,
              s_shift1,
              s_shift2,
              hm,
              qm,
              v1,
              v2,
              sumf1[v][row],
              sumf2[v][row]);
        }
      }
    }
  } else {
    for (int u = ix; u < results_per_simdgroup * nb; u += sb_stride) {
      const int row = u / nb;
      const int ib = u - row * nb;
      const int x_base = ib * KQ_Q3_K_SUPERBLOCK + y_offset;
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        const device T* xv =
            (v == 0       ? x
                 : v == 1 ? kq_x1
                 : v == 2 ? kq_x2
                          : kq_x3);
#pragma unroll
        for (int l = 0; l < 8; l++) {
          yl[v][l + 0] = U(xv[x_base + l + 0]);
          yl[v][l + 8] = U(xv[x_base + l + 16]);
          yl[v][l + 16] = U(xv[x_base + l + 32]);
          yl[v][l + 24] = U(xv[x_base + l + 48]);
        }
      }
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        kq_q3_k_fast_block(
            w + static_cast<int64_t>(out_row + row) * row_bytes +
                ib * KQ_Q3_K_BLOCK_BYTES,
            yl[v],
            q_offset_bytes,
            l0,
            il,
            s_shift1,
            s_shift2,
            hm,
            qm,
            v1,
            v2,
            sumf1[v][row],
            sumf2[v][row]);
      }
    }
  }

  const U shift_div = U(1) / U(1u << shift);
  for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      const U combined = (sumf1[v][row] + U(0.25) * sumf2[v][row]) * shift_div;
      const U reduced = simd_sum(combined);
      if constexpr (kRows) {
        kq_rows[v * results_per_simdgroup + row] = reduced;
      } else if (simd_lid == 0) {
        y[out_row + row] = static_cast<T>(reduced);
      }
    }
  }
}

// Verify-shaped qmv (see kq_q6_k_verify_qmv_impl). Q3_K folds the high-bit mask
// into the dot in an activation-dependent way, so the weight DEVICE LOADS (qs,
// hmask, scales) are cached once per output row and the exact qmv_fast math is
// re-run per activation row. The dominant per-row weight read is amortized; the
// math is bit-for-bit the qmv_fast path. Non-batched only.
template <typename T, int group_size, int bits>
METAL_FUNC void kq_q3_k_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");

  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 2;
  constexpr int sb_stride = 4;
  constexpr int MAX_VM = 8;

  const ushort4 mm_table[4] = {
      {0x0001, 0x0100, 0x0002, 0x0200},
      {0x0004, 0x0400, 0x0008, 0x0800},
      {0x0010, 0x1000, 0x0020, 0x2000},
      {0x0040, 0x4000, 0x0080, 0x8000},
  };
  const ushort4 qm_table[2] = {
      {0x0003, 0x0300, 0x000c, 0x0c00},
      {0x0030, 0x3000, 0x00c0, 0xc000},
  };

  typedef float U;
  thread U yl[32];
  thread U sumf1[MAX_VM][results_per_simdgroup];
  thread U sumf2[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      sumf1[m][row] = U(0);
      sumf2[m][row] = U(0);
    }
  }

  const int tid_lane = simd_lid / 4;
  const int ix = simd_lid % 4;
  const int ip = tid_lane / 4;
  const int il = 2 * ((tid_lane % 4) / 2);
  const int ir = tid_lane % 2;
  const int l0 = 8 * ir;
  const int tid_group = 2 * ip + il / 2;

  const ushort4 hm = mm_table[tid_group];
  const ushort4 qm = qm_table[il / 2];
  const int shift = 2 * il;
  const U v1 = (il == 0) ? U(4) : U(64);
  const U v2 = U(4) * v1;
  const uint16_t s_shift1 = uint16_t(4 * ip);
  const uint16_t s_shift2 = uint16_t(s_shift1 + il);

  const int row_bytes = in_vec_size * KQ_Q3_K_BLOCK_BYTES / KQ_Q3_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int q_offset_bytes = 32 * ip + l0;
  const int y_offset = 128 * ip + 32 * il + l0;
  const int nb = in_vec_size / KQ_Q3_K_SUPERBLOCK;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q3_K_SUPERBLOCK + y_offset;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q3_K_BLOCK_BYTES;

      const device uint16_t* q = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_qs_ptr(sb_addr) + q_offset_bytes);
      const device uint16_t* h = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_hmask_ptr(sb_addr) + l0);
      const device uint16_t* a = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_scales12_ptr(sb_addr));

      // --- cache this output row's device weight loads once ---
      uint16_t qc[8], hc[8];
#pragma unroll
      for (int l = 0; l < 8; l += 2) {
        qc[l / 2] = q[l / 2];
        qc[l / 2 + 4] = q[l / 2 + 8];
        hc[l / 2] = h[l / 2];
        hc[l / 2 + 4] = h[l / 2 + 8];
      }

      uint32_t scales32, aux32;
      thread uint16_t* scales16 = reinterpret_cast<thread uint16_t*>(&scales32);
      thread const int8_t* scales =
          reinterpret_cast<thread const int8_t*>(&scales32);
      scales16[0] = a[4];
      scales16[1] = a[5];
      aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030u;
      scales16[0] = a[il + 0];
      scales16[1] = a[il + 1];
      scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0fu) | aux32;
      const U d_all = U(kq_q3_k_d(sb_addr));
      const U sc0 = U(int(scales[0]) - 32);
      const U sc1 = U(int(scales[1]) - 32);
      const U sc2 = U(int(scales[2]) - 32);
      const U sc3 = U(int(scales[3]) - 32);

      // --- per activation row: rebuild yl + re-run the qmv_fast dot ---
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
#pragma unroll
        for (int l = 0; l < 8; l++) {
          yl[l + 0] = U(xm[l + 0]);
          yl[l + 8] = U(xm[l + 16]);
          yl[l + 16] = U(xm[l + 32]);
          yl[l + 24] = U(xm[l + 48]);
        }

        U s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
          const uint16_t qs = qc[l / 2];
          const uint16_t hh = hc[l / 2];
          s1 += yl[l + 0] * U(qs & qm[0]);
          s2 += yl[l + 1] * U(qs & qm[1]);
          s3 += ((hh & hm[0]) ? U(0) : yl[l + 0]) +
              ((hh & hm[1]) ? U(0) : yl[l + 1]);
          s4 += yl[l + 16] * U(qs & qm[2]);
          s5 += yl[l + 17] * U(qs & qm[3]);
          s6 += ((hh & hm[2]) ? U(0) : yl[l + 16]) +
              ((hh & hm[3]) ? U(0) : yl[l + 17]);
        }
        U d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
        U d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
        sumf1[m][row] += d1 * sc0;
        sumf2[m][row] += d2 * sc2;

        s1 = s2 = s3 = s4 = s5 = s6 = U(0);
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
          const uint16_t qs = qc[l / 2 + 4];
          const uint16_t hh = hc[l / 2 + 4];
          s1 += yl[l + 8] * U(qs & qm[0]);
          s2 += yl[l + 9] * U(qs & qm[1]);
          s3 += ((hh & hm[0]) ? U(0) : yl[l + 8]) +
              ((hh & hm[1]) ? U(0) : yl[l + 9]);
          s4 += yl[l + 24] * U(qs & qm[2]);
          s5 += yl[l + 25] * U(qs & qm[3]);
          s6 += ((hh & hm[2]) ? U(0) : yl[l + 24]) +
              ((hh & hm[3]) ? U(0) : yl[l + 25]);
        }
        d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
        d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
        sumf1[m][row] += d1 * sc1;
        sumf2[m][row] += d2 * sc3;
      }
    }
  }

  const U shift_div = U(1) / U(1u << shift);
  for (int m = 0; m < vm; m++) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      const U combined = (sumf1[m][row] + U(0.25) * sumf2[m][row]) * shift_div;
      const U reduced = simd_sum(combined);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(reduced);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_q3_k_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;

  const ushort4 mm_table[4] = {
      {0x0001, 0x0100, 0x0002, 0x0200},
      {0x0004, 0x0400, 0x0008, 0x0800},
      {0x0010, 0x1000, 0x0020, 0x2000},
      {0x0040, 0x4000, 0x0080, 0x8000},
  };
  const ushort4 qm_table[2] = {
      {0x0003, 0x0300, 0x000c, 0x0c00},
      {0x0030, 0x3000, 0x00c0, 0xc000},
  };

  typedef float U;
  thread U yl[32];
  thread U sumf1[results_per_simdgroup] = {0};
  thread U sumf2[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q3_K_BLOCK_BYTES / KQ_Q3_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int tid_lane = simd_lid / 4;
  const int ix = simd_lid % 4;
  const int ip = tid_lane / 4;
  const int il = 2 * ((tid_lane % 4) / 2);
  const int ir = tid_lane % 2;
  const int l0 = 8 * ir;
  const int tid_group = 2 * ip + il / 2;

  const ushort4 hm = mm_table[tid_group];
  const ushort4 qm = qm_table[il / 2];
  const int shift = 2 * il;
  const U v1 = (il == 0) ? U(4) : U(64);
  const U v2 = U(4) * v1;
  const uint16_t s_shift1 = uint16_t(4 * ip);
  const uint16_t s_shift2 = uint16_t(s_shift1 + il);

  const int q_offset_bytes = 32 * ip + l0;
  const int y_offset = 128 * ip + 32 * il + l0;
  const int nb = in_vec_size / KQ_Q3_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q3_K_SUPERBLOCK + y_offset;
#pragma unroll
    for (int l = 0; l < 8; l++) {
      yl[l + 0] = U(x[x_base + l + 0]);
      yl[l + 8] = U(x[x_base + l + 16]);
      yl[l + 16] = U(x[x_base + l + 32]);
      yl[l + 24] = U(x[x_base + l + 48]);
    }

    for (int row = 0; row < active_rows; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q3_K_BLOCK_BYTES;

      const device uint16_t* q = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_qs_ptr(sb_addr) + q_offset_bytes);
      const device uint16_t* h = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_hmask_ptr(sb_addr) + l0);
      const device uint16_t* a = reinterpret_cast<const device uint16_t*>(
          kq_q3_k_scales12_ptr(sb_addr));

      uint32_t scales32, aux32;
      thread uint16_t* scales16 = reinterpret_cast<thread uint16_t*>(&scales32);
      thread const int8_t* scales =
          reinterpret_cast<thread const int8_t*>(&scales32);

      scales16[0] = a[4];
      scales16[1] = a[5];
      aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030u;
      scales16[0] = a[il + 0];
      scales16[1] = a[il + 1];
      scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0fu) | aux32;

      const U d_all = U(kq_q3_k_d(sb_addr));

      U s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
#pragma unroll
      for (int l = 0; l < 8; l += 2) {
        const uint16_t qs = q[l / 2];
        s1 += yl[l + 0] * U(qs & qm[0]);
        s2 += yl[l + 1] * U(qs & qm[1]);
        s3 += ((h[l / 2] & hm[0]) ? U(0) : yl[l + 0]) +
            ((h[l / 2] & hm[1]) ? U(0) : yl[l + 1]);
        s4 += yl[l + 16] * U(qs & qm[2]);
        s5 += yl[l + 17] * U(qs & qm[3]);
        s6 += ((h[l / 2] & hm[2]) ? U(0) : yl[l + 16]) +
            ((h[l / 2] & hm[3]) ? U(0) : yl[l + 17]);
      }
      U d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
      U d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
      sumf1[row] += d1 * U(int(scales[0]) - 32);
      sumf2[row] += d2 * U(int(scales[2]) - 32);

      s1 = s2 = s3 = s4 = s5 = s6 = U(0);
#pragma unroll
      for (int l = 0; l < 8; l += 2) {
        const uint16_t qs = q[l / 2 + 8];
        s1 += yl[l + 8] * U(qs & qm[0]);
        s2 += yl[l + 9] * U(qs & qm[1]);
        s3 += ((h[l / 2 + 8] & hm[0]) ? U(0) : yl[l + 8]) +
            ((h[l / 2 + 8] & hm[1]) ? U(0) : yl[l + 9]);
        s4 += yl[l + 24] * U(qs & qm[2]);
        s5 += yl[l + 25] * U(qs & qm[3]);
        s6 += ((h[l / 2 + 8] & hm[2]) ? U(0) : yl[l + 24]) +
            ((h[l / 2 + 8] & hm[3]) ? U(0) : yl[l + 25]);
      }
      d1 = d_all * (s1 + s2 * (U(1) / U(256)) - s3 * v1);
      d2 = d_all * (s4 + s5 * (U(1) / U(256)) - s6 * v2);
      sumf1[row] += d1 * U(int(scales[1]) - 32);
      sumf2[row] += d2 * U(int(scales[3]) - 32);
    }
  }

  const U shift_div = U(1) / U(1u << shift);
  for (int row = 0; row < results_per_simdgroup; row++) {
    const U combined = (sumf1[row] + U(0.25) * sumf2[row]) * shift_div;
    const U reduced = simd_sum(combined);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(reduced);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ3_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q3_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q3_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(
      BCOLS == k_tile_size,
      "Q3_K loader requires BCOLS == 32 (one K-tile per iteration).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt;

  KqQ3_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt(0) {}

  void load_unsafe() thread {
    // Stateless per-k-tile decode: see KqQ2_KBlockLoader. (110-byte blocks
    // are only 2-aligned, so reads stay byte-wide.)
    const short kt_use = (reduction_dim == 1) ? kt : fixed_kt;
    const short outer_half = kt_use / 4;
    const short qs_shift = (kt_use & 3) * 2;
    const short hmask_bit = kt_use;
    const short scale_idx = kt_use * 2 + (bj >= 16 ? 1 : 0);

    const float d = float(*(const device half*)(src + KQ_Q3_K_D_OFFSET));
    const uint8_t sc_unsigned =
        kq_q3_k_unpack_scale(scale_idx, src + KQ_Q3_K_SCALES_OFFSET);
    const float eff_scale = d * float((int)sc_unsigned - 32);

    const device uint8_t* qs = src + KQ_Q3_K_QS_OFFSET + outer_half * 32 + bj;
    const device uint8_t* hm = src + KQ_Q3_K_HMASK_OFFSET + bj;

#pragma unroll
    for (short i = 0; i < n_reads; i++) {
      const uint8_t q2 = (qs[i] >> qs_shift) & 0x03;
      const bool hbit_set = ((hm[i] >> hmask_bit) & 1) != 0;
      const int q3 = (int)q2 - (hbit_set ? 0 : 4);
      dst[i] = T(eff_scale * float(q3));
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt++;
      if (kt == k_tiles_per_block) {
        kt = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q3_k_qmm_t(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ3_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q3_k_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ3_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_qmm_n(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ3_KBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q3_k_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for the
// same N. Dispatched (non-batched, N even) when the default tiling leaves
// the GPU short of threadgroups at decode-size N. Bit-exact vs the default
// variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q3_k_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q3_k_verify_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q3_k_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q3_k_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q3_k_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q3_k_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q3_k_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q3_K_SUPERBLOCK, "Q3_K kernel requires group_size=256");
  static_assert(bits == 3, "Q3_K kernel requires bits=3");
  kq_q3_k_dequantize_impl<T>(w, out, num_weights, gid);
}

// q3_k flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) + the
// per-codec chunk dequant below. Direct port of ggml-metal dequantize_q3_K (16
// contiguous weights of chunk il, natural order [il*16, il*16+16)). ml is taken
// from the pre-coef dl (4*dl), matching ggml; the hmask bit subtracts it.
inline void kq_q3_k_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const float d_all = kq_q3_k_d(block);
  const device uint8_t* q = kq_q3_k_qs_ptr(block);
  const device uint8_t* h = kq_q3_k_hmask_ptr(block);
  const device uint8_t* scales = kq_q3_k_scales12_ptr(block);
  q = q + 32 * (il / 8) + 16 * (il & 1);
  h = h + 16 * (il & 1);
  const uint8_t m = 1 << (il / 2);
  const uint16_t kmask1 =
      (il / 4) > 1 ? ((il / 4) > 2 ? 192 : 48) : ((il / 4) > 0 ? 12 : 3);
  const uint16_t kmask2 = (il / 8) ? 0xF0 : 0x0F;
  const uint16_t scale_2 = scales[il % 8];
  const uint16_t scale_1 = scales[8 + il % 4];
  const int16_t dl_int = ((il / 4) & 1)
      ? ((scale_2 & kmask2) | ((scale_1 & kmask1) << 2))
      : ((scale_2 & kmask2) | ((scale_1 & kmask1) << 4));
  float dl =
      il < 8 ? d_all * (dl_int - 32.0f) : d_all * (dl_int / 16.0f - 32.0f);
  const float ml = 4.0f * dl;
  il = (il / 2) & 3;
  const float coef = il > 1 ? (il > 2 ? 1.0f / 64.0f : 1.0f / 16.0f)
                            : (il > 0 ? 1.0f / 4.0f : 1.0f);
  const uint8_t mask = il > 1 ? (il > 2 ? 192 : 48) : (il > 0 ? 12 : 3);
  dl *= coef;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    reg[i / 4][i % 4] = dl * float(q[i] & mask) - (h[i] & m ? 0.0f : ml);
  }
}

struct KqQ3_KExt {
  MLX_MTL_CONST int superblock = KQ_Q3_K_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_Q3_K_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q3_k_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q3_k_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ3_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// Q2_K: 84 bytes/256 weights. [scales[16]][qs[64]][fp16 d][fp16 dmin].
// w[i] = d * (sc & 0xF) * q2 - dmin * (sc >> 4). Asymmetric.

MLX_MTL_CONST int KQ_Q2_K_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_Q2_K_BLOCK_BYTES = 84;
MLX_MTL_CONST int KQ_Q2_K_SCALES_OFFSET = 0;
MLX_MTL_CONST int KQ_Q2_K_QS_OFFSET = 16;
MLX_MTL_CONST int KQ_Q2_K_D_OFFSET = 80;
MLX_MTL_CONST int KQ_Q2_K_DMIN_OFFSET = 82;

inline float kq_q2_k_d(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q2_K_D_OFFSET));
}
inline float kq_q2_k_dmin(const device uint8_t* block_addr) {
  return float(*(const device half*)(block_addr + KQ_Q2_K_DMIN_OFFSET));
}
inline const device uint8_t* kq_q2_k_scales_ptr(
    const device uint8_t* block_addr) {
  return block_addr + KQ_Q2_K_SCALES_OFFSET;
}
inline const device uint8_t* kq_q2_k_qs_ptr(const device uint8_t* block_addr) {
  return block_addr + KQ_Q2_K_QS_OFFSET;
}

template <typename T>
METAL_FUNC void kq_q2_k_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_Q2_K_SUPERBLOCK;
  const int within_sb = gid - sb_id * KQ_Q2_K_SUPERBLOCK;

  const int outer_half = within_sb / 128;
  const int within_outer = within_sb - outer_half * 128;
  const int shift_idx = within_outer / 32;
  const int within_shift = within_outer - shift_idx * 32;

  const device uint8_t* sb_addr =
      w + static_cast<int64_t>(sb_id) * KQ_Q2_K_BLOCK_BYTES;
  const float d = kq_q2_k_d(sb_addr);
  const float dmin = kq_q2_k_dmin(sb_addr);
  const int scale_idx = within_sb / 16;
  const uint8_t sc_byte = kq_q2_k_scales_ptr(sb_addr)[scale_idx];
  const float eff_scale = d * float(sc_byte & 0x0F);
  const float eff_min = dmin * float(sc_byte >> 4);

  const uint8_t qs_byte =
      kq_q2_k_qs_ptr(sb_addr)[outer_half * 32 + within_shift];
  const uint8_t q2 = (qs_byte >> (shift_idx * 2)) & 0x03;
  out[gid] = T(eff_scale * float(q2) - eff_min);
}

// kVM of 2 to 4 (kRows only) dots the activation rows kq_x1 to kq_x3
// against the same weights, decoding each weight once; each row's sums are
// the one-row form's.
template <
    typename T,
    int group_size,
    int bits,
    int results_per_simdgroup = 2,
    bool kRows = false,
    int kVM = 1>
METAL_FUNC void kq_q2_k_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    thread float* kq_rows = nullptr,
    const device T* kq_x1 = nullptr,
    const device T* kq_x2 = nullptr,
    const device T* kq_x3 = nullptr) {
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");
  static_assert(
      kVM == 1 || (kVM >= 2 && kVM <= 4 && kRows), "more rows need kRows");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;

  typedef float U;
  thread U yl[kVM][32];
  thread U result[kVM][results_per_simdgroup];
#pragma unroll
  for (int v = 0; v < kVM; v++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[v][row] = U(0);
    }
  }

  const int ix = simd_lid / 8;
  const int it = simd_lid % 8;
  const int iq = it / 4;
  const int ir = it % 4;
  const int is = (8 * ir) / 16;

  const int row_bytes = in_vec_size * KQ_Q2_K_BLOCK_BYTES / KQ_Q2_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q2_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q2_K_SUPERBLOCK + 128 * iq + 8 * ir;
    U sumy[kVM][4];
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      const device T* xv =
          (v == 0       ? x
               : v == 1 ? kq_x1
               : v == 2 ? kq_x2
                        : kq_x3);
      sumy[v][0] = sumy[v][1] = sumy[v][2] = sumy[v][3] = U(0);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        yl[v][i + 0] = U(xv[x_base + i + 0]);
        sumy[v][0] += yl[v][i + 0];
        yl[v][i + 8] = U(xv[x_base + i + 32]);
        sumy[v][1] += yl[v][i + 8];
        yl[v][i + 16] = U(xv[x_base + i + 64]);
        sumy[v][2] += yl[v][i + 16];
        yl[v][i + 24] = U(xv[x_base + i + 96]);
        sumy[v][3] += yl[v][i + 24];
      }
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q2_K_BLOCK_BYTES;

      const device uint8_t* sc = kq_q2_k_scales_ptr(sb_addr) + 8 * iq + is;
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q2_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;

      U acc1[kVM][4];
      U acc2[kVM][4];
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        acc1[v][0] = acc1[v][1] = acc1[v][2] = acc1[v][3] = U(0);
        acc2[v][0] = acc2[v][1] = acc2[v][2] = acc2[v][3] = U(0);
      }
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qs_i = qs[i / 2];
        const U a0 = U(qs_i & 0x0003);
        const U b0 = U(qs_i & 0x0300);
        const U a1 = U(qs_i & 0x000c);
        const U b1 = U(qs_i & 0x0c00);
        const U a2 = U(qs_i & 0x0030);
        const U b2 = U(qs_i & 0x3000);
        const U a3 = U(qs_i & 0x00c0);
        const U b3 = U(qs_i & 0xc000);
#pragma unroll
        for (int v = 0; v < kVM; v++) {
          acc1[v][0] += yl[v][i + 0] * a0;
          acc2[v][0] += yl[v][i + 1] * b0;
          acc1[v][1] += yl[v][i + 8] * a1;
          acc2[v][1] += yl[v][i + 9] * b1;
          acc1[v][2] += yl[v][i + 16] * a2;
          acc2[v][2] += yl[v][i + 17] * b2;
          acc1[v][3] += yl[v][i + 24] * a3;
          acc2[v][3] += yl[v][i + 25] * b3;
        }
      }

      const U d = U(kq_q2_k_d(sb_addr));
      const U dmin = U(kq_q2_k_dmin(sb_addr));
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        result[v][row] += d *
                ((acc1[v][0] + acc2[v][0] * (U(1) / U(256))) * U(sc[0] & 0x0F) +
                 (acc1[v][1] + acc2[v][1] * (U(1) / U(256))) * U(sc[2] & 0x0F) *
                     (U(1) / U(4)) +
                 (acc1[v][2] + acc2[v][2] * (U(1) / U(256))) * U(sc[4] & 0x0F) *
                     (U(1) / U(16)) +
                 (acc1[v][3] + acc2[v][3] * (U(1) / U(256))) * U(sc[6] & 0x0F) *
                     (U(1) / U(64))) -
            dmin * (U(1) / U(16)) *
                (sumy[v][0] * U(sc[0] & 0xF0) + sumy[v][1] * U(sc[2] & 0xF0) +
                 sumy[v][2] * U(sc[4] & 0xF0) + sumy[v][3] * U(sc[6] & 0xF0));
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      result[v][row] = simd_sum(result[v][row]);
      if constexpr (kRows) {
        kq_rows[v * results_per_simdgroup + row] = result[v][row];
      } else if (simd_lid == 0) {
        y[out_row + row] = static_cast<T>(result[v][row]);
      }
    }
  }
}

// Verify-shaped qmv (see kq_q6_k_verify_qmv_impl). The masked weight values and
// scale bytes are cached once per output row; the m-loop rebuilds yl + dot and
// the dmin*sumy offset, so the dominant per-row weight read is amortized while
// the math stays bit-for-bit the qmv_fast path. Non-batched only.
template <typename T, int group_size, int bits>
METAL_FUNC void kq_q2_k_verify_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");

  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 2;
  constexpr int sb_stride = 4;
  constexpr int MAX_VM = 8;

  typedef float U;
  thread U wm[32]; // masked weight value per yl position, cached per output row
  thread U yl[32];
  thread U result[MAX_VM][results_per_simdgroup];
#pragma unroll
  for (int m = 0; m < MAX_VM; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[m][row] = U(0);
    }
  }

  const int ix = simd_lid / 8;
  const int it = simd_lid % 8;
  const int iq = it / 4;
  const int ir = it % 4;
  const int is = (8 * ir) / 16;

  const int row_bytes = in_vec_size * KQ_Q2_K_BLOCK_BYTES / KQ_Q2_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int nb = in_vec_size / KQ_Q2_K_SUPERBLOCK;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q2_K_SUPERBLOCK + 128 * iq + 8 * ir;

    for (int row = 0; row < results_per_simdgroup; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q2_K_BLOCK_BYTES;

      const device uint8_t* sc = kq_q2_k_scales_ptr(sb_addr) + 8 * iq + is;
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q2_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;

      // --- unpack this output row's masked weights + scales once ---
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qs_i = qs[i / 2];
        wm[i + 0] = U(qs_i & 0x0003);
        wm[i + 1] = U(qs_i & 0x0300);
        wm[i + 8] = U(qs_i & 0x000c);
        wm[i + 9] = U(qs_i & 0x0c00);
        wm[i + 16] = U(qs_i & 0x0030);
        wm[i + 17] = U(qs_i & 0x3000);
        wm[i + 24] = U(qs_i & 0x00c0);
        wm[i + 25] = U(qs_i & 0xc000);
      }
      const U d = U(kq_q2_k_d(sb_addr));
      const U dmin = U(kq_q2_k_dmin(sb_addr));
      const U scl0 = U(sc[0] & 0x0F);
      const U scl1 = U(sc[2] & 0x0F);
      const U scl2 = U(sc[4] & 0x0F);
      const U scl3 = U(sc[6] & 0x0F);
      const U sch0 = U(sc[0] & 0xF0);
      const U sch1 = U(sc[2] & 0xF0);
      const U sch2 = U(sc[4] & 0xF0);
      const U sch3 = U(sc[6] & 0xF0);

      // --- per activation row: rebuild yl + dot + dmin*sumy offset ---
      for (int m = 0; m < vm; m++) {
        const device T* xm = x + m * in_vec_size + x_base;
        U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 8; i++) {
          yl[i + 0] = U(xm[i + 0]);
          sumy[0] += yl[i + 0];
          yl[i + 8] = U(xm[i + 32]);
          sumy[1] += yl[i + 8];
          yl[i + 16] = U(xm[i + 64]);
          sumy[2] += yl[i + 16];
          yl[i + 24] = U(xm[i + 96]);
          sumy[3] += yl[i + 24];
        }

        U acc1[4] = {U(0), U(0), U(0), U(0)};
        U acc2[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          acc1[0] += yl[i + 0] * wm[i + 0];
          acc2[0] += yl[i + 1] * wm[i + 1];
          acc1[1] += yl[i + 8] * wm[i + 8];
          acc2[1] += yl[i + 9] * wm[i + 9];
          acc1[2] += yl[i + 16] * wm[i + 16];
          acc2[2] += yl[i + 17] * wm[i + 17];
          acc1[3] += yl[i + 24] * wm[i + 24];
          acc2[3] += yl[i + 25] * wm[i + 25];
        }

        result[m][row] += d *
                ((acc1[0] + acc2[0] * (U(1) / U(256))) * scl0 +
                 (acc1[1] + acc2[1] * (U(1) / U(256))) * scl1 * (U(1) / U(4)) +
                 (acc1[2] + acc2[2] * (U(1) / U(256))) * scl2 * (U(1) / U(16)) +
                 (acc1[3] + acc2[3] * (U(1) / U(256))) * scl3 *
                     (U(1) / U(64))) -
            dmin * (U(1) / U(16)) *
                (sumy[0] * sch0 + sumy[1] * sch1 + sumy[2] * sch2 +
                 sumy[3] * sch3);
      }
    }
  }

  for (int m = 0; m < vm; m++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * out_vec_size + out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_q2_k_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");

  constexpr int num_simdgroups = 2;
  constexpr int sb_stride = 4;

  typedef float U;
  thread U yl[32];
  thread U result[results_per_simdgroup] = {0};

  const int row_bytes = in_vec_size * KQ_Q2_K_BLOCK_BYTES / KQ_Q2_K_SUPERBLOCK;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  if (out_row >= out_vec_size) {
    return;
  }
  const int max_row = min(out_vec_size, out_row + results_per_simdgroup);
  const int active_rows = max_row - out_row;

  const int ix = simd_lid / 8;
  const int it = simd_lid % 8;
  const int iq = it / 4;
  const int ir = it % 4;
  const int is = (8 * ir) / 16;

  const int nb = in_vec_size / KQ_Q2_K_SUPERBLOCK;

  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;

  for (int ib = ix; ib < nb; ib += sb_stride) {
    const int x_base = ib * KQ_Q2_K_SUPERBLOCK + 128 * iq + 8 * ir;
    U sumy[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      yl[i + 0] = U(x[x_base + i + 0]);
      sumy[0] += yl[i + 0];
      yl[i + 8] = U(x[x_base + i + 32]);
      sumy[1] += yl[i + 8];
      yl[i + 16] = U(x[x_base + i + 64]);
      sumy[2] += yl[i + 16];
      yl[i + 24] = U(x[x_base + i + 96]);
      sumy[3] += yl[i + 24];
    }

    for (int row = 0; row < active_rows; row++) {
      const int row_idx = out_row + row;
      const device uint8_t* sb_addr = w +
          static_cast<int64_t>(row_idx) * row_bytes + ib * KQ_Q2_K_BLOCK_BYTES;

      const device uint8_t* sc = kq_q2_k_scales_ptr(sb_addr) + 8 * iq + is;
      const device uint16_t* qs =
          reinterpret_cast<const device uint16_t*>(kq_q2_k_qs_ptr(sb_addr)) +
          16 * iq + 4 * ir;

      U acc1[4] = {U(0), U(0), U(0), U(0)};
      U acc2[4] = {U(0), U(0), U(0), U(0)};
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint16_t qs_i = qs[i / 2];
        acc1[0] += yl[i + 0] * U(qs_i & 0x0003);
        acc2[0] += yl[i + 1] * U(qs_i & 0x0300);
        acc1[1] += yl[i + 8] * U(qs_i & 0x000c);
        acc2[1] += yl[i + 9] * U(qs_i & 0x0c00);
        acc1[2] += yl[i + 16] * U(qs_i & 0x0030);
        acc2[2] += yl[i + 17] * U(qs_i & 0x3000);
        acc1[3] += yl[i + 24] * U(qs_i & 0x00c0);
        acc2[3] += yl[i + 25] * U(qs_i & 0xc000);
      }

      const U d = U(kq_q2_k_d(sb_addr));
      const U dmin = U(kq_q2_k_dmin(sb_addr));
      result[row] += d *
              ((acc1[0] + acc2[0] * (U(1) / U(256))) * U(sc[0] & 0x0F) +
               (acc1[1] + acc2[1] * (U(1) / U(256))) * U(sc[2] & 0x0F) *
                   (U(1) / U(4)) +
               (acc1[2] + acc2[2] * (U(1) / U(256))) * U(sc[4] & 0x0F) *
                   (U(1) / U(16)) +
               (acc1[3] + acc2[3] * (U(1) / U(256))) * U(sc[6] & 0x0F) *
                   (U(1) / U(64))) -
          dmin * (U(1) / U(16)) *
              (sumy[0] * U(sc[0] & 0xF0) + sumy[1] * U(sc[2] & 0xF0) +
               sumy[2] * U(sc[4] & 0xF0) + sumy[3] * U(sc[6] & 0xF0));
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqQ2_KBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_Q2_K_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_Q2_K_BLOCK_BYTES;
  MLX_MTL_CONST int k_tile_size = 32;
  MLX_MTL_CONST int k_tiles_per_block = weights_per_block / k_tile_size;

  static_assert(
      BCOLS == k_tile_size,
      "Q2_K loader requires BCOLS == 32 (one K-tile per iteration).");
  static_assert(
      (BCOLS * BROWS) % tgp_size == 0,
      "tgp_size must evenly divide BCOLS * BROWS.");

  MLX_MTL_CONST short n_reads = (BCOLS * BROWS) / tgp_size;
  MLX_MTL_CONST short TCOLS = BCOLS / n_reads;

  const int src_ld;
  const int row_bytes;
  const int tile_stride;
  const short fixed_kt;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  short kt;

  KqQ2_KBlockLoader(
      const device uint8_t* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      int col_in_block = 0) thread
      : src_ld(src_ld_),
        row_bytes(src_ld_* bytes_per_block / weights_per_block),
        tile_stride(
            reduction_dim
                ? 0
                : BROWS*(src_ld_* bytes_per_block / weights_per_block)),
        fixed_kt(reduction_dim == 0 ? (col_in_block / k_tile_size) : 0),
        thread_idx(simd_group_id* SIMD_SIZE + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj((thread_idx % TCOLS) * n_reads),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * (src_ld_ * bytes_per_block / weights_per_block)),
        kt(0) {}

  void load_unsafe() thread {
    // Stateless per-k-tile decode (mirrors the iq2_xxs loader): the 84-byte
    // superblock stays L1-hot across its 8 k-tiles, and skipping a decoded
    // register cache keeps per-thread register pressure low enough for full
    // occupancy alongside the MMA accumulators.
    const short kt_use = (reduction_dim == 1) ? kt : fixed_kt;
    const short outer_half = kt_use / 4;
    const short qs_shift = (kt_use & 3) * 2;
    const short scale_idx = kt_use * 2 + (bj >= 16 ? 1 : 0);

    const float d = float(*(const device half*)(src + KQ_Q2_K_D_OFFSET));
    const float dmin = float(*(const device half*)(src + KQ_Q2_K_DMIN_OFFSET));
    const uint8_t sc_byte = src[KQ_Q2_K_SCALES_OFFSET + scale_idx];
    const float eff_scale = d * float(sc_byte & 0x0F);
    const float eff_min = dmin * float(sc_byte >> 4);

    const device uint8_t* qs = src + KQ_Q2_K_QS_OFFSET + outer_half * 32 + bj;

    if constexpr (n_reads % 4 == 0) {
      uint8_t qb[n_reads];
#pragma unroll
      for (short v = 0; v < n_reads / 4; v++) {
        *reinterpret_cast<thread uint*>(&qb[v * 4]) =
            *reinterpret_cast<const device uint*>(qs + v * 4);
      }
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(eff_scale * float((qb[i] >> qs_shift) & 0x03) - eff_min);
      }
    } else {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(eff_scale * float((qs[i] >> qs_shift) & 0x03) - eff_min);
      }
    }
  }

  void load_safe(short2 src_tile_dim) thread {
    if (bi >= src_tile_dim.y) {
#pragma unroll
      for (short i = 0; i < n_reads; i++) {
        dst[i] = T(0);
      }
      return;
    }
    load_unsafe();
  }

  void next() thread {
    if (reduction_dim == 1) {
      kt++;
      if (kt == k_tiles_per_block) {
        kt = 0;
        src += bytes_per_block;
      }
    } else {
      src += tile_stride;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void kq_q2_k_qmm_t(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ2_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/WM * WN * SIMD_SIZE>;
  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN>(
      w, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int small_bm = 0,
    typename U = T>
[[kernel]] void kq_q2_k_qmm_t_splitk(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device U* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& k_partition_size,
    const constant int& split_k_partition_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW = KqQ2_KBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      /*reduction_dim=*/1,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = w;
  wl += (k_start / LoaderW::weights_per_block) * LoaderW::bytes_per_block;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  kq_qmm_t_impl<T, LoaderW, aligned_N, BM, BK, BN, WM, WN, U>(
      wl,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_qmm_n(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW = KqQ2_KBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      /*reduction_dim=*/0,
      /*tgp_size=*/2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_qmv_fast(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q2_k_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for the
// same N. Dispatched (non-batched, N even) when the default tiling leaves
// the GPU short of threadgroups at decode-size N. Bit-exact vs the default
// variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_qmv_fast_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q2_k_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_verify_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& vm,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q2_k_verify_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, vm, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_qmv(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if constexpr (batched) {
    int batch_M = x_shape[x_batch_ndims];
    kq_adjust_matrix_offsets<T>(
        x,
        w,
        y,
        out_vec_size * batch_M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        tid);
  }
  kq_q2_k_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_q2_k_qmv_fast_fine): 2 output rows per threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_q2_k_qmv_fine(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& /* x_batch_ndims */,
    const constant int* /* x_shape */,
    const constant int64_t* /* x_strides */,
    const constant int& /* w_batch_ndims */,
    const constant int* /* w_shape */,
    const constant int64_t* /* w_strides */,
    const constant int64_t* /* s_strides */,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  kq_q2_k_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_q2_k_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_Q2_K_SUPERBLOCK, "Q2_K kernel requires group_size=256");
  static_assert(bits == 2, "Q2_K kernel requires bits=2");
  kq_q2_k_dequantize_impl<T>(w, out, num_weights, gid);
}

// q2_k flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) + the
// per-codec chunk dequant below. Direct port of ggml-metal dequantize_q2_K (16
// contiguous weights of chunk il, natural order [il*16, il*16+16)).
inline void kq_q2_k_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const float d = kq_q2_k_d(block);
  const float dmin = kq_q2_k_dmin(block);
  const device uint8_t* q = kq_q2_k_qs_ptr(block);
  const uint8_t sc = kq_q2_k_scales_ptr(block)[il];
  q = q + 32 * (il / 8) + 16 * (il & 1);
  if (kq_kquant_word) {
    // 84-byte blocks: 4-byte loads. The byte loop scales the masked code
    // by coef = 4^-shift; d * scale * code is the same product.
    const device uint* qw = (const device uint*)q;
    const uint sh = 2 * ((il / 2) % 4);
    const float dl = d * float(sc & 0xF);
    const float ml = dmin * float(sc >> 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] = dl * float4(as_type<uchar4>((qw[i] >> sh) & 0x03030303u)) - ml;
    }
    return;
  }
  il = (il / 2) % 4;
  const float coef = il > 1 ? (il > 2 ? 1.0f / 64.0f : 1.0f / 16.0f)
                            : (il > 0 ? 1.0f / 4.0f : 1.0f);
  const uint8_t mask = il > 1 ? (il > 2 ? 192 : 48) : (il > 0 ? 12 : 3);
  const float dl = d * float(sc & 0xF) * coef;
  const float ml = dmin * float(sc >> 4);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    reg[i / 4][i % 4] = dl * float(q[i] & mask) - ml;
  }
}

struct KqQ2_KExt {
  MLX_MTL_CONST int superblock = KQ_Q2_K_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_Q2_K_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_q2_k_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_q2_k_mv_ext(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    const device T* x,
    device T* y,
    const constant int& in_vec_size, // K
    const constant int& out_vec_size, // N
    const constant int& /* vm */, // == r1ptg
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {
  kq_mv_ext_impl<T, KqQ2_KExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ (importance-quantization) GGUF block formats: load geometry, dequant,
// qmv and qmm kernels. Decode math derives from ggml (llama.cpp, MIT); the
// qmv/qmm kernel structure is adapted from MLX (MIT). See mlx_kquant/licenses/.
// Included from kq_quantized.h after the shared machinery; not standalone.
#include "mlx/backend/metal/kernels/kq_quantized_iq_h4_tables.h"
// IQ4_XS: 136 bytes/256 weights. [fp16 d][u16 scales_h][u8
// scales_l[4]][qs[128]]. Symmetric (no min), signed 6-bit per-32 scale (ls -
// 32), kvalues LUT.

MLX_MTL_CONST int KQ_IQ4_XS_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ4_XS_BLOCK_BYTES = 136;
MLX_MTL_CONST int KQ_IQ4_XS_SCALESL_OFFSET = 4;
MLX_MTL_CONST int KQ_IQ4_XS_QS_OFFSET = 8;

template <typename T>
METAL_FUNC void kq_iq4_xs_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ4_XS_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ4_XS_SUPERBLOCK;
  const int ib = within / 32;
  const int j = within % 32;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ4_XS_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const uint16_t scales_h = uint16_t(sb[2]) | (uint16_t(sb[3]) << 8);
  const device uint8_t* scales_l = sb + KQ_IQ4_XS_SCALESL_OFFSET;
  const int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xf) |
      (((scales_h >> (2 * ib)) & 3) << 4);
  const float dl = d * float(ls - 32);
  const device uint8_t* qs = sb + KQ_IQ4_XS_QS_OFFSET + ib * 16;
  const int nib = (j < 16) ? (int(qs[j]) & 0xf) : (int(qs[j - 16]) >> 4);
  out[gid] = T(dl * float(kvalues_iq4nl[nib]));
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq4_xs_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ4_XS_SUPERBLOCK, "IQ4_XS kernel requires gs=256");
  static_assert(bits == 4, "IQ4_XS kernel requires bits=4");
  kq_iq4_xs_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq4_xs flat-with-M verify mat-vec: kq_mv_ext_impl (see kq_quantized.h) +
// chunk dequant. Mirrors kq_iq4_xs_dequantize_impl over 16 contiguous weights
// (natural order [il*16, il*16+16)). chunk il -> ib32 = il/2, half = il&1
// (low/high nibbles of qs[0..15] of that ib32). signed 6-bit per-32 scale (ls -
// 32), LUT.
inline void kq_iq4_xs_deq_chunk16s(
    const device uint8_t* block,
    short il,
    thread float4x4& reg,
    thread float& scale) {
  const int ib = il / 2; // ib32 within the super-block
  const int shift = (il & 1) ? 4 : 0; // low or high nibble
  const float d = float(*(const device half*)block);
  const uint16_t scales_h = uint16_t(block[2]) | (uint16_t(block[3]) << 8);
  const device uint8_t* scales_l = block + KQ_IQ4_XS_SCALESL_OFFSET;
  const int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xf) |
      (((scales_h >> (2 * ib)) & 3) << 4);
  scale = d * float(ls - 32);
  // qs is 8-aligned (block 136 bytes, quants at +8, ib*16): two uint2 loads
  // + kq_iq4nl_pairs replace sixteen byte loads and kvalues gathers,
  // bit-identically.
  const device uint2* qw =
      reinterpret_cast<const device uint2*>(block + KQ_IQ4_XS_QS_OFFSET) +
      ib * 2;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint n32 = (qw[u / 2][u & 1] >> shift) & 0x0f0f0f0fu;
    const float2 kv01 =
        as_type<float2>(kq_iq4nl_pairs[(n32 & 0xf) | ((n32 >> 4) & 0xf0)]);
    const float2 kv23 = as_type<float2>(
        kq_iq4nl_pairs[((n32 >> 16) & 0xf) | ((n32 >> 20) & 0xf0)]);
    reg[u] = float4(kv01.x, kv01.y, kv23.x, kv23.y);
  }
}

inline void kq_iq4_xs_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  float scale;
  kq_iq4_xs_deq_chunk16s(block, il, reg, scale);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    reg[u] *= scale;
  }
}

struct KqIq4_xsExt {
  MLX_MTL_CONST int superblock = KQ_IQ4_XS_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ4_XS_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq4_xs_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq4_xsExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    kq_iq4_xs_deq_chunk16s(block, il, reg, scale);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq4_xs_mv_ext(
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
  kq_mv_ext_impl<T, KqIq4_xsExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ3_XXS: 98 bytes/256 weights. [fp16 d][qs[64] grid idx][gas[32]]. Each ib32
// gas u32 holds the 4 sign indices (low 28 bits, via ksigns LUT) + a top-4-bit
// scale. The *0.5 is folded into the block scale on this (dequant) path.

MLX_MTL_CONST int KQ_IQ3_XXS_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ3_XXS_BLOCK_BYTES = 98;
MLX_MTL_CONST int KQ_IQ3_XXS_QS_OFFSET = 2;
MLX_MTL_CONST int KQ_IQ3_XXS_GAS_OFFSET = 66;

template <typename T>
METAL_FUNC void kq_iq3_xxs_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ3_XXS_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ3_XXS_SUPERBLOCK;
  const int ib32 = within / 32;
  const int p = within % 32;
  const int l = p / 8;
  const int sub = p % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ3_XXS_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qs = sb + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8;
  const device uint8_t* gas = sb + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4;
  const uint32_t aux32 = uint32_t(gas[0]) | (uint32_t(gas[1]) << 8) |
      (uint32_t(gas[2]) << 16) | (uint32_t(gas[3]) << 24);
  const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
  const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
  const int qi = (sub < 4) ? int(qs[2 * l]) : int(qs[2 * l + 1]);
  const int bytej = (sub < 4) ? sub : (sub - 4);
  const uint8_t gb = (iq3xxs_grid[qi] >> (8 * bytej)) & 0xff;
  const float sgn = (signs & kmask_iq2xs[sub]) ? -1.0f : 1.0f;
  out[gid] = T(db * float(gb) * sgn);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq3_xxs_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ3_XXS_SUPERBLOCK, "IQ3_XXS kernel requires gs=256");
  static_assert(bits == 3, "IQ3_XXS kernel requires bits=3");
  kq_iq3_xxs_dequantize_impl<T>(w, out, num_weights, gid);
}

// Grid-coded IQ decode helpers: one 64-bit (or 32-bit) table read per grid
// entry, byte lanes expanded with as_type and signs applied with one vector
// select per 4 weights. The scalar form (8 byte loads and 8 scalar selects
// per entry) was ALU-bound at decode, ~1.25 T weights/s across every grid
// codec regardless of wire bytes; this form is bit-identical.
METAL_FUNC float4 kq_grid_u8x4(uint32_t g) {
  return float4(as_type<uchar4>(g));
}
METAL_FUNC float4 kq_grid_i8x4(uint32_t g) {
  return float4(as_type<char4>(g));
}
// Negates lane j where bit j of s (low 4 bits) is set.
METAL_FUNC float4 kq_grid_sign4(float4 v, uint s) {
  return select(v, -v, bool4(s & 1, s & 2, s & 4, s & 8));
}

// iq3_xxs flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq3_xxs_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib32 = il/2; the 16 weights span the two
// grid-groups l = (il&1)*2 + i/8, byte sub = i%8.
inline void kq_iq3_xxs_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib32 = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const device uint8_t* qs = block + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8;
  const device uint8_t* gas = block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4;
  const uint32_t aux32 = uint32_t(gas[0]) | (uint32_t(gas[1]) << 8) |
      (uint32_t(gas[2]) << 16) | (uint32_t(gas[3]) << 24);
  const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int l = lbase + i / 8;
    const int sub = i % 8;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
    const int qi = (sub < 4) ? int(qs[2 * l]) : int(qs[2 * l + 1]);
    const int bytej = (sub < 4) ? sub : (sub - 4);
    const uint8_t gb = (iq3xxs_grid[qi] >> (8 * bytej)) & 0xff;
    const float sgn = (signs & kmask_iq2xs[sub]) ? -1.0f : 1.0f;
    reg[i / 4][i % 4] = db * float(gb) * sgn;
  }
}

struct KqIq3_xxsExt {
  MLX_MTL_CONST int superblock = KQ_IQ3_XXS_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ3_XXS_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq3_xxs_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq3_xxsExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8;
    // 98-byte blocks keep gas 2-byte aligned: two 16-bit loads.
    const device uint16_t* gas = reinterpret_cast<const device uint16_t*>(
        block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint32_t aux32 = uint32_t(gas[0]) | (uint32_t(gas[1]) << 16);
    scale = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
      const float4 v0 = float4(as_type<uchar4>(iq3xxs_grid[qs[2 * l]]));
      const float4 v1 = float4(as_type<uchar4>(iq3xxs_grid[qs[2 * l + 1]]));
      reg[2 * t] =
          select(v0, -v0, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
      reg[2 * t + 1] = select(
          v1, -v1, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
    }
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq3_xxs_mv_ext(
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
  kq_mv_ext_impl<T, KqIq3_xxsExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ3_S: 110 bytes/256 weights. [fp16 d][qs[64]][qh[8]][signs[32]][scales[4]].
// 9-bit grid index (qs low 8 + qh bit 8), signs from block bytes, 4-bit scale
// -> 2*s+1. No min.

MLX_MTL_CONST int KQ_IQ3_S_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ3_S_BLOCK_BYTES = 110;
MLX_MTL_CONST int KQ_IQ3_S_QS_OFFSET = 2;
MLX_MTL_CONST int KQ_IQ3_S_QH_OFFSET = 66;
MLX_MTL_CONST int KQ_IQ3_S_SIGNS_OFFSET = 74;
MLX_MTL_CONST int KQ_IQ3_S_SCALES_OFFSET = 106;

template <typename T>
METAL_FUNC void kq_iq3_s_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ3_S_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ3_S_SUPERBLOCK;
  const int s = within / 32;
  const int p = within % 32;
  const int l = p / 8;
  const int sub = p % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ3_S_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qs = sb + KQ_IQ3_S_QS_OFFSET + s * 8;
  const device uint8_t* qh = sb + KQ_IQ3_S_QH_OFFSET;
  const device uint8_t* signs = sb + KQ_IQ3_S_SIGNS_OFFSET + s * 4;
  const device uint8_t* scales = sb + KQ_IQ3_S_SCALES_OFFSET;
  const int sc_nib = (scales[s / 2] >> (4 * (s & 1))) & 0xf;
  const float db = d * float(1 + 2 * sc_nib);
  const int qhbit = (sub < 4) ? ((int(qh[s]) << (8 - 2 * l)) & 256)
                              : ((int(qh[s]) << (7 - 2 * l)) & 256);
  const int qi =
      (sub < 4) ? (int(qs[2 * l]) | qhbit) : (int(qs[2 * l + 1]) | qhbit);
  const int bytej = (sub < 4) ? sub : (sub - 4);
  const uint8_t gb = (iq3s_grid[qi] >> (8 * bytej)) & 0xff;
  const float sgn = (signs[l] & kmask_iq2xs[sub]) ? -1.0f : 1.0f;
  out[gid] = T(db * float(gb) * sgn);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq3_s_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ3_S_SUPERBLOCK, "IQ3_S kernel requires gs=256");
  static_assert(bits == 3, "IQ3_S kernel requires bits=3");
  kq_iq3_s_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq3_s flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq3_s_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> s = il/2; l = (il&1)*2 + i/8, byte sub = i%8.
// 9-bit grid index (qs low 8 + qh bit 8), signs from block bytes, 4-bit scale.
inline void kq_iq3_s_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int s = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const device uint8_t* qs = block + KQ_IQ3_S_QS_OFFSET + s * 8;
  const device uint8_t* qh = block + KQ_IQ3_S_QH_OFFSET;
  const device uint8_t* signs = block + KQ_IQ3_S_SIGNS_OFFSET + s * 4;
  const device uint8_t* scales = block + KQ_IQ3_S_SCALES_OFFSET;
  const int sc_nib = (scales[s / 2] >> (4 * (s & 1))) & 0xf;
  const float db = d * float(1 + 2 * sc_nib);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int l = lbase + i / 8;
    const int sub = i % 8;
    const int qhbit = (sub < 4) ? ((int(qh[s]) << (8 - 2 * l)) & 256)
                                : ((int(qh[s]) << (7 - 2 * l)) & 256);
    const int qi =
        (sub < 4) ? (int(qs[2 * l]) | qhbit) : (int(qs[2 * l + 1]) | qhbit);
    const int bytej = (sub < 4) ? sub : (sub - 4);
    const uint8_t gb = (iq3s_grid[qi] >> (8 * bytej)) & 0xff;
    const float sgn = (signs[l] & kmask_iq2xs[sub]) ? -1.0f : 1.0f;
    reg[i / 4][i % 4] = db * float(gb) * sgn;
  }
}

struct KqIq3_sExt {
  MLX_MTL_CONST int superblock = KQ_IQ3_S_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ3_S_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq3_s_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq3_sExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    const int s = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ3_S_QS_OFFSET + s * 8;
    const device uint8_t* signs = block + KQ_IQ3_S_SIGNS_OFFSET + s * 4;
    const device uint8_t* scales = block + KQ_IQ3_S_SCALES_OFFSET;
    const int sc_nib = (scales[s / 2] >> (4 * (s & 1))) & 0xf;
    scale = d * float(1 + 2 * sc_nib);
    const int qhb = int(block[KQ_IQ3_S_QH_OFFSET + s]);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const int hi0 = (qhb << (8 - 2 * l)) & 256;
      const int hi1 = (qhb << (7 - 2 * l)) & 256;
      const float4 v0 =
          float4(as_type<uchar4>(iq3s_grid[int(qs[2 * l]) | hi0]));
      const float4 v1 =
          float4(as_type<uchar4>(iq3s_grid[int(qs[2 * l + 1]) | hi1]));
      const uint8_t sb = signs[l];
      reg[2 * t] = select(v0, -v0, bool4(sb & 1, sb & 2, sb & 4, sb & 8));
      reg[2 * t + 1] =
          select(v1, -v1, bool4(sb & 16, sb & 32, sb & 64, sb & 128));
    }
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq3_s_mv_ext(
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
  kq_mv_ext_impl<T, KqIq3_sExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ2_XXS: 66 bytes/256 weights. [fp16 d][qs[32] u16]. Each ib32 (8 bytes) = 4
// grid-index bytes + a u32 with 4 7-bit sign indices (low 28, via ksigns LUT) +
// a top-4-bit scale. The grid is uint64 (one entry = the full 8-weight group),
// so byte j of the group is (grid >> 8*j). db folds (0.5+scale)*0.25 here.

MLX_MTL_CONST int KQ_IQ2_XXS_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ2_XXS_BLOCK_BYTES = 66;
MLX_MTL_CONST int KQ_IQ2_XXS_QS_OFFSET = 2;

template <typename T>
METAL_FUNC void kq_iq2_xxs_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ2_XXS_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ2_XXS_SUPERBLOCK;
  const int ib32 = within / 32;
  const int p = within % 32;
  const int l = p / 8;
  const int j = p % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ2_XXS_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qs = sb + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8;
  const uint32_t signbits = uint32_t(qs[4]) | (uint32_t(qs[5]) << 8) |
      (uint32_t(qs[6]) << 16) | (uint32_t(qs[7]) << 24);
  const float db = d * (0.5f + float(signbits >> 28)) * 0.25f;
  const uint8_t signs = ksigns_iq2xs[(signbits >> (7 * l)) & 127];
  const uint8_t gb = (iq2xxs_grid[qs[l]] >> (8 * j)) & 0xff;
  const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
  out[gid] = T(db * float(gb) * sgn);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq2_xxs_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ2_XXS_SUPERBLOCK, "IQ2_XXS kernel requires gs=256");
  static_assert(bits == 2, "IQ2_XXS kernel requires bits=2");
  kq_iq2_xxs_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq2_xxs flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq2_xxs_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib32 = il/2; l = (il&1)*2 + i/8, byte j =
// i%8.
inline void kq_iq2_xxs_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib32 = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const device uint8_t* qs = block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8;
  const uint32_t signbits = uint32_t(qs[4]) | (uint32_t(qs[5]) << 8) |
      (uint32_t(qs[6]) << 16) | (uint32_t(qs[7]) << 24);
  const float db = d * (0.5f + float(signbits >> 28)) * 0.25f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int l = lbase + i / 8;
    const int j = i % 8;
    const uint8_t signs = ksigns_iq2xs[(signbits >> (7 * l)) & 127];
    const uint8_t gb = (iq2xxs_grid[qs[l]] >> (8 * j)) & 0xff;
    const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
    reg[i / 4][i % 4] = db * float(gb) * sgn;
  }
}

struct KqIq2_xxsExt {
  MLX_MTL_CONST int superblock = KQ_IQ2_XXS_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ2_XXS_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq2_xxs_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq2_xxsExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8;
    // 66-byte blocks keep qs 2-byte aligned: two 16-bit sign-word loads.
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(qs);
    const uint32_t signbits = uint32_t(qs16[2]) | (uint32_t(qs16[3]) << 16);
    scale = d * (0.5f + float(signbits >> 28)) * 0.25f;
    // One u64 grid load + vector uchar4 -> float4 conversions + selects
    // replace the per-byte load/convert/select chain. Integer-exact:
    // outputs bit-identical to the scalar form.
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint64_t ge = iq2xxs_grid[qs[l]];
      const uint8_t signs = ksigns_iq2xs[(signbits >> (7 * l)) & 127];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(ge)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(ge >> 32)));
      reg[2 * t] =
          select(v0, -v0, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
      reg[2 * t + 1] = select(
          v1, -v1, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
    }
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq2_xxs_mv_ext(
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
  kq_mv_ext_impl<T, KqIq2_xxsExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ2_XS: 74 bytes/256 weights. [fp16 d][qs[32] u16][scales[8]]. Each qs u16 =
// 9-bit grid idx + 7-bit sign idx (via ksigns LUT). scales: two 4-bit per byte,
// low nibble for the first half of the ib32, high nibble for the second; db
// folds (0.5+s)*0.25. uint64 grid.

MLX_MTL_CONST int KQ_IQ2_XS_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ2_XS_BLOCK_BYTES = 74;
MLX_MTL_CONST int KQ_IQ2_XS_QS_OFFSET = 2;
MLX_MTL_CONST int KQ_IQ2_XS_SCALES_OFFSET = 66;

template <typename T>
METAL_FUNC void kq_iq2_xs_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ2_XS_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ2_XS_SUPERBLOCK;
  const int ib32 = within / 32;
  const int p = within % 32;
  const int l = p / 8;
  const int j = p % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ2_XS_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qp = sb + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 + l * 2;
  const uint q = uint(qp[0]) | (uint(qp[1]) << 8);
  const uint8_t sc = sb[KQ_IQ2_XS_SCALES_OFFSET + ib32];
  const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
  const float db = d * (0.5f + float(sc_nib)) * 0.25f;
  const uint8_t signs = ksigns_iq2xs[q >> 9];
  const uint8_t gb = (iq2xs_grid[q & 511] >> (8 * j)) & 0xff;
  const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
  out[gid] = T(db * float(gb) * sgn);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq2_xs_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ2_XS_SUPERBLOCK, "IQ2_XS kernel requires gs=256");
  static_assert(bits == 2, "IQ2_XS kernel requires bits=2");
  kq_iq2_xs_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq2_xs flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq2_xs_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib32 = il/2; l = (il&1)*2 + i/8, byte j =
// i%8. Each qs u16 = 9-bit grid idx + 7-bit sign idx; scale nibble by l (l<2
// low).
inline void kq_iq2_xs_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib32 = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const uint8_t sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int l = lbase + i / 8;
    const int j = i % 8;
    const device uint8_t* qp = block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 + l * 2;
    const uint q = uint(qp[0]) | (uint(qp[1]) << 8);
    const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
    const float db = d * (0.5f + float(sc_nib)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q >> 9];
    const uint8_t gb = (iq2xs_grid[q & 511] >> (8 * j)) & 0xff;
    const float sgn = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
    reg[i / 4][i % 4] = db * float(gb) * sgn;
  }
}

struct KqIq2_xsExt {
  MLX_MTL_CONST int superblock = KQ_IQ2_XS_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ2_XS_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq2_xs_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq2_xsExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint8_t sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const int sc_nib = (lbase < 2) ? (sc & 0xf) : (sc >> 4);
    scale = d * (0.5f + float(sc_nib)) * 0.25f;
    const device uint8_t* qp = block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint q = uint(qp[2 * l]) | (uint(qp[2 * l + 1]) << 8);
      const uint64_t ge = iq2xs_grid[q & 511];
      const uint8_t signs = ksigns_iq2xs[q >> 9];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(ge)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(ge >> 32)));
      reg[2 * t] =
          select(v0, -v0, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
      reg[2 * t + 1] = select(
          v1, -v1, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
    }
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq2_xs_mv_ext(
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
  kq_mv_ext_impl<T, KqIq2_xsExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ2_S: 82 bytes/256 weights. [fp16 d][qs[32]][signs[32]][qh[8]][scales[8]].
// 10-bit grid index (qs low 8 + 2 bits from qh), signs from block bytes,
// scales like IQ2_XS (two 4-bit per byte -> (0.5+s)*0.25). uint64 grid.

MLX_MTL_CONST int KQ_IQ2_S_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ2_S_BLOCK_BYTES = 82;
MLX_MTL_CONST int KQ_IQ2_S_QS_OFFSET = 2;
MLX_MTL_CONST int KQ_IQ2_S_SIGNS_OFFSET = 34;
MLX_MTL_CONST int KQ_IQ2_S_QH_OFFSET = 66;
MLX_MTL_CONST int KQ_IQ2_S_SCALES_OFFSET = 74;

template <typename T>
METAL_FUNC void kq_iq2_s_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ2_S_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ2_S_SUPERBLOCK;
  const int ib32 = within / 32;
  const int p = within % 32;
  const int l = p / 8;
  const int j = p % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ2_S_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qs = sb + KQ_IQ2_S_QS_OFFSET;
  const device uint8_t* qh = sb + KQ_IQ2_S_QH_OFFSET;
  const device uint8_t* signs = sb + KQ_IQ2_S_SIGNS_OFFSET;
  const uint8_t sc = sb[KQ_IQ2_S_SCALES_OFFSET + ib32];
  const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
  const float db = d * (0.5f + float(sc_nib)) * 0.25f;
  const int high2 = (int(qh[ib32]) << (8 - 2 * l)) & 0x300;
  const int qi = int(qs[ib32 * 4 + l]) | high2;
  const uint8_t signs_byte = signs[ib32 * 4 + l];
  const uint8_t gb = (iq2s_grid[qi] >> (8 * j)) & 0xff;
  const float sgn = (signs_byte & kmask_iq2xs[j]) ? -1.0f : 1.0f;
  out[gid] = T(db * float(gb) * sgn);
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq2_s_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ2_S_SUPERBLOCK, "IQ2_S kernel requires gs=256");
  static_assert(bits == 2, "IQ2_S kernel requires bits=2");
  kq_iq2_s_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq2_s flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq2_s_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib32 = il/2; l = (il&1)*2 + i/8, byte j =
// i%8. 10-bit grid index (qs low 8 + 2 bits from qh), signs from block bytes.
inline void kq_iq2_s_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib32 = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const device uint8_t* qs = block + KQ_IQ2_S_QS_OFFSET;
  const device uint8_t* qh = block + KQ_IQ2_S_QH_OFFSET;
  const device uint8_t* signs = block + KQ_IQ2_S_SIGNS_OFFSET;
  const uint8_t sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int l = lbase + i / 8;
    const int j = i % 8;
    const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
    const float db = d * (0.5f + float(sc_nib)) * 0.25f;
    const int high2 = (int(qh[ib32]) << (8 - 2 * l)) & 0x300;
    const int qi = int(qs[ib32 * 4 + l]) | high2;
    const uint8_t signs_byte = signs[ib32 * 4 + l];
    const uint8_t gb = (iq2s_grid[qi] >> (8 * j)) & 0xff;
    const float sgn = (signs_byte & kmask_iq2xs[j]) ? -1.0f : 1.0f;
    reg[i / 4][i % 4] = db * float(gb) * sgn;
  }
}

struct KqIq2_sExt {
  MLX_MTL_CONST int superblock = KQ_IQ2_S_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ2_S_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq2_s_deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq2_sExt> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ2_S_QS_OFFSET;
    const device uint8_t* signs = block + KQ_IQ2_S_SIGNS_OFFSET;
    const uint8_t sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const int sc_nib = (lbase < 2) ? (sc & 0xf) : (sc >> 4);
    scale = d * (0.5f + float(sc_nib)) * 0.25f;
    const int qhb = int(block[KQ_IQ2_S_QH_OFFSET + ib32]);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const int qi = int(qs[ib32 * 4 + l]) | ((qhb << (8 - 2 * l)) & 0x300);
      const uint64_t ge = iq2s_grid[qi];
      const uint8_t sb = signs[ib32 * 4 + l];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(ge)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(ge >> 32)));
      reg[2 * t] = select(v0, -v0, bool4(sb & 1, sb & 2, sb & 4, sb & 8));
      reg[2 * t + 1] =
          select(v1, -v1, bool4(sb & 16, sb & 32, sb & 64, sb & 128));
    }
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq2_s_mv_ext(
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
  kq_mv_ext_impl<T, KqIq2_sExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ1_S: 50 bytes/256 weights. [fp16 d][qs[32]][qh[8] u16]. Eight 32-blocks;
// each qh u16 carries a 3-bit scale (bits 12..14), a block sign (bit 15) folded
// into a +/-0.125 delta, and 3 high bits per 8-group of the 11-bit grid index.
// The grid stores SIGNED int8 -> y = dl*(grid + delta). uint64 grid, shared
// with IQ1_M.

MLX_MTL_CONST int KQ_IQ1_S_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ1_S_BLOCK_BYTES = 50;
MLX_MTL_CONST int KQ_IQ1_S_QS_OFFSET = 2;
MLX_MTL_CONST int KQ_IQ1_S_QH_OFFSET = 34;

template <typename T>
METAL_FUNC void kq_iq1_s_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ1_S_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ1_S_SUPERBLOCK;
  const int ib = within / 32;
  const int l = (within % 32) / 8;
  const int j = within % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ1_S_BLOCK_BYTES;
  const float d = float(*(const device half*)sb);
  const device uint8_t* qhp = sb + KQ_IQ1_S_QH_OFFSET + ib * 2;
  const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 8);
  const uint8_t qs = sb[KQ_IQ1_S_QS_OFFSET + ib * 4 + l];
  const float dl = d * float(2 * int((qh >> 12) & 7) + 1);
  const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
  const uint grid_idx = uint(qs) | (((qh >> (3 * l)) & 7) << 8);
  const int8_t gv =
      as_type<int8_t>(uint8_t((iq1s_grid[grid_idx] >> (8 * j)) & 0xff));
  out[gid] = T(dl * (float(gv) + delta));
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq1_s_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ1_S_SUPERBLOCK, "IQ1_S kernel requires gs=256");
  static_assert(bits == 1, "IQ1_S kernel requires bits=1");
  kq_iq1_s_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq1_s flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq1_s_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib = il/2; l = (il&1)*2 + i/8, byte j = i%8.
// 11-bit grid index (qs + 3 high bits per 8-group), SIGNED grid, +/-delta.
inline void kq_iq1_s_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib = il / 2;
  const int lbase = (il & 1) * 2;
  const float d = float(*(const device half*)block);
  const device uint8_t* qhp = block + KQ_IQ1_S_QH_OFFSET + ib * 2;
  const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 8);
  const float dl = d * float(2 * int((qh >> 12) & 7) + 1);
  const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int l = lbase + t;
    const uint8_t qs = block[KQ_IQ1_S_QS_OFFSET + ib * 4 + l];
    const uint grid_idx = uint(qs) | (((qh >> (3 * l)) & 7) << 8);
    const uint64_t ge = iq1s_grid[grid_idx];
    reg[2 * t] = dl * (kq_grid_i8x4(uint32_t(ge)) + delta);
    reg[2 * t + 1] = dl * (kq_grid_i8x4(uint32_t(ge >> 32)) + delta);
  }
}

struct KqIq1_sExt {
  MLX_MTL_CONST int superblock = KQ_IQ1_S_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ1_S_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq1_s_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq1_s_mv_ext(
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
  kq_mv_ext_impl<T, KqIq1_sExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// IQ1_M: 56 bytes/256 weights. [qs[32]][qh[16]][scales[8]]. NO super-block d --
// the fp16 scale is rebuilt from the top nibbles of the four uint16 scale
// words. Each 32-block splits into two 16-halves: per-half 3-bit scale (from
// word sc[ib/2]), per-half sign (qh bit 0x08/0x80 -> +/-0.125 delta), and a
// 3-bit grid-index high part per 8-group (qh<<8 / qh<<4). SIGNED uint64 grid
// (shared with IQ1_S).

MLX_MTL_CONST int KQ_IQ1_M_SUPERBLOCK = 256;
MLX_MTL_CONST int KQ_IQ1_M_BLOCK_BYTES = 56;
MLX_MTL_CONST int KQ_IQ1_M_QS_OFFSET = 0;
MLX_MTL_CONST int KQ_IQ1_M_QH_OFFSET = 32;
MLX_MTL_CONST int KQ_IQ1_M_SCALES_OFFSET = 48;

template <typename T>
METAL_FUNC void kq_iq1_m_dequantize_impl(
    const device uint8_t* w,
    device T* out,
    const constant uint& num_weights,
    uint gid) {
  if (gid >= num_weights) {
    return;
  }
  const int sb_id = gid / KQ_IQ1_M_SUPERBLOCK;
  const int within = gid - sb_id * KQ_IQ1_M_SUPERBLOCK;
  const int ib = within / 32;
  const int l = (within % 32) / 8; // 0..3
  const int j = within % 8;
  const device uint8_t* sb =
      w + static_cast<int64_t>(sb_id) * KQ_IQ1_M_BLOCK_BYTES;
  const device uint8_t* scp = sb + KQ_IQ1_M_SCALES_OFFSET;
  // Rebuild the fp16 super-block scale from four scattered top nibbles.
  const ushort sc0 = ushort(scp[0]) | (ushort(scp[1]) << 8);
  const ushort sc1 = ushort(scp[2]) | (ushort(scp[3]) << 8);
  const ushort sc2 = ushort(scp[4]) | (ushort(scp[5]) << 8);
  const ushort sc3 = ushort(scp[6]) | (ushort(scp[7]) << 8);
  const ushort scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
      ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
  const float d = float(as_type<half>(scale_u16));
  // Per-16-half 3-bit scale: field base 0 (l<2) or 3 (l>=2), +6 for the odd ib.
  const device uint8_t* swp = scp + (ib / 2) * 2;
  const uint sc_word = uint(swp[0]) | (uint(swp[1]) << 8);
  const int shift = 6 * (ib & 1) + ((l < 2) ? 0 : 3);
  const float dl = d * float(2 * int((sc_word >> shift) & 7) + 1);
  // Grid-index high bits + sign delta from the per-half qh byte.
  const uint8_t qh = sb[KQ_IQ1_M_QH_OFFSET + ib * 2 + l / 2];
  const int hshift = (l & 1) ? 4 : 8;
  const uint grid_idx = uint(sb[KQ_IQ1_M_QS_OFFSET + ib * 4 + l]) |
      ((uint(qh) << hshift) & 0x700);
  const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
  const int8_t gv =
      as_type<int8_t>(uint8_t((iq1s_grid[grid_idx] >> (8 * j)) & 0xff));
  out[gid] = T(dl * (float(gv) + delta));
}

template <typename T, int group_size, int bits>
[[kernel]] void kq_iq1_m_dequantize(
    const device uint8_t* w,
    const device uint8_t* /* scales */,
    device T* out,
    const constant uint& num_weights,
    uint gid [[thread_position_in_grid]]) {
  static_assert(
      group_size == KQ_IQ1_M_SUPERBLOCK, "IQ1_M kernel requires gs=256");
  static_assert(bits == 1, "IQ1_M kernel requires bits=1");
  kq_iq1_m_dequantize_impl<T>(w, out, num_weights, gid);
}

// iq1_m flat-with-M verify mat-vec: kq_mv_ext_impl + chunk dequant. Mirrors
// kq_iq1_m_dequantize_impl over 16 contiguous weights (natural order
// [il*16, il*16+16)). chunk il -> ib = il/2; l = (il&1)*2 + i/8, byte j = i%8.
// No super-block d (rebuilt from four scale-word top nibbles); per-16-half
// scale + sign; SIGNED grid (shared with iq1_s).
inline void kq_iq1_m_deq_chunk16(
    const device uint8_t* block,
    short il,
    thread float4x4& reg) {
  const int ib = il / 2;
  const int lbase = (il & 1) * 2;
  const device uint8_t* scp = block + KQ_IQ1_M_SCALES_OFFSET;
  const ushort sc0 = ushort(scp[0]) | (ushort(scp[1]) << 8);
  const ushort sc1 = ushort(scp[2]) | (ushort(scp[3]) << 8);
  const ushort sc2 = ushort(scp[4]) | (ushort(scp[5]) << 8);
  const ushort sc3 = ushort(scp[6]) | (ushort(scp[7]) << 8);
  const ushort scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
      ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
  const float d = float(as_type<half>(scale_u16));
  const device uint8_t* swp = scp + (ib / 2) * 2;
  const uint sc_word = uint(swp[0]) | (uint(swp[1]) << 8);
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int l = lbase + t;
    const int shift = 6 * (ib & 1) + ((l < 2) ? 0 : 3);
    const float dl = d * float(2 * int((sc_word >> shift) & 7) + 1);
    const uint8_t qh = block[KQ_IQ1_M_QH_OFFSET + ib * 2 + l / 2];
    const int hshift = (l & 1) ? 4 : 8;
    const uint grid_idx = uint(block[KQ_IQ1_M_QS_OFFSET + ib * 4 + l]) |
        ((uint(qh) << hshift) & 0x700);
    const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
    const uint64_t ge = iq1s_grid[grid_idx];
    reg[2 * t] = dl * (kq_grid_i8x4(uint32_t(ge)) + delta);
    reg[2 * t + 1] = dl * (kq_grid_i8x4(uint32_t(ge >> 32)) + delta);
  }
}

struct KqIq1_mExt {
  MLX_MTL_CONST int superblock = KQ_IQ1_M_SUPERBLOCK;
  MLX_MTL_CONST int block_bytes = KQ_IQ1_M_BLOCK_BYTES;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    kq_iq1_m_deq_chunk16(block, il, reg);
  }
};

template <typename T, short r1ptg, short nsg, short nxpsg>
[[kernel]] void kq_iq1_m_mv_ext(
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
  kq_mv_ext_impl<T, KqIq1_mExt, r1ptg, nsg, nxpsg>(
      w, x, y, in_vec_size, out_vec_size, tgpig, tiisg, sgitg);
}

// ===================== IQ4_XS matmul / gather / qmv =====================

// Lane `simd_lid` owns one 8-weight group (sub-block lid/4, half lid%4) of
// every superblock; simd_sum reduces the 32 lanes. bn=4 -> 2 rows/simdgroup.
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
METAL_FUNC void kq_iq4_xs_qmv_impl(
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
  static_assert(group_size == KQ_IQ4_XS_SUPERBLOCK, "IQ4_XS requires gs=256");
  static_assert(bits == 4, "IQ4_XS requires bits=4");
  static_assert(
      kVM == 1 || (kVM >= 2 && kVM <= 4 && kRows), "more rows need kRows");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ4_XS_BLOCK_BYTES / KQ_IQ4_XS_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ4_XS_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  // A byte holds two weights of the sub-block. The low nibble gives weight b
  // and the high nibble gives weight b + 16. Each lane takes four bytes and
  // uses both nibbles, so it still covers eight weights but reads each byte
  // once. The old shape read a byte for each weight and dropped one nibble,
  // which doubled the load count.
  //
  // A block is 136 bytes and the quants start at byte 8. Both divide by four,
  // so one uint load is safe for every block.
  constexpr int bytes_per_lane = vpt / 2;
  const int s = simd_lid / 4; // sub-block
  const int q0 = int(simd_lid % 4) * bytes_per_lane; // first byte of the lane
  U result[kVM][results_per_simdgroup];
#pragma unroll
  for (int v = 0; v < kVM; v++) {
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[v][row] = U(0);
    }
  }
  for (int ib = 0; ib < nb; ib++) {
    U xlo[kVM][bytes_per_lane];
    U xhi[kVM][bytes_per_lane];
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      const device T* xb = (v == 0       ? x
                                : v == 1 ? kq_x1
                                : v == 2 ? kq_x2
                                         : kq_x3) +
          ib * KQ_IQ4_XS_SUPERBLOCK + s * 32 + q0;
#pragma unroll
      for (int i = 0; i < bytes_per_lane; i++) {
        xlo[v][i] = U(xb[i]);
        xhi[v][i] = U(xb[16 + i]);
      }
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ4_XS_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      const uint scales_h = uint(*(const device ushort*)(sb + 2));
      const device uint8_t* scales_l = sb + KQ_IQ4_XS_SCALESL_OFFSET;
      const int ls = ((scales_l[s / 2] >> (4 * (s & 1))) & 0xf) |
          (((scales_h >> (2 * s)) & 3) << 4);
      const U dl = d * U(ls - 32);
      const uint qb = *reinterpret_cast<const device uint*>(
          sb + KQ_IQ4_XS_QS_OFFSET + s * 16 + q0);
      U partial[kVM];
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        partial[v] = 0;
      }
#pragma unroll
      for (int i = 0; i < bytes_per_lane; i++) {
        const float2 kv =
            as_type<float2>(kq_iq4nl_pairs[(qb >> (8 * i)) & 0xFF]);
#pragma unroll
        for (int v = 0; v < kVM; v++) {
          partial[v] += xlo[v][i] * U(kv.x);
          partial[v] += xhi[v][i] * U(kv.y);
        }
      }
#pragma unroll
      for (int v = 0; v < kVM; v++) {
        result[v][row] += dl * partial[v];
      }
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
#pragma unroll
    for (int v = 0; v < kVM; v++) {
      U r = simd_sum(result[v][row]);
      if constexpr (kRows) {
        kq_rows[v * results_per_simdgroup + row] = r;
      } else if (simd_lid == 0 && row < active_rows) {
        y[out_row + row] = static_cast<T>(r);
      }
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq4_xs_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq4_xs_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Decodes n_reads weights at tile column `bj` of sub-block `sb` per call; no
// odd-sub-block caching (correctness over the q4_k vectorization).
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq4_xsBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ4_XS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ4_XS_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ4_XS loader requires BCOLS==32.");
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

  KqIq4_xsBlockLoader(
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

  void load_unsafe() const thread {
    // Each 8-group covers one nibble half of eight consecutive quant bytes:
    // one uint2 load + adjacent-nibble bytes into kq_iq4nl_pairs replace
    // eight byte loads and eight kvalues gathers. The pair entries are the
    // exact float codebook values, so outputs stay bit-identical.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const uint16_t scales_h = uint16_t(src[2]) | (uint16_t(src[3]) << 8);
    const device uint8_t* scales_l = src + KQ_IQ4_XS_SCALESL_OFFSET;
    const int ls = ((scales_l[sb / 2] >> (4 * (sb & 1))) & 0xf) |
        (((scales_h >> (2 * sb)) & 3) << 4);
    const float dl = d * float(ls - 32);
    const device uint8_t* qs = src + KQ_IQ4_XS_QS_OFFSET + sb * 16;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short p0 = bj + 8 * t;
      const bool is_high = p0 >= 16;
      // qs is 8-aligned (block 136 bytes, quants at +8) and p0 is a
      // multiple of 8, so the uint2 load is safe.
      const uint2 qw =
          *reinterpret_cast<const device uint2*>(qs + (is_high ? p0 - 16 : p0));
#pragma unroll
      for (short u = 0; u < 2; ++u) {
        const uint n32 =
            is_high ? ((qw[u] >> 4) & 0x0f0f0f0fu) : (qw[u] & 0x0f0f0f0fu);
        const float2 kv01 =
            as_type<float2>(kq_iq4nl_pairs[(n32 & 0xf) | ((n32 >> 4) & 0xf0)]);
        const float2 kv23 = as_type<float2>(
            kq_iq4nl_pairs[((n32 >> 16) & 0xf) | ((n32 >> 20) & 0xf0)]);
        const float4 r = float4(kv01.x, kv01.y, kv23.x, kv23.y) * dl;
        *(threadgroup vec<T, 4>*)(dst + 8 * t + 4 * u) = vec<T, 4>(r);
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq4_xs_qmm_t(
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
  static_assert(group_size == KQ_IQ4_XS_SUPERBLOCK, "IQ4_XS requires gs=256");
  static_assert(bits == 4, "IQ4_XS requires bits=4");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq4_xsBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq4_xs_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ4_XS_SUPERBLOCK, "IQ4_XS requires gs=256");
  static_assert(bits == 4, "IQ4_XS requires bits=4");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq4_xsBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq4_xs_qmm_n(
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
  static_assert(group_size == KQ_IQ4_XS_SUPERBLOCK, "IQ4_XS requires gs=256");
  static_assert(bits == 4, "IQ4_XS requires bits=4");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq4_xsBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq4_xs_qmv_fast(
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
  kq_iq4_xs_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq4_xs_qmv_fast_fine(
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
  kq_iq4_xs_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq4_xs_qmv(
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
  kq_iq4_xs_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq4_xs_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq4_xs_qmv_fine(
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
  kq_iq4_xs_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ3_XXS matmul / gather / qmv =====================

// Grid bytes are magnitudes (<128); signs come from the per-block "gas" word
// (high nibble = scale, low bits index ksigns). 0.5 factor folded into db to
// match the dequant path (bit-equivalent to the mat-vec post-sum *0.5).
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq3_xxs_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ3_XXS_SUPERBLOCK, "IQ3_XXS requires gs=256");
  static_assert(bits == 3, "IQ3_XXS requires bits=3");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ3_XXS_BLOCK_BYTES / KQ_IQ3_XXS_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ3_XXS_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ3_XXS_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ3_XXS_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      const device uint8_t* qs = sb + KQ_IQ3_XXS_QS_OFFSET + s * 8;
      // Blocks are 98 bytes (2-aligned), so the aux word is two ushort
      // loads, not four byte loads.
      const device ushort* gw = reinterpret_cast<const device ushort*>(
          sb + KQ_IQ3_XXS_GAS_OFFSET + s * 4);
      const uint aux32 = uint(gw[0]) | (uint(gw[1]) << 16);
      const U db = d * (U(0.5f) + U(aux32 >> 28)) * U(0.5f);
      const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
      // Reinterpret each grid word as a uchar4; folding the sign into the
      // integer-valued magnitude is exact, so the single rounding per fma
      // is unchanged.
      const uchar4 g1 = as_type<uchar4>(iq3xxs_grid[qs[2 * l]]);
      const uchar4 g2 = as_type<uchar4>(iq3xxs_grid[qs[2 * l + 1]]);
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv1 = (signs & kmask_iq2xs[j]) ? -U(g1[j]) : U(g1[j]);
        partial += xt[j] * gv1;
        const U gv2 = (signs & kmask_iq2xs[4 + j]) ? -U(g2[j]) : U(g2[j]);
        partial += xt[j + 4] * gv2;
      }
      result[row] += db * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq3_xxs_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq3_xxs_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq3_xxsBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ3_XXS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ3_XXS_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ3_XXS loader requires BCOLS==32.");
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

  KqIq3_xxsBlockLoader(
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

  void load_unsafe() const thread {
    // Two u32 grid loads + vector uchar4 -> float4 conversions + selects per
    // 8-weight group replace the per-byte load/convert/select chain. The
    // products are exact sign flips, so outputs stay bit-identical to the
    // scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* qs = src + KQ_IQ3_XXS_QS_OFFSET + sb * 8;
    const device uint8_t* gas = src + KQ_IQ3_XXS_GAS_OFFSET + sb * 4;
    const uint aux32 = uint(gas[0]) | (uint(gas[1]) << 8) |
        (uint(gas[2]) << 16) | (uint(gas[3]) << 24);
    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const uint8_t sbyte = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
      const float4 v0 = float4(as_type<uchar4>(iq3xxs_grid[qs[2 * l]]));
      const float4 v1 = float4(as_type<uchar4>(iq3xxs_grid[qs[2 * l + 1]]));
      const float4 r0 =
          select(v0, -v0, bool4(sbyte & 1, sbyte & 2, sbyte & 4, sbyte & 8)) *
          db;
      const float4 r1 =
          select(
              v1, -v1, bool4(sbyte & 16, sbyte & 32, sbyte & 64, sbyte & 128)) *
          db;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(r0);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(r1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq3_xxs_qmm_t(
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
  static_assert(group_size == KQ_IQ3_XXS_SUPERBLOCK, "IQ3_XXS requires gs=256");
  static_assert(bits == 3, "IQ3_XXS requires bits=3");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq3_xxsBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq3_xxs_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ3_XXS_SUPERBLOCK, "IQ3_XXS requires gs=256");
  static_assert(bits == 3, "IQ3_XXS requires bits=3");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq3_xxsBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq3_xxs_qmm_n(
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
  static_assert(group_size == KQ_IQ3_XXS_SUPERBLOCK, "IQ3_XXS requires gs=256");
  static_assert(bits == 3, "IQ3_XXS requires bits=3");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq3_xxsBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_xxs_qmv_fast(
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
  kq_iq3_xxs_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_xxs_qmv_fast_fine(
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
  kq_iq3_xxs_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_xxs_qmv(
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
  kq_iq3_xxs_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq3_xxs_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_xxs_qmv_fine(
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
  kq_iq3_xxs_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ3_S matmul / gather / qmv =====================

// 9-bit grid index (qs low 8 + qh high bit), per-block sign bytes, scale =
// d*(1+2*nibble) (no 0.5 factor).
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq3_s_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ3_S_SUPERBLOCK, "IQ3_S requires gs=256");
  static_assert(bits == 3, "IQ3_S requires bits=3");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ3_S_BLOCK_BYTES / KQ_IQ3_S_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ3_S_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ3_S_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ3_S_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      const device uint8_t* scales = sb + KQ_IQ3_S_SCALES_OFFSET;
      const U db = d * U(1 + 2 * ((scales[s / 2] >> (4 * (s & 1))) & 0xf));
      const uint qh = sb[KQ_IQ3_S_QH_OFFSET + s];
      // The qs pair is 2-aligned: one ushort load instead of two byte
      // loads.
      const uint qpair = uint(*reinterpret_cast<const device ushort*>(
          sb + KQ_IQ3_S_QS_OFFSET + s * 8 + 2 * l));
      const uint8_t signs = sb[KQ_IQ3_S_SIGNS_OFFSET + s * 4 + l];
      // One shifted qh covers both grid indices: bit 8 of qt is qh bit 2l
      // (first index), bit 9 is qh bit 2l+1 (second index).
      const uint qt = qh << (8 - 2 * l);
      const uint i1 = (qpair & 0xff) | (qt & 256);
      const uint i2 = (qpair >> 8) | ((qt >> 1) & 256);
      // Reinterpret each grid word as a uchar4; folding the sign into the
      // integer-valued magnitude is exact, so the single rounding per fma
      // is unchanged.
      const uchar4 g1 = as_type<uchar4>(iq3s_grid[i1]);
      const uchar4 g2 = as_type<uchar4>(iq3s_grid[i2]);
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv1 = (signs & kmask_iq2xs[j]) ? -U(g1[j]) : U(g1[j]);
        partial += xt[j] * gv1;
        const U gv2 = (signs & kmask_iq2xs[4 + j]) ? -U(g2[j]) : U(g2[j]);
        partial += xt[j + 4] * gv2;
      }
      result[row] += db * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq3_s_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq3_s_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq3_sBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ3_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ3_S_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ3_S loader requires BCOLS==32.");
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

  KqIq3_sBlockLoader(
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

  void load_unsafe() const thread {
    // Two u32 grid loads + vector uchar4 -> float4 conversions + selects per
    // 8-weight group replace the per-byte load/convert/select chain. The
    // products are exact sign flips, so outputs stay bit-identical to the
    // scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* scales = src + KQ_IQ3_S_SCALES_OFFSET;
    const float db =
        d * float(1 + 2 * ((scales[sb / 2] >> (4 * (sb & 1))) & 0xf));
    const uint qh = src[KQ_IQ3_S_QH_OFFSET + sb];
    const device uint8_t* qs = src + KQ_IQ3_S_QS_OFFSET + sb * 8;
    const device uint8_t* sg = src + KQ_IQ3_S_SIGNS_OFFSET + sb * 4;
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const uint8_t sbyte = sg[l];
      const uint idx0 = qs[2 * l] | ((qh << (8 - 2 * l)) & 256);
      const uint idx1 = qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256);
      const float4 v0 = float4(as_type<uchar4>(iq3s_grid[idx0]));
      const float4 v1 = float4(as_type<uchar4>(iq3s_grid[idx1]));
      const float4 r0 =
          select(v0, -v0, bool4(sbyte & 1, sbyte & 2, sbyte & 4, sbyte & 8)) *
          db;
      const float4 r1 =
          select(
              v1, -v1, bool4(sbyte & 16, sbyte & 32, sbyte & 64, sbyte & 128)) *
          db;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(r0);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(r1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq3_s_qmm_t(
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
  static_assert(group_size == KQ_IQ3_S_SUPERBLOCK, "IQ3_S requires gs=256");
  static_assert(bits == 3, "IQ3_S requires bits=3");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq3_sBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq3_s_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ3_S_SUPERBLOCK, "IQ3_S requires gs=256");
  static_assert(bits == 3, "IQ3_S requires bits=3");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq3_sBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq3_s_qmm_n(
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
  static_assert(group_size == KQ_IQ3_S_SUPERBLOCK, "IQ3_S requires gs=256");
  static_assert(bits == 3, "IQ3_S requires bits=3");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq3_sBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_s_qmv_fast(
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
  kq_iq3_s_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_s_qmv_fast_fine(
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
  kq_iq3_s_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_s_qmv(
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
  kq_iq3_s_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq3_s_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq3_s_qmv_fine(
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
  kq_iq3_s_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ2_XXS matmul / gather / qmv =====================

// Grid is uint64 (one entry = the full 8-weight group). Signs/scale come from
// the per-ib32 u32 (top 4 bits = scale, low 28 index ksigns). (0.5+scale)*0.25
// folded into db to match the dequant path.
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_xxs_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ2_XXS_SUPERBLOCK, "IQ2_XXS requires gs=256");
  static_assert(bits == 2, "IQ2_XXS requires bits=2");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ2_XXS_BLOCK_BYTES / KQ_IQ2_XXS_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ2_XXS_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group (one 8-weight group)
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ2_XXS_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ2_XXS_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      const device uint8_t* qs = sb + KQ_IQ2_XXS_QS_OFFSET + s * 8;
      // Blocks are 66 bytes (2-aligned), so the sign word is two ushort
      // loads, not four byte loads.
      const device ushort* qw = reinterpret_cast<const device ushort*>(qs);
      const uint signbits = uint(qw[2]) | (uint(qw[3]) << 16);
      const U db = d * (U(0.5f) + U(signbits >> 28)) * U(0.25f);
      const uint8_t signs = ksigns_iq2xs[(signbits >> (7 * l)) & 127];
      // Reinterpret the grid word as two uchar4s; folding the sign into
      // the integer-valued magnitude is exact, so the single rounding per
      // fma is unchanged and results stay bit-exact.
      const uint64_t g = iq2xxs_grid[qs[l]];
      const uchar4 g_lo = as_type<uchar4>(uint(g & 0xffffffffu));
      const uchar4 g_hi = as_type<uchar4>(uint(g >> 32));
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv = (signs & kmask_iq2xs[j]) ? -U(g_lo[j]) : U(g_lo[j]);
        partial += xt[j] * gv;
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv = (signs & kmask_iq2xs[4 + j]) ? -U(g_hi[j]) : U(g_hi[j]);
        partial += xt[4 + j] * gv;
      }
      result[row] += db * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_xxs_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq2_xxs_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq2_xxsBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_XXS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_XXS_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ2_XXS loader requires BCOLS==32.");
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

  KqIq2_xxsBlockLoader(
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

  void load_unsafe() const thread {
    // One u64 grid load + vector uchar4 -> float4 conversions + selects per
    // 8-weight group replace the per-byte load/convert/select chain. The
    // products are exact sign flips, so outputs stay bit-identical to the
    // scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* qs = src + KQ_IQ2_XXS_QS_OFFSET + sb * 8;
    const uint signbits = uint(qs[4]) | (uint(qs[5]) << 8) |
        (uint(qs[6]) << 16) | (uint(qs[7]) << 24);
    const float db = d * (0.5f + float(signbits >> 28)) * 0.25f;
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const uint8_t sbyte = ksigns_iq2xs[(signbits >> (7 * l)) & 127];
      const uint64_t g = iq2xxs_grid[qs[l]];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(g)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(g >> 32)));
      const float4 r0 =
          select(v0, -v0, bool4(sbyte & 1, sbyte & 2, sbyte & 4, sbyte & 8)) *
          db;
      const float4 r1 =
          select(
              v1, -v1, bool4(sbyte & 16, sbyte & 32, sbyte & 64, sbyte & 128)) *
          db;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(r0);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(r1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq2_xxs_qmm_t(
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
  static_assert(group_size == KQ_IQ2_XXS_SUPERBLOCK, "IQ2_XXS requires gs=256");
  static_assert(bits == 2, "IQ2_XXS requires bits=2");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_xxsBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_xxs_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ2_XXS_SUPERBLOCK, "IQ2_XXS requires gs=256");
  static_assert(bits == 2, "IQ2_XXS requires bits=2");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_xxsBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_xxs_qmm_n(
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
  static_assert(group_size == KQ_IQ2_XXS_SUPERBLOCK, "IQ2_XXS requires gs=256");
  static_assert(bits == 2, "IQ2_XXS requires bits=2");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq2_xxsBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xxs_qmv_fast(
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
  kq_iq2_xxs_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xxs_qmv_fast_fine(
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
  kq_iq2_xxs_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xxs_qmv(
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
  kq_iq2_xxs_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq2_xxs_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xxs_qmv_fine(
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
  kq_iq2_xxs_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ2_XS matmul / gather / qmv =====================

// Grid is uint64 (one entry = the full 8-weight group). Each qs u16 = 9-bit
// grid idx + 7-bit sign idx (ksigns). scales: two 4-bit per byte, low nibble
// for the first half of the ib32, high for the second; (0.5+s)*0.25 into db.
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_xs_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ2_XS_SUPERBLOCK, "IQ2_XS requires gs=256");
  static_assert(bits == 2, "IQ2_XS requires bits=2");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ2_XS_BLOCK_BYTES / KQ_IQ2_XS_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ2_XS_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group (one 8-weight group)
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ2_XS_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ2_XS_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      // The qs entry is a 2-aligned uint16: one ushort load instead of
      // two byte loads.
      const uint q = uint(*reinterpret_cast<const device ushort*>(
          sb + KQ_IQ2_XS_QS_OFFSET + s * 8 + l * 2));
      const uint8_t sc = sb[KQ_IQ2_XS_SCALES_OFFSET + s];
      const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
      const U db = d * (U(0.5f) + U(sc_nib)) * U(0.25f);
      const uint8_t signs = ksigns_iq2xs[q >> 9];
      // Reinterpret the grid word as two uchar4s; folding the sign into
      // the integer-valued magnitude is exact, so the single rounding per
      // fma is unchanged.
      const uint64_t g = iq2xs_grid[q & 511];
      const uchar4 g_lo = as_type<uchar4>(uint(g & 0xffffffffu));
      const uchar4 g_hi = as_type<uchar4>(uint(g >> 32));
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv = (signs & kmask_iq2xs[j]) ? -U(g_lo[j]) : U(g_lo[j]);
        partial += xt[j] * gv;
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv = (signs & kmask_iq2xs[4 + j]) ? -U(g_hi[j]) : U(g_hi[j]);
        partial += xt[4 + j] * gv;
      }
      result[row] += db * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_xs_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq2_xs_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq2_xsBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_XS_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_XS_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ2_XS loader requires BCOLS==32.");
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

  KqIq2_xsBlockLoader(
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

  void load_unsafe() const thread {
    // One u64 grid load + vector uchar4 -> float4 conversions + selects per
    // 8-weight group replace the per-byte load/convert/select chain. The
    // products are exact sign flips, so outputs stay bit-identical to the
    // scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* qs = src + KQ_IQ2_XS_QS_OFFSET + sb * 8;
    const uint8_t sc = src[KQ_IQ2_XS_SCALES_OFFSET + sb];
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
      const float db = d * (0.5f + float(sc_nib)) * 0.25f;
      const device uint8_t* qp = qs + l * 2;
      const uint q = uint(qp[0]) | (uint(qp[1]) << 8);
      const uint8_t sbyte = ksigns_iq2xs[q >> 9];
      const uint64_t g = iq2xs_grid[q & 511];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(g)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(g >> 32)));
      const float4 r0 =
          select(v0, -v0, bool4(sbyte & 1, sbyte & 2, sbyte & 4, sbyte & 8)) *
          db;
      const float4 r1 =
          select(
              v1, -v1, bool4(sbyte & 16, sbyte & 32, sbyte & 64, sbyte & 128)) *
          db;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(r0);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(r1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq2_xs_qmm_t(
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
  static_assert(group_size == KQ_IQ2_XS_SUPERBLOCK, "IQ2_XS requires gs=256");
  static_assert(bits == 2, "IQ2_XS requires bits=2");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_xsBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_xs_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ2_XS_SUPERBLOCK, "IQ2_XS requires gs=256");
  static_assert(bits == 2, "IQ2_XS requires bits=2");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_xsBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_xs_qmm_n(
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
  static_assert(group_size == KQ_IQ2_XS_SUPERBLOCK, "IQ2_XS requires gs=256");
  static_assert(bits == 2, "IQ2_XS requires bits=2");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq2_xsBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xs_qmv_fast(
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
  kq_iq2_xs_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xs_qmv_fast_fine(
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
  kq_iq2_xs_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xs_qmv(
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
  kq_iq2_xs_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq2_xs_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_xs_qmv_fine(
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
  kq_iq2_xs_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ2_S matmul / gather / qmv =====================

// Grid is uint64 (one entry = the full 8-weight group). 10-bit grid index (qs
// low 8 + 2 bits from qh), signs from the block's own sign bytes, scales like
// IQ2_XS (two 4-bit per byte -> (0.5+s)*0.25 into db).
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_s_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ2_S_SUPERBLOCK, "IQ2_S requires gs=256");
  static_assert(bits == 2, "IQ2_S requires bits=2");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ2_S_BLOCK_BYTES / KQ_IQ2_S_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ2_S_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group (one 8-weight group)
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ2_S_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ2_S_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      const device uint8_t* qs = sb + KQ_IQ2_S_QS_OFFSET + s * 4;
      const device uint8_t* sg = sb + KQ_IQ2_S_SIGNS_OFFSET + s * 4;
      const uint qh = sb[KQ_IQ2_S_QH_OFFSET + s];
      const uint8_t sc = sb[KQ_IQ2_S_SCALES_OFFSET + s];
      const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
      const U db = d * (U(0.5f) + U(sc_nib)) * U(0.25f);
      const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300);
      const uint8_t signs_byte = sg[l];
      // Reinterpret the grid word as two uchar4s; folding the sign into
      // the integer-valued magnitude is exact, so the single rounding per
      // fma is unchanged.
      const uint64_t g = iq2s_grid[idx];
      const uchar4 g_lo = as_type<uchar4>(uint(g & 0xffffffffu));
      const uchar4 g_hi = as_type<uchar4>(uint(g >> 32));
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv = (signs_byte & kmask_iq2xs[j]) ? -U(g_lo[j]) : U(g_lo[j]);
        partial += xt[j] * gv;
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const U gv =
            (signs_byte & kmask_iq2xs[4 + j]) ? -U(g_hi[j]) : U(g_hi[j]);
        partial += xt[4 + j] * gv;
      }
      result[row] += db * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq2_s_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq2_s_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq2_sBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ2_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ2_S_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ2_S loader requires BCOLS==32.");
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

  KqIq2_sBlockLoader(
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

  void load_unsafe() const thread {
    // One u64 grid load + vector uchar4 -> float4 conversions + selects per
    // 8-weight group replace the per-byte load/convert/select chain. The
    // products are exact sign flips, so outputs stay bit-identical to the
    // scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* qs = src + KQ_IQ2_S_QS_OFFSET + sb * 4;
    const device uint8_t* sg = src + KQ_IQ2_S_SIGNS_OFFSET + sb * 4;
    const uint qh = src[KQ_IQ2_S_QH_OFFSET + sb];
    const uint8_t sc = src[KQ_IQ2_S_SCALES_OFFSET + sb];
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const int sc_nib = (l < 2) ? (sc & 0xf) : (sc >> 4);
      const float db = d * (0.5f + float(sc_nib)) * 0.25f;
      const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300);
      const uint64_t g = iq2s_grid[idx];
      const uint8_t sbyte = sg[l];
      const float4 v0 = float4(as_type<uchar4>(uint32_t(g)));
      const float4 v1 = float4(as_type<uchar4>(uint32_t(g >> 32)));
      const float4 r0 =
          select(v0, -v0, bool4(sbyte & 1, sbyte & 2, sbyte & 4, sbyte & 8)) *
          db;
      const float4 r1 =
          select(
              v1, -v1, bool4(sbyte & 16, sbyte & 32, sbyte & 64, sbyte & 128)) *
          db;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(r0);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(r1);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq2_s_qmm_t(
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
  static_assert(group_size == KQ_IQ2_S_SUPERBLOCK, "IQ2_S requires gs=256");
  static_assert(bits == 2, "IQ2_S requires bits=2");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_sBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_s_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ2_S_SUPERBLOCK, "IQ2_S requires gs=256");
  static_assert(bits == 2, "IQ2_S requires bits=2");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq2_sBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq2_s_qmm_n(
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
  static_assert(group_size == KQ_IQ2_S_SUPERBLOCK, "IQ2_S requires gs=256");
  static_assert(bits == 2, "IQ2_S requires bits=2");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq2_sBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_s_qmv_fast(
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
  kq_iq2_s_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_s_qmv_fast_fine(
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
  kq_iq2_s_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_s_qmv(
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
  kq_iq2_s_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq2_s_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq2_s_qmv_fine(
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
  kq_iq2_s_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ1_S matmul / gather / qmv =====================

// uint64 grid with SIGNED int8 entries. Each 32-block: 3-bit scale (qh bits
// 12..14 -> 2s+1), a block sign (qh bit 15) folded into a +/-0.125 delta, and 3
// high index bits per 8-group (qh >> 3l). y = dl*(grid + delta); no sign array,
// no post-sum factor.
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq1_s_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ1_S_SUPERBLOCK, "IQ1_S requires gs=256");
  static_assert(bits == 1, "IQ1_S requires bits=1");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ1_S_BLOCK_BYTES / KQ_IQ1_S_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ1_S_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group (one 8-weight group)
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ1_S_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ1_S_BLOCK_BYTES;
      const U d = U(float(*(const device half*)sb));
      // The qh entry is a 2-aligned uint16: one ushort load instead of
      // two byte loads.
      const uint qh = uint(*reinterpret_cast<const device ushort*>(
          sb + KQ_IQ1_S_QH_OFFSET + s * 2));
      const uint8_t qs = sb[KQ_IQ1_S_QS_OFFSET + s * 4 + l];
      const U dl = d * U(2 * int((qh >> 12) & 7) + 1);
      const U delta = (qh & 0x8000) ? U(-0.125f) : U(0.125f);
      const uint idx = uint(qs) | (((qh >> (3 * l)) & 7) << 8);
      // Reinterpret the signed grid word as two char4s: value-identical to
      // the byte extract chain, same fma order, so results stay bit-exact.
      const uint64_t g = iq1s_grid[idx];
      const char4 g_lo = as_type<char4>(uint(g & 0xffffffffu));
      const char4 g_hi = as_type<char4>(uint(g >> 32));
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        partial += xt[j] * (U(g_lo[j]) + delta);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        partial += xt[4 + j] * (U(g_hi[j]) + delta);
      }
      result[row] += dl * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq1_s_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq1_s_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq1_sBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ1_S_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ1_S_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ1_S loader requires BCOLS==32.");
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

  KqIq1_sBlockLoader(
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

  void load_unsafe() const thread {
    // One u64 grid load + vector char4 -> float4 conversions per 8-weight
    // group replace the per-byte load/convert chain. The grid is SIGNED and
    // the sums/products match the scalar order exactly, so outputs stay
    // bit-identical to the scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const float d = float(*(const device half*)src);
    const device uint8_t* qhp = src + KQ_IQ1_S_QH_OFFSET + sb * 2;
    const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 8);
    const device uint8_t* qs = src + KQ_IQ1_S_QS_OFFSET + sb * 4;
    const float dl = d * float(2 * int((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const uint idx = uint(qs[l]) | (((qh >> (3 * l)) & 7) << 8);
      const uint64_t g = iq1s_grid[idx];
      const float4 v0 = float4(as_type<char4>(uint32_t(g))) + delta;
      const float4 v1 = float4(as_type<char4>(uint32_t(g >> 32))) + delta;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(v0 * dl);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(v1 * dl);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq1_s_qmm_t(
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
  static_assert(group_size == KQ_IQ1_S_SUPERBLOCK, "IQ1_S requires gs=256");
  static_assert(bits == 1, "IQ1_S requires bits=1");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq1_sBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq1_s_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ1_S_SUPERBLOCK, "IQ1_S requires gs=256");
  static_assert(bits == 1, "IQ1_S requires bits=1");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq1_sBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq1_s_qmm_n(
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
  static_assert(group_size == KQ_IQ1_S_SUPERBLOCK, "IQ1_S requires gs=256");
  static_assert(bits == 1, "IQ1_S requires bits=1");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq1_sBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_s_qmv_fast(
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
  kq_iq1_s_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_s_qmv_fast_fine(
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
  kq_iq1_s_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_s_qmv(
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
  kq_iq1_s_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq1_s_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_s_qmv_fine(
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
  kq_iq1_s_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// ===================== IQ1_M matmul / gather / qmv =====================

// Like IQ1_S but no super-block d (rebuilt from four scattered scale-word top
// nibbles) and per-16-half structure: per-half 3-bit scale (word sc[s/2]) and
// per-half sign (qh bit 0x08/0x80 -> +/-0.125 delta); grid-index high part is
// qh<<8 (even l) / qh<<4 (odd l). SIGNED uint64 grid (shared with IQ1_S).
template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq1_m_qmv_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(group_size == KQ_IQ1_M_SUPERBLOCK, "IQ1_M requires gs=256");
  static_assert(bits == 1, "IQ1_M requires bits=1");
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  typedef float U;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) {
    return;
  }
  const int active_rows = min(results_per_simdgroup, out_vec_size - out_row);
  const int row_bytes =
      in_vec_size * KQ_IQ1_M_BLOCK_BYTES / KQ_IQ1_M_SUPERBLOCK;
  const int nb = in_vec_size / KQ_IQ1_M_SUPERBLOCK;
  x += tid.x * in_vec_size;
  y += tid.x * out_vec_size;
  const int s = simd_lid / 4; // sub-block
  const int l = simd_lid % 4; // l-group (one 8-weight group)
  // Per-lane constants: field shift within the scale word, qh nibble shift,
  // sign-bit mask (invariant across superblocks).
  const int shift0 = (l < 2) ? 0 : 3;
  const int hshift = (l & 1) ? 4 : 8;
  const uint8_t sign_mask = (l & 1) ? 0x80 : 0x08;
  const int sc_half = s / 2;
  const int sc_shift = 6 * (s & 1) + shift0;
  U result[results_per_simdgroup] = {0};
  for (int ib = 0; ib < nb; ib++) {
    U xt[vpt];
#pragma unroll
    for (int i = 0; i < vpt; i++) {
      xt[i] = U(x[ib * KQ_IQ1_M_SUPERBLOCK + simd_lid * vpt + i]);
    }
    // static trip count; the clamped tail row is dropped at the store
#pragma unroll
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* sb = w +
          static_cast<int64_t>(min(out_row + row, out_vec_size - 1)) *
              row_bytes +
          ib * KQ_IQ1_M_BLOCK_BYTES;
      // Blocks are 56 bytes and scales sit at +48, so the 8-byte scale
      // block is always 8-aligned: one vector load replaces eight byte
      // loads, and the per-half word is a select from the same vector.
      const ushort4 scv =
          *reinterpret_cast<const device ushort4*>(sb + KQ_IQ1_M_SCALES_OFFSET);
      const ushort scale_u16 = (scv.x >> 12) | ((scv.y >> 8) & 0x00f0) |
          ((scv.z >> 4) & 0x0f00) | (scv.w & 0xf000);
      const U d = U(float(as_type<half>(scale_u16)));
      const uint sc_word = scv[sc_half];
      const U dl = d * U(2 * int((sc_word >> sc_shift) & 7) + 1);
      const uint8_t qh = sb[KQ_IQ1_M_QH_OFFSET + s * 2 + l / 2];
      const uint idx = uint(sb[KQ_IQ1_M_QS_OFFSET + s * 4 + l]) |
          ((uint(qh) << hshift) & 0x700);
      const U delta = (qh & sign_mask) ? U(-0.125f) : U(0.125f);
      // Reinterpret the signed grid word as two char4s: value-identical to
      // the byte extract chain, same fma order, so results stay bit-exact.
      const uint64_t g = iq1s_grid[idx];
      const char4 g_lo = as_type<char4>(uint(g & 0xffffffffu));
      const char4 g_hi = as_type<char4>(uint(g >> 32));
      U partial = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        partial += xt[j] * (U(g_lo[j]) + delta);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        partial += xt[4 + j] * (U(g_hi[j]) + delta);
      }
      result[row] += dl * partial;
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    U r = simd_sum(result[row]);
    if (simd_lid == 0 && row < active_rows) {
      y[out_row + row] = static_cast<T>(r);
    }
  }
}

template <typename T, int group_size, int bits, int results_per_simdgroup = 2>
METAL_FUNC void kq_iq1_m_qmv_fast_impl(
    const device uint8_t* w,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  kq_iq1_m_qmv_impl<T, group_size, bits, results_per_simdgroup>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct KqIq1_mBlockLoader {
  MLX_MTL_CONST int weights_per_block = KQ_IQ1_M_SUPERBLOCK;
  MLX_MTL_CONST int bytes_per_block = KQ_IQ1_M_BLOCK_BYTES;
  MLX_MTL_CONST int sub_block_size = 32;
  MLX_MTL_CONST int sub_blocks_per_block = weights_per_block / sub_block_size;
  static_assert(BCOLS == sub_block_size, "IQ1_M loader requires BCOLS==32.");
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

  KqIq1_mBlockLoader(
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

  void load_unsafe() const thread {
    const short sb = (reduction_dim == 0) ? fixed_sub_block_idx : sub_block_idx;
    const device uint8_t* scp = src + KQ_IQ1_M_SCALES_OFFSET;
    const ushort sc0 = ushort(scp[0]) | (ushort(scp[1]) << 8);
    const ushort sc1 = ushort(scp[2]) | (ushort(scp[3]) << 8);
    const ushort sc2 = ushort(scp[4]) | (ushort(scp[5]) << 8);
    const ushort sc3 = ushort(scp[6]) | (ushort(scp[7]) << 8);
    const ushort scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
        ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    const float d = float(as_type<half>(scale_u16));
    const device uint8_t* swp = scp + (sb / 2) * 2;
    const uint sc_word = uint(swp[0]) | (uint(swp[1]) << 8);
    const device uint8_t* qhp = src + KQ_IQ1_M_QH_OFFSET + sb * 2;
    const device uint8_t* qs = src + KQ_IQ1_M_QS_OFFSET + sb * 4;
    // One u64 grid load + vector char4 -> float4 conversions per 8-weight
    // group replace the per-byte load/convert chain. The grid is SIGNED and
    // the sums/products match the scalar order exactly, so outputs stay
    // bit-identical to the scalar form.
    static_assert(n_reads % 8 == 0, "vector loader needs whole 8-groups");
    const short lbase = bj / 8;
#pragma unroll
    for (short t = 0; t < n_reads / 8; ++t) {
      const short l = lbase + t;
      const int shift = 6 * (sb & 1) + ((l < 2) ? 0 : 3);
      const float dl = d * float(2 * int((sc_word >> shift) & 7) + 1);
      const uint8_t qh = qhp[l / 2];
      const int hshift = (l & 1) ? 4 : 8;
      const uint idx = uint(qs[l]) | ((uint(qh) << hshift) & 0x700);
      const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
      const uint64_t g = iq1s_grid[idx];
      const float4 v0 = float4(as_type<char4>(uint32_t(g))) + delta;
      const float4 v1 = float4(as_type<char4>(uint32_t(g >> 32))) + delta;
      *(threadgroup vec<T, 4>*)(dst + 8 * t) = vec<T, 4>(v0 * dl);
      *(threadgroup vec<T, 4>*)(dst + 8 * t + 4) = vec<T, 4>(v1 * dl);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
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
[[kernel]] void kq_iq1_m_qmm_t(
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
  static_assert(group_size == KQ_IQ1_M_SUPERBLOCK, "IQ1_M requires gs=256");
  static_assert(bits == 1, "IQ1_M requires bits=1");
  constexpr int BK = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq1_mBlockLoader<T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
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
[[kernel]] void kq_iq1_m_qmm_t_splitk(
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
  static_assert(group_size == KQ_IQ1_M_SUPERBLOCK, "IQ1_M requires gs=256");
  static_assert(bits == 1, "IQ1_M requires bits=1");
  constexpr int BM = small_bm ? small_bm : 32;
  constexpr int BK = 32, BN = small_bm ? 64 : 32;
  constexpr int WM = BM == 8 ? 1 : 2, WN = 4 / WM;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  using LoaderW =
      KqIq1_mBlockLoader<T, BN, BK, BK_padded, 1, 2 * 2 * SIMD_SIZE>;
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
[[kernel]] void kq_iq1_m_qmm_n(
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
  static_assert(group_size == KQ_IQ1_M_SUPERBLOCK, "IQ1_M requires gs=256");
  static_assert(bits == 1, "IQ1_M requires bits=1");
  constexpr int BM = 64, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];
  using LoaderW =
      KqIq1_mBlockLoader<T, BK, BN, BN_padded, 0, 2 * 2 * SIMD_SIZE>;
  kq_qmm_n_impl<T, LoaderW, BM, BK, BN>(
      w, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_m_qmv_fast(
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
  kq_iq1_m_qmv_fast_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv_fast: 1 result per simdgroup -> 2 output rows per
// threadgroup (vs 4 in the default), doubling the threadgroup count for
// the same N. Dispatched (non-batched, N even) when the default tiling
// leaves the GPU short of threadgroups at decode-size N. Bit-exact vs the
// default variant (same per-row lane fold + simd_sum).
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_m_qmv_fast_fine(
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
  kq_iq1_m_qmv_fast_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_m_qmv(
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
  kq_iq1_m_qmv_impl<T, group_size, bits>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Finer-tiled qmv (see kq_iq1_m_qmv_fast_fine): 2 output rows per
// threadgroup.
template <typename T, int group_size, int bits, bool batched>
[[kernel]] void kq_iq1_m_qmv_fine(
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
  kq_iq1_m_qmv_impl<T, group_size, bits, 1>(
      w, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

// Threadgroup-staged decode LUTs. Codecs whose tables stay in constant memory
// (including the pre-expanded half4 IQ2/IQ3 tables) keep bytes = 0 and an
// empty stage, avoiding staging overhead and threadgroup-memory occupancy caps.
//
// deq_chunk16s writes the weights sign-applied without the block scale
// and returns the scale for the caller to fold once per chunk dot.
// Codecs with no hoistable scale pass scale = 1 and unchanged weights.
template <typename Codec>
struct KqTgLuts {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*) {
    Codec::deq_chunk16(block, il, reg);
  }
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    KqExtDeq<Codec>::deq_chunk16s(block, il, reg, scale);
  }
};

METAL_FUNC float kq_f4_hsum(float4 p) {
  return (p.x + p.y) + (p.z + p.w);
}

template <>
struct KqTgLuts<KqIq2_xxsExt> {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint32_t sb = uint32_t(qv.z) | (uint32_t(qv.w) << 16);
    scale = d * (0.5f + float(sb >> 28)) * 0.25f;
    const uint q16 = lbase == 0 ? uint(qv.x) : uint(qv.y);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint qi = (q16 >> (8 * t)) & 0xFFu;
      const uint4 w8 = kq_iq2xxs_grid_h[qi] ^
          kq_ksigns_hmask[(sb >> (7 * (lbase + t))) & 127];
      reg[2 * t] = float4(as_type<half4>(w8.xy));
      reg[2 * t + 1] = float4(as_type<half4>(w8.zw));
    }
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    float scale;
    deq_chunk16s(block, il, reg, luts, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] *= scale;
    }
  }
};

template <>
struct KqTgLuts<KqIq3_xxsExt> {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ3_XXS_QS_OFFSET +
                                        ib32 * 8 + lbase * 2);
    const packed_ushort2 gv = *(
        const device packed_ushort2*)(block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint32_t aux32 = uint32_t(gv.x) | (uint32_t(gv.y) << 16);
    scale = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint q = uint(qv[t]);
      const uint4 m = kq_ksigns_hmask[(aux32 >> (7 * (lbase + t))) & 127];
      reg[2 * t] = float4(as_type<half4>(kq_iq3xxs_grid_h[q & 0xFFu] ^ m.xy));
      reg[2 * t + 1] = float4(as_type<half4>(kq_iq3xxs_grid_h[q >> 8] ^ m.zw));
    }
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    float scale;
    deq_chunk16s(block, il, reg, luts, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] *= scale;
    }
  }
};

template <>
struct KqTgLuts<KqIq2_xsExt> {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint8_t sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const int sc_nib = (lbase < 2) ? (sc & 0xf) : (sc >> 4);
    scale = d * (0.5f + float(sc_nib)) * 0.25f;
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint q = uint(qv[t]);
      const uint4 w8 = kq_iq2xs_grid_h[q & 511u] ^ kq_ksigns_hmask[q >> 9];
      reg[2 * t] = float4(as_type<half4>(w8.xy));
      reg[2 * t + 1] = float4(as_type<half4>(w8.zw));
    }
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    float scale;
    deq_chunk16s(block, il, reg, luts, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] *= scale;
    }
  }
};

template <>
struct KqTgLuts<KqIq3_sExt> {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    const int s = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ3_S_QS_OFFSET + s * 8 +
                                        lbase * 2);
    const uint sb16 = uint(
        *(const device ushort*)(block + KQ_IQ3_S_SIGNS_OFFSET + s * 4 + lbase));
    const int sc_nib =
        (block[KQ_IQ3_S_SCALES_OFFSET + s / 2] >> (4 * (s & 1))) & 0xf;
    scale = d * float(1 + 2 * sc_nib);
    const uint qhb = uint(block[KQ_IQ3_S_QH_OFFSET + s]);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint q = uint(qv[t]);
      const uint hi0 = (qhb << (8 - 2 * l)) & 256u;
      const uint hi1 = (qhb << (7 - 2 * l)) & 256u;
      const uint sb = (sb16 >> (8 * t)) & 0xFFu;
      reg[2 * t] = float4(as_type<half4>(
          kq_iq3s_grid_h[(q & 0xFFu) | hi0] ^ kq_nib_hmask[sb & 15u]));
      reg[2 * t + 1] = float4(as_type<half4>(
          kq_iq3s_grid_h[(q >> 8) | hi1] ^ kq_nib_hmask[sb >> 4]));
    }
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    float scale;
    deq_chunk16s(block, il, reg, luts, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] *= scale;
    }
  }
};

template <>
struct KqTgLuts<KqIq2_sExt> {
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint8_t sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const int sc_nib = (lbase < 2) ? (sc & 0xf) : (sc >> 4);
    scale = d * (0.5f + float(sc_nib)) * 0.25f;
    const uint qhb = uint(block[KQ_IQ2_S_QH_OFFSET + ib32]);
    const uint q16 = uint(
        *(const device ushort*)(block + KQ_IQ2_S_QS_OFFSET + ib32 * 4 + lbase));
    const uint s16 =
        uint(*(const device ushort*)(block + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4 +
                                     lbase));
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint qi =
          ((q16 >> (8 * t)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
      const uint4 g = kq_iq2s_grid_h[qi];
      const uint sb = (s16 >> (8 * t)) & 0xFFu;
      reg[2 * t] = float4(as_type<half4>(g.xy ^ kq_nib_hmask[sb & 15u]));
      reg[2 * t + 1] = float4(as_type<half4>(g.zw ^ kq_nib_hmask[sb >> 4]));
    }
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    float scale;
    deq_chunk16s(block, il, reg, luts, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reg[i] *= scale;
    }
  }
};

// 32-weight decode step for the Ext gathers (the "_c32" kernels): one call
// decodes a whole 32-weight group, so the block scale, the qh byte and the
// scale byte load once per 32 weights and qs and signs load as ushort
// pairs. r0 holds weights 0..15 and r1 weights 16..31, sign-applied and
// unscaled; the return value holds their two scales. `luts` is the codec's
// KqTgLuts block. Codecs without a 32-weight decode keep ok = false and
// never reach these kernels.
// One signed u64 grid entry (8 weights) plus delta, unscaled.
METAL_FUNC void kq_c32_i8_delta(
    uint64_t ge,
    float delta,
    thread float4& lo,
    thread float4& hi) {
  lo = kq_grid_i8x4(uint32_t(ge)) + delta;
  hi = kq_grid_i8x4(uint32_t(ge >> 32)) + delta;
}

template <typename Codec>
struct KqExtC32 {
  MLX_MTL_CONST bool ok = false;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t*,
      short,
      thread float4x4&,
      thread float4x4&,
      const threadgroup uint8_t*) {
    return float2(0.0f);
  }
};

template <>
struct KqExtC32<KqIq2_sExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint qhb = block[KQ_IQ2_S_QH_OFFSET + ib32];
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ2_S_QS_OFFSET + ib32 * 4);
    const packed_ushort2 sv = *(
        const device packed_ushort2*)(block + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4);
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint qb =
          ((l < 2 ? uint(qv.x) : uint(qv.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint qi = qb | ((qhb << (8 - 2 * l)) & 0x300u);
      const uint sb =
          ((l < 2 ? uint(sv.x) : uint(sv.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint4 g = kq_iq2s_grid_h[qi];
      thread float4x4& r = l < 2 ? r0 : r1;
      r[2 * (l & 1)] = float4(as_type<half4>(g.xy ^ kq_nib_hmask[sb & 15u]));
      r[2 * (l & 1) + 1] = float4(as_type<half4>(g.zw ^ kq_nib_hmask[sb >> 4]));
    }
    return d * (0.5f + float2(float(sc & 0xf), float(sc >> 4))) * 0.25f;
  }
};

template <>
struct KqExtC32<KqIq2_xxsExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint sb = uint(qv.z) | (uint(qv.w) << 16);
    const uint qi[4] = {
        uint(qv.x) & 0xFFu,
        uint(qv.x) >> 8,
        uint(qv.y) & 0xFFu,
        uint(qv.y) >> 8};
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint4 w8 =
          kq_iq2xxs_grid_h[qi[l]] ^ kq_ksigns_hmask[(sb >> (7 * l)) & 127];
      thread float4x4& r = l < 2 ? r0 : r1;
      r[2 * (l & 1)] = float4(as_type<half4>(w8.xy));
      r[2 * (l & 1) + 1] = float4(as_type<half4>(w8.zw));
    }
    return float2(d * (0.5f + float(sb >> 28)) * 0.25f);
  }
};

template <>
struct KqExtC32<KqIq2_xsExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const packed_ushort4 qv =
        *(const device packed_ushort4*)(block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8);
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint4 w8 = kq_iq2xs_grid_h[q & 511u] ^ kq_ksigns_hmask[q >> 9];
      thread float4x4& r = l < 2 ? r0 : r1;
      r[2 * (l & 1)] = float4(as_type<half4>(w8.xy));
      r[2 * (l & 1) + 1] = float4(as_type<half4>(w8.zw));
    }
    return d * (0.5f + float2(float(sc & 0xf), float(sc >> 4))) * 0.25f;
  }
};

template <>
struct KqExtC32<KqIq3_xxsExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort2 gv = *(
        const device packed_ushort2*)(block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint aux = uint(gv.x) | (uint(gv.y) << 16);
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint4 m = kq_ksigns_hmask[(aux >> (7 * l)) & 127];
      thread float4x4& r = l < 2 ? r0 : r1;
      r[2 * (l & 1)] =
          float4(as_type<half4>(kq_iq3xxs_grid_h[q & 0xFFu] ^ m.xy));
      r[2 * (l & 1) + 1] =
          float4(as_type<half4>(kq_iq3xxs_grid_h[q >> 8] ^ m.zw));
    }
    return float2(d * (0.5f + float(aux >> 28)) * 0.5f);
  }
};

template <>
struct KqExtC32<KqIq3_sExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv =
        *(const device packed_ushort4*)(block + KQ_IQ3_S_QS_OFFSET + ib32 * 8);
    const packed_ushort2 sv = *(
        const device packed_ushort2*)(block + KQ_IQ3_S_SIGNS_OFFSET + ib32 * 4);
    const uint qhb = block[KQ_IQ3_S_QH_OFFSET + ib32];
    const uint sc =
        (block[KQ_IQ3_S_SCALES_OFFSET + ib32 / 2] >> (4 * (ib32 & 1))) & 0xf;
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint hi0 = (qhb << (8 - 2 * l)) & 256u;
      const uint hi1 = (qhb << (7 - 2 * l)) & 256u;
      const uint sb =
          ((l < 2 ? uint(sv.x) : uint(sv.y)) >> (8 * (l & 1))) & 0xFFu;
      thread float4x4& r = l < 2 ? r0 : r1;
      r[2 * (l & 1)] = float4(as_type<half4>(
          kq_iq3s_grid_h[(q & 0xFFu) | hi0] ^ kq_nib_hmask[sb & 15u]));
      r[2 * (l & 1) + 1] = float4(as_type<half4>(
          kq_iq3s_grid_h[(q >> 8) | hi1] ^ kq_nib_hmask[sb >> 4]));
    }
    return float2(d * float(1 + 2 * sc));
  }
};

// Streaming 8-weight dot helpers for the IQ2/IQ3 codecs: decode 8 signed
// half weights at a time from constant tables and accumulate directly into
// float4 lanes without materializing float4x4 weight registers or staging
// activation arrays. Per-row arithmetic is identical across NR = 1, 2, 4.
template <typename Codec>
struct KqExtStream {
  MLX_MTL_CONST bool ok = false;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t*,
      short,
      const thread array<const device T*, 4>&) {
    return float4(0.0f);
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t*,
      const device uint8_t*,
      short,
      const thread array<const device T*, 4>&,
      thread float4&,
      thread float4&) {}
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t*,
      short,
      const thread array<const device T*, 4>&) {
    return float4(0.0f);
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t*,
      const device uint8_t*,
      short,
      const thread array<const device T*, 4>&,
      thread float4&,
      thread float4&) {}
};

template <>
struct KqExtStream<KqIq2_xxsExt> {
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint sb = uint(qv.z) | (uint(qv.w) << 16);
    const float sc = d * (0.5f + float(sb >> 28)) * 0.25f;
    const uint q16 = lbase == 0 ? uint(qv.x) : uint(qv.y);
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint4 w8 = kq_iq2xxs_grid_h[(q16 >> (8 * t)) & 0xFFu] ^
          kq_ksigns_hmask[(sb >> (7 * (lbase + t))) & 127];
      const half4 w0 = as_type<half4>(w8.xy);
      const half4 w1 = as_type<half4>(w8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort4 gq =
        *(const device packed_ushort4*)(gb + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort4 uq =
        *(const device packed_ushort4*)(ub + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint gsb = uint(gq.z) | (uint(gq.w) << 16);
    const uint usb = uint(uq.z) | (uint(uq.w) << 16);
    const uint gq16 = lbase == 0 ? uint(gq.x) : uint(gq.y);
    const uint uq16 = lbase == 0 ? uint(uq.x) : uint(uq.y);
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint4 gw8 = kq_iq2xxs_grid_h[(gq16 >> (8 * t)) & 0xFFu] ^
          kq_ksigns_hmask[(gsb >> (7 * (lbase + t))) & 127];
      const uint4 uw8 = kq_iq2xxs_grid_h[(uq16 >> (8 * t)) & 0xFFu] ^
          kq_ksigns_hmask[(usb >> (7 * (lbase + t))) & 127];
      const half4 gw0 = as_type<half4>(gw8.xy);
      const half4 gw1 = as_type<half4>(gw8.zw);
      const half4 uw0 = as_type<half4>(uw8.xy);
      const half4 uw1 = as_type<half4>(uw8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * (0.5f + float(gsb >> 28)) * 0.25f;
    const float usc = ud * (0.5f + float(usb >> 28)) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint sb = uint(qv.z) | (uint(qv.w) << 16);
    const float sc = d * (0.5f + float(sb >> 28)) * 0.25f;
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint qi =
          ((l < 2 ? uint(qv.x) : uint(qv.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint4 w8 =
          kq_iq2xxs_grid_h[qi] ^ kq_ksigns_hmask[(sb >> (7 * l)) & 127];
      const half4 w0 = as_type<half4>(w8.xy);
      const half4 w1 = as_type<half4>(w8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort4 gq =
        *(const device packed_ushort4*)(gb + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort4 uq =
        *(const device packed_ushort4*)(ub + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8);
    const uint gsb = uint(gq.z) | (uint(gq.w) << 16);
    const uint usb = uint(uq.z) | (uint(uq.w) << 16);
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint gqi =
          ((l < 2 ? uint(gq.x) : uint(gq.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint uqi =
          ((l < 2 ? uint(uq.x) : uint(uq.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint4 gw8 =
          kq_iq2xxs_grid_h[gqi] ^ kq_ksigns_hmask[(gsb >> (7 * l)) & 127];
      const uint4 uw8 =
          kq_iq2xxs_grid_h[uqi] ^ kq_ksigns_hmask[(usb >> (7 * l)) & 127];
      const half4 gw0 = as_type<half4>(gw8.xy);
      const half4 gw1 = as_type<half4>(gw8.zw);
      const half4 uw0 = as_type<half4>(uw8.xy);
      const half4 uw1 = as_type<half4>(uw8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * (0.5f + float(gsb >> 28)) * 0.25f;
    const float usc = ud * (0.5f + float(usb >> 28)) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
};

template <>
struct KqExtStream<KqIq3_xxsExt> {
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ3_XXS_QS_OFFSET +
                                        ib32 * 8 + lbase * 2);
    const packed_ushort2 gv = *(
        const device packed_ushort2*)(block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint aux = uint(gv.x) | (uint(gv.y) << 16);
    const float sc = d * (0.5f + float(aux >> 28)) * 0.5f;
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint q = uint(qv[t]);
      const uint4 m = kq_ksigns_hmask[(aux >> (7 * (lbase + t))) & 127];
      const half4 w0 = as_type<half4>(kq_iq3xxs_grid_h[q & 0xFFu] ^ m.xy);
      const half4 w1 = as_type<half4>(kq_iq3xxs_grid_h[q >> 8] ^ m.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort2 gq =
        *(const device packed_ushort2*)(gb + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
    const packed_ushort2 uq =
        *(const device packed_ushort2*)(ub + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
    const packed_ushort2 gg =
        *(const device packed_ushort2*)(gb + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const packed_ushort2 ug =
        *(const device packed_ushort2*)(ub + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint gaux = uint(gg.x) | (uint(gg.y) << 16);
    const uint uaux = uint(ug.x) | (uint(ug.y) << 16);
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint gqt = uint(gq[t]);
      const uint uqt = uint(uq[t]);
      const uint4 gm = kq_ksigns_hmask[(gaux >> (7 * (lbase + t))) & 127];
      const uint4 um = kq_ksigns_hmask[(uaux >> (7 * (lbase + t))) & 127];
      const half4 gw0 = as_type<half4>(kq_iq3xxs_grid_h[gqt & 0xFFu] ^ gm.xy);
      const half4 gw1 = as_type<half4>(kq_iq3xxs_grid_h[gqt >> 8] ^ gm.zw);
      const half4 uw0 = as_type<half4>(kq_iq3xxs_grid_h[uqt & 0xFFu] ^ um.xy);
      const half4 uw1 = as_type<half4>(kq_iq3xxs_grid_h[uqt >> 8] ^ um.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * (0.5f + float(gaux >> 28)) * 0.5f;
    const float usc = ud * (0.5f + float(uaux >> 28)) * 0.5f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv = *(
        const device packed_ushort4*)(block + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort2 gv = *(
        const device packed_ushort2*)(block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint aux = uint(gv.x) | (uint(gv.y) << 16);
    const float sc = d * (0.5f + float(aux >> 28)) * 0.5f;
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint4 m = kq_ksigns_hmask[(aux >> (7 * l)) & 127];
      const half4 w0 = as_type<half4>(kq_iq3xxs_grid_h[q & 0xFFu] ^ m.xy);
      const half4 w1 = as_type<half4>(kq_iq3xxs_grid_h[q >> 8] ^ m.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort4 gq =
        *(const device packed_ushort4*)(gb + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort4 uq =
        *(const device packed_ushort4*)(ub + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8);
    const packed_ushort2 gg =
        *(const device packed_ushort2*)(gb + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const packed_ushort2 ug =
        *(const device packed_ushort2*)(ub + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint gaux = uint(gg.x) | (uint(gg.y) << 16);
    const uint uaux = uint(ug.x) | (uint(ug.y) << 16);
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint gql = uint(gq[l]);
      const uint uql = uint(uq[l]);
      const uint4 gm = kq_ksigns_hmask[(gaux >> (7 * l)) & 127];
      const uint4 um = kq_ksigns_hmask[(uaux >> (7 * l)) & 127];
      const half4 gw0 = as_type<half4>(kq_iq3xxs_grid_h[gql & 0xFFu] ^ gm.xy);
      const half4 gw1 = as_type<half4>(kq_iq3xxs_grid_h[gql >> 8] ^ gm.zw);
      const half4 uw0 = as_type<half4>(kq_iq3xxs_grid_h[uql & 0xFFu] ^ um.xy);
      const half4 uw1 = as_type<half4>(kq_iq3xxs_grid_h[uql >> 8] ^ um.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * (0.5f + float(gaux >> 28)) * 0.5f;
    const float usc = ud * (0.5f + float(uaux >> 28)) * 0.5f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
};

template <>
struct KqExtStream<KqIq2_xsExt> {
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const float scale =
        d * (0.5f + float(lbase < 2 ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint q = uint(qv[t]);
      const uint4 w8 = kq_iq2xs_grid_h[q & 511u] ^ kq_ksigns_hmask[q >> 9];
      const half4 w0 = as_type<half4>(w8.xy);
      const half4 w1 = as_type<half4>(w8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = scale * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const uint gsc = gb[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const uint usc = ub[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const packed_ushort2 gq =
        *(const device packed_ushort2*)(gb + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
    const packed_ushort2 uq =
        *(const device packed_ushort2*)(ub + KQ_IQ2_XS_QS_OFFSET + ib32 * 8 +
                                        lbase * 2);
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const uint gqt = uint(gq[t]);
      const uint uqt = uint(uq[t]);
      const uint4 gw8 = kq_iq2xs_grid_h[gqt & 511u] ^ kq_ksigns_hmask[gqt >> 9];
      const uint4 uw8 = kq_iq2xs_grid_h[uqt & 511u] ^ kq_ksigns_hmask[uqt >> 9];
      const half4 gw0 = as_type<half4>(gw8.xy);
      const half4 gw1 = as_type<half4>(gw8.zw);
      const half4 uw0 = as_type<half4>(uw8.xy);
      const half4 uw1 = as_type<half4>(uw8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gscale =
        gd * (0.5f + float(lbase < 2 ? (gsc & 0xf) : (gsc >> 4))) * 0.25f;
    const float uscale =
        ud * (0.5f + float(lbase < 2 ? (usc & 0xf) : (usc >> 4))) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gscale, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(uscale, kq_f4_hsum(pu[r]), au[r]);
    }
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const packed_ushort4 qv =
        *(const device packed_ushort4*)(block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8);
    float4 p0[NR], p1[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p0[r] = float4(0.0f);
      p1[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint4 w8 = kq_iq2xs_grid_h[q & 511u] ^ kq_ksigns_hmask[q >> 9];
      const half4 w0 = as_type<half4>(w8.xy);
      const half4 w1 = as_type<half4>(w8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        if (l < 2) {
          p0[r] = fma(float4(w0), a0, p0[r]);
          p0[r] = fma(float4(w1), a1, p0[r]);
        } else {
          p1[r] = fma(float4(w0), a0, p1[r]);
          p1[r] = fma(float4(w1), a1, p1[r]);
        }
      }
    }
    const float2 sc2 =
        d * (0.5f + float2(float(sc & 0xf), float(sc >> 4))) * 0.25f;
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = fma(sc2.x, kq_f4_hsum(p0[r]), sc2.y * kq_f4_hsum(p1[r]));
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const uint gsc = gb[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const uint usc = ub[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const packed_ushort4 gq =
        *(const device packed_ushort4*)(gb + KQ_IQ2_XS_QS_OFFSET + ib32 * 8);
    const packed_ushort4 uq =
        *(const device packed_ushort4*)(ub + KQ_IQ2_XS_QS_OFFSET + ib32 * 8);
    float4 pg0[NR], pg1[NR], pu0[NR], pu1[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg0[r] = float4(0.0f);
      pg1[r] = float4(0.0f);
      pu0[r] = float4(0.0f);
      pu1[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint gql = uint(gq[l]);
      const uint uql = uint(uq[l]);
      const uint4 gw8 = kq_iq2xs_grid_h[gql & 511u] ^ kq_ksigns_hmask[gql >> 9];
      const uint4 uw8 = kq_iq2xs_grid_h[uql & 511u] ^ kq_ksigns_hmask[uql >> 9];
      const half4 gw0 = as_type<half4>(gw8.xy);
      const half4 gw1 = as_type<half4>(gw8.zw);
      const half4 uw0 = as_type<half4>(uw8.xy);
      const half4 uw1 = as_type<half4>(uw8.zw);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        if (l < 2) {
          pg0[r] = fma(float4(gw0), a0, pg0[r]);
          pg0[r] = fma(float4(gw1), a1, pg0[r]);
          pu0[r] = fma(float4(uw0), a0, pu0[r]);
          pu0[r] = fma(float4(uw1), a1, pu0[r]);
        } else {
          pg1[r] = fma(float4(gw0), a0, pg1[r]);
          pg1[r] = fma(float4(gw1), a1, pg1[r]);
          pu1[r] = fma(float4(uw0), a0, pu1[r]);
          pu1[r] = fma(float4(uw1), a1, pu1[r]);
        }
      }
    }
    const float2 gsc2 =
        gd * (0.5f + float2(float(gsc & 0xf), float(gsc >> 4))) * 0.25f;
    const float2 usc2 =
        ud * (0.5f + float2(float(usc & 0xf), float(usc >> 4))) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(
          gsc2.x, kq_f4_hsum(pg0[r]), fma(gsc2.y, kq_f4_hsum(pg1[r]), ag[r]));
      au[r] = fma(
          usc2.x, kq_f4_hsum(pu0[r]), fma(usc2.y, kq_f4_hsum(pu1[r]), au[r]));
    }
  }
};

template <>
struct KqExtStream<KqIq3_sExt> {
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    const int s = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ3_S_QS_OFFSET + s * 8 +
                                        lbase * 2);
    const uint sb16 = uint(
        *(const device ushort*)(block + KQ_IQ3_S_SIGNS_OFFSET + s * 4 + lbase));
    const int sc_nib =
        (block[KQ_IQ3_S_SCALES_OFFSET + s / 2] >> (4 * (s & 1))) & 0xf;
    const float sc = d * float(1 + 2 * sc_nib);
    const uint qhb = uint(block[KQ_IQ3_S_QH_OFFSET + s]);
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint q = uint(qv[t]);
      const uint hi0 = (qhb << (8 - 2 * l)) & 256u;
      const uint hi1 = (qhb << (7 - 2 * l)) & 256u;
      const uint sb = (sb16 >> (8 * t)) & 0xFFu;
      const half4 w0 = as_type<half4>(
          kq_iq3s_grid_h[(q & 0xFFu) | hi0] ^ kq_nib_hmask[sb & 15u]);
      const half4 w1 = as_type<half4>(
          kq_iq3s_grid_h[(q >> 8) | hi1] ^ kq_nib_hmask[sb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const int s = il / 2;
    const int lbase = (il & 1) * 2;
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort2 gq =
        *(const device packed_ushort2*)(gb + KQ_IQ3_S_QS_OFFSET + s * 8 +
                                        lbase * 2);
    const packed_ushort2 uq =
        *(const device packed_ushort2*)(ub + KQ_IQ3_S_QS_OFFSET + s * 8 +
                                        lbase * 2);
    const uint gsb16 = uint(
        *(const device ushort*)(gb + KQ_IQ3_S_SIGNS_OFFSET + s * 4 + lbase));
    const uint usb16 = uint(
        *(const device ushort*)(ub + KQ_IQ3_S_SIGNS_OFFSET + s * 4 + lbase));
    const uint gqh = uint(gb[KQ_IQ3_S_QH_OFFSET + s]);
    const uint uqh = uint(ub[KQ_IQ3_S_QH_OFFSET + s]);
    const int gsc_n =
        (gb[KQ_IQ3_S_SCALES_OFFSET + s / 2] >> (4 * (s & 1))) & 0xf;
    const int usc_n =
        (ub[KQ_IQ3_S_SCALES_OFFSET + s / 2] >> (4 * (s & 1))) & 0xf;
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint gqt = uint(gq[t]);
      const uint uqt = uint(uq[t]);
      const uint gsb = (gsb16 >> (8 * t)) & 0xFFu;
      const uint usb = (usb16 >> (8 * t)) & 0xFFu;
      const half4 gw0 = as_type<half4>(
          kq_iq3s_grid_h[(gqt & 0xFFu) | ((gqh << (8 - 2 * l)) & 256u)] ^
          kq_nib_hmask[gsb & 15u]);
      const half4 gw1 = as_type<half4>(
          kq_iq3s_grid_h[(gqt >> 8) | ((gqh << (7 - 2 * l)) & 256u)] ^
          kq_nib_hmask[gsb >> 4]);
      const half4 uw0 = as_type<half4>(
          kq_iq3s_grid_h[(uqt & 0xFFu) | ((uqh << (8 - 2 * l)) & 256u)] ^
          kq_nib_hmask[usb & 15u]);
      const half4 uw1 = as_type<half4>(
          kq_iq3s_grid_h[(uqt >> 8) | ((uqh << (7 - 2 * l)) & 256u)] ^
          kq_nib_hmask[usb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * float(1 + 2 * gsc_n);
    const float usc = ud * float(1 + 2 * usc_n);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    const float d = float(*(const device half*)block);
    const packed_ushort4 qv =
        *(const device packed_ushort4*)(block + KQ_IQ3_S_QS_OFFSET + ib32 * 8);
    const packed_ushort2 sv = *(
        const device packed_ushort2*)(block + KQ_IQ3_S_SIGNS_OFFSET + ib32 * 4);
    const uint qhb = block[KQ_IQ3_S_QH_OFFSET + ib32];
    const uint sc_n =
        (block[KQ_IQ3_S_SCALES_OFFSET + ib32 / 2] >> (4 * (ib32 & 1))) & 0xf;
    const float sc = d * float(1 + 2 * sc_n);
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint q = uint(qv[l]);
      const uint hi0 = (qhb << (8 - 2 * l)) & 256u;
      const uint hi1 = (qhb << (7 - 2 * l)) & 256u;
      const uint sb =
          ((l < 2 ? uint(sv.x) : uint(sv.y)) >> (8 * (l & 1))) & 0xFFu;
      const half4 w0 = as_type<half4>(
          kq_iq3s_grid_h[(q & 0xFFu) | hi0] ^ kq_nib_hmask[sb & 15u]);
      const half4 w1 = as_type<half4>(
          kq_iq3s_grid_h[(q >> 8) | hi1] ^ kq_nib_hmask[sb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = sc * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const packed_ushort4 gq =
        *(const device packed_ushort4*)(gb + KQ_IQ3_S_QS_OFFSET + ib32 * 8);
    const packed_ushort4 uq =
        *(const device packed_ushort4*)(ub + KQ_IQ3_S_QS_OFFSET + ib32 * 8);
    const packed_ushort2 gs =
        *(const device packed_ushort2*)(gb + KQ_IQ3_S_SIGNS_OFFSET + ib32 * 4);
    const packed_ushort2 us =
        *(const device packed_ushort2*)(ub + KQ_IQ3_S_SIGNS_OFFSET + ib32 * 4);
    const uint gqh = gb[KQ_IQ3_S_QH_OFFSET + ib32];
    const uint uqh = ub[KQ_IQ3_S_QH_OFFSET + ib32];
    const uint gsc_n =
        (gb[KQ_IQ3_S_SCALES_OFFSET + ib32 / 2] >> (4 * (ib32 & 1))) & 0xf;
    const uint usc_n =
        (ub[KQ_IQ3_S_SCALES_OFFSET + ib32 / 2] >> (4 * (ib32 & 1))) & 0xf;
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint gql = uint(gq[l]);
      const uint uql = uint(uq[l]);
      const uint gsb =
          ((l < 2 ? uint(gs.x) : uint(gs.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint usb =
          ((l < 2 ? uint(us.x) : uint(us.y)) >> (8 * (l & 1))) & 0xFFu;
      const half4 gw0 = as_type<half4>(
          kq_iq3s_grid_h[(gql & 0xFFu) | ((gqh << (8 - 2 * l)) & 256u)] ^
          kq_nib_hmask[gsb & 15u]);
      const half4 gw1 = as_type<half4>(
          kq_iq3s_grid_h[(gql >> 8) | ((gqh << (7 - 2 * l)) & 256u)] ^
          kq_nib_hmask[gsb >> 4]);
      const half4 uw0 = as_type<half4>(
          kq_iq3s_grid_h[(uql & 0xFFu) | ((uqh << (8 - 2 * l)) & 256u)] ^
          kq_nib_hmask[usb & 15u]);
      const half4 uw1 = as_type<half4>(
          kq_iq3s_grid_h[(uql >> 8) | ((uqh << (7 - 2 * l)) & 256u)] ^
          kq_nib_hmask[usb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gsc = gd * float(1 + 2 * gsc_n);
    const float usc = ud * float(1 + 2 * usc_n);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gsc, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(usc, kq_f4_hsum(pu[r]), au[r]);
    }
  }
};

template <>
struct KqExtStream<KqIq2_sExt> {
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const float scale =
        d * (0.5f + float(lbase < 2 ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint qhb = uint(block[KQ_IQ2_S_QH_OFFSET + ib32]);
    const uint q16 = uint(
        *(const device ushort*)(block + KQ_IQ2_S_QS_OFFSET + ib32 * 4 + lbase));
    const uint s16 =
        uint(*(const device ushort*)(block + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4 +
                                     lbase));
    float4 p[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint qi =
          ((q16 >> (8 * t)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
      const uint4 g = kq_iq2s_grid_h[qi];
      const uint sb = (s16 >> (8 * t)) & 0xFFu;
      const half4 w0 = as_type<half4>(g.xy ^ kq_nib_hmask[sb & 15u]);
      const half4 w1 = as_type<half4>(g.zw ^ kq_nib_hmask[sb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        p[r] = fma(float4(w0), a0, p[r]);
        p[r] = fma(float4(w1), a1, p[r]);
      }
    }
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = scale * kq_f4_hsum(p[r]);
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const uint gsc = gb[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint usc = ub[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint gqh = uint(gb[KQ_IQ2_S_QH_OFFSET + ib32]);
    const uint uqh = uint(ub[KQ_IQ2_S_QH_OFFSET + ib32]);
    const uint gq16 = uint(
        *(const device ushort*)(gb + KQ_IQ2_S_QS_OFFSET + ib32 * 4 + lbase));
    const uint uq16 = uint(
        *(const device ushort*)(ub + KQ_IQ2_S_QS_OFFSET + ib32 * 4 + lbase));
    const uint gs16 = uint(
        *(const device ushort*)(gb + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4 + lbase));
    const uint us16 = uint(
        *(const device ushort*)(ub + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4 + lbase));
    float4 pg[NR], pu[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg[r] = float4(0.0f);
      pu[r] = float4(0.0f);
    }
#pragma unroll
    for (short t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint gqi =
          ((gq16 >> (8 * t)) & 0xFFu) | ((gqh << (8 - 2 * l)) & 0x300u);
      const uint uqi =
          ((uq16 >> (8 * t)) & 0xFFu) | ((uqh << (8 - 2 * l)) & 0x300u);
      const uint gsb = (gs16 >> (8 * t)) & 0xFFu;
      const uint usb = (us16 >> (8 * t)) & 0xFFu;
      const uint4 gg = kq_iq2s_grid_h[gqi];
      const uint4 ug = kq_iq2s_grid_h[uqi];
      const half4 gw0 = as_type<half4>(gg.xy ^ kq_nib_hmask[gsb & 15u]);
      const half4 gw1 = as_type<half4>(gg.zw ^ kq_nib_hmask[gsb >> 4]);
      const half4 uw0 = as_type<half4>(ug.xy ^ kq_nib_hmask[usb & 15u]);
      const half4 uw1 = as_type<half4>(ug.zw ^ kq_nib_hmask[usb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * t, a0, a1);
        pg[r] = fma(float4(gw0), a0, pg[r]);
        pg[r] = fma(float4(gw1), a1, pg[r]);
        pu[r] = fma(float4(uw0), a0, pu[r]);
        pu[r] = fma(float4(uw1), a1, pu[r]);
      }
    }
    const float gscale =
        gd * (0.5f + float(lbase < 2 ? (gsc & 0xf) : (gsc >> 4))) * 0.25f;
    const float uscale =
        ud * (0.5f + float(lbase < 2 ? (usc & 0xf) : (usc >> 4))) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(gscale, kq_f4_hsum(pg[r]), ag[r]);
      au[r] = fma(uscale, kq_f4_hsum(pu[r]), au[r]);
    }
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    const float d = float(*(const device half*)block);
    const uint sc = block[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint qhb = block[KQ_IQ2_S_QH_OFFSET + ib32];
    const packed_ushort2 qv =
        *(const device packed_ushort2*)(block + KQ_IQ2_S_QS_OFFSET + ib32 * 4);
    const packed_ushort2 sv = *(
        const device packed_ushort2*)(block + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4);
    float4 p0[NR], p1[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      p0[r] = float4(0.0f);
      p1[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint qb =
          ((l < 2 ? uint(qv.x) : uint(qv.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint qi = qb | ((qhb << (8 - 2 * l)) & 0x300u);
      const uint sb =
          ((l < 2 ? uint(sv.x) : uint(sv.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint4 g = kq_iq2s_grid_h[qi];
      const half4 w0 = as_type<half4>(g.xy ^ kq_nib_hmask[sb & 15u]);
      const half4 w1 = as_type<half4>(g.zw ^ kq_nib_hmask[sb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        if (l < 2) {
          p0[r] = fma(float4(w0), a0, p0[r]);
          p0[r] = fma(float4(w1), a1, p0[r]);
        } else {
          p1[r] = fma(float4(w0), a0, p1[r]);
          p1[r] = fma(float4(w1), a1, p1[r]);
        }
      }
    }
    const float2 sc2 =
        d * (0.5f + float2(float(sc & 0xf), float(sc >> 4))) * 0.25f;
    float4 out = float4(0.0f);
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      out[r] = fma(sc2.x, kq_f4_hsum(p0[r]), sc2.y * kq_f4_hsum(p1[r]));
    }
    return out;
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    const float gd = float(*(const device half*)gb);
    const float ud = float(*(const device half*)ub);
    const uint gsc = gb[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint usc = ub[KQ_IQ2_S_SCALES_OFFSET + ib32];
    const uint gqh = gb[KQ_IQ2_S_QH_OFFSET + ib32];
    const uint uqh = ub[KQ_IQ2_S_QH_OFFSET + ib32];
    const packed_ushort2 gq =
        *(const device packed_ushort2*)(gb + KQ_IQ2_S_QS_OFFSET + ib32 * 4);
    const packed_ushort2 gs =
        *(const device packed_ushort2*)(gb + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4);
    const packed_ushort2 uq =
        *(const device packed_ushort2*)(ub + KQ_IQ2_S_QS_OFFSET + ib32 * 4);
    const packed_ushort2 us =
        *(const device packed_ushort2*)(ub + KQ_IQ2_S_SIGNS_OFFSET + ib32 * 4);
    float4 pg0[NR], pg1[NR], pu0[NR], pu1[NR];
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      pg0[r] = float4(0.0f);
      pg1[r] = float4(0.0f);
      pu0[r] = float4(0.0f);
      pu1[r] = float4(0.0f);
    }
#pragma unroll
    for (short l = 0; l < 4; ++l) {
      const uint gqb =
          ((l < 2 ? uint(gq.x) : uint(gq.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint uqb =
          ((l < 2 ? uint(uq.x) : uint(uq.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint gqi = gqb | ((gqh << (8 - 2 * l)) & 0x300u);
      const uint uqi = uqb | ((uqh << (8 - 2 * l)) & 0x300u);
      const uint gsb =
          ((l < 2 ? uint(gs.x) : uint(gs.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint usb =
          ((l < 2 ? uint(us.x) : uint(us.y)) >> (8 * (l & 1))) & 0xFFu;
      const uint4 gg = kq_iq2s_grid_h[gqi];
      const uint4 ug = kq_iq2s_grid_h[uqi];
      const half4 gw0 = as_type<half4>(gg.xy ^ kq_nib_hmask[gsb & 15u]);
      const half4 gw1 = as_type<half4>(gg.zw ^ kq_nib_hmask[gsb >> 4]);
      const half4 uw0 = as_type<half4>(ug.xy ^ kq_nib_hmask[usb & 15u]);
      const half4 uw1 = as_type<half4>(ug.zw ^ kq_nib_hmask[usb >> 4]);
#pragma unroll
      for (short r = 0; r < NR; ++r) {
        float4 a0, a1;
        kq_ld8_f4(xs[r] + 8 * l, a0, a1);
        if (l < 2) {
          pg0[r] = fma(float4(gw0), a0, pg0[r]);
          pg0[r] = fma(float4(gw1), a1, pg0[r]);
          pu0[r] = fma(float4(uw0), a0, pu0[r]);
          pu0[r] = fma(float4(uw1), a1, pu0[r]);
        } else {
          pg1[r] = fma(float4(gw0), a0, pg1[r]);
          pg1[r] = fma(float4(gw1), a1, pg1[r]);
          pu1[r] = fma(float4(uw0), a0, pu1[r]);
          pu1[r] = fma(float4(uw1), a1, pu1[r]);
        }
      }
    }
    const float2 gsc2 =
        gd * (0.5f + float2(float(gsc & 0xf), float(gsc >> 4))) * 0.25f;
    const float2 usc2 =
        ud * (0.5f + float2(float(usc & 0xf), float(usc >> 4))) * 0.25f;
#pragma unroll
    for (short r = 0; r < NR; ++r) {
      ag[r] = fma(
          gsc2.x, kq_f4_hsum(pg0[r]), fma(gsc2.y, kq_f4_hsum(pg1[r]), ag[r]));
      au[r] = fma(
          usc2.x, kq_f4_hsum(pu0[r]), fma(usc2.y, kq_f4_hsum(pu1[r]), au[r]));
    }
  }
};

// iq1_s and iq1_m return grid + delta, unscaled.
template <>
struct KqExtC32<KqIq1_sExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const float d = float(*(const device half*)block);
    const uint qh =
        *(const device ushort*)(block + KQ_IQ1_S_QH_OFFSET + ib * 2);
    const device ushort* qp =
        (const device ushort*)(block + KQ_IQ1_S_QS_OFFSET + ib * 4);
    const uint q01 = qp[0];
    const uint q23 = qp[1];
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    kq_c32_i8_delta(
        iq1s_grid[(q01 & 0xFF) | ((qh << 8) & 0x700)], delta, r0[0], r0[1]);
    kq_c32_i8_delta(
        iq1s_grid[(q01 >> 8) | ((qh << 5) & 0x700)], delta, r0[2], r0[3]);
    kq_c32_i8_delta(
        iq1s_grid[(q23 & 0xFF) | ((qh << 2) & 0x700)], delta, r1[0], r1[1]);
    kq_c32_i8_delta(
        iq1s_grid[(q23 >> 8) | ((qh >> 1) & 0x700)], delta, r1[2], r1[3]);
    return float2(d * float(2 * int((qh >> 12) & 7) + 1));
  }
};

template <>
struct KqExtC32<KqIq1_mExt> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t*) {
    const device ushort* scw =
        (const device ushort*)(block + KQ_IQ1_M_SCALES_OFFSET);
    const ushort su = (scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) |
        ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000);
    const float d = float(as_type<half>(su));
    const uint w = scw[ib / 2];
    const int sh = 6 * (ib & 1);
    const device ushort* qp =
        (const device ushort*)(block + KQ_IQ1_M_QS_OFFSET + ib * 4);
    const uint q01 = qp[0];
    const uint q23 = qp[1];
    const uint qh =
        *(const device ushort*)(block + KQ_IQ1_M_QH_OFFSET + ib * 2);
    kq_c32_i8_delta(
        iq1s_grid[(q01 & 0xFF) | ((qh << 8) & 0x700)],
        (qh & 0x08) ? -0.125f : 0.125f,
        r0[0],
        r0[1]);
    kq_c32_i8_delta(
        iq1s_grid[(q01 >> 8) | ((qh << 4) & 0x700)],
        (qh & 0x80) ? -0.125f : 0.125f,
        r0[2],
        r0[3]);
    kq_c32_i8_delta(
        iq1s_grid[(q23 & 0xFF) | (qh & 0x700)],
        (qh & 0x0800) ? -0.125f : 0.125f,
        r1[0],
        r1[1]);
    kq_c32_i8_delta(
        iq1s_grid[(q23 >> 8) | ((qh >> 4) & 0x700)],
        (qh & 0x8000) ? -0.125f : 0.125f,
        r1[2],
        r1[3]);
    return d *
        float2(float(2 * int((w >> sh) & 7) + 1),
               float(2 * int((w >> (sh + 3)) & 7) + 1));
  }
};

// ---------------------------------------------------------------------------
// Half-dot decode tables (KQ_MOE_HALF): the grid codecs' 8-bit magnitude
// entries pre-expanded to half4 pairs in threadgroup memory, so the chunk
// dequant is a table read plus a sign select in half. The caller widens
// the weights and a half-staged activation row to float for each chunk
// dot. Specialized for the codecs where the float path is ALU-bound at
// decode (iq2_xs, iq2_xxs, iq3_xxs); every other codec reports has_half =
// false and never reaches these kernels (host gate). deq_chunk16h mirrors
// deq_chunk16s: 16 unscaled weights in natural order plus the chunk scale,
// applied by the caller in float once per chunk.
// ---------------------------------------------------------------------------

// Negates lane j of a half4 where bit j of s (low 4 bits) is set.
METAL_FUNC half4 kq_grid_sign4h(half4 v, uint s) {
  return select(v, -v, bool4(s & 1, s & 2, s & 4, s & 8));
}

template <typename Codec>
struct KqTgLutsH {
  MLX_MTL_CONST bool has_half = false;
  MLX_MTL_CONST int bytes = 0;
  static METAL_FUNC void stage(threadgroup uint8_t*, ushort, ushort) {}
  static METAL_FUNC void deq_chunk16h(
      const device uint8_t*,
      short,
      thread half4x4& reg,
      const threadgroup uint8_t*,
      thread float& scale) {
    reg = half4x4(half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h));
    scale = 0.0f;
  }
};

template <>
struct KqTgLutsH<KqIq2_xsExt> {
  MLX_MTL_CONST bool has_half = true;
  MLX_MTL_CONST int bytes = 8192 + 128; // half4 grid[512][2] | ksigns[128]
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    threadgroup half4* gh = reinterpret_cast<threadgroup half4*>(dst);
    const constant uint32_t* grid32 =
        reinterpret_cast<const constant uint32_t*>(iq2xs_grid);
    for (int i = lin; i < 1024; i += n_threads) {
      gh[i] = half4(as_type<uchar4>(grid32[i]));
    }
    threadgroup uint32_t* d32 =
        reinterpret_cast<threadgroup uint32_t*>(dst + 8192);
    const constant uint32_t* signs32 =
        reinterpret_cast<const constant uint32_t*>(ksigns_iq2xs);
    for (int i = lin; i < 32; i += n_threads) {
      d32[i] = signs32[i];
    }
  }
  static METAL_FUNC void deq_chunk16h(
      const device uint8_t* block,
      short il,
      thread half4x4& reg,
      const threadgroup uint8_t* luts,
      thread float& scale) {
    const threadgroup half4* gh =
        reinterpret_cast<const threadgroup half4*>(luts);
    const threadgroup uint8_t* ksigns = luts + 8192;
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const uint8_t sc = block[KQ_IQ2_XS_SCALES_OFFSET + ib32];
    const int sc_nib = (lbase < 2) ? (sc & 0xf) : (sc >> 4);
    scale = d * (0.5f + float(sc_nib)) * 0.25f;
    const device uint16_t* qp = reinterpret_cast<const device uint16_t*>(
        block + KQ_IQ2_XS_QS_OFFSET + ib32 * 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint q = uint(qp[lbase + t]);
      const uint s = uint(ksigns[q >> 9]);
      reg[2 * t] = kq_grid_sign4h(gh[(q & 511) * 2], s);
      reg[2 * t + 1] = kq_grid_sign4h(gh[(q & 511) * 2 + 1], s >> 4);
    }
  }
};

template <>
struct KqTgLutsH<KqIq2_xxsExt> {
  MLX_MTL_CONST bool has_half = true;
  MLX_MTL_CONST int bytes = 4096 + 128; // half4 grid[256][2] | ksigns[128]
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    threadgroup half4* gh = reinterpret_cast<threadgroup half4*>(dst);
    const constant uint32_t* grid32 =
        reinterpret_cast<const constant uint32_t*>(iq2xxs_grid);
    for (int i = lin; i < 512; i += n_threads) {
      gh[i] = half4(as_type<uchar4>(grid32[i]));
    }
    threadgroup uint32_t* d32 =
        reinterpret_cast<threadgroup uint32_t*>(dst + 4096);
    const constant uint32_t* signs32 =
        reinterpret_cast<const constant uint32_t*>(ksigns_iq2xs);
    for (int i = lin; i < 32; i += n_threads) {
      d32[i] = signs32[i];
    }
  }
  static METAL_FUNC void deq_chunk16h(
      const device uint8_t* block,
      short il,
      thread half4x4& reg,
      const threadgroup uint8_t* luts,
      thread float& scale) {
    const threadgroup half4* gh =
        reinterpret_cast<const threadgroup half4*>(luts);
    const threadgroup uint8_t* ksigns = luts + 4096;
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ2_XXS_QS_OFFSET + ib32 * 8;
    const device uint16_t* qs16 = reinterpret_cast<const device uint16_t*>(qs);
    const uint32_t signbits = uint32_t(qs16[2]) | (uint32_t(qs16[3]) << 16);
    scale = d * (0.5f + float(signbits >> 28)) * 0.25f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint q = uint(qs[l]);
      const uint s = uint(ksigns[(signbits >> (7 * l)) & 127]);
      reg[2 * t] = kq_grid_sign4h(gh[q * 2], s);
      reg[2 * t + 1] = kq_grid_sign4h(gh[q * 2 + 1], s >> 4);
    }
  }
};

// IQ2_XXS in the c32 MoE gathers (t = 1 by default): the same blocks and
// tables, plus the 128 sign patterns staged as u64 byte masks (0xFF where
// the weight is negative), so the 32-weight step signs four grid bytes with
// one xor and add and converts them once. The dense c32 mat-vec and the
// other kernels keep KqIq2_xxsExt: there the 1 KB more of threadgroup
// memory cost more than the decode saves.
struct KqIq2_xxsC32Ext {
  MLX_MTL_CONST int superblock = KqIq2_xxsExt::superblock;
  MLX_MTL_CONST int block_bytes = KqIq2_xxsExt::block_bytes;
  static METAL_FUNC void
  deq_chunk16(const device uint8_t* block, short il, thread float4x4& reg) {
    KqIq2_xxsExt::deq_chunk16(block, il, reg);
  }
};

template <>
struct KqExtDeq<KqIq2_xxsC32Ext> {
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      thread float& scale) {
    KqExtDeq<KqIq2_xxsExt>::deq_chunk16s(block, il, reg, scale);
  }
};

template <>
struct KqTgLutsH<KqIq2_xxsC32Ext> {
  typedef KqTgLutsH<KqIq2_xxsExt> B;
  MLX_MTL_CONST bool has_half = B::has_half;
  MLX_MTL_CONST int bytes = B::bytes;
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    B::stage(dst, lin, n_threads);
  }
  static METAL_FUNC void deq_chunk16h(
      const device uint8_t* block,
      short il,
      thread half4x4& reg,
      const threadgroup uint8_t* luts,
      thread float& scale) {
    B::deq_chunk16h(block, il, reg, luts, scale);
  }
};

template <>
struct KqTgLuts<KqIq2_xxsC32Ext> {
  typedef KqTgLuts<KqIq2_xxsExt> B;
  MLX_MTL_CONST int bytes = B::bytes;
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    B::stage(dst, lin, n_threads);
  }
  static METAL_FUNC void deq_chunk16s(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts,
      thread float& scale) {
    B::deq_chunk16s(block, il, reg, luts, scale);
  }
  static METAL_FUNC void deq_chunk16(
      const device uint8_t* block,
      short il,
      thread float4x4& reg,
      const threadgroup uint8_t* luts) {
    B::deq_chunk16(block, il, reg, luts);
  }
};

template <>
struct KqExtC32<KqIq2_xxsC32Ext> {
  MLX_MTL_CONST bool ok = true;
  static METAL_FUNC float2 deq_group32s(
      const device uint8_t* block,
      short ib32,
      thread float4x4& r0,
      thread float4x4& r1,
      const threadgroup uint8_t* luts) {
    return KqExtC32<KqIq2_xxsExt>::deq_group32s(block, ib32, r0, r1, luts);
  }
};

template <>
struct KqExtStream<KqIq2_xxsC32Ext> {
  typedef KqExtStream<KqIq2_xxsExt> B;
  MLX_MTL_CONST bool ok = true;
  template <typename T, int NR>
  static METAL_FUNC float4 dot_chunk16s(
      const device uint8_t* block,
      short il,
      const thread array<const device T*, 4>& xs) {
    return B::template dot_chunk16s<T, NR>(block, il, xs);
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu16s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short il,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    B::template dot_glu16s<T, NR>(gb, ub, il, xs, ag, au);
  }
  template <typename T, int NR>
  static METAL_FUNC float4 dot_group32s(
      const device uint8_t* block,
      short ib32,
      const thread array<const device T*, 4>& xs) {
    return B::template dot_group32s<T, NR>(block, ib32, xs);
  }
  template <typename T, int NR>
  static METAL_FUNC void dot_glu32s(
      const device uint8_t* gb,
      const device uint8_t* ub,
      short ib32,
      const thread array<const device T*, 4>& xs,
      thread float4& ag,
      thread float4& au) {
    B::template dot_glu32s<T, NR>(gb, ub, ib32, xs, ag, au);
  }
};

template <>
struct KqTgLutsH<KqIq3_xxsExt> {
  MLX_MTL_CONST bool has_half = true;
  MLX_MTL_CONST int bytes = 2048 + 128; // half4 grid[256] | ksigns[128]
  static METAL_FUNC void
  stage(threadgroup uint8_t* dst, ushort lin, ushort n_threads) {
    threadgroup half4* gh = reinterpret_cast<threadgroup half4*>(dst);
    for (int i = lin; i < 256; i += n_threads) {
      gh[i] = half4(as_type<uchar4>(iq3xxs_grid[i]));
    }
    threadgroup uint32_t* d32 =
        reinterpret_cast<threadgroup uint32_t*>(dst + 2048);
    const constant uint32_t* signs32 =
        reinterpret_cast<const constant uint32_t*>(ksigns_iq2xs);
    for (int i = lin; i < 32; i += n_threads) {
      d32[i] = signs32[i];
    }
  }
  static METAL_FUNC void deq_chunk16h(
      const device uint8_t* block,
      short il,
      thread half4x4& reg,
      const threadgroup uint8_t* luts,
      thread float& scale) {
    const threadgroup half4* gh =
        reinterpret_cast<const threadgroup half4*>(luts);
    const threadgroup uint8_t* ksigns = luts + 2048;
    const int ib32 = il / 2;
    const int lbase = (il & 1) * 2;
    const float d = float(*(const device half*)block);
    const device uint8_t* qs = block + KQ_IQ3_XXS_QS_OFFSET + ib32 * 8;
    const device uint16_t* gas = reinterpret_cast<const device uint16_t*>(
        block + KQ_IQ3_XXS_GAS_OFFSET + ib32 * 4);
    const uint32_t aux32 = uint32_t(gas[0]) | (uint32_t(gas[1]) << 16);
    scale = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int l = lbase + t;
      const uint s = uint(ksigns[(aux32 >> (7 * l)) & 127]);
      reg[2 * t] = kq_grid_sign4h(gh[qs[2 * l]], s);
      reg[2 * t + 1] = kq_grid_sign4h(gh[qs[2 * l + 1]], s >> 4);
    }
  }
};

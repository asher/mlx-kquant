// Shared paged KV pool constants and 64-bit stream/region validation helpers
// used by both src/kquant_kv_pool.cpp and src/kquant_kv_disk.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "kquant.h"

namespace mx = mlx::core;

namespace mlx_kquant {

constexpr int kKVPoolMaxExtents = 16;
constexpr int kKVPoolSlotBits = 20;
constexpr int32_t kKVPoolSlotMask = (1 << kKVPoolSlotBits) - 1;
constexpr int64_t kKVPoolMaxExtentPages = int64_t(1) << kKVPoolSlotBits;

inline bool mul_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return true;
  }
  out = a * b;
  return false;
}

inline bool add_overflow_i64(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b < 0) {
    return true;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return true;
  }
  out = a + b;
  return false;
}

inline bool kv_itemsize_ok(size_t itemsize) {
  return itemsize == 1 || itemsize == 2 || itemsize == 4;
}

inline void validate_kv_stream(
    const KVStream& st,
    int pool_page_rows,
    const std::string& op) {
  if (pool_page_rows <= 0) {
    throw std::invalid_argument(op + " pool_page_rows must be positive.");
  }
  if (st.heads <= 0 || st.width <= 0 || st.tokens_per_row <= 0) {
    throw std::invalid_argument(
        op + " stream heads, width, and tokens_per_row must be positive.");
  }
  if (pool_page_rows % st.tokens_per_row != 0) {
    throw std::invalid_argument(
        op + " pool_page_rows must be divisible by stream.tokens_per_row.");
  }
  if (!kv_itemsize_ok(mx::size_of(st.dtype))) {
    throw std::invalid_argument(
        op + " stream dtype must be 1, 2 or 4 bytes wide.");
  }
}

inline int64_t stream_region_bytes(
    int64_t extent_pages,
    int pool_page_rows,
    const KVStream& st,
    const std::string& op) {
  const int64_t stream_page_rows = pool_page_rows / st.tokens_per_row;
  int64_t extent_rows = 0;
  int64_t head_stride = 0;
  int64_t elems = 0;
  int64_t bytes = 0;
  if (mul_overflow_i64(extent_pages, stream_page_rows, extent_rows) ||
      mul_overflow_i64(extent_rows, st.width, head_stride) ||
      mul_overflow_i64(st.heads, head_stride, elems) ||
      mul_overflow_i64(
          elems, static_cast<int64_t>(mx::size_of(st.dtype)), bytes)) {
    throw std::invalid_argument(op + " stream region size overflows int64.");
  }
  return bytes;
}

} // namespace mlx_kquant

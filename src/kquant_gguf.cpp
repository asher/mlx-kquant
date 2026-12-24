// GGUF loader implementation: metadata walk, get_shape, direct-dtype tensors,
// and the K-quant wire-byte load path. gguflib is the antirez/gguf-tools
// single-file parser (vendored in third_party/gguflib); it mmaps the file, so
// tensor.weights_data points into the mmap. By default each tensor is a NO-COPY
// view over that mmap (see try_zero_copy_array); with zero_copy=false it is
// memcpy'd out via the array(It, shape, dtype) constructor (one memcpy,
// ~15 GB/s).
#include <algorithm>
#include <climits>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <unistd.h> // getpagesize

#include "kquant_codec.h"
#include "kquant_gguf.h"
#include "kquant_internal.h"

#include "mlx/allocator.h"
#include "mlx/dtype.h"
#include "mlx/ops.h"
#include "mlx/types/half_types.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

extern "C" {
#include <gguflib.h>
}

namespace mlx_kquant {

namespace {

constexpr int kGgufArrayHeaderSize = 12; // 4-byte elem type + 8-byte length.

// Live zero-copy tensor ranges: the tensor's exact wire bytes and dtype (NOT
// the enclosing page window -- adjacent tensors can share a page, and exact
// ranges keep the dtype unambiguous). Registered when a no-copy view is
// built, erased by the view's buffer deleter. Backs verify_zero_copy_views().
struct ZcRange {
  uintptr_t base;
  size_t bytes;
  mx::Dtype dtype;
};
std::mutex g_zc_mutex;
std::vector<ZcRange> g_zc_ranges;

void zc_register(uintptr_t base, size_t bytes, mx::Dtype dtype) {
  std::lock_guard<std::mutex> lock(g_zc_mutex);
  g_zc_ranges.push_back({base, bytes, dtype});
}

void zc_unregister(uintptr_t base) {
  std::lock_guard<std::mutex> lock(g_zc_mutex);
  for (auto it = g_zc_ranges.begin(); it != g_zc_ranges.end(); ++it) {
    if (it->base == base) {
      g_zc_ranges.erase(it);
      return;
    }
  }
}

// Local dtype name map (mlx::core::dtype_to_string is not exported from the
// wheel dylib).
const char* zc_dtype_name(mx::Dtype d) {
  if (d == mx::float32)
    return "float32";
  if (d == mx::float16)
    return "float16";
  if (d == mx::bfloat16)
    return "bfloat16";
  if (d == mx::float64)
    return "float64";
  if (d == mx::uint8)
    return "uint8";
  if (d == mx::uint16)
    return "uint16";
  if (d == mx::uint32)
    return "uint32";
  if (d == mx::uint64)
    return "uint64";
  if (d == mx::int8)
    return "int8";
  if (d == mx::int16)
    return "int16";
  if (d == mx::int32)
    return "int32";
  if (d == mx::int64)
    return "int64";
  if (d == mx::bool_)
    return "bool";
  if (d == mx::complex64)
    return "complex64";
  return "unknown";
}

// A no-copy Metal buffer over [ptr, ptr + size) that MLX's allocator never
// sees. allocator::make_buffer makes the same buffer but also adds it to MLX's
// active-memory count and its resource count, and a tracked view then joins
// MLX's residency sets (kq_residency_join), where MLX wires everything up to
// the wired limit, with no per-buffer opt-out. This buffer does neither. The
// options match the allocator's (shared storage, untracked hazards), so MLX's
// encoders bind it like one of their own. It must be freed with
// release_untracked_buffer, never allocator::release, which would subtract
// from the active-memory count it never added to. Returns a null buffer when
// the wrap is rejected or there is no Metal backend.
mx::allocator::Buffer make_untracked_buffer(void* ptr, size_t size) {
#ifdef _METAL_
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto* dev = mx::metal::device(mx::Device(mx::Device::gpu)).mtl_device();
  // The four-argument form is newBufferWithBytesNoCopy; the three-argument
  // one copies.
  MTL::Buffer* buf = dev->newBuffer(
      ptr,
      size,
      MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked,
      nullptr);
  return mx::allocator::Buffer{static_cast<void*>(buf)};
#else
  (void)ptr;
  (void)size;
  return mx::allocator::Buffer{nullptr};
#endif
}

// Drops the reference make_untracked_buffer took. Deleters run on whichever
// thread frees the last array, a Metal completion thread included, so the
// release gets its own autorelease pool, as MLX's own buffer releases do.
void release_untracked_buffer(mx::allocator::Buffer b) {
#ifdef _METAL_
  auto* buf = static_cast<MTL::Buffer*>(b.ptr());
  if (buf != nullptr) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    buf->release();
  }
#else
  (void)b;
#endif
}

[[noreturn]] void throw_untracked_unavailable(const std::string& name) {
  throw std::runtime_error(
      "[load_gguf] tensor " + name +
      " is listed in untracked but cannot get an untracked no-copy view "
      "(this needs the Metal backend and a tensor the loader can view "
      "without a copy); a copy would be a buffer MLX tracks.");
}

// Build a no-copy mx.array viewing `nbytes` of `dtype`/`shape` starting at `wd`
// (a pointer into gguflib's mmap). Wraps a page-aligned window enclosing the
// tensor in a Metal shared-storage buffer via allocator::make_buffer (=
// newBufferWithBytesNoCopy), then slices/reshapes to the tensor - all no-copy.
// The buffer joins MLX's residency sets, which make_buffer no longer does from
// mlx 0.32.5, so a raised wired limit wires it as it wires MLX's own buffers.
// The window array's deleter takes it out of the sets, releases it and drops a
// ref to the captured gguf_ctx, so the mmap survives exactly as long as some
// viewing array does. A tensor with more elements than INT32_MAX at its own
// dtype (mx::Shape is int32 - e.g. a >2 GB uint8 expert wire stack of a
// many-hundred-expert MoE) is window-sliced at a wider integer dtype and
// view()ed back at the end; slice and view both stay buffer-sharing on the
// contiguous window, so that path is still no-copy. Past INT32_MAX * 8 bytes no
// width is wide enough, and a row byte count that divides only by 2 or 4 lowers
// that ceiling to 4 or 8 GB: a 30 GiB Q2_K n-gram table of 84-byte rows is past
// it, and the q8_0 build of the same table is far past it. The window then gets
// a second dimension, and the tensor becomes a whole-row slice of it. That
// needs the window to start a whole number of rows before the tensor, so the
// window base walks back page by page until it does, bounded by the mmap base.
// Returns nullopt when no wrap is possible; the caller then memcpy's. With
// `untracked` the window buffer comes from make_untracked_buffer instead of
// allocator::make_buffer, it joins no residency set, and its deleter never
// calls into the allocator.
//
// Alignment reasoning: gguflib mmaps at a page-aligned base and GGUF tensor
// data sits at a file offset aligned to general.alignment, 32 by default and
// a multiple of 8 by the spec, so `wd` is 8-aligned -> win_off is a multiple
// of every dtype's itemsize (1/2/4/8) and win_base is page-aligned (the
// pointer-alignment newBufferWithBytesNoCopy requires). load_block_tensor
// also checks the codec's GPU start alignment before it asks for a view.
std::optional<mx::array> try_zero_copy_array(
    const void* wd,
    size_t nbytes,
    mx::Dtype dtype,
    const mx::Shape& shape,
    const std::shared_ptr<gguf_ctx>& ctx_holder,
    bool untracked) {
  if (wd == nullptr || nbytes == 0) {
    return std::nullopt;
  }
  const size_t isz = mx::size_of(dtype);
  if (nbytes % isz != 0) {
    return std::nullopt;
  }

  const auto addr = reinterpret_cast<uintptr_t>(wd);
  const size_t page = static_cast<size_t>(getpagesize());
  const uintptr_t win_base = addr & ~(static_cast<uintptr_t>(page) - 1);
  const size_t win_off = static_cast<size_t>(addr - win_base);
  if (win_off % isz != 0) {
    return std::nullopt; // 8-byte GGUF alignment should make this unreachable.
  }

  const size_t win_bytes = win_off + nbytes;
  const size_t int_max = static_cast<size_t>(std::numeric_limits<int>::max());

  // Dtype the window is built and sliced at: normally the tensor's own,
  // widened when the element count would overflow int32 shape dims.
  mx::Dtype win_dtype = dtype;
  size_t win_isz = isz;
  // Nonzero makes the window 2-D with this many bytes per row, for a tensor
  // too large for a 1-D window at any width, and win_back_pages then says how
  // far below the tensor's own page the window starts.
  size_t win_row_bytes = 0;
  size_t win_back_pages = 0;
  if (win_bytes / isz > int_max) {
    const size_t last_bytes =
        shape.empty() ? 0 : static_cast<size_t>(shape.back()) * isz;
    const std::pair<size_t, mx::Dtype> wide[] = {
        {8, mx::uint64}, {4, mx::uint32}, {2, mx::uint16}};
    bool widened = false;
    for (const auto& [w, dt] : wide) {
      if (w <= isz || last_bytes == 0) {
        break;
      }
      if (win_off % w != 0 || nbytes % w != 0 || last_bytes % w != 0) {
        continue;
      }
      if (win_bytes / w > int_max) {
        continue;
      }
      win_dtype = dt;
      win_isz = w;
      widened = true;
      break;
    }
    if (!widened) {
      // No width makes the window a 1-D int32 shape: a tensor over
      // INT32_MAX * 8 bytes cannot be. Give the window a second dimension
      // instead, so each dim fits on its own. The row stride must divide the
      // window offset and the tensor, so the tensor stays a whole-row slice.
      const size_t need = (win_bytes + int_max - 1) / int_max;
      const uintptr_t map_base = ctx_holder && ctx_holder->data != nullptr
          ? reinterpret_cast<uintptr_t>(ctx_holder->data)
          : win_base;
      auto row_fits = [&](size_t s, size_t off) {
        return s >= need && s % isz == 0 && s / isz <= int_max &&
            nbytes % s == 0 && off % s == 0 && (off + nbytes) / s <= int_max;
      };
      // The tensor's own row. Walking the base back by whole pages changes the
      // offset modulo the row, so an unaligned data section is recoverable.
      if (last_bytes != 0) {
        for (size_t k = 0; k <= last_bytes; ++k) {
          if (win_base - map_base < k * page) {
            break;
          }
          if (row_fits(last_bytes, win_off + k * page)) {
            win_row_bytes = last_bytes;
            win_back_pages = k;
            break;
          }
        }
      }
      // Else the widest power-of-two stride the window offset already carries.
      // The search starts at the first one that is wide enough: a narrower
      // stride never fits, and a tensor at the head of its file has no pages
      // below it to walk back over.
      if (win_row_bytes == 0) {
        size_t p2 = isz;
        while (p2 < need) {
          p2 *= 2;
        }
        if (row_fits(p2, win_off)) {
          while (p2 * 2 <= nbytes && row_fits(p2 * 2, win_off)) {
            p2 *= 2;
          }
          win_row_bytes = p2;
        }
      }
      if (win_row_bytes == 0) {
        return std::nullopt;
      }
    }
  }
  const size_t win_elems = win_bytes / win_isz;
  const size_t off_elems = win_off / win_isz;
  const size_t num_elems = nbytes / win_isz;

  const uintptr_t buf_base = win_base - win_back_pages * page;
  const size_t buf_off = win_off + win_back_pages * page;
  const size_t buf_bytes = win_row_bytes != 0 ? buf_off + nbytes : win_bytes;
  void* const buf_ptr = reinterpret_cast<void*>(buf_base);
  mx::allocator::Buffer buf = untracked
      ? make_untracked_buffer(buf_ptr, buf_bytes)
      : mx::allocator::make_buffer(buf_ptr, buf_bytes);
  if (buf.ptr() == nullptr) {
    return std::nullopt; // no-copy wrap rejected (e.g. alignment).
  }

  zc_register(addr, nbytes, dtype);
  // The captured ctx_holder is the mapping hold: it drops when MLX destroys
  // this deleter, right after the call below releases the buffer. A tracked
  // buffer leaves MLX's residency sets first, so no set still holds it once
  // the mapping is gone.
  mx::allocator::Deleter del =
      [ctx_holder, addr, untracked](mx::allocator::Buffer b) {
        zc_unregister(addr);
        if (untracked) {
          release_untracked_buffer(b);
        } else {
          kq_residency_leave(b.ptr());
          mx::allocator::release(b);
        }
      };
  mx::allocator::Data data(buf, std::move(del));
  if (!untracked) {
    kq_residency_join(buf.ptr());
  }
  if (win_row_bytes != 0) {
    const auto row_elems = static_cast<int>(win_row_bytes / isz);
    const auto rows = static_cast<int>(buf_bytes / win_row_bytes);
    const auto first = static_cast<int>(buf_off / win_row_bytes);
    mx::array window(std::move(data), mx::Shape{rows, row_elems}, win_dtype);
    return mx::reshape(
        mx::slice(window, mx::Shape{first, 0}, mx::Shape{rows, row_elems}),
        shape);
  }
  mx::array window(
      std::move(data), mx::Shape{static_cast<int>(win_elems)}, win_dtype);
  mx::array view = mx::slice(
      window,
      mx::Shape{static_cast<int>(off_elems)},
      mx::Shape{static_cast<int>(off_elems + num_elems)});
  if (win_isz == isz) {
    return mx::reshape(view, shape);
  }
  mx::Shape wide_shape = shape;
  wide_shape.back() = static_cast<mx::ShapeElem>(
      static_cast<size_t>(shape.back()) * isz / win_isz);
  return mx::view(mx::reshape(view, wide_shape), dtype);
}

// Map a GGUF tensor type to one of the extension's supported codecs, or
// nullptr for non-quantized / unsupported types.
const KQuantCodec* gguf_type_to_kquant_codec(uint32_t t) {
  switch (t) {
    case GGUF_TYPE_Q4_0:
      return codec_by_name("q4_0");
    case GGUF_TYPE_Q4_1:
      return codec_by_name("q4_1");
    case GGUF_TYPE_Q5_0:
      return codec_by_name("q5_0");
    case GGUF_TYPE_Q5_1:
      return codec_by_name("q5_1");
    case GGUF_TYPE_Q8_0:
      return codec_by_name("q8_0");
    case GGUF_TYPE_Q2_K:
      return codec_by_name("q2_k");
    case GGUF_TYPE_Q3_K:
      return codec_by_name("q3_k");
    case GGUF_TYPE_Q4_K:
      return codec_by_name("q4_k");
    case GGUF_TYPE_Q5_K:
      return codec_by_name("q5_k");
    case GGUF_TYPE_Q6_K:
      return codec_by_name("q6_k");
    case GGUF_TYPE_IQ4_NL:
      return codec_by_name("iq4_nl");
    case GGUF_TYPE_IQ4_XS:
      return codec_by_name("iq4_xs");
    case GGUF_TYPE_IQ3_S:
      return codec_by_name("iq3_s");
    case GGUF_TYPE_IQ3_XXS:
      return codec_by_name("iq3_xxs");
    case GGUF_TYPE_IQ2_XXS:
      return codec_by_name("iq2_xxs");
    case GGUF_TYPE_IQ2_XS:
      return codec_by_name("iq2_xs");
    case GGUF_TYPE_IQ2_S:
      return codec_by_name("iq2_s");
    case GGUF_TYPE_IQ1_S:
      return codec_by_name("iq1_s");
    case GGUF_TYPE_IQ1_M:
      return codec_by_name("iq1_m");
    // Bare literals (MXFP4=39, NVFP4=40, Q2_0=42, PQ2_0=142, PTQ1_0=143):
    // gguflib's enum may predate these types. Type 43 is not here: two
    // formats claim it (see resolve_type_43). The Hy4 llama.cpp tree moves
    // STQ1_0 to 44, since F8_E4M3 takes 43 there.
    case 39:
      return codec_by_name("mxfp4");
    case 40:
      return codec_by_name("nvfp4");
    case 42:
      return codec_by_name("q2_0");
    case 44:
      return codec_by_name("stq1_0");
    case 142:
      return codec_by_name("pq2_0");
    case 143:
      return codec_by_name("ptq1_0");
    default:
      return nullptr;
  }
}

// Wire bytes of n weights in whole blocks of the codec (gguflib's sizing).
uint64_t codec_wire_bytes(const KQuantCodec& c, uint64_t n) {
  const uint64_t wpb = static_cast<uint64_t>(c.weights_per_block);
  return (n + wpb - 1) / wpb * static_cast<uint64_t>(c.bytes_per_block);
}

// GGML type 43 is claimed by two formats: STQ1_0 (256 weights in 42 bytes)
// and MXFP8 (32 weights in 33 bytes). The type id cannot tell them apart,
// but the bytes the tensor spans can: the distance to the next tensor's data,
// or to the end of the file for the last one, holds at least its size. MXFP8
// is 6.3x larger, so the tensor is MXFP8 when its span holds that size and
// STQ1_0 when it holds only the STQ1_0 size. A count that is not whole blocks
// of a format rules that format out. The last tensor in a file can be cut
// short: when its span is under the MXFP8 size but at least the STQ1_0 size
// plus max(alignment, 1 MiB), or STQ1_0 is ruled out, it is an MXFP8 table
// that the file does not hold, and the load fails instead of reading it as
// STQ1_0.
const KQuantCodec* resolve_type_43(
    const gguf_tensor& tensor,
    const std::string& name,
    uint64_t span,
    bool last,
    uint64_t alignment) {
  const KQuantCodec* stq = codec_by_name("stq1_0");
  const KQuantCodec* mx8 = codec_by_name("mxfp8");
  const uint64_t n = tensor.num_weights;
  const uint64_t stq_size = codec_wire_bytes(*stq, n);
  const uint64_t mx8_size = codec_wire_bytes(*mx8, n);
  const bool stq_fits_count =
      n % static_cast<uint64_t>(stq->weights_per_block) == 0;
  const bool mx8_fits_count =
      n % static_cast<uint64_t>(mx8->weights_per_block) == 0;
  if (mx8_fits_count && span >= mx8_size) {
    return mx8;
  }
  const uint64_t slack = std::max<uint64_t>(alignment, uint64_t(1) << 20);
  if (last && mx8_fits_count && (!stq_fits_count || span >= stq_size + slack)) {
    std::ostringstream msg;
    msg << "[load_gguf] tensor " << name << " has type 43 and is the last "
        << "tensor in the file. It reads as mxfp8, which needs " << mx8_size
        << " bytes for its " << n << " elements, but its byte span to the "
        << "end of the file is " << span << ": the file looks cut short.";
    throw std::runtime_error(msg.str());
  }
  if (stq_fits_count && span >= stq_size) {
    return stq;
  }
  std::ostringstream msg;
  msg << "[load_gguf] tensor " << name << " has type 43, which both "
      << "stq1_0 and mxfp8 use, and fits neither: its " << n
      << " elements span " << span << " bytes, where stq1_0 needs whole "
      << "256-element blocks (" << stq_size
      << " bytes) and mxfp8 whole 32-element blocks (" << mx8_size
      << " bytes).";
  throw std::runtime_error(msg.str());
}

// Non-quantized GGUF tensor types we pass through with their native dtype. BF16
// is kept as native bfloat16 (not down-converted to float16).
std::optional<mx::Dtype> gguf_type_to_dtype(uint32_t t) {
  switch (t) {
    case GGUF_TYPE_F32:
      return mx::float32;
    case GGUF_TYPE_F16:
      return mx::float16;
    case GGUF_TYPE_BF16:
      return mx::bfloat16;
    case GGUF_TYPE_I8:
      return mx::int8;
    case GGUF_TYPE_I16:
      return mx::int16;
    case GGUF_TYPE_I32:
      return mx::int32;
    default:
      return std::nullopt;
  }
}

// MLX axis order = reverse of GGUF (innermost-first -> innermost-last).
mx::Shape mlx_shape(const gguf_tensor& tensor) {
  mx::Shape shape;
  for (int i = static_cast<int>(tensor.ndim) - 1; i >= 0; --i) {
    shape.push_back(static_cast<mx::ShapeElem>(tensor.dim[i]));
  }
  return shape;
}

std::string strip_weight_suffix(const std::string& name) {
  constexpr std::string_view suffix = ".weight";
  if (name.size() > suffix.size() &&
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return name.substr(0, name.size() - suffix.size());
  }
  return name;
}

// Build a native-dtype array from a tensor's wire bytes: a no-copy mmap view
// when zero_copy is set and the wrap succeeds, else the copying constructor.
// An untracked tensor has no copy fallback.
mx::array make_direct_array(
    const gguf_tensor& tensor,
    mx::Dtype dtype,
    const mx::Shape& shape,
    bool zero_copy,
    bool untracked,
    const std::shared_ptr<gguf_ctx>& ctx_holder) {
  const void* wd = tensor.weights_data;
  if (wd == nullptr) {
    throw std::runtime_error(
        "[load_gguf] NULL tensor data pointer for " +
        std::string(tensor.name, tensor.namelen));
  }
  if (zero_copy) {
    if (auto a = try_zero_copy_array(
            wd, tensor.bsize, dtype, shape, ctx_holder, untracked)) {
      return *a;
    }
  }
  if (untracked) {
    throw_untracked_unavailable(std::string(tensor.name, tensor.namelen));
  }
  if (dtype == mx::float32) {
    return mx::array(static_cast<const float*>(wd), shape, mx::float32);
  }
  if (dtype == mx::float16) {
    return mx::array(static_cast<const mx::float16_t*>(wd), shape, mx::float16);
  }
  if (dtype == mx::bfloat16) {
    return mx::array(
        static_cast<const mx::bfloat16_t*>(wd), shape, mx::bfloat16);
  }
  if (dtype == mx::int8) {
    return mx::array(static_cast<const int8_t*>(wd), shape, mx::int8);
  }
  if (dtype == mx::int16) {
    return mx::array(static_cast<const int16_t*>(wd), shape, mx::int16);
  }
  if (dtype == mx::int32) {
    return mx::array(static_cast<const int32_t*>(wd), shape, mx::int32);
  }
  throw std::runtime_error("[load_gguf] unhandled direct dtype");
}

// Load one block-quantized tensor as uint8 wire bytes (MLX order, byte-packed
// last dim) + a 1-byte scales placeholder. All block codecs - K-quants and the
// native-fp codecs mxfp4/nvfp4 - route here via the registry geometry; a
// Python loader may still de-interleave the native-fp wire bytes into MLX's
// packed layout downstream (gguf-mlx packed mode).
void load_block_tensor(
    GgufLoadResult& res,
    const gguf_tensor& tensor,
    int weights_per_block,
    int bytes_per_block,
    const std::string& codec_name,
    const std::string& name,
    bool zero_copy,
    bool untracked,
    const std::shared_ptr<gguf_ctx>& ctx_holder) {
  mx::Shape logical = mlx_shape(tensor);
  if (logical.empty()) {
    throw std::runtime_error(
        "[load_gguf] block tensor " + name + " has no dimensions");
  }
  auto last_dim = logical.back();
  if (last_dim % weights_per_block != 0) {
    std::ostringstream msg;
    msg << "[load_gguf] block tensor " << name << " last dim " << last_dim
        << " is not divisible by weights_per_block " << weights_per_block
        << " for codec " << codec_name;
    throw std::runtime_error(msg.str());
  }
  auto bytes_per_row = (last_dim / weights_per_block) * bytes_per_block;
  mx::Shape packed = logical;
  packed.back() = bytes_per_row;

  size_t total_bytes = std::accumulate(
      packed.begin(),
      packed.end(),
      static_cast<size_t>(1),
      std::multiplies<size_t>());
  if (total_bytes != tensor.bsize) {
    std::ostringstream msg;
    msg << "[load_gguf] block tensor " << name << " (" << codec_name
        << ") computed byte size " << total_bytes
        << " does not match tensor.bsize " << tensor.bsize;
    throw std::runtime_error(msg.str());
  }
  if (tensor.weights_data == nullptr) {
    throw std::runtime_error(
        "[load_gguf] NULL tensor data pointer for " + name);
  }

  // A GGUF with a general.alignment under 16 can place a tensor off the
  // start alignment the codec's GPU kernels need. Such a tensor is copied
  // into a new buffer instead of viewed, so the ops accept it. An untracked
  // tensor has no copy fallback.
  const bool base_ok = reinterpret_cast<uintptr_t>(tensor.weights_data) %
          kq_weight_base_align(codec_name) ==
      0;
  mx::array packed_arr = [&]() -> mx::array {
    if (zero_copy && base_ok) {
      if (auto a = try_zero_copy_array(
              tensor.weights_data,
              tensor.bsize,
              mx::uint8,
              packed,
              ctx_holder,
              untracked)) {
        return *a;
      }
    }
    if (untracked) {
      throw_untracked_unavailable(name);
    }
    return mx::array(
        static_cast<const uint8_t*>(tensor.weights_data), packed, mx::uint8);
  }();
  res.arrays.emplace(name, std::move(packed_arr));

  uint8_t zero = 0;
  res.arrays.emplace(
      strip_weight_suffix(name) + ".scales",
      mx::array(&zero, mx::Shape{1}, mx::uint8));

  res.codecs.emplace_back(name, codec_name);
}

// Byte size of a fixed-width GGUF scalar value type (0 for STRING/ARRAY).
uint64_t gguf_scalar_size(uint32_t t) {
  switch (t) {
    case GGUF_VALUE_TYPE_UINT8:
    case GGUF_VALUE_TYPE_INT8:
    case GGUF_VALUE_TYPE_BOOL:
      return 1;
    case GGUF_VALUE_TYPE_UINT16:
    case GGUF_VALUE_TYPE_INT16:
      return 2;
    case GGUF_VALUE_TYPE_UINT32:
    case GGUF_VALUE_TYPE_INT32:
    case GGUF_VALUE_TYPE_FLOAT32:
      return 4;
    case GGUF_VALUE_TYPE_UINT64:
    case GGUF_VALUE_TYPE_INT64:
    case GGUF_VALUE_TYPE_FLOAT64:
      return 8;
    default:
      return 0;
  }
}

// Read a fixed-width integer (or bool) from a (possibly unaligned) pointer,
// widening to int64. memcpy avoids unaligned-load UB.
int64_t read_int_at(const char* p, uint32_t t) {
  switch (t) {
    case GGUF_VALUE_TYPE_UINT8:
    case GGUF_VALUE_TYPE_BOOL: {
      uint8_t v;
      std::memcpy(&v, p, 1);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_INT8: {
      int8_t v;
      std::memcpy(&v, p, 1);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_UINT16: {
      uint16_t v;
      std::memcpy(&v, p, 2);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_INT16: {
      int16_t v;
      std::memcpy(&v, p, 2);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_UINT32: {
      uint32_t v;
      std::memcpy(&v, p, 4);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_INT32: {
      int32_t v;
      std::memcpy(&v, p, 4);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_UINT64: {
      uint64_t v;
      std::memcpy(&v, p, 8);
      return static_cast<int64_t>(v);
    }
    case GGUF_VALUE_TYPE_INT64: {
      int64_t v;
      std::memcpy(&v, p, 8);
      return v;
    }
    default:
      return 0;
  }
}

double read_float_at(const char* p, uint32_t t) {
  if (t == GGUF_VALUE_TYPE_FLOAT32) {
    float v;
    std::memcpy(&v, p, 4);
    return static_cast<double>(v);
  }
  double v;
  std::memcpy(&v, p, 8); // FLOAT64
  return v;
}

// Decode one GGUF KV value into a GgufMetaValue, advancing ctx->off past the
// value bytes (gguflib's gguf_get_key relies on the caller advancing ctx->off
// past each value).
void read_metadata_value(
    gguf_ctx* ctx,
    uint32_t type,
    gguf_value* val,
    GgufMetaValue& out) {
  switch (type) {
    case GGUF_VALUE_TYPE_UINT8:
    case GGUF_VALUE_TYPE_INT8:
    case GGUF_VALUE_TYPE_UINT16:
    case GGUF_VALUE_TYPE_INT16:
    case GGUF_VALUE_TYPE_UINT32:
    case GGUF_VALUE_TYPE_INT32:
    case GGUF_VALUE_TYPE_UINT64:
    case GGUF_VALUE_TYPE_INT64:
      out = read_int_at(reinterpret_cast<const char*>(val), type);
      ctx->off += gguf_scalar_size(type);
      break;
    case GGUF_VALUE_TYPE_FLOAT32:
    case GGUF_VALUE_TYPE_FLOAT64:
      out = read_float_at(reinterpret_cast<const char*>(val), type);
      ctx->off += gguf_scalar_size(type);
      break;
    case GGUF_VALUE_TYPE_BOOL:
      out = static_cast<bool>(val->boolval);
      ctx->off += 1;
      break;
    case GGUF_VALUE_TYPE_STRING:
      out =
          std::string(val->string.string, static_cast<size_t>(val->string.len));
      ctx->off += sizeof(gguf_string) + val->string.len;
      break;
    case GGUF_VALUE_TYPE_ARRAY: {
      ctx->off += kGgufArrayHeaderSize; // skip elem-type + length header
      char* data = reinterpret_cast<char*>(val) + kGgufArrayHeaderSize;
      uint64_t n = val->array.len;
      uint32_t et = val->array.type;
      switch (et) {
        case GGUF_VALUE_TYPE_STRING: {
          std::vector<std::string> strs;
          strs.reserve(n);
          for (uint64_t i = 0; i < n; ++i) {
            auto* s = reinterpret_cast<gguf_string*>(data);
            strs.emplace_back(s->string, static_cast<size_t>(s->len));
            uint64_t adv = sizeof(gguf_string) + s->len;
            data += adv;
            ctx->off += adv;
          }
          out = std::move(strs);
          break;
        }
        case GGUF_VALUE_TYPE_FLOAT32:
        case GGUF_VALUE_TYPE_FLOAT64: {
          std::vector<double> v;
          v.reserve(n);
          uint64_t es = gguf_scalar_size(et);
          for (uint64_t i = 0; i < n; ++i) {
            v.push_back(read_float_at(data + i * es, et));
          }
          ctx->off += n * es;
          out = std::move(v);
          break;
        }
        case GGUF_VALUE_TYPE_ARRAY:
          throw std::invalid_argument(
              "[load_gguf] only one level of nested arrays is supported");
        default: { // integer / bool element types
          uint64_t es = gguf_scalar_size(et);
          if (es == 0) {
            throw std::runtime_error(
                "[load_gguf] unsupported array element type");
          }
          std::vector<int64_t> v;
          v.reserve(n);
          for (uint64_t i = 0; i < n; ++i) {
            v.push_back(read_int_at(data + i * es, et));
          }
          ctx->off += n * es;
          out = std::move(v);
          break;
        }
      }
      break;
    }
    default:
      throw std::runtime_error("[load_gguf] unexpected metadata value type");
  }
}

} // namespace

GgufLoadResult load_gguf(
    const std::string& path,
    bool zero_copy /* = true */,
    const std::vector<std::string>& skip /* = {} */,
    const std::vector<std::string>& untracked /* = {} */) {
  if (!zero_copy && !untracked.empty()) {
    throw std::invalid_argument(
        "[load_gguf] untracked tensors are no-copy views, so untracked "
        "needs zero_copy=True.");
  }
  {
    std::ifstream f(path.c_str());
    if (!f.good()) {
      throw std::invalid_argument("[load_gguf] failed to open " + path);
    }
  }

  // shared_ptr (not unique_ptr): zero-copy tensor arrays capture it in their
  // deleters so the mmap outlives this function and is gguf_close'd (munmap'd)
  // only when the last viewing array is freed. With zero_copy=false no array
  // captures it, so it is closed when this local ref drops on return.
  // Read-only mapping (default PROT_READ/MAP_SHARED; see KQ_GGUF_MMAP in
  // third_party/gguflib/gguflib.c): tensor pages stay clean, evictable
  // file-cache pages and the source file can never be written through a
  // zero-copy view.
  std::shared_ptr<gguf_ctx> ctx(gguf_open_ro(path.c_str()), gguf_close);
  if (!ctx) {
    throw std::runtime_error("[load_gguf] gguf_open_ro failed for " + path);
  }

  GgufLoadResult res;
  const std::unordered_set<std::string> skip_set(skip.begin(), skip.end());
  const std::unordered_set<std::string> untracked_set(
      untracked.begin(), untracked.end());

  // 1. metadata KVs (must be fully consumed before tensor infos so gguflib
  //    positions ctx->off at the tensor-info section).
  gguf_key key;
  while (gguf_get_key(ctx.get(), &key)) {
    std::string key_name(key.name, key.namelen);
    GgufMetaValue mv;
    read_metadata_value(ctx.get(), key.type, key.val, mv);
    res.metadata.emplace_back(std::move(key_name), std::move(mv));
  }

  // 2. tensor infos, all of them first: a type-43 tensor resolves by its
  //    byte span, which the next tensor's data offset bounds.
  std::vector<gguf_tensor> infos;
  {
    gguf_tensor t;
    while (gguf_get_tensor(ctx.get(), &t)) {
      infos.push_back(t);
    }
  }
  std::vector<uint64_t> starts;
  starts.reserve(infos.size());
  for (const auto& t : infos) {
    starts.push_back(t.offset);
  }
  std::sort(starts.begin(), starts.end());
  // The bytes from a tensor's data to the next tensor's, or to the end of
  // the file for the last tensor (second: true).
  auto span_of = [&](uint64_t offset) -> std::pair<uint64_t, bool> {
    auto next = std::upper_bound(starts.begin(), starts.end(), offset);
    const bool last = next == starts.end();
    const uint64_t end = last ? ctx->size : *next;
    return {end > offset ? end - offset : 0, last};
  };

  // 3. tensors.
  for (gguf_tensor tensor : infos) {
    std::string name(tensor.name, tensor.namelen);
    const KQuantCodec* codec = nullptr;
    if (tensor.type == 43) {
      const auto [span, last] = span_of(tensor.offset);
      codec = resolve_type_43(tensor, name, span, last, ctx->alignment);
      // gguflib's type table sizes every type-43 tensor as stq1_0.
      tensor.bsize = codec_wire_bytes(*codec, tensor.num_weights);
    } else {
      codec = gguf_type_to_kquant_codec(tensor.type);
    }
    // The header places every tensor; a file cut short ends before some of
    // them, and reading one would run past the mapping.
    if (tensor.offset > ctx->size || tensor.bsize > ctx->size - tensor.offset) {
      std::ostringstream msg;
      msg << "[load_gguf] tensor " << name << " ends at byte "
          << tensor.offset + tensor.bsize << ", past the end of the file at "
          << "byte " << ctx->size << ": the file looks cut short.";
      throw std::runtime_error(msg.str());
    }

    // Logical shape in GGUF native order (matches gguf-py ReaderTensor.shape).
    std::vector<int64_t> native_shape;
    native_shape.reserve(tensor.ndim);
    for (uint32_t i = 0; i < tensor.ndim; ++i) {
      native_shape.push_back(static_cast<int64_t>(tensor.dim[i]));
    }
    res.tensor_shapes.emplace_back(name, std::move(native_shape));

    if (!skip_set.empty() && skip_set.count(name)) {
      if (codec != nullptr) {
        res.codecs.emplace_back(name, codec->name);
      }
      continue;
    }

    const bool want_untracked =
        !untracked_set.empty() && untracked_set.count(name) > 0;
    if (codec != nullptr) {
      load_block_tensor(
          res,
          tensor,
          codec->weights_per_block,
          codec->bytes_per_block,
          codec->name,
          name,
          zero_copy,
          want_untracked,
          ctx);
    } else if (auto dtype = gguf_type_to_dtype(tensor.type)) {
      res.arrays.emplace(
          name,
          make_direct_array(
              tensor,
              *dtype,
              mlx_shape(tensor),
              zero_copy,
              want_untracked,
              ctx));
    } else {
      std::ostringstream msg;
      msg << "[load_gguf] tensor " << name << " has unsupported type "
          << tensor.type
          << " (not a K-quant / MXFP4 / NVFP4 / MXFP8 codec or a "
             "F32/F16/BF16/I8/I16/I32 dtype)";
      throw std::runtime_error(msg.str());
    }
  }

  return res;
}

size_t zero_copy_view_count() {
  std::lock_guard<std::mutex> lock(g_zc_mutex);
  return g_zc_ranges.size();
}

std::tuple<int64_t, int64_t, int64_t, int64_t> mlx_residency_probe(
    int64_t set_cap) {
#ifdef _METAL_
  if (mx::metal::is_available()) {
    auto& rs = mx::metal::device(mx::Device(mx::Device::gpu)).residency_sets();
    if (rs.enabled()) {
      const auto cap = static_cast<int64_t>(rs.max_bytes_per_set());
      if (set_cap >= 0) {
        rs.set_max_bytes_per_set(static_cast<size_t>(set_cap));
      }
      return {
          static_cast<int64_t>(rs.wired_size()),
          static_cast<int64_t>(rs.num_sets()),
          cap,
          kq_residency_metal_bytes()};
    }
  }
#endif
  (void)set_cap;
  return {-1, 0, 0, -1};
}

std::vector<std::string> verify_zero_copy_views(
    const std::vector<std::pair<std::string, mx::array>>& items,
    const std::vector<std::string>& no_alias) {
  std::vector<ZcRange> ranges;
  {
    std::lock_guard<std::mutex> lock(g_zc_mutex);
    ranges = g_zc_ranges;
  }
  std::sort(
      ranges.begin(), ranges.end(), [](const ZcRange& a, const ZcRange& b) {
        return a.base < b.base;
      });
  std::unordered_set<std::string> must_own(no_alias.begin(), no_alias.end());

  // Tensor ranges never overlap, so the candidate is the last range starting
  // at or before p.
  auto find_range = [&](uintptr_t p) -> const ZcRange* {
    auto it = std::upper_bound(
        ranges.begin(), ranges.end(), p, [](uintptr_t v, const ZcRange& r) {
          return v < r.base;
        });
    if (it == ranges.begin()) {
      return nullptr;
    }
    --it;
    return p < it->base + it->bytes ? &*it : nullptr;
  };

  std::vector<std::string> problems;
  for (const auto& [name, arr] : items) {
    if (!arr.is_available()) {
      problems.push_back(name + ": unevaluated (mx.eval the arrays first)");
      continue;
    }
    const auto p = reinterpret_cast<uintptr_t>(arr.data<char>());
    const ZcRange* r = find_range(p);
    if (r == nullptr) {
      continue; // owned buffer
    }
    if (must_own.count(name)) {
      problems.push_back(
          name + ": transformed param still aliases the mapping");
      continue;
    }
    // Integer<->integer reinterprets (uint8 wire viewed as uint32 for packed
    // layouts) are legitimate; any float-involved dtype change on mapped
    // bytes is the donation-corruption signature.
    const bool both_int = mx::issubdtype(arr.dtype(), mx::integer) &&
        mx::issubdtype(r->dtype, mx::integer);
    if (arr.dtype() != r->dtype && !both_int) {
      problems.push_back(
          name + ": mapped view dtype " + zc_dtype_name(arr.dtype()) +
          " != wire dtype " + zc_dtype_name(r->dtype) +
          " (buffer donation through the mapping?)");
    }
  }
  return problems;
}

} // namespace mlx_kquant

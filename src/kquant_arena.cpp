// Writable zero-copy host buffers for the feeder loop (docs/feeder/DESIGN.md).
//
// arena_alloc gives the feeder the memory both sides of the handoff share: a
// page-aligned host allocation wrapped no-copy in a Metal shared-storage
// buffer (allocator::make_buffer, the same mechanism the read-only GGUF
// tensor views use), returned as a uint8 mx.array plus the raw base address
// so the binding can hand Python a writable memoryview over the same bytes.
// The CPU feeder preads expert bytes straight into that memoryview and
// host-signals; kernels encoded after the paired event_wait then read the
// array. Ordering and coherence come from the event edge - nothing here
// synchronizes on its own.

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "kquant.h"

#ifdef _METAL_
#include <sys/mman.h>
#include <unistd.h>

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#endif

namespace mx = mlx::core;

namespace mlx_kquant {

std::pair<mx::array, uintptr_t> arena_alloc(
    const mx::Shape& shape,
    mx::Dtype dtype) {
  if (dtype != mx::uint8 && dtype != mx::uint16 && dtype != mx::uint32 &&
      dtype != mx::uint64) {
    throw std::invalid_argument(
        "[mlx_kquant.arena_alloc] dtype must be an unsigned integer type.");
  }
  size_t nbytes = mx::size_of(dtype);
  for (auto d : shape) {
    if (d <= 0) {
      throw std::invalid_argument(
          "[mlx_kquant.arena_alloc] shape dims must be positive.");
    }
    const size_t dim = static_cast<size_t>(d);
    if (nbytes > std::numeric_limits<size_t>::max() / dim) {
      throw std::invalid_argument(
          "[mlx_kquant.arena_alloc] requested size overflows size_t.");
    }
    nbytes *= dim;
  }
  auto alloc_cpu_fallback = [&]() -> std::pair<mx::array, uintptr_t> {
    auto data = mx::allocator::malloc(nbytes);
    if (data.buffer().ptr() == nullptr) {
      throw std::runtime_error(
          "[mlx_kquant.arena_alloc] failed to allocate " +
          std::to_string(nbytes) + " bytes.");
    }
    mx::array arr(std::move(data), shape, dtype);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(arr.data<uint8_t>());
    return {std::move(arr), addr};
  };
#ifdef _METAL_
  if (!mx::metal::is_available()) {
    return alloc_cpu_fallback();
  }
  const size_t page = static_cast<size_t>(getpagesize());
  if (nbytes > std::numeric_limits<size_t>::max() - (page - 1)) {
    throw std::invalid_argument(
        "[mlx_kquant.arena_alloc] requested size overflows page alignment.");
  }
  const size_t alloc_bytes = (nbytes + page - 1) & ~(page - 1);
  // mmap, not malloc: libmalloc keeps a freed block of this size mapped
  // and dirty, so a shrink or an unload would hand the pages to its
  // cache instead of the kernel. munmap returns them at once.
  void* ptr = mmap(
      nullptr,
      alloc_bytes,
      PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS,
      -1,
      0);
  if (ptr == MAP_FAILED) {
    throw std::runtime_error(
        "[mlx_kquant.arena_alloc] failed to allocate " +
        std::to_string(alloc_bytes) + " bytes.");
  }
  mx::allocator::Buffer buf = mx::allocator::make_buffer(ptr, alloc_bytes);
  if (buf.ptr() == nullptr) {
    munmap(ptr, alloc_bytes);
    throw std::runtime_error(
        "[mlx_kquant.arena_alloc] no-copy buffer wrap rejected (needs the "
        "Metal allocator).");
  }
  mx::allocator::Deleter del = [ptr, alloc_bytes](mx::allocator::Buffer b) {
    mx::allocator::release(b);
    munmap(ptr, alloc_bytes);
  };
  mx::array arr(mx::allocator::Data(buf, std::move(del)), shape, dtype);
  return {std::move(arr), reinterpret_cast<uintptr_t>(ptr)};
#else
  return alloc_cpu_fallback();
#endif
}

#ifdef _METAL_

// mlx 0.31 exposed its queue-attached MTL::ResidencySet and these helpers
// piggybacked on it; 0.32 split residency into size-capped sets budgeted
// by set_wired_limit, with no raw handle out and the command queues
// private. The arena keeps its own standalone set instead: created once
// against MLX's MTL device with a standing requestResidency, mutations
// applied at residency_commit(). The arena's host pages stay pinned by
// mlock either way; this set keeps their GPU mappings resident without
// consuming MLX's wired-limit budget, which the arena must not depend on
// (streaming-mode servers run with that budget at zero). metal-cpp is
// header-only, so the additions run entirely in this TU.
static MTL::ResidencySet* kq_residency_set() {
  static MTL::ResidencySet* rs = []() -> MTL::ResidencySet* {
    if (__builtin_available(macOS 15, *)) {
      auto& d = mx::metal::device(mx::Device(mx::Device::gpu));
      auto* desc = MTL::ResidencySetDescriptor::alloc()->init();
      NS::Error* error = nullptr;
      auto* set = d.mtl_device()->newResidencySet(desc, &error);
      desc->release();
      if (set != nullptr) {
        set->requestResidency();
      }
      return set;
    }
    return nullptr;
  }();
  return rs;
}

// Metal's residency set is not thread-safe, and the bindings release the GIL.
// One lock serializes every call on the set.
static std::mutex kq_residency_mu;

bool residency_insert(const mx::array& a) {
  if (a.data_shared_ptr() == nullptr) {
    return false;
  }
  const void* ptr = a.buffer().ptr();
  if (ptr == nullptr) {
    return false;
  }
  auto* rs = kq_residency_set();
  if (rs == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lk(kq_residency_mu);
  rs->addAllocation(static_cast<MTL::Buffer*>(const_cast<void*>(ptr)));
  return true;
}

bool residency_commit() {
  auto* rs = kq_residency_set();
  if (rs == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lk(kq_residency_mu);
  rs->commit();
  rs->requestResidency();
  return true;
}

bool residency_erase(const mx::array& a) {
  if (a.data_shared_ptr() == nullptr) {
    return false;
  }
  const void* ptr = a.buffer().ptr();
  if (ptr == nullptr) {
    return false;
  }
  auto* rs = kq_residency_set();
  if (rs == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lk(kq_residency_mu);
  rs->removeAllocation(static_cast<MTL::Buffer*>(const_cast<void*>(ptr)));
  return true;
}

#else

bool residency_insert(const mx::array&) {
  return false;
}

bool residency_commit() {
  return false;
}

bool residency_erase(const mx::array&) {
  return false;
}

#endif

} // namespace mlx_kquant

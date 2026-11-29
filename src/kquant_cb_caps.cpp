// Runtime access to MLX's command-buffer split caps (max ops and MB per
// buffer). Decode wants coarse buffers (submission otherwise blocks on
// in-flight drain) while deep prefill needs fine ones (a giant buffer holds
// every layer's transients live at once and can exhaust GPU memory), so
// serving flips the caps per phase.
//
// mlx reads the caps at every primitive it encodes, with
// config::get("MLX_MAX_OPS_PER_BUFFER" / "MLX_MAX_MB_PER_BUFFER", device
// default) on the evaluating thread: a thread's scoped values first, then
// the global table, which the first read fills from the environment or the
// device default. set_cb_caps writes the global table; set_thread_cb_caps
// holds scoped values for the calling thread only.
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "mlx/config.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

#include "mlx/device.h"

#include "kquant.h"

namespace mx = mlx::core;

namespace mlx_kquant {

#ifdef _METAL_

namespace {

constexpr const char* kOpsKey = "MLX_MAX_OPS_PER_BUFFER";
constexpr const char* kMbKey = "MLX_MAX_MB_PER_BUFFER";

void check_caps(const char* op, int ops, int mb) {
  if (ops <= 0 || ops > (1 << 30) || mb <= 0 || mb > (1 << 30)) {
    throw std::invalid_argument(
        std::string("[mlx_kquant.") + op + "] caps must be in [1, 2^30].");
  }
}

// The caps the calling thread encodes with, read the way mlx reads them.
std::pair<int, int> effective_caps() {
  auto& d = mx::metal::device(mx::Device::gpu);
  auto [ops, mb] = d.get_default_max_ops_mb_per_buffer();
  return {mx::config::get(kOpsKey, ops), mx::config::get(kMbKey, mb)};
}

// The caps of a thread that holds no scoped values. Read on a thread of its
// own: scoped values on the calling thread, kq's or those of
// mx.config.scoped_update, would hide the global table.
std::pair<int, int> global_caps() {
  std::pair<int, int> caps{0, 0};
  std::exception_ptr err;
  std::thread([&] {
    try {
      caps = effective_caps();
    } catch (...) {
      err = std::current_exception();
    }
  }).join();
  if (err) {
    std::rethrow_exception(err);
  }
  return caps;
}

// A thread's scoped caps. mlx keeps its scoped list in a function-local
// thread_local, which is destroyed before a thread_local of ours built
// earlier would run its destructor. So the holder is a raw pointer with no
// destructor: only clear_thread_cb_caps frees it, and a thread that exits
// holding caps leaks the holder instead of erasing from a destroyed list.
struct ThreadCaps {
  mx::config::ScopedUpdate ops;
  mx::config::ScopedUpdate mb;
  ThreadCaps(int max_ops, int max_mb)
      : ops(mx::config::ConfigDict{{kOpsKey, max_ops}}),
        mb(mx::config::ConfigDict{{kMbKey, max_mb}}) {}
};

thread_local ThreadCaps* t_caps = nullptr;

} // namespace

std::pair<int, int> get_cb_caps() {
  return effective_caps();
}

std::pair<int, int> set_cb_caps(int max_ops, int max_mb) {
  check_caps("set_cb_caps", max_ops, max_mb);
  auto prev = global_caps();
  mx::config::update(kOpsKey, max_ops);
  mx::config::update(kMbKey, max_mb);
  return prev;
}

std::pair<int, int> set_thread_cb_caps(int max_ops, int max_mb) {
  check_caps("set_thread_cb_caps", max_ops, max_mb);
  // Reads through mlx's scoped list before the holder is first touched.
  auto prev = effective_caps();
  auto* next = new ThreadCaps(max_ops, max_mb);
  delete std::exchange(t_caps, next);
  return prev;
}

void clear_thread_cb_caps() {
  delete std::exchange(t_caps, nullptr);
}

#else // !_METAL_

std::pair<int, int> get_cb_caps() {
  throw std::runtime_error("[mlx_kquant.get_cb_caps] requires Metal.");
}

std::pair<int, int> set_cb_caps(int, int) {
  throw std::runtime_error("[mlx_kquant.set_cb_caps] requires Metal.");
}

std::pair<int, int> set_thread_cb_caps(int, int) {
  throw std::runtime_error("[mlx_kquant.set_thread_cb_caps] requires Metal.");
}

void clear_thread_cb_caps() {}

#endif

} // namespace mlx_kquant

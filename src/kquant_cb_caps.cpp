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
#include <list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// set_cb_caps reads the global caps past the calling thread's own caps by
// taking its keys out of the thread's scoped entry for the read, which
// ScopedUpdate keeps private.
#define private public
#include "mlx/config.h"
#undef private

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

// A thread's scoped caps. mlx keeps its scoped list in a function-local
// thread_local, which is destroyed before a thread_local of ours built
// earlier would run its destructor. So the holder is a raw pointer with no
// destructor: only clear_thread_cb_caps frees it, and a thread that exits
// holding caps leaks the holder instead of erasing from a destroyed list.
struct ThreadCaps {
  int max_ops;
  int max_mb;
  mx::config::ScopedUpdate scope;
  ThreadCaps(int ops, int mb)
      : max_ops(ops),
        max_mb(mb),
        scope(mx::config::ConfigDict{{kOpsKey, ops}, {kMbKey, mb}}) {}
};

thread_local ThreadCaps* t_caps = nullptr;

// The caps of a thread that holds none of its own, read on the calling
// thread. Its own caps are out of its scoped entry for the read, and back
// in the same place in the list after it, so the order of the thread's
// scopes is kept. Scoped values of the keys the thread set through
// mx.config.scoped_update show through, as they would for its evals.
std::pair<int, int> global_caps() {
  if (t_caps == nullptr) {
    return effective_caps();
  }
  struct Hide {
    ThreadCaps& c;
    mx::config::ConfigDict saved;
    explicit Hide(ThreadCaps& caps) : c(caps) {
      saved = std::move(*c.scope.it_);
      c.scope.it_->clear();
      mx::config::clear_cached_configs();
    }
    ~Hide() {
      *c.scope.it_ = std::move(saved);
      mx::config::clear_cached_configs();
    }
  } hide(*t_caps);
  return effective_caps();
}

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

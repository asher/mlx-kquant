# Vendored gguflib

Source: https://github.com/antirez/gguf-tools
Upstream commit: fdfafbed766db0a1e9019b07994cd88f133d1aab
License: MIT (see `LICENSE` in this directory and `mlx_kquant/licenses/gguf-tools-LICENSE`).

Files kept: `gguflib.c`, `gguflib.h`, `fp16.c`, `fp16.h`, `bf16.h`, `LICENSE`.

Local patches applied over upstream:

- Added post-BF16 GGML type enum values and block geometry (`TQ1_0`, `TQ2_0`,
  `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `STQ1_0` slots 43 and 44, `PQ2_0`, `PTQ1_0`).
- Corrected `IQ1_S` (256 vals / 50 B) and `IQ4_NL` (32 vals / 18 B) block geometry.
- Added `gguf_open_ro()` for read-only shared mmap (`PROT_READ | MAP_SHARED`,
  with `KQ_GGUF_MMAP=private_rw|private_ro` override) and `ctx->ro` handling in
  `gguf_remap()`.

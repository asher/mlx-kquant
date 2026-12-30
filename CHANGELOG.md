# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project aims to
adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.4]

### Changed
- Replaces unpublished 0.7.3 GitHub release tag.

## [0.7.3]

### Added
- Paged KV pool primitives (`KVStream`, `KVPoolRef`, `kv_append_strided`, `kv_pool_view`, `kv_pool_gather`, `kv_pool_gather_rows`, `kv_pool_scatter`, `kv_pool_append`, `kv_pool_copy_rows`, and `kv_pool_fill`) with 64-bit offsets, CPU eval paths, and host input guards (`kv_append_strided`, `kv_pool_append`, and `kv_pool_gather_rows` support direct graph replay, while `kv_pool_view`, `kv_pool_gather`, `kv_pool_scatter`, `kv_pool_copy_rows`, and `kv_pool_fill` are excluded from direct replay). `kv_pool_append` treats batch rows with negative table row indices or negative start offsets as no-op rows.
- Direct host-to-slab POSIX disk I/O ops for paged KV pools and sidecars (`KVPageIOItem`, `KVPageIOResult`, `KVSidecarTensorDesc`, `kv_pool_pwrite_pages`, `kv_pool_pread_pages`, `kv_sidecar_pwrite`, `array_pread_new`, and `crc32c`) with 16 KiB-aligned 4 MiB strip and bounce buffers, Castagnoli CRC32C checks, GIL release, and full CPU and Linux support.
- Paged KV pool attention kernels (`sdpa_decode_gqa_pool` for dense and affine 8-bit 6-stream pools, `sdpa_fa_verify_pool`, `sdpa_decode_gqa_kvarn_pool`, `sdpa_fa_verify_kvarn_pool`, `sdpa_paged_rows_pool`, `sdpa_fa_indexed_pool`, `qsa_batch_dense_attend_pool`, `qsa_batch_sparse_attend_pool`, `sdpa_sparse_decode_pool`, and `sdpa_sparse_prefill_pool`) with extent-class specialization (1, 4, 16), bounds-checked page table reads, CPU eval paths, and direct graph replay support. `sdpa_decode_gqa_pool` and `sdpa_fa_verify_pool` accept optional `k_stream_idx` and `v_stream_idx` (defaults 0 and 1) for dense pools, covering 1-stream `K == V` MLA and N-stream pools.
- Paged KV pool decode indexer scoring (`dsa_indexer_score_decode_pool`) and batched sparse selection (`qsa_batch_sparse_select_pool`) with GPU and CPU paths, bounds-checked page table reads, and direct graph replay support.
- Per-input offset rebase in direct graph replay for non-overlapping views of a shared buffer (such as multi-stream KV slab views at moved bases), and zero-copy strided view reads in `sdpa_decode_gqa_kvarn` and `sdpa_fa_verify_kvarn`.
- CPU and non-Metal fallback in `arena_alloc` when no-copy Metal buffer wrapping is unavailable.

### Changed
- `dsa_indexer_scores`, `dsa_indexer_topk`, and `dsa_sparse_attention` accept single-run `kv_pool_view` inputs without copying via `kq_row_major`.

## [0.7.2]

### Added
- Half-float (`float16`/`bfloat16`) weight support and 1 to 32 row lane kernels in `moe_router_matmul_topk`, with single-dispatch direct-replay counter reset at `T == 1`.
- Non-interleaved split-half (`traditional=False`) and partial `rotary_dims` direct RoPE plus parallel-head one-pass decode dispatch in `qk_norm_rope`.
- Optional `weight=None` plain residual handoff mode in `add_rmsnorm_norm`.

### Changed
- `hc_lowrank_front` and `hc_lowrank_front_fn` specialize `D` and `LR` with `KQ_SHAPE` function constants.

## [0.7.1]

### Changed
- First PyPI release targeting `mlx==0.33.0` (replaces unpublished `0.7.0` tag) and moves the hosted macOS CI job to manual `workflow_dispatch` in favor of `gate/gpu`.

## [0.7.0]

### Added
- `gdp_chunk_nax` Metal chunkwise WY recurrence op for NemoChonk gated delta product prefill (`DK=128, DV=64, R=3, C_TOK=21`).
- `kq_qsa_sparse_mqa_nax` NAX sparse MQA attention path in `qsa_batch_sparse_attend` for `G >= 16` multiples of 16 and `D=256`.
- Optional fused `relu2_limit` clamped ReLU2 epilogue on `gather_qmm_seg` NAX kernels.
- Optional fused `relu2_limit` clamped ReLU2 epilogue on `planar_int8_matmul` (`qmv_splitk` and `rows_nax` paths, with MLX fallback for `W8A8` and large-`M` non-NAX calls).
- 8-head (`H=8`) support in DSA indexer decode, top-k, and batched sparse select ops.
- `--keep-codecs` option on `convert_gguf_to_planar_int8` to keep selected codecs (such as `mxfp4`) untouched for hybrid planar INT8 GGUFs.

### Changed
- Requires `mlx==0.33.0` (was `0.32.5`). Environments pinned to `mlx 0.32.5` stay on `mlx-kquant` 0.6.x.
- `hc_lowrank_mix` is faster at 2 to 6 rows on M5 and later GPUs with more than 40 cores. On those GPUs, low bits now differ between calls of 6 rows or fewer and calls of 7 or more.
- Small score-mixed MoE down projections (up to 1M weights per expert) are faster at 7 and 8 rows on GPUs with more than 40 cores.

## [0.6.2]

### Added
- Batched (`B >= 1`), `q_len` up to 64 (32 at `D=512`), and single-dispatch GQA `q_chunks` support in `sdpa_fa_verify` with per-row `starts` and `ends`, and `window`.
- GQA (`Hq != Hk`), direct GPU `offsets` + `base` + `scale` RoPE, NoPE (`apply_rope=False`), and native weight dtype support in `qk_norm_rope`.
- Per-projection `out_scales` fusion for `nvfp4` weights in `quantized_matmul_multi`.
- Direct graph replay and bound-session support (`direct_listed`) for `KQuantSDPAFAVerify`, `KQuantAddRMSNorm`, `KQuantAddRMSNormNorm`, and `KQuantQkNormRope`.

### Changed
- Faster small-batch (`M <= 16`) NAX quantized matmul across all codecs, with the largest gains on `nvfp4` at 9 to 16 rows.

## [0.6.1]

### Added
- Fused query tail-RoPE, inverse output tail-RoPE, grouped output stores, and zero-copy strided query reads in `sdpa_sparse_decode`.
- `hc_sinkhorn_collapse_lag` and `hc_front_expand_collapse_lag` Metal ops for lagged hyper-connection collapse, enabled for direct graph replay alongside the hyper-connection glue, DSA QAT, and `sdpa_sparse_decode` ops.
- Native FP4 packed pool and per-row `left_padding` support in `sdpa_sparse_prefill` on NAX and simdgroup Metal paths.
- Batched row-class NAX path in `gather_qmm` (`2 <= M <= 16`) across NAX codecs, and `KQuantMultiLinear.call_folded` for pre-folded multi-head projections.
- Opt-in W8A8 NAX prefill path in `KQuantLinear` (`KQ_NAX_PREFILL_A8=1`, off by default) using on-the-fly per-row `int8_matmul`.

### Changed
- Single-dispatch fused MMA router matmul and top-k in `moe_router_matmul_topk`, and automatic fusion in `quantized_matmul_multi` when equal-nsg weights underfill the GPU.
- Faster NAX prefill block loaders for `iq2_xxs`, `q2_k`, `iq4_xs`, `iq1_s`, and `iq1_m`, plus compact threadgroup-SRAM IQ2/IQ3 LUTs (`BM >= 128`), 8-simdgroup `BM=128, BK=128` pair loaders, and lower `seg_tile_rows` 128-row floors for pair codecs and 128+ expert MoEs.
- Faster IQ2/IQ3 dequantization and MoE GLU and down decode across small batch widths and large expert tables.
- Faster `file_rows` reads through in-call deduplication, coalesced aligned reads, and a sharded row cache.

### Fixed
- Direct graph recording drains any pending encoder barrier onto the real compute encoder before installing the proxy, preventing spurious recording mismatches under `KQ_FUSED_DIRECT_CHECK=1`.

## [0.6.0]

### Added
- `set_thread_cb_caps` sets command-buffer caps for the calling thread alone, over the global caps;
  `clear_thread_cb_caps` drops them.
- `cb_probe` and `cb_probe_log` count the command buffers a thread commits between its probes, so a
  test can count the commits of an eval.

### Changed
- Requires mlx 0.32.5 (was 0.32.3) and builds against nanobind 3.1.0 (was 3.0.1). Environments
  pinned to mlx 0.32.3 stay on mlx-kquant 0.5.x.
- `set_cb_caps` sets mlx's global caps, and `get_cb_caps` returns the caps the calling thread
  encodes with. `cb_commit_mark` reads the same caps.
- Importing mlx_kquant beside an mlx other than the release it was built against, a dev, rc or
  local build of that release included, raises ImportError naming both versions. A source build
  without NDEBUG fails to compile.
- A CMake configure with no build type builds Release, as a pip build does.
- `quantized_matmul_glu` with `gelu_tanh`, where it runs no fused kernel, has the bits of mlx
  0.32.5's `nn.gelu_approx`, and on the GPU runs the activation as one kernel with half the peak.

### Fixed
- `quantized_matmul_residual` on a q6_k weight without a gate no longer returns, in some calls, the
  residual alone for a few outputs in the last N mod 64 columns (M5, from 1024 rows).
- A direct replay no longer gives the bits of an earlier mlx config after `mx.config` changes
  TF32 or an SDPA or conv key, for the process or for one thread: the record learns again.
- `vsa_attention` follows `MLX_ENABLE_TF32` set through `mx.config` for the process or one thread,
  instead of scoring every call as the setting of its first call asked. A compiled call keeps the
  setting it was traced under.
- `load_gguf` zero-copy tensors are wired under a raised `mx.set_wired_limit` again, as on mlx
  0.32.3; mlx 0.32.5 left them out of its residency sets and wired none of them.
- A direct replay or bound call that fails because mlx refuses a pool buffer no longer leaves its
  counters held in the pool until the pool closes.
- A direct record called in one bound session after another no longer keeps an entry for each
  closed session for its whole life.

## [0.5.22]

### Added
- `moe_pack_tiles` computes the MoE expert histogram, segmented tile map,
  permuted token row map, and inverse scatter indices in one GPU pass (with a
  CPU and wide-expert fallback).
- `sdpa_fa_verify` and `sdpa_fa_verify_lse` accept an optional causal sliding
  `window` parameter on head dimensions 64, 128 and 256.
- Planar INT8 ops (`planar_int8_*`) run row-major `int8` weights with separate
  float scales across decode, MoE and NAX prefill, with ALU and CPU fallbacks,
  including fused dense GLU (`planar_int8_glu_matmul`) and fused segmented MoE
  GLU (`planar_int8_gather_seg_glu`).
- `mlx_kquant.convert_int8` streams single or multi-shard GGUFs into zero-copy planar INT8 GGUFs
  in bounded memory.
- `hc_lowrank_mix` now supports folding a preceding hyper-connection combine (`combine_out` and
  `combine_inj`) on both float32 and half-float streams, and half-float `up`, `down` and
  `inject` weights.
- `slot_write` scatters rows into a fixed-slot pool buffer in place with GPU and CPU support, and
  `gdn_decode_slotted` runs slotted single-token GDN decode directly over pooled conv and recurrent
  state buffers with optional ping-pong state output (`state_out_buf`).
- `bound_call_chain` encodes a consecutive sequence of direct-replay fused graphs in one
  GIL-released C++ call with explicit command-buffer commit points.

### Changed
- Planar INT8 verify and prefill kernels add tiled NAX rows for `M <= 128`
  (`planar_int8_matmul` and `planar_int8_glu_matmul`), fused NAX W8A16
  segmented MoE GLU (`tile_rows` 16 and 32), vectorized `x_rows` gathering,
  64-token chunked expert deduplication, and `direct_listed` fused-graph replay.
- `hc_lowrank_mix` tiles its simdgroup MMA epilogue and folded-norm front up to
  256 rows, extending fused hyper-connection combines to wide verify batches.
- `expert_tile_map` accepts `tile_rows=16` in addition to 32, 64 and 128.
- `qsa_batch_dense_attend` shares K/V loads across GQA heads on deep dense batched contexts
  (384+ keys), reducing memory bandwidth on wide-batch decode.
- `sdpa_paged_rows` adds head-dim-split block-mask-skipping and single-pass page-union NAX
  prefill kernels for 4-row paged head_dim 256 attention.
- `gdn_chunk` and `gdn_chunk_gates` support optional Stage-3 fused output gating (`z`,
  `norm_weight`, `norm_eps`) and Dk-split Stage-2 state recurrence on NAX GPUs.
- `bound_session_info` reports `in_flight` committed command buffers, and `bound_commit` on an
  empty session non-blockingly reaps completed buffers and surfaces any Metal failure.
- `hc_lowrank_epilogue` runs a fused NAX prefill kernel for half-float streams above 16 rows
  without materializing the `[R, 4 * D]` up projection.
- `planar_int8_moe_glu_gather` and `planar_int8_gather_qmv_mix` deduplicate up to 16 tokens per
  active expert in register-only passes with vectorized `float4` partial reduction.
- `qsa_batch_sparse_select` runs multi-chunk split top-k passes concurrently across batch rows
  at deep contexts, improving wide-batch deep-context indexing throughput.
- `expert_tile_map` now accepts `tile_rows=32` and includes a CPU fallback.
- `int8_quantize_rows` uses a single-pass register-cached path for group sizes up to 256.

## [0.5.21]

### Added
- `kv_append_batch` appends a batch of new K/V rows into per-row cache buffers in one dispatch.
- `qsa_batch_dense_attend` runs dense attention over per-row segmented base+tail caches in one
  dispatch (decode and causal or non-causal multi-query verify).
- `moe_glu_gather_shexp_kq` and `gather_qmv_mix_kq` accept `bf16` and `f16` shared-expert weights
  (`shexp_kquant_type="bf16"` or `"f16"`) over every K-quant MoE codec.
- `gdn_chunk` and `gdn_chunk_gates` run chunk-parallel NAX gated-delta prefill over 32-token chunks
  with a CPU fallback.
- `dsa_indexer_topk` streams slab-wise lightning-indexer scoring and online top-k selection in
  bounded score memory (4, 16, 32 or 64 heads, top-k 512 or 2048), and `dsa_indexer_scores`
  now accepts 4-head inputs.
- `qsa_batch_sparse_select` and `qsa_batch_sparse_attend` run concurrent batched sparse
  indexing and segmented paged attention over independent per-row QSA caches.

### Changed
- `sdpa_paged_rows` uses an O(1)-depth in-threadgroup bitonic page union at long contexts for
  windows up to 4 queries, matching within floating-point rounding.
- The q4_k and q5_k MoE downs of K 512 or less with a shared expert run faster at 2 to 7 rows,
  same output.
- On GPUs with more than 40 cores, 8 to 16 row score-mixed MoE down projections default to the
  grouped path instead of the tiled path.
- On GPUs with more than 40 cores, fused MoE quantized shared experts stay fused below 7 rows and
  take the dense matmul route from 7 rows (8 rows for q5_k half-lane downs of K 512 or less).
- Fused MoE gathers run faster across decode and verify widths on q8_0, q6_k, q5_k, q4_k,
  iq4_xs, iq3_s and iq3_xxs with a q8_0 or q6_k shared expert on GPUs with more than 40 cores.
- Direct Metal fused-graph replay now covers `gather_qmv_kq`.

### Fixed
- `quantize` now initializes its 1-byte `scales` placeholder to zero on both GPU and CPU.

## [0.5.20]

### Added
- `quantized_matmul_rms_norm` runs a one-row q8_0 matmul and the rms norm after it as one dispatch,
  same output; an MLA query's low-rank norm decodes one dispatch less a layer.
- `quantized_matmul_rms_norm` at 4 rows on the q8_0 row-class kernel norms in the same dispatch,
  same output: a 4-row verify of an MLA model 0.04 ms faster (M5 Ultra).
- `quantized_matmul_rms_norm_pair` runs a normed q8_0 matmul and a second one on the same x as one
  dispatch at one row, same output: Hy4-flash plain decode 0.02-0.07 ms a token faster (M5 Ultra).

### Changed
- The score-mixed MoE down at 4 rows runs grouped, except on qf codecs kept on their plain kernels
  (`KQ_MOE_GROUP_MIX_M`), within rounding: a 4-row Hy4-flash verify 0.03-0.05 ms faster (M5 Ultra).
- `gather_qmm` without sorted indices reads a one-row x whose heads sit apart (an absorbed MLA's
  q_nope view) in place: one copy less a call, same output.
- `sdpa_sparse_decode` over several key splits runs up to 19% faster at 1 query and up to 16% at
  2 to 6, same output: its merge loads four splits before it adds them (M5 Ultra, also 40 cores).
- `moe_router_topk` runs faster at every top k, same output: 2.8-6.0 us less a call at 512 experts
  and top 16 (about 10 to 5.5-7 us), 0.6-3.0 us less at top 6 to 10, 0.3-0.5 us at top 4 (M5 Ultra).
- MoE layers with no shared expert run faster at up to 6 rows on q6_k, q5_k, q8_0, iq3_xxs and
  iq2_xxs experts, same output: down gathers and the q8_0 GLU load two chunks ahead (M5 Ultra).
- On M5 GPUs with more than 40 cores, verify-width `quantized_matmul` on q4_k, q5_k, q6_k, q8_0,
  q4_0 and iq4_nl splits K in two on parts of N 1505-3072 from K 8192, up to 31% faster (M5 Ultra).
- On M5 GPUs with more than 40 cores, `q8_0` `quantized_matmul` at 2 rows takes the split-K
  kernel from K 3072 (was 4096), about 10% faster at N 16384 K 3072 (M5 Ultra).
- On 80-core M5 GPUs, `q8_0` `quantized_matmul` at 2 rows on bfloat16 activations also takes the
  split-K kernel at N 1056-2048 and K 1024-2560, up to 22% faster (M5 Ultra).
- On 80-core M5 GPUs, `sdpa_sparse_decode` of 64 heads over a 512-row window with no picks at 2
  queries runs about 3% faster: it keeps the 40-core split count (M5 Ultra).
- On M5 GPUs with more than 40 cores, the verify-width row kernel is up to 15% faster (22% at 12
  rows) at N 8192 and up and K 1536-3072 (q4_k 3072-7168, iq4_nl 5120), lm heads too (M5 Ultra).
- On 80-core M5 GPUs, the verify-width row kernel on q3_k, q4_k, q5_k, q6_k and q8_0 is up to 19%
  faster on bfloat16 activations at N 8161-15872 and K 768-7680 (M5 Ultra).
- On GPUs with more than 40 cores, MoE layers with q6_k, q5_k or iq2_xxs experts and no
  shared expert run their gathers up to 5% faster at 1 to 3 rows, iq2_xxs up to 18% (M5 Ultra).
  Their low bits change: the wider K-lanes add in another order.
- MoE layers with iq3_xxs experts and no shared expert run their down gather 12-34% faster at 2
  rows (M5 Ultra, also `KQ_GPU_CORES=40`).
- On M5 GPUs, `quantized_matmul` at verify widths runs up to 3.5x faster where few K steps meet a
  small grid (N 1025 to 8192), as q4_k, q6_k, q8_0 at K 2816 (M5 Ultra, also `KQ_GPU_CORES=40`).
- On GPUs of 40 cores or fewer too, the per-head q8_0 query projections of an absorbed MLA take the
  one-read row kernel at 2 to 8 rows, up to 4.8x faster (M5 Ultra under `KQ_GPU_CORES=40`).
- On M5 GPUs with more than 40 cores, q8_0 `quantized_matmul` at 3 to 6 rows takes the row kernel
  on parts of N 128-1024 (most at N 992-1024 and 5-6 rows), up to 34% faster (M5 Ultra).
- MoE layers with q6_k, iq2_xxs or iq1_m experts and no shared expert run their GLU gather up to 14%
  faster at 2 and 3 rows (M5 Ultra, also `KQ_GPU_CORES=40`; K 1536-4096 q6_k, 1536-2560 others).
- On GPUs with more than 40 cores, MoE layers with iq2_xxs or iq1_m experts and no shared expert
  run their GLU gather up to 11% faster at 2 rows on wide routes (E 896, top 16; M5 Ultra).
- Recorded graphs (`fuse_graph(direct=True)`) holding `gather_qmm`, such as the per-head query
  projections of an absorbed MLA, replay their Metal calls in place of running the graph.

### Fixed
- A long-running process that drops direct-replay recordings (`fuse_graph(direct=True)`), as a
  server does on a new width or another model, no longer keeps their GPU memory until it exits.

## [0.5.19]

### Added
- `KQ_HC_MIX_FN=2` gives `hc_lowrank_mix` with an up of any codec the q8_0 up's faster folded
  front. Its low bits differ from the default, so it is off by default.

### Changed
- `hc_lowrank_mix` on float32 streams with a q8_0 down, a float32 inject and an up other than q8_0
  runs one launch fewer, with the same bits.
- The q8_0 front of `hc_lowrank_front` and `hc_lowrank_mix` is faster at small row counts, with
  the same bits.
- The MoE router top-k and the expert gathers are faster in a decode step, with the same bits.
  `KQ_SHAPE_FC=0` restores the old kernels.
- On GPUs past 40 cores, q8_0 `quantized_matmul` with a narrow output at 129 to a few hundred rows
  runs 10 to 25% faster, with the same bits. `KQ_NAX_BM32_FILL=0` restores the old tile.

### Fixed
- A direct-replay recording holding an mlx matmul of more than one row, or a convolution, no longer
  refuses at random ("two recordings differ in their Metal calls").

## [0.5.18]

### Added
- `moe_router_matmul_topk` routes from the activations and the float32 router weight: the logits are
  computed inside the op, so a decode step no longer launches a cast and a matmul ahead of the router.
- `hc_lowrank_mix` takes `mixed_dtype`: on float32 streams it writes the mixed row in the gamma dtype,
  the bits of a cast of the float32 row, so the cast after each mixer is no longer a launch.

### Changed
- On GPUs with the tensor-op units, MoE decode at 5 to 16 rows was slower per row than at 4 rows for
  q2_k, q3_k, q4_k, q4_0, q4_1, q5_0, q5_1, q2_0, mxfp4 and nvfp4 experts. See `KQ_MOE_GROUP_QF`.
- There, at 7 to 16 rows, those codecs' shared expert stays on its dense route: its low bits change.

### Fixed
- `skinny_matmul` inside a `mx.compile(shapeless=True)` function called with more than 16 rows
  returned wrong values. It now raises, as the call itself does.

## [0.5.17]

### Changed
- Decode and verify are faster on GPUs with more than 40 cores (M5 Ultra): attention, DSA indexer
  and gather launches size their grids by the core count. 40 cores or fewer launch as before.
- Past 40 cores the single-row mat-vec's fine-tiling ceiling scales by cores/40 with `KQ_GPU_CORES`
  unset.

## [0.5.16]

### Added
- `bound_session` and `bound_call` replay direct records onto a session's own command buffers with no
  eval between them; a failed session buffer raises at `bound_wait` and the session's later calls.
- `fuse_graph(bound=True)` lets a session's records replay `Sign`, `Abs`, `Sqrt`, `Maximum`, `Sum`
  and `Convolution` direct; other records run those primitives as before.
- `sdpa_fa_verify` takes `starts` and `ends`, key bounds held on the GPU, so a caller attends over a
  window of a buffer in place without reading the bounds on the host.

### Changed
- A direct replay puts a memory barrier ahead of a record only where mlx would put one ahead of its
  first kernels, and none after it, so a replayed step no longer waits on barriers an eval skips.
- `fuse_graph` orders a record in barrier groups by default (`level=2`); `level=0` keeps the order of
  a walk from the outputs, which took more barriers. Same bits.
- `fused_direct_info` reports `opened`, the replays that took a barrier ahead of the record;
  `calls` leaves that barrier out.
- Direct replay takes records with `Arange`, `Minimum`, `Greater`, `Select` and `Gather`, so a
  record of a cut verify's expert ids replays instead of running plain.

### Fixed
- A direct record that appends to an input in place, called with that buffer as another input too,
  runs plain instead of replaying without the barrier between the write and the read.
- A direct record that appends into an array it holds, called with that array as an input, or with
  a held array as the input it appends to, runs plain instead of replaying with wrong bits.

## [0.5.15]

### Added
- `fuse_graph` records a lazy graph once and `fused_call` runs it as one primitive on new inputs of
  the same shapes, with the same bits and less host time per call. `direct=True` replays the recorded
  Metal calls from the second eval on; it needs `env_cache(True)`.
- `fuse_graph(level=True)` runs a record's primitives by depth from its inputs, independent ones
  next to each other, with the same bits.
- `fuse_graph(level=2)` orders a record in barrier groups; `encoder_trace_begin` and
  `encoder_trace_end` list the Metal encoder calls of an eval (debug).
- `fuse_graph(params=i, param_ranges=[...])` lets one record serve changing offsets and lengths:
  `kv_append`, `dsa_indexer_score_decode` and `sdpa_paged_rows` take `params` and a slot.
- `fused_bind`, `fused_patch` and `fused_encode` (C++) replay a record into a caller's own command
  buffer with no eval and no Python; `fused_commit_detached` does it from Python for tests.
- `env_cache(True)` reads each `KQ_*` lever once per thread instead of on every call. Off by default.
- `sdpa_paged_rows` attends a block of queries, each over its own page list, in one dispatch, with K
  and V read in place from a cache base and a tail segment. A block-sparse verify block no longer
  copies its selected keys per query. `tail_page=True` adds each query's partial last page, so the
  page lists need no extra column. Past 2 queries, windows of up to 4 queries stage each key tile once
  for every query that selected it; `window` picks the form. On M5 and later GPUs the windows run on
  the tensor-op units, from 2 queries up, and run faster.
- `dsa_indexer_score_decode` scores up to 8 queries in one call and takes `keys_tail`, a second key
  segment scored after `keys`, so a verify block over cached and new pooled keys is one dispatch.
- Expert stores on M5 and later GPUs: `moe_store_pack` copies a MoE layer's routed experts into
  planes, and `moe_store_glu`, `moe_store_down` and `moe_store_seg` run decode, verify and prefill
  rows from them; `moe_store_supported` and `moe_store_seg_supported` say where they run.
- `moe_store_seg_pair` runs the gate and up products of an iq3_xxs, iq4_xs or iq2_s expert store in
  one kernel; `fused=True` returns `silu(gate) * up` with the bits of MLX's own ops.
- `moe_store_warm` builds the pipelines of a block's store ops before their first call, and
  `kernel_keys` lists the pipelines built in the process.
- `KQ_SEG_COL_ROWS=1` to `4` runs wide expert-store tiles of at most that many rows on a per-column
  path (q5_0, iq4_nl, iq3_xxs, iq4_xs). Off by default; low bits change.
- `hc_lowrank_mix` runs a low-rank hyper-connection mix (norm, front and epilogue) as one op, with
  the norm folded into the front on float32 streams; `hc_lowrank_mix_codecs` lists its weight codecs.
- `cb_commit_mark` ends the GPU command buffer at a chosen node of a graph, and `cb_commit_marks`
  counts the boundaries it made.
- `file_rows` keeps a row cache when `KQ_FILE_ROWS_CACHE` is set; `file_rows_cache_stats` reports
  its hits, misses and bytes.
- `load_gguf` reads GGML type 44 as `stq1_0`, the id Tencent's Hy4 GGUFs use for it (43 is F8_E4M3
  in that llama.cpp tree).
- The fused MoE GLU gathers take `up_kquant_type` for an up stack in another codec than the gate
  stack (Hy4 iq2_xxs gate with stq1_0 up); `moe_glu_pair_has_kernel` lists the pairs.
- `moe_glu_gather_kq` and `gather_qmv_mix_ns_kq` take `absent=True`: an expert id with bit 31 set
  reads no expert, so a verify can skip the rows it will not keep.

### Changed
- A `direct=True` record that holds `moe_glu_gather_kq`, `gather_qmv_mix_ns_kq` or `stop_gradient`
  now replays its Metal calls instead of running its primitives one by one.
- `gather_qmv_mix_ns_kq` on `q4_0`, `q4_1` and `nvfp4` experts with rows under 2048 wide runs faster
  at 1 to 4 rows, with the same bits.
- `stq1_0` fused MoE gathers and one-row `quantized_matmul` run 1.9x to 3.7x faster, split pairs
  with `iq2_xxs` 1.3x to 2.4x (Hy4, M5 Max); they and `hc_lowrank_mix` on `stq1_0` change low bits.
- On M5 and later GPUs the fused MoE gathers at 5 to 16 rows read each expert once for up to eight
  rows: a 512-expert verify forward at 8 to 16 rows takes about 10% less time (M5 Max). Low bits
  change on most codecs; `KQ_MOE_GROUP=0` turns it off and `1` turns it on for other GPUs.
- From 8 rows, `gather_qmv_mix_kq` and `gather_qmv_mix_ns_kq` sort their pairs by expert into tiles
  on GPUs with the tensor-op units: 3 to 12% faster at 8 rows and 23% at 16 than the grouped down
  (512 experts of 2560 by 640, M5 Max); low bits change with the call's width. `KQ_MOE_TILE=0`
  turns it off.
- `skinny_matmul` (a MoE router's logits) at 1 to 16 rows, K a multiple of 8, runs on a
  simdgroup-matrix kernel on M5 and later GPUs: 1.4x to 2.4x faster at 4 to 16 rows (M5 Max).
  Outputs differ at rounding level. `KQ_SKINNY_MMA=0` restores the previous kernel.
- `hc_lowrank_epilogue` runs 1.4x to 1.85x faster on M5 and later GPUs (2560 wide, rank 320, M5
  Max). Outputs differ at rounding level. `KQ_HC_EPI_LPR=0` restores the previous kernel.
- `sdpa_prefill_block_sparse` splits long page lists across the GPU on M5 and later GPUs: up to 1.5x
  faster on chunks of about 200 rows. Outputs differ at rounding level. `KQ_SDPA_BS_SPLITS=1` keeps
  one pass.
- `quantized_matmul` at 2 to 16 activation rows on M5 and later GPUs runs faster on most codecs
  (`q6_k` 0.84x the time at 8 rows, 0.57x at 16). Outputs differ at rounding level.
  `KQ_DENSE_ROWS=0` restores the previous kernels.
- `q6_k` `quantized_matmul_multi` at prefill rows on M5 and later GPUs runs its two to four weights
  in one grid, with the same outputs. `KQ_QMM_MULTI_ROWS=0` keeps a dispatch per weight.
- On M5 and later GPUs, `quantized_matmul` takes 128-row tiles only when their grid fills at least
  3 threadgroups a core: narrow outputs at prefill rows run 10 to 35% faster, with the same outputs.
  `KQ_NAX_BM128_MIN_TPC=0` restores the old choice.
- `q6_k` `quantized_matmul` at prefill rows on M5 and later GPUs runs up to 5% faster, with the same
  outputs.

### Fixed
- The macOS wheels fit under PyPI's file size limit again. The fused MoE gather kernels are built once
  for float16 and bfloat16 activations and once for every GLU activation, with the same outputs.

## [0.5.14]

Not published to PyPI. Its changes ship in 0.5.15.

## [0.5.13]

### Added
- `moe_glu_gather_kq(act="situ")` runs the Kimi K3 and Inkling 2 expert activation in the fused gate and
  up gather, with `limit` as beta and `alpha` as the linear bound (0 leaves the up branch unbounded).

## [0.5.12]

### Added
- `load_gguf(untracked=[...])` loads the named tensors as no-copy views MLX never wires or counts in
  active memory, so a large table read a few rows at a time stays pageable at any wired limit.
- `buffer_id` names the memory behind an array without evaluating it or waiting on it, so a caller
  can tell which arrays share one buffer, such as a KV cache and the views of it.
- `file_rows` reads rows of a table straight from a file, in parallel, as a lazy node on a CPU
  stream, so a table too large to hold is looked up without holding the decode loop.
- `sdpa_sparse_prefill` and `sdpa_sparse_decode` take `score_tail=64` on rows 576 wide: the last 64
  values of a query and of each row count in the score only, so an absorbed MLA key reads its 512
  latent and its rope half from one row.
- `dsa_indexer_score_decode` accepts 16 indexer heads and `dsa_topk_indices` a width of 511, the
  pools a 2048-key budget holds at ratio 4 beside the query's own group.
- `dsa_indexer_scores` accepts 16 indexer heads, fp32 head weights and `causal_ratio`, the positions
  one pooled key stands for, so a prefill chunk over pooled keys is scored and masked in one kernel.

### Changed
- `q3_k` matvecs and fused MoE gathers run about 1.15x faster on rows whose width is not a
  multiple of 1024, such as 1536-wide experts (16 experts of 1536 by 1536 on M5 Max).
- `gather_qmm` at one activation row runs `q8_0` rows under 256 weights about 1.7x faster (64 heads
  by 512 rows of 128 on M5 Max), the per-head projections of an absorbed MLA. `KQ_GATHER_ROWS=0`
  restores the previous kernel.
- `sdpa_sparse_decode` at a 512 latent, with or without `score_tail=64`, runs 2.2x to 2.8x faster on
  M5 and later GPUs (64 heads over 512 window rows, 32 heads over 2048 listed rows, M5 Max). Outputs
  differ at rounding level. `KQ_SDPA_SPARSE_NAX=0` restores the previous kernel.
- `sdpa_sparse_prefill` at a 512 latent, with or without `score_tail=64`, runs 3.2x faster on M5 and
  later GPUs (32 heads, 2048 queries, 2052 keys each, M5 Max). Outputs differ at rounding level.
  `KQ_SDPA_SPARSE_NAX=0` restores the previous kernel.
- `sdpa_prefill_window` at head dim 256 with a key head per query head runs 1.7x to 1.85x faster
  (64 heads, a 2048 or 4096 row chunk over a 512 window, M5 Max). Outputs differ at rounding level.
  `KQ_SDPA_WINDOW_CB=0` restores the previous kernel.

### Fixed
- `sdpa_sparse_prefill` no longer returns NaN when window row 0 holds a non-finite value that no
  query attends and a query has a padded or masked slot.
- `sdpa_sparse_decode` refuses an empty window with an empty pool, which read past a buffer.

## [0.5.11]

### Added
- `int8_matmul`, an int8 x int8 matmul with per-row (or per-row per K group) activation scales and
  per-channel weight scales on M5 and later GPUs, about 1.7x faster than a Q4_K `quantized_matmul`
  at 38010 rows on M5 Max with the activation quantize included; lossy. `int8_quantize_rows` makes
  its codes and scales, for activations and weights.

### Changed
- The rows LoRA epilogue of `quantized_matmul`, `quantized_matmul_qmv_bias` and `gather_qmv_kq` adds
  less time at decode widths. In `benchmarks/bench_lora_epilogue.py` on M3 Max (K 512, N 2048, 8
  gathered rows, rank 1) it adds about 4 us over the base op instead of about 68 us. Rank 1, and
  small ranks at K up to 2048, run one epilogue dispatch; `KQ_LORA_SPLIT=1` forces the split kernels.

## [0.5.10]

### Added
- `sdpa_qk8`, attention with int8 Q K^T and bfloat16 P V at head dim 128 on M5 and later GPUs, about
  1.15x MLX's attention at 37888 rows x 56 heads on M5 Max with the int8 conversion of Q and K
  included; lossy. `sdpa_qk8_inputs` quantizes Q and K for it.

## [0.5.9]

### Added
- `vsa_block_sparse`, MiniMax-H3's block-sparse video attention on M5 and later GPUs, ported from
  FastVideo. On M5 Max at sparsity 0.8, 2.7x (512x512) to 4.5x (768x768) faster than dense attention.
- `vsa_attention`, MiniMax-H3's whole video sparse attention call, with float32 routing scores.
  `vsa_block_sparse` takes `coarse` and `gate` and adds MiniMax-H3's gate term in its epilogue.

### Fixed
- Later GPU ops read the right values from `kv_append` on a cache that is not row-contiguous, such
  as a slice of a larger buffer.
- `kda_chunk` and `kda_chunk_gated` keep every token of a batch of 2 or more rows padded past 2^31
  elements.
- `quantized_matmul_lora` with `bands` keeps the band columns of rows past output element 2^31 on
  the GPU.

## [0.5.8]

### Added
- `moe_glu_gather_kq` and `moe_glu_gather_shexp_kq` take `act="swiglu_oai"` with `limit` and
  `alpha`, the clamped SwiGLU of MiniMax-M3, on every GLU codec. The shared-expert op gains `alpha`.
- `skinny_matmul` takes a `float32` x with a `float16` or `bfloat16` weight and returns `float32`.
- `moe_qf_kernels(kquant_type)` reports whether a codec's fused MoE gathers run on its own
  matrix-vector loop, where a row's routed experts give the same output at every call width.
- `seg_nax_enabled(kquant_type, k)` reports whether `gather_qmm_seg` runs its NAX kernel for a codec
  at input width k.

### Changed
- The fused MoE gathers of q2_k to q4_k, iq4_xs, iq4_nl, q4_0 to q5_1, mxfp4, nvfp4 and q2_0 run
  faster on M5 Max, except at 3 to 8 rows on mostly repeated experts; `KQ_MOE_QF=0` restores them.
- From 4 tokens, the fused MoE ops read a shared expert's weights once per call, up to 15% faster
  at 8 tokens on M5 Max; `KQ_MOE_SHEXP_DENSE=0` restores the per-token form.
- Outputs of the fused MoE ops and of some sorted MoE expert calls differ from 0.5.7 by rounding;
  `KQ_MOE_QF=0`, `KQ_MOE_SHEXP_DENSE=0` and `KQ_SWITCH_GEMM_MIN_ROWS=512` restore the 0.5.7 kernels.
- A sorted MoE expert call under 512 rows runs a median 1.4x faster on M5 Max with 8 or 32 experts
  and 1.2x with 128; `KQ_SWITCH_GEMM_MIN_ROWS=512` restores the 0.5.7 choice.
- On NAX GPUs a sorted MoE call over 384 or 512 experts starts the segment GEMM at 672 or 896 rows
  instead of 512; `KQ_SWITCH_GEMM_MIN_ROWS=512` restores 512.

### Fixed
- Sorted `gather_qmm` calls, `gather_qmm_seg` and `skinny_matmul` read a dense slice of a larger
  buffer as their weight in place instead of copying it per call, 3.7x faster at 64 rows on M5 Max.
- `kda_conv`, `hc_sinkhorn_collapse`, `hc_front_expand_collapse`, `add_rmsnorm`, `add_rmsnorm_norm`,
  `rmsnorm2_add`, `rmsnorm_multi3` and `rmsnorm_gate` read such a weight in place too.

## [0.5.7]

### Added
- `quantized_matmul` and `quantized_matmul_qmv_bias` take `lora_ids` and `lora_table` with
  stacked LoRA factors, so each row of a dense matmul adds its own adapter inside the same
  dispatch. `HAS_LORA_STACK` marks the build.
- `quantized_matmul` and `KQuantLinear` take `out_scale` for `nvfp4` weights: the per-tensor
  or per-column scale of an NVFP4 GGUF. The unscaled product never passes through float16,
  so float16 activations do not overflow.
- `gather_qmm`, `gather_qmm_seg` and `KQuantSwitchLinear` take `out_scale` for `nvfp4` experts:
  one scale for all experts, per column, per expert, or per expert and column.
- The fused MoE gathers and `quantized_matmul_multi` take the `.scale` of `nvfp4` weights,
  including an `nvfp4` shared expert's, and apply it before the bias and the GLU activation.

### Changed
- Up to 32 rows, a live LoRA adapter on `quantized_matmul`, `quantized_matmul_qmv_bias` and
  `gather_qmv_kq` forms `x @ A` beside the base matvec and reads each adapter's factors once per
  block of rows, which removes most of the adapter's cost at decode widths.
- `nvfp4` and `mxfp4` matmuls decode fp4 values without a lookup table, with the same output.
  On M5 Max, `nvfp4` matmuls of 1 to 16 rows take 8 to 10% less time.
- On M5, `nvfp4` matmuls of 2 to 8 rows take a further 12% less time, and up to half on weights
  of 2048 rows or fewer. Their outputs differ from 0.5.6 by rounding.
- One-row `nvfp4` matmuls take up to 34% less time on M5 Max on weights of up to 1536 rows, and up
  to 12% less on most wider ones, with the same output.

### Fixed
- A MoE layer whose shared expert uses another codec than its routed experts no longer prints
  a `KQ_MOE_SX_SPLIT` warning when the lever is unset.

## [0.5.6]

### Added
- `sdpa_prefill_window` runs sliding-window prefill attention on M5 and later GPUs,
  reading only the keys inside each query block's window. `starts` takes a left-padded batch.
- `expert_tile_map` and `gather_qmm_seg` take `tile_rows` (64 or 128), and `seg_tile_rows`
  picks one for a sorted MoE prefill gather.
- `gather_qmm_seg` and `KQuantSwitchLinear` take `x_rows`, the activation row each sorted row
  reads, so a sorted MoE prefill reads the activations in place instead of copying them into
  expert order.

### Changed
- On M5 and later GPUs, sorted MoE prefill gathers run 7-23% faster on `q6_k` experts and up to
  10% on `q4_k`, with the same output. `KQ_SEG_TILE_ROWS=64`, `KQ_SEG_BK128=0` and
  `KQ_SEG_GX=0` restore the old kernel.
- On M5 and later GPUs, `mxfp4` prefill matmuls and MoE gathers run on the matrix units. A
  gpt-oss 20B expert gather of a 2048-token chunk takes 3.2 to 4.2x less time.
- On GPUs without NAX, `mxfp4` matmuls of 33 to 128 rows take the split-K tile where the other
  codecs do.

### Fixed
- `quantized_matmul` raises a ValueError for a stack of more than one weight matrix with
  a 2-D `x`, where it ran only the first matrix. A stack of one runs as that matrix.
- `gather_qmm` without indices on a stack of weight matrices returns one product per matrix,
  where it returned the first matrix's product alone.

## [0.5.5]

### Added
- `KQ_GQA_NAX_SPLIT_P=1` gives head-dim-128 decode on the matrix units the error of the
  older kernel, at up to 10% more time.
- `kv_append` writes new rows into a KV cache buffer without copying the buffer,
  so a pipelined decode step no longer copies the whole cache to append one token.
- `KQ_VERIFY_NAX_Q4_1_SB=0` keeps `q4_1` on its two-block `verify_nax` kernel,
  as `KQ_VERIFY_NAX_Q4_0_SB` does for `q4_0`.
- `moe_glu_gather_shexp_kq` and `gather_qmv_mix_kq` take a shared expert k
  routed experts wide as k shared slots, so models that merge their shared
  experts (Flint) keep the fused MoE path. `shexp_glu_combo_has_kernel` and
  `shexp_mix_combo_has_kernel` take `shared_slots` (and the mix probe
  `slot_width`) and return False for a shape that does not run.
  `KQ_MOE_SHEXP_MULTI=0` declines a wider shared expert.

### Changed
- On M5 and later GPUs, `sdpa_decode_gqa` decodes one query at head dim 128 on the
  matrix units, 1.04 to 2.4x faster than before. `KQ_GQA_NAX=0` restores the old kernel.
- Without the matrix units, `sdpa_decode_gqa` stages 16 keys by default for one query
  of one row at head dim 128, which decodes 4 to 10% faster at 4 KV heads from 17k keys.
- The `q2_k`, `q4_k` and `q5_k` MoE gathers and `mv_ext` mat-vecs take 2-18% less
  time on M5 Max, with the same output. `KQ_KQUANT_WORD=0` restores the old decode.
- At one activation row, `gather_qmv_mix_kq` with a shared expert in another
  codec than the routed experts takes 2-10% less time on M5 Max: each shared row
  runs as two pieces. `KQ_MOE_SX_SPLIT=1` restores one piece.
- `q4_1` `quantized_matmul` at 4 to 8 activation rows takes less time on GPUs
  without NAX, about 1.1-1.2x faster on M3 Max: it now runs the
  register-resident `verify_mma` kernel that `q4_0` runs.
- On NAX GPUs (M5), `q4_1` `quantized_matmul` and `quantized_matmul_multi` at 2
  to 8 activation rows run the `verify_nax` kernels and follow the `q4_0`
  routing rows. These kernels and rows are not yet measured on `q4_1`.
- The score-mixed MoE down gathers on `q4_1` expert stacks at one or two rows
  and K of 2048 or more run 16 K-lanes per row, as `q4_0` does. At two rows
  on an M3 Max they take 8 to 34% less time.
- Source builds compile the Metal kernels in parallel, so `pip install` from
  source and rebuilds after a kernel edit finish sooner.
- `q8_0` `gather_qmm` at one activation row and K of 2048 or more, and `q6_k`
  from K 1024, take up to 38% less time, most at one to four entries.
  `KQ_GATHER_SPLITK=0` restores the previous kernels.
- `q6_k` matmuls with one activation row and K under 3840, and `q8_0` ones with K
  under 2048, take up to 13% less time under sustained load.
  `KQ_QMV_SPLITK_TRIM=0` restores the previous launch.
- `KQ_QMM_LOG` lines give the threadgroup size as `tg=<x>,<y>,<z>` after the
  grid.

### Removed
- Python 3.10 support. On Python 3.10, pip installs 0.5.4, the last release
  that supports it.

### Fixed
- `sdpa_decode_gqa` and `sdpa_decode_gqa_kvarn` raise a ValueError for a
  `tile_c` with no verify-width kernel at query length 2 to 4, where the
  process aborted.
- `KQ_MOE_NX=32` on the shared-expert gathers with a `q5_k` shared expert
  raises an error that names the setting, in place of a bare kernel load error.

## [0.5.4]

### Added
- `kq.load_gguf` loads the `mxfp8` lookup tables of DeepSeek-V4.1 GGUFs, which
  share ggml type 43 with `stq1_0`, and `kq.dequantize` decodes their rows.

### Fixed
- `kq.load_gguf` on a GGUF cut short inside a tensor raises an error naming the
  tensor, instead of crashing or loading bytes from past the end of the file.

## [0.5.3]

### Changed
- A residency commit or `arena_alloc` on a worker thread no longer pauses the
  other Python threads.

### Fixed
- `residency_insert` and `residency_erase` return False for an array that was
  never evaluated instead of crashing.

## [0.5.2]

### Changed
- `q8_0` `quantized_matmul` at one activation row takes less time on every GPU.
  `KQ_QMV_SPLITK=0` restores the previous kernels.
- The iq2_s fused MoE gate/up and down gathers at one activation row take less
  time on every GPU. `KQ_MOE_C32=0` restores the previous kernels.
- On M5 GPUs the iq2_s MoE gathers at one activation row take a few percent
  less time again. `KQ_MOE_NX=8` restores the earlier width.
- On M5 GPUs the iq1, iq2 and iq3 fused MoE gathers at one activation row take
  up to 19% less time, shared-expert and score-mixed gathers included.
  `KQ_MOE_C32=0` restores the previous kernels.
- On M5 GPUs `quantized_matmul` at one activation row takes up to 26% less
  time for the iq1, iq2 and iq3 codecs. `KQ_QMV_C32=0` restores the previous
  kernels.
- `nvfp4` `quantized_matmul` at one activation row takes about a third of the
  time, and from 4 to 32 rows on GPUs without NAX it runs on split-K tiles,
  about half the time at 8 rows. An `nvfp4` weight must now start on a 4-byte
  boundary, as GGUF tensors do.
- `nvfp4` runs on the NAX tensor units of M5 GPUs, for matmuls, MoE gathers
  and speculative verify, with small-batch routing tuned for M5.

## [0.5.1]

### Added
- `kq.quantized_matmul_multi` computes the products of several packed weights
  with one input, such as the q, k and v projections, in one dispatch on NAX
  GPUs (M5) at speculative-verify widths of 2 to 8 rows.

### Changed
- `kq.sdpa_fa_verify` runs its key pass on the NAX tensor-op units (M5) at head
  dims 128 and 256, so verify attention over a deep cache takes less time.
- On NAX GPUs (M5), the `verify_nax` matmul kernels of `q4_0` at a K that is a
  multiple of 256, `q8_0`, the k-quants and `iq4_*` read two steps of activations
  per load, so speculative verify at 2 to 8 rows takes less time.

## [0.5.0]

### Added
- `kq.qk_norm_rope` normalizes and rotates DiT attention q and k in one
  dispatch, about 25x faster than the unfused ops at Z-Image shapes.
- `kq.quantized_matmul_glu` computes a gated feed-forward product of two packed
  weights. On NAX GPUs (M5) a call holds one output buffer, not two or three.
- `kq.quantized_matmul_lora` adds a low-rank adapter term to a packed matmul in
  one call. On NAX GPUs (M5) the call is 0 to 11% faster than the unfused ops on
  the layer shapes of an image model, 4% at the median.
- `kq.quantized_matmul_residual` adds a residual, gated or not, to a packed
  matmul in one call. On NAX GPUs (M5) it costs what the matmul alone costs.
- `kq.conv2d_3x3` runs the 3x3 convolutions of an image VAE decoder. On NAX
  GPUs (M5) a bfloat16 call takes 0.25 to 0.34 of the time of MLX's convolution.
- `KQ_TUNE_LIVE=1` makes the NAX tile levers take effect on the next call, so
  tile A/B runs share one process. `KQ_QMM_LOG` now logs NAX tile dispatches.
- `KQ_NAX_TILE` and `KQ_QMM_TILE` pin the quantized matmul tile, and raise
  with the kernel name on a tile that is not built; `KQ_QMM_TILE` accepts
  only `64,64,2,2` for now. `kq.metallib_kernels()` lists the built kernels.
- `kq.max_threadgroup_memory()` reports the GPU's threadgroup memory limit.
- `benchmarks/bench_dit_shapes.py` and `benchmarks/bench_roofline.py` time
  matmul tiles against stock and MLX affine arms at diffusion model shapes.
- `KQ_SPLITK_CAP` caps the K slices of the NAX and ALU split-K routes at 32 or
  fewer rows by GPU core count, for A/B runs on wide ones such as a vocab head.
- `KQ_DEQUANT_ROUTE` turns the dequantize route off or forces it on any GPU,
  and `KQ_QMM_LOG` logs each call that takes it.
- `KQ_QMM_LOG` also logs the mat-vec, gather and MoE dispatches with `xa`, the
  activation's byte offset modulo 16, and each operand an op copies to align it.
- `KQ_SPLITK_F32=1` makes bfloat16 split-K matmuls, MTP verify among them,
  round once instead of once per K slice. `0` stores float16 partials again,
  which can return inf.

### Changed
- Requires mlx 0.32.3, which fixes wrong values from dequantizing a strided
  array and a crash at process exit.
- `mlx-kquant[tools]` now installs beside transformers 5.13.1 and later, as
  mlx-vlm 0.7 requires. Only 5.13.0, which cannot import mlx-lm, is excluded.
- `KQ_NAX_SWIZZLE=n` folds 2^n row tiles on the BM=64 and BM=128 NAX tiles.
  `1` now folds two row tiles, where it folded four.
- On NAX GPUs (M5), prefill and image steps of 4096 or more tokens no longer
  change matmul kernels with the token count.
- On NAX GPUs (M5), `q6_k` matmuls in prefill and image steps run 5 to 20%
  faster, with the same output.
- On NAX GPUs (M5), `q5_k` and `q3_k` matmuls in prefill and image steps run
  up to 10% faster on most shapes, with the same output.
- On NAX GPUs (M5), `q4_k` matmuls in image steps run up to 5% faster, with
  the same output.
- On NAX GPUs (M5), `q4_0`, `q4_1`, `q5_0`, `iq4_nl`, `iq3_xxs`, `iq3_s`,
  `iq2_xs` and `iq2_s` matmuls in image steps run up to 8% faster, with the
  same output.
- On NAX GPUs (M5), matmuls of 4096 or more rows at a large K, in image steps
  such as the Qwen-Image MLP down projection and in text prefill of 4096 or
  more tokens, run 1 to 8% faster on most codecs.
- On NAX GPUs (M5), output heads and `q4_0` and `q8_0` float16 matmuls at 9 to
  32 rows, as in batched decode and speculative verify, run up to 30% faster.
- On NAX GPUs (M5), batched gemma-4 decode of prompts of different lengths
  runs 1 to 2% faster. `KQ_GQA_NAX=0` restores the previous kernel.
- On M3 Max, `q3_k` to `q6_k`, `nvfp4` and `ptq1_0` matmuls from 2048 rows (`q4_k` 16384), K 3840-12288,
  N 3840-24576, run up to 12% faster, `nvfp4` 39%; other pre-M5 GPUs without NAX take the rows unmeasured.
- The bundled metallib drops the float32-activation matmul kernels, which no
  call reached, about 22 MB.

### Fixed
- `quantized_matmul`, `quantized_matmul_qmv_bias` and `gather_qmm` return
  correct values for a strided weight view that is not evaluated before the
  call, such as `w[0::2]`.
- `dequantize`, `quantize` and the bias of `quantized_matmul_qmv_bias` take a
  strided view that is not evaluated before the call, such as `w[::-1]`.
- `route_shed` returns correct slots for strided views of its indices,
  scores or slot table.
- The fused MoE ops and `moe_router_topk` take a strided activation or logits
  view that is not evaluated before the call, and raise for such a stack.
- `sdpa_prefill_block_sparse` raises for keys or values with a strided head
  dim that are not evaluated before the call, instead of reading them as dense.
- `sdpa_sparse_decode` and `sdpa_sparse_prefill` return correct values for a
  window, pool or pool scales view with a strided or reversed last dim.
- `dsa_indexer_score_decode` returns correct scores for one sequence whose
  keys are a view with a strided or reversed last dim.
- `sdpa_decode_gqa` and the cascade raise for quantized-cache scales and biases
  that differ in layout or have a strided last dim, instead of misreading them.
- The fused MoE ops with a limited activation (`silu_limit`, `swiglu_clamp`)
  return NaN for a NaN gate or up value instead of the value of the limit.
- `quantized_matmul` returns zeros for an inner dim of 0. On a CPU stream a
  weight with no rows ended the process at more than 16 rows of x.
- A float16 matmul of 128 or fewer rows split over K, MTP verify among them,
  no longer returns inf where its output is finite.
- Matmuls of 2 to 8 rows on q4_0, pq2_0, q2_0 and ptq1_0 weights, MTP verify among
  them, no longer return inf for activations past 65504, and fp16 error drops 3-5x.
- Decode and MTP verify steps on pq2_0 and q2_0 weights no longer return inf for
  bfloat16 activations past 65504.
- `KQ_MOE_HALF=1` no longer returns inf for activations of a few hundred and
  up; only activations past 65504 still do.
- Tuning levers that default on or to a per-codec rule, such as `KQ_QMV_SPLITK`
  and `KQ_MOE_DEDUP`, keep that default when set empty instead of turning off.
- After `patch_mlx_lm_load()`, `mlx_lm.utils.load_model` builds a kquant
  checkpoint with the caller's `get_model_classes` instead of the stock class.
  `mlx_kquant.loader.load` takes it too.
- float16 and bfloat16 inputs that start off a 16-byte boundary, such as a row
  slice, no longer give wrong output from matmul, norm, attention and DSA ops.

## [0.4.18]

### Fixed
- On GPUs of two dies such as M5 Ultra, `hc_front_expand_collapse` could read stale values from
  other threadgroups and give garbage GLM-5.3 decode; its handoff is now device coherent.
- Hyper-connection kernels capped below 64 threads per threadgroup raise an error instead of hanging.

## [0.4.17]

### Added
- `shexp_mix_slot_parallel` reports whether `gather_qmv_mix_kq` runs a codec
  combination on its slot-parallel kernel.

### Changed
- `dsa_topk_indices` runs faster with the same indices in the same order,
  about 4x on a row of 65,536 scores. `KQ_DSA_TOPK_CHUNKS=1` keeps a row in
  one threadgroup.
- `dsa_indexer_score_decode` with 4 heads scores 2 to 4 query rows in about
  the time of one, with the same scores. `KQ_DSA_SCORE_PAIR=0` keeps the
  previous kernel.
- `quantized_matmul` on `iq4_xs` and `iq4_nl` weights runs up to 1.4x faster
  at 3 to 8 activation rows on M5 GPUs. `KQ_VERIFY_NAX=0` keeps the previous
  routes.
- `gather_qmv_mix_kq` and `gather_qmv_mix_ns_kq` run up to 1.5x faster at
  decode and verify widths on expert stacks with a few thousand output rows.
  `KQ_MOE_MIX_FORM=dd` keeps the previous kernel from 2 rows.

### Fixed
- `load_gguf(zero_copy=True)` copied a tensor of many GiB into memory when it
  was the first tensor in its file. It now loads as a view like the rest.

## [0.4.16]

### Added
- `q2_0` codec (ggml type 42, 64-weight blocks with one fp16 scale): GGUFs
  with `Q2_0` tensors load zero-copy and run on the CPU and Metal kernels.
- `moe_glu_gather_shexp_kq` takes `shexp_up_kquant_type`, so the shared
  expert's gate and up tensors can each use their own codec.
  `shexp_glu_combo_has_kernel` and `shexp_mix_combo_has_kernel` list the
  codec combinations with a fused kernel.

### Changed
- `moe_router_topk` picks more than one expert per row faster, about a
  quarter at 10 of 512, with the same indices and scores.
- On NAX GPUs (M5), matmuls with 33 to 128 activation rows run faster, such
  as the short prompts of a structured decision. `KQ_QMM_MIDM=0` keeps the
  previous kernel.

## [0.4.15]

### Added
- `add_rmsnorm_norm`: a residual add with the norm before it and the norm
  after it in one dispatch, bit-identical to the unfused MLX ops.

### Changed
- On GPUs without NAX (M1-M4), matmuls with 33 to 128 activation rows run
  faster on narrow output widths, such as the short prompts of a structured
  decision. `KQ_QMM_MIDM=0` keeps the previous kernel.
- `q6_k` matmuls with one activation row, such as plain decode, run faster
  under sustained load. `KQ_QMV_SPLITK=0` restores the previous kernels.
- On NAX GPUs, `sdpa_decode_gqa` runs one query at head dim 512 faster, such
  as gemma-4 global-layer decode. `KQ_GQA_NAX=0` restores the previous kernel.

### Fixed
- Batched `sdpa_vector`, `sdpa_decode_gqa` and cascade calls return correct
  rows past the first when K and V are batch-major views.
- `sdpa_vector` and `sdpa_decode_gqa` raise on a K or V batch size other than
  q's instead of reading past the array.
- q8 scales and biases that are batch-major views raise at evaluation instead
  of reading another row's values.

## [0.4.14]

### Added
- `KQ_QMM_ROUTE` and `KQ_QMM_ROUTE_STRICT` probe levers and
  `benchmarks/bench_verify_routes.py`, which time every small-M route of a
  codec in one process.

### Changed
- On NAX GPUs, speculative-decode verification runs faster on `pq2_0`,
  `ptq1_0`, `q4_0`, `q8_0`, `q2_k`, `q3_k`, `q4_k`, `q5_k` and `q6_k`
  weights.
- `ptq1_0` matmuls with one activation row, such as plain decode, run faster.
- On NAX GPUs, matmuls with up to 16 activation rows that run on a NAX tile,
  such as speculative-decode verification, run faster. The same holds up to
  32 rows on the 64-row tile, which `iq2_xs`, `iq2_s`, `iq1_m` and gathered
  matmuls use.
- On NAX GPUs, matmuls with 2 to 12 activation rows, such as batched decode
  and multi-token verification, pick faster kernels on every codec, most of
  all at small output widths. `KQ_NAX_QMV` controls the new per-row route.
- On NAX GPUs, matmuls with a few activation rows run faster at inner
  dimensions such as 11008, 17408 and 18944, which split-K could not divide
  evenly into enough slices. `KQ_SPLITK_RAGGED=0` restores the equal split.
- `sdpa_fa_verify` and `sdpa_decode_gqa_cascade` run faster when the folded
  query holds 33 to 48 rows, such as Qwen3.x full attention verifying 6 to 8
  draft tokens.
- On Max and Ultra GPUs, `sdpa_fa_verify` and `sdpa_decode_gqa_cascade` run
  faster, most of all with few KV heads below about 16k keys.
- On Max and Ultra NAX GPUs, `sdpa_fa_indexed` runs faster at 3 or more
  queries, such as a sparse-attention step verifying MTP drafts.

### Fixed
- `q4_0` matmuls with 2 to 8 activation rows no longer return inf when one
  activation channel exceeds about 8000.
- GPU ops on a packed weight that starts off the 2- to 16-byte boundary its
  codec needs raise `ValueError` instead of returning wrong values or NaN.
- `load_gguf` copies a tensor that a GGUF with a small `general.alignment`
  places off its codec's boundary, so the GPU ops accept it.

## [0.4.13]

### Added
- `glu_hadamard`: a swiglu or sigmoid output gate fused with the
  `hadamard_rotate` rotation, so a folded down or output projection gets its
  input in one dispatch.

### Changed
- On GPUs without NAX (M1 to M4), `pq2_0` and `ptq1_0` at M 3 to 8 and
  `q4_0` at M 2 to 8 run on register-resident simdgroup-MMA verify kernels
  that read each weight block once for all M rows. NAX GPUs keep their
  existing routes, and `KQ_VERIFY_MMA` forces or disables the new one.
- `q4_0`, `q4_1`, `q5_0` and `q5_1` join the split-K small-M tiles on GPUs
  without NAX, with the bm8 and bm16 variants, which speeds up their M 5 to
  32 band. NAX GPUs route these codecs as before.

## [0.4.12]

### Added
- `pq2_0` and `ptq1_0`: the PrismML Ternary Bonsai codecs (ggml types 142
  and 143, 128-wide blocks with one fp16 scale; `pq2_0` four-level 2-bit,
  `ptq1_0` base-3 packed ternary) with the full decode, matmul, NAX, gather
  and MoE GLU kernel set and CPU encoders. The ids are private to the PrismML
  llama.cpp fork and may change.
- `hadamard_rotate`: the signed block Walsh-Hadamard rotation of activation
  rows that a Hadamard-folded weight expects, with an optional grouped-head
  permute of the row.

### Changed
- The M=1 mat-vec kernels loop over their output rows with a static trip
  count, which lets the compiler interleave the rows' loads. The iq, fp4 and
  stq1_0 codecs decode markedly faster; the K-quant and legacy codecs were
  already at the bandwidth floor and are unchanged.
- The `mxfp4` M=1 mat-vec reads each block with two lanes of eight bytes and
  keeps the activation in registers across its rows, in place of one weight
  per lane, so the GGUF wire tensors decode at about twice the rate.
- `gpu_core_count` reads the GPU core count from IOKit, and `KQ_GPU_CORES`
  opts the M=1 mat-vec's fine-tiling ceiling into scaling by that count, for
  parts with fewer cores than the machine the ceilings were calibrated on.


## [0.4.11]

### Fixed
- `moe_router_topk`: a row whose logits were all NaN returned expert index
  4294967295, which crashed any caller that indexed by expert id, and a row
  with fewer finite logits than `top_k` repeated an expert it had already
  picked. NaN entries now rank below every value and such a row routes its
  remaining picks to the lowest expert ids not yet taken.

## [0.4.10]

### Added
- `load_gguf(skip=...)`: named tensors load no array but still report their
  shape and codec, for a table the caller must read itself because it passes
  the device max buffer length.
- `dsa_kv_qat(block=32)` and `dsa_indexer_qat(hadamard=False)`: the
  DeepSeek-V4.1 forms of the fused QAT round-trips.
- `moe_glu_gather_shexp_kq(act="silu_limit", limit=...)`: the shared-expert
  fold with the DeepSeek-V4 clamp.
- `sdpa_sparse_decode`: attention over a window plus index-listed pool rows
  at head dims 128, 256 and 512, for the DeepSeek-V4 sparse attention step.
  With `pool_scales=` it reads the pool in its `latent_fp4_pack` form.
- `sdpa_sparse_prefill`: the prefill form of `sdpa_sparse_decode`, one
  dispatch per prompt block.
- `latent_fp4_pack` and `latent_fp4_unpack`: rows at rest as FP4 codes with
  one scale per 16 values, so a 512-wide row takes 288 bytes instead of
  1024.

### Changed
- `dsa_indexer_score_decode` runs on simdgroup matrix tiles, several times
  faster at depth with the same scores. With `cand=` it scores only the
  listed key rows.

### Fixed
- `dsa_indexer_score_decode` no longer copies a key block that is a prefix
  slice of a larger cache buffer.
- Zero-copy views for tensors no 1-D window can address, past `INT32_MAX * 8`
  bytes or lower when the row byte count divides only by 2 or 4. The window
  gains a second dimension and the tensor becomes a whole-row slice of it, so
  a large n-gram table is a view instead of a memcpy.

## [0.4.9]

### Added
- Per-row `ends` on `sdpa_decode_gqa` and `sdpa_decode_gqa_kvarn`: batched
  rows may differ in length over one capacity instead of sharing a
  right-justified watermark. The kvarn op's `tail_rows` walks each row's
  body short of its own end, the per-row form of `n_attend`, for a ragged
  fp16 tail merge.

## [0.4.8]

### Added
- Gated-delta (KDA) kernels for GLM-5.3-Flash and Kimi Linear.
  `kda_chunk` and `kda_chunk_gated` run the delta rule with a
  per-key-channel decay in 32-token chunks on tensor-op GPUs, with a
  sequential CPU path. `kda_conv` fuses the causal short conv, its silu,
  an optional per-head l2 norm and the tail state, and `rmsnorm_gate` is
  the output gate.
- `gather_mix`: the sorted-prefill MoE unsort and score-weighted sum over
  the routed slots in one dispatch.
- `hc_front_expand_collapse`: the hyper-connection front reduction and
  sinkhorn collapse as one dispatch, bit-identical to the two ops it
  replaces, which both remain.
- `sdpa_fa_indexed`: index-gathered attention over one shared K/V latent
  at head dim 512, for the absorbed-MLA sparse decode step. A NAX tile
  kernel serves tensor-op GPUs and `KQ_SDPA_IDX_NAX=0` forces the
  simdgroup kernel.
- Fused MoE decode gathers at MTP verify widths dequantize each routed
  expert once per pair of rows that select it. Outputs are bit-identical
  to the per-row kernels and `KQ_MOE_DEDUP=0` restores them.
- `KQ_MOE_HALF=1`, off by default, switches the iq2_xs, iq2_xxs and
  iq3_xxs fused MoE decode gathers to half-dot kernels. Outputs differ
  from the float kernels at half rounding level.

### Changed
- The NAX loaders for iq2_xs, iq3_xxs, iq2_s and iq3_s fold the sign into
  the grid bytes. Every NAX kernel on these codecs takes the change and
  the products stay bit-identical.
- The hyper-connection M=1 glue kernels run up to 1024 threads per
  threadgroup, capped at what the GPU reports for each pipeline, and read
  each activation row once for all four streams. The expanded stream stays
  bit-identical and the f32 reductions change summation order.
- Sorted MoE prefill on NAX GPUs runs `gather_qmm_seg` on an expert-major
  tile kernel instead of the fixed-tile leaf, whose row tiles straddle
  expert segments. `KQ_GATHER_SEG_NAX=0` restores the old routing.

## [0.4.7]

### Fixed
- `arena_alloc` maps its buffer with mmap and unmaps it on release.
  libmalloc kept a freed block of arena size mapped and dirty, so a
  decode-arena shrink or a model unload left tens of GB resident in the
  process and the kernel saw none of it as free.

## [0.4.6]

### Added
- KVarN KV-cache quantization: `kvarn_quantize` / `kvarn_dequant`
  (widths 2/3/4/5/6/8), `kvarn_rotate`, and `sdpa_decode_gqa_kvarn`, a
  fused decode kernel that attends the records in place, plus
  `sdpa_fa_verify_kvarn`, the matrix-unit verify pass (q_len 2 to 8)
  over the same records. Head dims 128, 256 and 512.
  `KVARN_RECORD_VERSION` names the record layout the kernels read.
  Method: Huawei's KVarN (arXiv:2606.03458); format and numerics follow
  beellama.cpp (MIT, see the README acknowledgements).

## [0.4.5]

### Added
- q5_k joins q6_k / q8_0 as a shared-expert codec for the fused MoE
  gathers over any expert codec (UD builds put the shared expert one tier
  below q6_k). gather_qmv_mix_kq also takes [T, S - 1] scores with the
  shared slot at an implicit weight of 1, so callers stop appending a ones
  column per layer, and its decode dispatch takes the same codec-keyed
  16-lane widening as the no-shared-expert mix.
- `dsa_indexer_score_decode` accepts 32 indexer heads and fp32 head weights
  (read as-is instead of rounded to the q/k dtype).
- moe_router_topk scoring="sigmoid": the deepseek-v3 / glm5 noaux-tc
  router (sigmoid scores, bias-steered selection, renormalized routed
  weights) in one dispatch.

### Changed
- Score-mixed MoE down gather (mix_ns) at decode widths (t <= 2, K >=
  2048) dispatches the 16-lane launch instead of the slot-parallel kernel
  for q4_k, q4_0, q5_0 and iq3_xxs: 9-25% faster per call on M5 Max
  (2-9% in a dependent chain); results differ from the previous launch by
  summation order only. Other codecs keep the slot-parallel form.
- Grid-coded IQ decode (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s,
  iq1_m) reads each grid entry as one table word and applies signs with
  vector selects instead of 8 byte loads and scalar selects; results are
  bit-identical. Ext gather threadgroups now take their simdgroup count
  from the launch, and iq2_xs dispatches 8 simdgroups (its 4 KB table
  staging amortized over 4x the rows): gate/up gathers +10% at one token
  and +47% at four tokens on M5 Max (E=288 N=2048 K=4096). KQ_MOE_SG
  forces the count.

## [0.4.4]

### Added
- The stq1_0 codec, a 1.3125 bpw structured-sparse ternary QAT quant
  from llama.cpp PR #22836 (GGML type 43; unmerged, the id may shift).
  It ships CPU decode, a bit-exact encoder, Metal ALU kernels on every
  route, fused MoE-GLU, and NAX kernels (compile-verified; M5
  calibration pending, see docs/kernels.md). On M3 Max it matches
  iq1_s at M 1-4 and from M 16, and runs 1.24-1.34x faster through the
  M 8-12 verify band.

### Changed
- load_gguf parse releases the python GIL

## [0.4.3]

### Fixed
- dsa_topk: tied scores at the admission threshold were compacted in a
  racy order, so repeated identical forwards could select different
  indexer columns. Compaction is now stable in block order and the same
  input always yields the same selection.

## [0.4.2]

### Added
- `quantized_matmul`, `quantized_matmul_qmv_bias`, `gather_qmv_kq` and
  `gather_qmv_mix_ns_kq` take optional LoRA operands (`lora_a`, `lora_b`,
  `lora_rows`; the gathers also `lora_ids` and `lora_table`) and add the
  low-rank delta inside the op on every codec and route, so a live adapter
  adds no graph ops at decode. `KQuantLinear(x, lora=...)` forwards them;
  `mlx_kquant.HAS_LORA_EPILOGUE` marks the build. Strided or lazily built
  LoRA operands (a broadcast row vector, a sliced id matrix) are densified
  at eval, so they read correctly on every route.

## [0.4.1]

### Added
- sdpa_prefill_block_sparse: block-sparse FA prefill for QSA-style block
  selection at head_dim 256. Queries fold into 4-wide windows (with the
  GQA-12 group, 48 MMA rows); each window walks only its own 4-row page
  list with per-page membership bitmasks, so a prefill chunk pays for the
  selected blocks instead of the full key axis, with no [L, S] mask
  materialized.
- sdpa_decode_gqa_paged takes tile_c: 4-row pages are instantiated at
  head_dim 256 so block-sparse attention with a 4-token selection unit
  (qwen4exp QSA) can walk its selected blocks directly, with no
  gathered K/V copy per token.
- hc_lowrank_norm / hc_lowrank_front / hc_lowrank_epilogue: fused
  low-rank hyper-connection ops for qwen4exp decode. Grouped rms norm in
  one dispatch; q8_0 down qmv, silu and the float32 inject dots in a
  second; up qmv, sigmoid gate and the stream mean in a third.
- KQ_QMM_LOG=1 logs the dispatched qmm kernel name and shape to stderr
  (routing-diagnosis lever for the ALU/NAX qmm paths).
### Changed
- The seven grid-codebook GEMM block loaders (iq1_s, iq1_m, iq2_xxs,
  iq2_xs, iq2_s, iq3_xxs, iq3_s) decode a whole 8-weight group per step:
  one grid-word load, uchar4/char4 reinterpret, vector sign fold and
  vec4 threadgroup stores replace the per-weight byte/gather/store
  chain. Bit-identical outputs. On machines with no NAX tile the GEMM
  spread across IQ codecs drops from 1.63x to about 1.07x (M3 Max,
  [12288x4096] M=512: iq2_xs -26%, iq1_m -35%, iq1_s -22%, iq2_s -18%),
  which moves iq2_s/iq2_xs prefill from behind llama.cpp to ahead of it
  at the same shape.
- iq4_xs and iq4_nl decode through a shared 256-entry byte-to-float-pair
  table (kq_iq4nl_pairs) instead of two kvalues_iq4nl gathers plus two
  int-to-float converts per quant byte; bit-identical by construction.
  Applied to the iq4_xs qmv, GEMM loader and mv_ext chunk dequant and
  the iq4_nl GEMM loader (M3 Max: iq4_xs GEMM -8.6%, now at the
  grid-codec floor; mv_ext at M=8 -34%; qmv -2%).
- iq3_s qmv derives both grid indices from one shifted qh word (-3%
  decode on M3 Max); iq1_m qmv hoists its lane-invariant scale offsets.

## [0.4.0]

### Changed
- Requires mlx 0.32.1 (was 0.31.2). This is the breaking change behind
  the major-minor bump: environments pinned to mlx 0.31.x must stay on
  mlx-kquant 0.3.x.
- The arena keeps a standalone Metal residency set. mlx 0.32 made its
  queue-attached residency set private and budgeted by set_wired_limit;
  the arena's GPU mappings now stay resident without consuming that
  budget, so streaming-mode servers can run with the wired limit at zero.
- Builds against nanobind 2.13.0 (was 2.12.0).
- Quantized matmul at 4 to 8 rows is faster on machines with no NAX tile:
  an 8-row split-K tile (one simdgroup along M, four along N) replaces the
  16-row tile there, so a speculative verify of 8 rows pays for 8 rows of
  MMA instead of 16. Measured on M3 Max at the Qwen3.8-27B projection
  shapes, 8 rows: q4_k 0.73x, q6_k 0.75-0.80x, q8_0 0.82-0.85x of the
  16-row tile. `KQ_QMM_SPLITK_BM8=0` keeps the 16-row tile.
- Every split-K codec enters the non-NAX route at a re-measured row count
  (q4_k, q6_k, q2_k, iq2_xxs at 4; q5_k, q8_0, iq4_nl, iq3_xxs, iq3_s at 5;
  q3_k 6; iq4_xs, iq2_s 8; iq2_xs 12; iq1_s, iq1_m 13). iq2_xxs, iq2_xs,
  iq1_s and iq1_m were on the environment lever only. 1-row decode is
  unchanged.

### Fixed
- sdpa_vector's float16 pass-1 partials could overflow to inf under long
  flat attention with large V outliers; they now store as float32
  (bfloat16 partials are unchanged).

## [0.3.13]

### Changed
- Quantized matmul is faster from 2 to 32 rows on machines with no NAX tile,
  which is the band a speculative-decoding verify step runs in. A 16-row
  split-K tile carries M <= 16, and each codec enters the route at its own
  measured row count. Measured on M3 Max at [17920x6656], 16 rows: q4_k
  5.6 -> 1.9 ms, iq4_nl 4.1 -> 1.5, iq3_xxs 4.2 -> 1.7, iq3_s 4.3 -> 1.8,
  iq4_xs 4.7 -> 2.6. Single-row decode keeps its own route and is unchanged.
- `KQ_QMM_SPLITK` forces or disables that route for every codec it supports.
  iq2_xxs, iq2_xs, iq1_s and iq1_m have no measured entry point, because ggml
  refuses to encode them without an importance matrix, so they stay on the
  environment lever.
- Speculative verify is faster on NAX hardware: a target forward of 8-32
  rows now costs about 1.4x a single-row forward instead of about 2x, so
  drafted tokens ride the weight read instead of paying per row. Measured
  1.40x per full forward at verify widths on a 30B q4_k model.
- The NAX split-K tile covers every codec that has NAX kernels, not just
  q6_k and q8_0. Per-call wins from the routing entry are 1.05-1.25x
  worst-shape and up to 2.5x on small-N projections, biggest for the
  grid-dequant IQ codecs.
- `KQ_QMM_SPLITK_NAX` unset now takes a measured per-codec entry M rather
  than disabling the route. Set it to 0 to disable, or to a split count to
  force the route at every width up to 32.
- The non-NAX split-K entry points are picked per device instead of from one
  table, so NAX machines running with the tile forced off get their own
  measured entries.
- `KQ_QMM_SPLITK` now takes effect when NAX is disabled by environment on
  NAX hardware. It keyed off the hardware rather than the active route, so
  that combination silently fell back to the plain tile.

### Removed
- `KQ_MV_EXT_TS` and its staged-activation kernels. Against the current
  BM=32 tile the route is 0.27-0.72x, so it loses at every width it covered.

## [0.3.12]

### Added
- `dsa_kv_qat` takes `f16_round=False`, which stops at the fp8 result and
  copies the RoPE tail through unchanged. Fuses the DeepSeek-V4 compressor
  emit-path quantization, which has no f16 cache step, into one dispatch.

### Changed
- IQ4_NL decode is faster, because each mat-vec lane now reads eight weights
  instead of one. IQ4_NL no longer trails the other 4-bit codecs.
- IQ4_XS decode is faster, because each mat-vec lane now reads a quant byte
  once and uses both nibbles instead of dropping one.
- IQ4_XS prefill is faster, because the tensor-core loader now reads the
  quant bytes with vector loads and uses both nibbles of each byte. IQ4_XS
  prefill no longer trails the other 4-bit codecs.

## [0.3.11]

### Changed
- MoE prefill gather (sorted-rhs NAX path) is 12-28% faster per call
  below ~64 rows per expert, biggest at 128-529-token chunks on top-8
  256-expert shapes (bit-identical; KQ_GATHER_RHS_NAX_BM forces the
  tile height).

## [0.3.10]

### Added
- `skinny_matmul`: x @ w.T at token widths 1..16 against small-N large-K
  nn.Linear-layout weights, 4-8x faster than the stock GEMM at widths
  2..16 (router gates, indexer projections at speculative verify widths).
- `hc_front_reduce` / `hc_front_expand_reduce` / `hc_sinkhorn_collapse` /
  `hc_expand`: fused deepseek4 hyper-connection glue for single-token
  decode; replaces ~176 python kernel launches per step with 4 native ops.
- `get_cb_caps` / `set_cb_caps`: runtime read/write of MLX's command
  buffer split caps, so a server can run coarse buffers during decode and
  fine buffers during deep prefill.

### Changed
- iq2_xxs / iq2_xs / iq2_s / iq3_s MoE gather decode is 9-12% faster per
  call (hoisted block scale, byte-indexed grids); the ext mat-vec at
  verify widths 2..8 gains 7-10% on the same codecs.
- Score-mixed MoE down gather gains a slot-parallel kernel at decode
  scale (bit-identical; KQ_MOE_SP forces either form).

## [0.3.9]

### Changed
- Grid-codec mat-vec decode is faster per call via vectorized scale and
  grid unpack (bit-exact): iq1_m 1.2-1.6x, iq2_xxs 1.2x, iq2_xs 1.4x;
  iq1_s, iq3_xxs, iq3_s small gains; iq2_s neutral.

### Added
- `arena_alloc` accepts `itemsize` 2/4/8 so >2 GiB staging slots fit int32
  shape dims.
- `residency_insert` / `residency_commit` / `residency_erase`: wire chosen
  buffers into the Metal residency set, ending per-command-buffer re-wiring
  of large host-pinned weights.

### Fixed
- Zero-copy GGUF load of tensors whose wire bytes exceed 2 GiB (e.g. the
  expert stacks of a many-hundred-expert MoE): these silently fell back to
  an eager per-tensor memcpy, exhausting memory at load on over-RAM models.

## [0.3.8]

Batched and shared-prefix decode attention: cascade, paged sparse, q8 KV
operands, routed-expert shed.

### Added
- `sdpa_decode_gqa_cascade`: fused shared-prefix batched decode; one KV
  walk serves the shared prefix for every batch row, private suffixes read
  per row. 1.6-4.2x vs per-row calls at P 14k-32k, hd128/hd256.
- Verify width (qL 1-8) on the cascade op: end-aligned causal over each
  row's private slab with full shared-prefix visibility; `lse` gains the
  qL axis.
- q8 KV operands (bits 8, group 64) on the cascade op, dequantized on the
  staged tiles in both passes; bit-exact vs the fp16 cascade on
  dequantized arrays (head_dim 512 declines).
- `sdpa_decode_gqa` optional `starts` (int32 [B]): per-batch-row key start
  offsets for left-padded batched KV caches; padded-out key chunks are
  skipped, not staged.
- `sdpa_decode_gqa` q8 KV operands (affine wire, bits 8, group 64): batched
  decode attends over quantized KV directly, dequantizing on the staged
  tile; up to 1.9x/call at depth vs dequantize-then-attend.
- `sdpa_decode_gqa_paged`: page-gather decode over per-kv-head page lists
  for top-k sparse attention, with `starts` for left-padded batch rows.
- `sdpa_fa_verify` head_dim 64/128 tiles; `return_lse` on
  `sdpa_decode_gqa` and `sdpa_fa_verify`.
- `route_shed(indices, scores, slot_table)`: GPU-side routed-expert slot
  remap plus residency shed for streamed MoE decode; non-resident experts
  are shed and reported (miss ids and scores) without a host sync.
- Env-gated small-M qmm experiment kernels (`KQ_QMM_SPLITK`,
  `KQ_QMM_SPLITK_NAX`, `KQ_MV_EXT_SB`, `KQ_MV_EXT_NX`, `KQ_MV_EXT_HD`,
  `KQ_MV_EXT_TS`): the NAX split-K path lifts the collapsed M9-16 band
  65-76%; the rest measured flat to negative on M5 and stay off by default.

## [0.3.7]

Build and publish cp314 wheel

### Added
- CPython 3.14 in the CI build/test matrix.

### Changed
- `pypa/cibuildwheel` v2.21 -> v4.1.1 in the release workflow. cp314 is only
  built by default from v3.1.0 on, so the old pin would have silently dropped
  the new `cp314-*` entry from `[tool.cibuildwheel] build`.

## [0.3.6]

### Added
- BM=32 double-buffered NAX qmm tile for the M<=32 batch-decode band, where
  the BM=64 tile wastes up to 75% of MMA issues on row padding. Rolled out
  codec by codec (q6_k, q8_0, q4_k, q5_k, q2_k/q3_k, then all 19 codecs)
  behind a measured per-codec policy; q3_k M12 +65% and q2_k M12 +110% at
  the wide decode shape.
- Name-suffixed `_db` double-buffered BM=64 qmm_t variant for the M33-64
  band, N-gated per codec (q6_k >= 16384; q8_0/q4_1/q5_1/q5_0 >= 8192):
  blanket double-buffering at BM=64 regressed M96+ and prefill, so only the
  band and the codecs that measured wins carry it.
- BM=128 qmm_t tile for M >= 193 when ceil(M/64) is even (odd ceilings add
  64 padding rows), with per-codec entry floors from a 19-codec paired ABBA
  (`benchmarks/bench_qmm_bm128_ab.py`): 193 for q6_k and the IQ grid codecs
  (+4-27%, the taller tile amortizes grid-dequant ALU over 2x rows), 449
  for the K-quants and byte-loaders that lose the padded M224 cell, 961 for
  the flat quartet. `KQ_NAX_BM128` is tri-state like `KQ_NAX_DB64`, plus a
  floor-dropping probe mode `2`.
- Flat-codec ushort loader fast paths: the q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl
  block loaders read each 32-weight block as aligned ushorts instead of 32
  single-byte device loads (q4_0 113 -> 306 GB/s at the M16 wide decode
  shape; q8_0 +15-25% at M48-128).
- Batch-decode routing levers documented in docs/kernels.md: `KQ_NAX_SMALL_BM`,
  `KQ_NAX_BM128`, `KQ_NAX_DB64`, `KQ_FORCE_QMM_MIN_M`, plus the two
  falsified-but-kept probe levers `KQ_NAX_SWIZZLE` (row-tile traversal
  swizzle; the M>64 band is per-threadgroup-bound, not DRAM-bound) and
  `KQ_MV_EXT_NR` (two-rows-per-thread mv_ext; no faster than shipped).

### Changed
- Transpose decode shapes above a per-codec crossover (M 6-9, with per-codec
  small-N/big-K floors, vocab-head N shifting q6_k to M >= 8) now route to
  the NAX qmm instead of riding the mat-vec paths to M 13; the mat-vec
  kernels decay past M~5 (q6_k M >= 9: 274-305 GB/s on qmm vs 221-254 cold).
- The q6_k/q5_k/q3_k/q2_k loaders drop their replay caches (scale/qh/pair/
  hmask), unifying each to one position-generic body; the caches only added
  register state, so the default BM=64 prefill path also speeds up (q5_k
  M2048 +13%).
- Metallib instantiation trim: `_db` variants exist only for the five
  policy-enabled codecs and the new tile macros (smallbm, db64, bm128) drop
  their float-x variants (float32 x is promoted to bf16 before the
  primitive). Release-over-release the metallib goes 80.6 MB (0.3.5) ->
  93.2 MB; the trim recovers 12.5 MB of what the new tiles would otherwise
  have added.
- Decode matmul width gate: M==2 now routes to the flat mat-vec
  (`kq_<codec>_mv_ext`) for every codec except q4_k and q8_0, where
  `verify_qmv` measures faster DRAM-cold. The K-quants and legacy codecs
  crater on the old M==2 route (q6_k 328 vs 536 GB/s cold), and mxfp4/nvfp4
  (no verify kernel) fell through to per-row qmv at half their M==1 rate
  (mv_ext is 5.6-7.1x there). M==2 is every B=2 batched decode step, not just
  draft-width-1 verify; qwen3.6-27B Q6_K B=2 decode gains ~6-12% aggregate
  tok/s end-to-end.

## [0.3.5]

### Added
- Fine-tiled qmv decode variant (`qmv_fast_fine`/`qmv_fine`, 2 output rows per
  threadgroup) for all matmul codecs, bit-exact, with per-codec dispatch-size
  defaults and a `KQ_QMV_FINE` override; recovers occupancy on mid-size decode
  matvecs (dense-llama 8B Q6_K decode ~+3% end-to-end).
- Fine-tiled MoE gather variants (2 output rows per threadgroup, 4x the
  threadgroups) for the tuned q6_k/q8_0 `gather_qmv`/`gather_qmv_mix` and the
  packed-mxfp4 `gather_qmv_bias`/`gather_qmv_mix_bias` kernels, plus the
  bias-fused q8_0 `qmv_bias` fine siblings; bit-exact, on by default for
  starved decode grids with a `KQ_GATHER_FINE` override (uniform-q6_k
  qwen3.6-35B decode ~+2.7%, gpt-oss-20b ~+1.25% end-to-end; the generic Ext
  codec-matrix equivalents measured E2E-neutral and are not instantiated).
- Tensor-op DSA indexer score GEMM: a Metal MMA (f16) path plus an i8mx
  quantized arm for the DeepSeek sparse-attention indexer, with a QAT emit
  helper (`dsa_indexer_qat_pack`) that packs pre-rotated, on-grid key rows,
  and an A/B benchmark (`benchmarks/bench_dsa_indexer_ab.py`).
- `gather_qmv_mix_bias`: packed-mxfp4 gathered down projection with the routing mix + expert bias folded in (f32 slot accumulation), replacing `gather_qmv_bias` + `(y * scores).sum(-2)` for gpt-oss

### Fixed
- `KQuantSwitchLinear` sorted-expert GEMM arm now also requires the default
  device to be the GPU, not just a present Metal backend: `expert_tile_map`/
  `gather_qmm_seg` are Metal-only, so a CPU default device (e.g.
  `KQUANT_FORCE_CPU`) correctly falls through to the per-expert loop instead
  of dispatching Metal-only ops.

## [0.3.4]

### Added
- Native-fp wire codecs `mxfp4` (GGML type 39: 17-byte blocks, e8m0 scale +
  16 two-halves nibble bytes) and `nvfp4` (type 40: 36-byte blocks, four
  ue4m3-scaled 16-value groups) as first-class kquant codecs: zero-copy GGUF
  wire bytes with scalar + NEON CPU decode/matvec, the full Metal ALU matmul
  and gather families, and the fused MoE GLU family (`moe_glu_gather_kq`,
  `gather_qmv_kq`, shexp/mix variants). Decode-only - GGUFs ship these
  tensors pre-quantized, so there is no encoder; `nvfp4` is verified at the
  kernel level against synthetic wire (no real-model artifact yet).
- `swiglu_clamp` activation + per-expert gate/up/down biases on the fused
  MoE ops (fp4 codecs only): the gpt-oss clamped SwiGLU runs as one dispatch
  per GLU and the biased down gather as another - bit-identical to the
  packed-mxfp4 `moe_glu_gather`/`gather_qmv_bias` pair on the same weights.
- `codec_has_matmul` / `codec_has_moe_glu` capability queries, so consumers
  gate GPU routing and fused installs off the registry instead of
  hard-coding codec lists.
- `KQuantSwitchLinear` sorted-GEMM prefill arm now serves biased expert
  stacks (bias applied after the segmented GEMM) - gpt-oss prefill takes
  the one-GEMM-per-expert-segment path instead of per-row gathers.
- `benchmarks/bench_native_fp_ab.py`: packed-vs-wire MoE A/B bench (decode +
  sorted-prefill units; gpt-oss/DeepSeek-V4 shapes; packed, packed-fused,
  wire, wire-fused(+bias) and CPU arms).

### Fixed
- E8M0/UE4M3 scale decode on Metal builds the float bits directly instead of
  fast-math `exp2`, which lands ulps off on some Metal compiler versions -
  keeps GPU dequant bit-exact with the CPU decoders and gguf-py on every
  toolchain, and matches MLX's own `fp8_e8m0` conversion.

## [0.3.3]

### Added
- DeepSeek-V4-Flash / GLM sparse attention, ported with modifications from
  omlx's `glm_moe_dsa` custom kernels (Apache-2.0; per-file OpenAI/Apple
  notices preserved). `dsa_sparse_attention` runs the sliding local window plus
  the indexer-selected pooled KV rows plus per-head attention sinks in one
  flash-softmax dispatch (f32 accumulation); the lightning indexer is
  `dsa_indexer_scores` (prefill GEMM), `dsa_indexer_score_decode` (fused
  decode-width scores), and `dsa_topk_indices` (2-pass radix arg-select). All
  accept `qL >= 1`, so decode, MTP verify (`qL = 2`), and prefill share them.
- `dsa_kv_qat` and `dsa_indexer_qat`: fused DeepSeek-V4 quantization-aware
  round-trips - per-64-block FP8-E4M3FN on the main-attention KV, and a 128-wide
  Hadamard transform then per-32-block FP4-E2M1 on the indexer activations -
  each bit-identical to the equivalent MLX graph.
- `silu_limit` activation for the fused K-quant MoE GLU gather: the clamped
  SwiGLU `silu(min(g, limit)) * clip(u, -limit, limit)` that DeepSeek-V4's
  `LimitedSwiGLU` needs, passed as a constant-buffer limit (dead-arg-stripped
  for the existing silu/gelu paths, so their kernels are unchanged).
- `moe_router_topk` gains `sqrtsoftplus` scoring (`sqrt(softplus(x))`),
  score-plus-bias ranked selection, and an optional per-expert routed scale -
  DeepSeek-V4 routing in one dispatch.
- `gather_qmm_seg` + `expert_tile_map`: expert-sorted MoE prefill as one GEMM
  per expert segment instead of per-row gathers, with the 64-row tile map built
  on the GPU from the sorted routing indices (no host sync). `KQuantSwitchLinear`
  takes this arm on large prefill batches, gated by `KQ_SWITCH_GEMM_MIN_ROWS`
  (default `512`). `nax_gather_enabled` reports whether the sorted-gather NAX
  leaf is reachable, so the arm defers to it on tensor-unit GPUs.
- `docs/kernels.md`: a capability-grouped reference for the fused and
  architecture-specific kernels beyond the four core codec ops.
- `sdpa_fa_verify` head_dim 512: 256-thread d-split kernel (gemma-4
  global-attention verify/decode, folds to 32 rows) + vectorized K/V staging.
- `sdpa_fa_verify` now takes a 64-row query tile (up from 32), so a GQA-16
  fold at `q_len` 4 stays on the matrix units instead of falling to the
  stock materialized path. `q_len` 1 is also accepted now, routing plain
  GQA decode through the same kernel.
- Non-NAX `gather_qmm_rhs`: steel simdgroup-mma GEMM for the sorted-rhs
  (SwitchGLU prefill) gather leaf on GPUs without tensor units, all 19
  codecs. Walks each row tile's per-expert segments and runs one full-K
  matmul per segment, so the sorted batch no longer decomposes into
  per-row `gather_qmv` calls. The row tile height adapts to the batch's
  rows-per-expert (BM 16/32/64 at M/E thresholds 40/384): every segment pays a
  full-tile mma pass, so a tile much taller than a segment wastes most of every
  matmul. This is a large speedup on MoE prefill shapes at big batches, and more
  at mid sizes where the adaptive tile kicks in.
  `KQ_DISABLE_GATHER_RHS_ALU=1` forces the old per-row path;
  `KQ_GATHER_RHS_BM` pins the tile height (retuning lever). On NAX machines
  the NAX leaf still takes precedence; the new kernel serves the cases NAX
  refuses (older macOS, `K % 64 != 0`, `KQ_DISABLE_NAX=1`).

### Changed
- iq2_xxs / iq3_xxs Ext MoE gathers stage their dequant LUTs in threadgroup
  memory, shared across the gather's lanes.
- q2_k / q3_k decode `qmm_t` weight loaders re-read each K-tile statelessly
  instead of carrying a deep decoded-register cache; q6_k keeps its shallow
  cache (its two-stream nibble decode is heavy enough that re-reading is
  slower).
- `KQuantMultiLinear` memoizes its gather index arrays across calls, so a decode
  loop reuses one constant pair instead of rebuilding the arange/broadcast graph
  every layer.

### Fixed
- `sdpa_fa_verify` read a lazily-strided query as packed: it trusted the
  query layout at graph-build time, so a non-contiguous q tile was streamed
  at the wrong stride. Layout is now checked at eval time.
- The sorted-rhs gather leaf mis-walked expert strides on the FIRST
  evaluation of a lazily-sliced weight stack (e.g. a fresh `w[:, :n]` view):
  the op trusted `w.flags().row_contiguous` at graph-build time, but flags of
  an unevaluated array are meaningless, so the compaction copy was skipped
  and the stride-less kernel read experts at the packed stride. Affected the
  NAX leaf too. The op now always inserts the `Contiguous` node when the rhs
  leaf is reachable (zero-copy at eval when already packed) and eval_gpu
  additionally gates on `w.flags().row_contiguous`.

## [0.3.2]

### Added
- `sdpa_fa_verify`: simdgroup-matrix speculative-verify attention for a
  GQA-folded query tile (G*q_len <= 32 rows, q_len 2..8, head_dim 256).
  Streams each contiguous KV split once through threadgroup-staged K/V tiles
  with S = Q@K^T and O += P@V on the matrix units, float32 accumulators, and a
  per-row offset-causal online softmax; reuses the `sdpa_decode_gqa`
  split-merge pass.
- `verify_zero_copy_views(items, no_alias=[])` and `zero_copy_view_count()`:
  post-load integrity check that arrays backed by a GGUF mapping still carry
  their wire dtype (integer reinterprets allowed) and that `no_alias` names
  own their buffers. Catches buffer donation into the file mapping: a donated
  dtype-changing copy leaves an array typed X over wire bytes typed Y, and
  the write is dropped on read-only maps. Metadata-only, O(#tensors).

### Changed
- `load_gguf` zero-copy mappings are now read-only shared (`PROT_READ` +
  `MAP_SHARED`) instead of writable private. Private mappings made the GPU
  write-fault every wired page, lazily copying the whole file into anonymous
  memory that can only be compressed, never dropped (a hidden full-model RAM
  copy on top of the page cache carrying the same bytes); read-only shared
  pages are wired in place and stay clean, evictable file cache.
  `KQ_GGUF_MMAP=private_rw` restores the old mode; `private_ro` is a
  diagnostic quadrant.

## [0.3.0]

### Added
- Fused MoE gather kernels: for quantized experts: `moe_glu_gather_kq` /
  `gather_qmv_kq` cover all 19 GGUF codecs (K-quant, legacy, IQ) plus
  mixed-codec shared experts; `moe_glu_gather` / `gather_qmv_bias` cover mxfp4.
  Each fuses the expert gather, dequant mat-vec, and GLU activation into one
  dispatch. Wide K-lane (NX=16/32) variants engage automatically for
  decode-scale two-stream GLU gathers.
- Fused MoE router: (`moe_router_topk`): softmax + top-k + weight norm +
  shared-gate sigmoid in one dispatch; no-shexp routing-mix gather and
  per-expert-scale support; q8_0 odd-K fallback.
- `sdpa_decode_gqa`: tile-staged GQA decode SDPA kernel (head_dim
  64/128/256/512, GQA factor 2..16, attention sinks folded into the merge
  pass), with pair variants accepting verify widths (q_len 2..4, subject to
  gqa_factor * q_len <= 32).
- Fused residual/rmsnorm glue ops (`add_rmsnorm`, `rmsnorm_multi3`,
  `rmsnorm2_add`) with register-cached 4-wide reads, row-sized threadgroups,
  and scalar CPU eval paths.

### Changed
- `KQuantEmbedding` output dtype defaults to bf16 (was f16).
- q8_0 decode `qmv`/`qmv_fast` fuse the bias add.

## [0.2.1]

### Added
- **Verify mat-vec kernels (`mul_mv_ext` port)** for speculative-decode verify
  and batched MTP. Flat-with-M kernels ported from ggml's `mul_mv_ext` for all
  K-quant, legacy, and IQ codecs via a shared `kq_mv_ext_impl` template. Gated
  at M>=3 for non-IQ codecs (verify_qmv wins at M<=2) and all-M for IQ. Extends
  to M=12 for batch MTP verify.
- **Compiled vector SDPA kernel (`kq.sdpa_vector`)** for head_dim 256 and 512
  with GQA and strided KV support.
- **Synthetic all-codec matmul test** (`test_matmul_synth.py`) - GGUF-free
  quantized-matmul validation across all codecs.

## [0.2.0]

### Added
- IQ codecs are now full-featured alongside the K-quant/legacy codecs. All nine
  (`iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_xxs, iq2_xs, iq2_s, iq1_s, iq1_m`) gained:
  - **NAX (tensor-core) matmul** for prefill, matching the K-quant kernels
    (decode `qmv` unchanged).
  - **`quantize` (encode)** — a scalar CPU port of ggml's `quantize_row_iq*`
    quantizers (grid search + inverse-index neighbour tables), so `kq.quantize`,
    the `convert` driver, and the `mlx-kquant quantize` CLI now produce every IQ
    codec. IQ encode is CPU-only (ggml has no GPU IQ quantizer) and is routed to
    a CPU stream internally. `iq2_xxs`, `iq2_xs`, and `iq1_s` require an
    importance matrix (mirroring ggml) and reject a missing one.

## [0.1.2]

### Fixed
- `mlx-kquant lora`/`chat` require `--model` and no longer fall back to an mlx-lm
  default model, potentially fetched from hf hub.
- expanded cli help

## [0.1.1]

Docs: PyPI install instructions, no code changes

## [0.1.0]

First public release. A C++/Metal extension for a stock `mlx==0.31.2` wheel that
adds the K-quant superblock and per-block integer codecs as native MLX ops
(`kq.dequantize` / `quantized_matmul` / `gather_qmm` / `quantize`), with Metal and
portable CPU paths for all ten codecs. On top of the ops, the `mlx-kquant` CLI
quantizes an HF / mlx-lm model into a K-quant MLX safetensors checkpoint and runs,
chats with, LoRA-fine-tunes, and fuses it, with importance-matrix calibration and
per-tensor recipe inspection. A loader runs those checkpoints on stock mlx-lm.

### Notes
- `requires-python >= 3.10` (mlx 0.31.2 ships no cp39 wheel).
- The GPU path is macOS 26 (Tahoe) or later on Apple Silicon (Metal); the NAX
  matmul kernel needs the Metal 4 SDK (`MetalPerformancePrimitives`). Linux is
  supported CPU-only - build against `mlx[cpu]==0.31.2`; model forwards there also
  need `MLX_DISABLE_COMPILE=1` (an upstream MLX CPU-JIT limitation under GCC, not
  mlx-kquant).

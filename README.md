# mlx-kquant

[![ci](https://github.com/asher/mlx-kquant/actions/workflows/ci.yml/badge.svg)](https://github.com/asher/mlx-kquant/actions/workflows/ci.yml)

Bring **K-quant precision to [MLX](https://github.com/ml-explore/mlx)** on Apple Silicon: a C++/Metal
**extension** for a stock `mlx` wheel that adds the K-quant superblock and per-block integer codecs
as native MLX ops, plus a toolchain that quantizes a model into a **K-quant MLX safetensors
checkpoint** and runs, LoRA-trains, and fuses it.

Two layers:

- **Ops** (C++/Metal) - a `kq.*` namespace (`dequantize`, `quantized_matmul`, `gather_qmm`,
  `quantize`) backed by Metal kernels compiled to a `.metallib` at build time (no runtime JIT). All
  ten K-quant/legacy codecs: `q2_k, q3_k, q4_k, q5_k, q6_k` and `q4_0, q4_1, q5_0, q5_1, q8_0`, plus
  nine IQ codecs
  (`iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_xxs, iq2_xs, iq2_s, iq1_s, iq1_m`), plus the QAT
  structured-sparse ternary codec `stq1_0` and the two PrismML Ternary Bonsai codecs `pq2_0, ptq1_0`
  (ggml types 142 and 143, private to the PrismML llama.cpp fork, so the ids may change), plus the
  four-level 2-bit codec `q2_0` - all
  twenty-three decode, matmul (incl. tensor-core prefill), and encode (IQ, stq1_0, Prism and q2_0
  encode is CPU-only) - plus the native-fp wire
  codecs `mxfp4, nvfp4` (decode, CPU NEON + Metal matmul incl. tensor-core prefill, and the fused
  MoE family incl. biased gpt-oss experts; no encoder - GGUFs ship these tensors pre-quantized) -
  plus `mxfp8`, a
  gather-only codec for lookup tables (CPU and Metal dequantize of gathered rows, no matmul; see
  [GGML type 43](#ggml-type-43)). On top of these four core
  ops the namespace also carries fused decode/prefill kernels (MoE GLU and router, attention, norm
  fusions) and a set of DeepSeek/GLM sparse-attention kernels - see
  [docs/kernels.md](docs/kernels.md).
- **Tooling** (Python) - `mlx-kquant quantize / run / chat / lora / fuse` (plus `verify`, `inspect`,
  `calibrate-imatrix`) and a `loader` that create and run K-quant checkpoints in **MLX-native
  safetensors** format, plus `python -m mlx_kquant.convert_int8` (requires `[tools]`, or `gguf`
  and `numpy`) to convert GGUFs into zero-copy planar INT8 (`GGML_TYPE_I8` + `.qscale`) files;
  see [docs/kernels.md](docs/kernels.md).

## Why

K-quants have roughly half the divergence vs. affine quants at the same bitrate (as measured by KLD).

| Model | Budget | MLX affine | K-quant | Divergence cut |
|-------|--------|------------|---------|---------------:|
| Qwen3.6-27B | 4-bit | 0.0577 @ 4.69 bpw | Q4_K_M 0.0208 @ 4.88 bpw | 2.8× |
| Qwen3.6-27B | 5-bit | 0.0214 @ 5.68 bpw | Q5_K_M 0.0096 @ 5.73 bpw | 2.2× |
| gemma-4-E2B | 4-bit | 1.2254 @ 5.76 bpw | Q4_K_M 0.6657 @ 5.77 bpw | 1.8× |
| gemma-4-E2B | 5-bit | 0.4979 @ 6.67 bpw | Q5_K_XL 0.2316 @ 6.67 bpw | 2.2× |

mlx-kquant brings them to the MLX ecosystem with tuned Metal kernels. Quantize an MLX safetensors model
to a uniform- or mixed-precision K-quant checkpoint, then load, generate, LoRA-train, and fuse it
on a stock `mlx` wheel.

## Install

**macOS 26.2 (Tahoe) or later on Apple Silicon.** Prebuilt wheels (CPython 3.11-3.14):

```sh
pip install mlx-kquant            # the K-quant ops + precompiled metallib
pip install "mlx-kquant[tools]"   # the CLI (quantize / run / chat / lora / fuse)
```

Either pulls the ABI-matched `mlx==0.32.5` automatically.

**From source** (or to develop) needs the Metal toolchain (`xcrun metal`); the metallib compiles at
install time, no runtime JIT:

```sh
git clone https://github.com/asher/mlx-kquant && cd mlx-kquant
pip install "mlx==0.32.5"         # pinned, ABI-matched stock wheel (pulls the Metal backend)
pip install -e ".[tools]"         # builds _ext + mlx_kquant.metallib; adds mlx-lm for the CLI
```

**Linux (CPU-only)** also builds, with no Metal toolchain. The ops run on their portable `eval_cpu`
paths and no metallib is produced. (The tuned matmul/gather are Apple-Silicon-targeted: arm64 Linux
picks up the NEON int8 GEMV when the CPU has dot-product, but the Accelerate GEMM is Apple-only, and
x86_64 stays on the scalar/threaded path.) The base `mlx` wheel ships no backend on Linux, so
install the CPU one explicitly:

```sh
pip install "mlx[cpu]==0.32.5"   # base frontend + libmlx CPU backend
pip install -e . --no-build-isolation
```

CPU is for portability and CI, not throughput. Running a full model forward on Linux also needs
`MLX_DISABLE_COMPILE=1`, see [Limitations](#limitations).

Smoke-test the toolchain:

```python
import mlx_kquant as kq
kq.codecs()          # -> ['q2_k', 'q3_k', ..., 'q8_0']
kq.metallib_loads()  # -> True  (the bundled metallib opened on the Metal device)
```

> The extension links `libmlx` and its kernels `#include` MLX's steel-GEMM headers, so it is bound to
> an exact MLX ABI **and** header API. The pin is intentionally `==`, never `>=`; moving to a newer
> `mlx` may require updating the bundled headers and recompiling. See [Version pinning](#version-pinning).

## Quickstart

Quantize a checkpoint and run it, load it through mlx-lm, fine-tune it with LoRA, or build directly on
the `kq.*` ops.

### Create and run a checkpoint

The CLI (the `[tools]` extra adds `mlx-lm`) quantizes an HF / `mlx-lm` model into a K-quant **MLX
safetensors** checkpoint and runs it:

```sh
pip install "mlx-kquant[tools]"
mlx-kquant quantize --model Qwen/Qwen3-0.6B --preset q4_k_m --mlx-path qwen3-q4
mlx-kquant run --model qwen3-q4 --prompt "Explain entropy in one sentence."
mlx-kquant chat --model qwen3-q4 --temp 0.7      # interactive REPL (mlx-lm chat)
```

`run` takes the usual sampling knobs (`--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`,
`--repetition-penalty`, `--presence-penalty`, `--frequency-penalty`) and chat-template controls
(`--system-prompt`, `--no-chat-template`, `--chat-template-config` for template kwargs such as
`'{"enable_thinking": false}'`). The `chat` REPL has a line-editable prompt with persistent
history (`--no-history` or in-chat `/history off|on|clear` to control it) and in-chat sampling
control (`/temp`, `/top-p`, `/top-k`, `/min-p`, `/max-tokens`, and the three penalties;
`/sampling` shows current values); `/load <file>` prefills the next prompt from a text file for
editing; `/clear` resets the conversation and wipes the screen; Tab completes `/commands` and
paths; Ctrl-C cancels the in-flight reply (at an idle
prompt it exits, as does Ctrl-D). `--max-kv-size` bounds the KV cache for long sessions (a rotating
window, set at start).

The result is a standard MLX checkpoint (`config.json` + sharded safetensors, weights as K-quant wire
bytes). Load it in code with the bundled loader:

```python
import mlx.core as mx
from mlx_kquant.loader import load

model, config = load("qwen3-q4")          # KQuant* layers swapped in, on a stock mlx-lm model
mx.eval(model(mx.array([[1, 2, 3]])))
```

`mlx-kquant lora` (train an adapter) and `mlx-kquant fuse` (merge it back) round out the toolchain -
see [LoRA fine-tuning](#lora-fine-tuning). Run `mlx-kquant --help` for every subcommand.

### Using with mlx-lm

In-process, a kquant checkpoint also loads through **stock mlx-lm**: one idempotent call installs the
load shim, and from then on `mlx_lm.load` / `mlx_lm.generate` (and anything built on
`mlx_lm.utils.load_model`, e.g. an eval harness or your own serving loop) open a kquant checkpoint
transparently:

```python
from mlx_kquant.mlx_lm_patch import patch_mlx_lm_load
patch_mlx_lm_load()                 # process-wide, idempotent; call once before mlx_lm.load

from mlx_lm import load, generate
model, tokenizer = load("qwen3-q4")
print(generate(model, tokenizer, "Explain entropy.", max_tokens=64))
```

This is the load-only shim for inference / eval / serving; `patch_mlx_lm_lora()`
([below](#lora-fine-tuning)) adds the train/merge shims on top. The bundled `mlx_kquant.loader.load`
(above) is the standalone path when you don't need the rest of mlx-lm.

### LoRA fine-tuning

A kquant checkpoint is a frozen base you can adapt with LoRA. Attach an adapter for inference, train
one (the matmul/gather ops define a gradient-through-the-base `vjp`, so the adapter is differentiable
while the quantized weights stay frozen), and merge it back with `mlx-kquant fuse` (re-encode to
kquant, or `--dequantize` to float). One call wires it into stock mlx-lm:

```python
from mlx_kquant.mlx_lm_patch import patch_mlx_lm_lora
patch_mlx_lm_lora()   # before building LoRA layers / loading adapters; idempotent
```

See **[docs/lora.md](https://github.com/asher/mlx-kquant/blob/main/docs/lora.md)** for attach / train / merge workflows. (DoRA on a kquant base is
not supported - use LoRA.)

### Using K-quant ops directly

Under the toolchain, the four `kq.*` ops operate on raw K-quant wire bytes. K-quant scales live
*inside* the packed bytes, so the `scales` argument is a vestigial placeholder (the API keeps it for
shape symmetry with MLX's affine quant); `kq.quantize` returns one for you.

```python
import mlx.core as mx
import mlx_kquant as kq

N, K = 256, 512                       # q4_k: K must be a multiple of 256
w = mx.random.normal((N, K))

# encode float -> K-quant wire bytes (CPU or Metal); optional imatrix steers the encoder
wq, scales = kq.quantize(w, "q4_k")           # wq: uint8 [N, bytes_per_row]

# dequantize back to float
deq = kq.dequantize(wq, scales, "q4_k")       # float16 [N, K]

# quantized matmul: x @ dequant(w).T   (transpose=True => w is [N, K])
x = mx.random.normal((8, K))
y = kq.quantized_matmul(x, wq, scales, "q4_k", transpose=True)   # [8, N]
```

Mixture-of-experts (gathered) matmul:

```python
E, N, K = 128, 704, 2816
we = mx.random.normal((E, N, K))
weq, sc = kq.quantize(we, "q4_k")             # per-expert wire bytes
x = mx.random.normal((1, 8, K))               # (tokens, top_k, K)
idx = mx.array([[0, 5, 9, 17, 33, 41, 88, 120]], dtype=mx.uint32)
out = kq.gather_qmm(x, weq, sc, "q4_k", rhs_indices=idx, transpose=True)
```

Ready-made modules that store the wire bytes and dispatch the matching `kq.*` op ship in
`mlx_kquant.nn`:

```python
from mlx_kquant.nn import KQuantLinear, KQuantEmbedding, KQuantSwitchLinear

x = mx.random.normal((8, 512))   # a (tokens, in_dims) activation batch
lin = KQuantLinear(in_dims=512, out_dims=256, bias=False, codec="q4_k")
lin.weight = wq                  # the uint8 wire bytes from kq.quantize, above
lin.scales = scales              # [1] placeholder (scales live in the bytes)
y = lin(x)                       # kq.quantized_matmul under the hood
```

`KQuantEmbedding` (with a tied-`as_linear`), the `gather_qmm`-backed `KQuantSwitchLinear` for MoE
experts, and `KQuantMultiLinear` (absorbed-MLA) are exported alongside it. To swap the quantizable
leaves of a whole constructed mlx-lm model in one call, use
`mlx_kquant.nn.install_kquant_modules(model, {"<path>.weight": "q4_k", ...})`.

The `[tools]` layer is itself a worked reference for wiring `kq.*` into the MLX ecosystem: the loader,
encoder, layer modules, and the mlx-lm monkeypatch are all small and self-contained. See
**[docs/integration.md](https://github.com/asher/mlx-kquant/blob/main/docs/integration.md)** if you're building on the ops.

## Performance

The Metal kernels use a single-pass NAX matmul and matrix-contiguity handling for fused MoE expert
weights. Measured on an M5 Max (128 GB):

| Model | Codec | Decode (tok/s) | Prefill pp512 (tok/s) |
|-------|-------|---------------:|----------------------:|
| gemma-4-26B-A4B-it (MoE) | q4_k_xl | ~111 | ~2330 |
| Qwen3.5-9B (dense)       | q5_k_xl | ~83  | ~2396 |

Transposed matmuls with a small row count (the speculative-decode verify regime) automatically route
through a weight-read-amortizing `verify_qmv` kernel; `KQ_DISABLE_VERIFY_QMV=1` forces the plain
per-row `qmv` path (see [Environment variables](#environment-variables)). Sorted MoE prefill batches
(`sorted_indices=True`) route to a per-expert-segment GEMM on all GPUs instead of decomposing into
per-row gathers: `KQuantSwitchLinear` takes the expert-major `gather_qmm_seg` walk (a NAX tile
kernel where tensor units are available, steel simdgroup-mma elsewhere), and a bare
`gather_qmm` call takes the fixed-tile `gather_qmm_rhs` kernels.

## How it works

- **Own ops.** Four `Primitive` subclasses (`KQuantDequantize`, `KQuantMatmul`, `KQuantGatherQMM`,
  `KQuantQuantize`) and their op functions live entirely in the extension.
- **Precompiled metallib on stock headers.** The `kq_*` kernels are compiled against the stock
  wheel's steel-GEMM headers into `mlx_kquant.metallib` at build time; host dispatch resolves them
  through MLX's exported `Device::get_kernel`. No JIT, no steel host structs.
- **Codec registry** derives `group_size`/`bits` from the codec name, so callers pass only
  `kquant_type`.
- **CPU and GPU execution.** The decode ops (`dequantize` / `quantized_matmul` / `gather_qmm`) run on
  either stream for all twenty-three codecs; `quantize` (encode) covers the ten K-quant/legacy codecs
  on either stream and the nine IQ codecs plus `stq1_0`, `pq2_0`, `ptq1_0` and `q2_0` CPU-only (ggml has no
  GPU quantizer for these), so the full
  quantize/decode pipeline (and the op tests) runs in CI without a GPU. The per-block `dequantize` is
  a scalar, bit-exact (per-codec, vs the `gguf.quants` reference quantizer) decoder. The CPU **matmul**
  and **gather** are tuned for Apple Silicon: a shared worker pool over output rows, NEON int8
  dot-product GEMV for the small-M (decode) shape, and an Accelerate (AMX/SME) GEMM for the large-M
  (prefill) shape. The NEON path quantizes activations to int8 (lossy, as ggml does), so its matmul
  matches at tolerance, not bit-exactly; `KQ_CPU_NEON=0` forces the scalar path for exact parity.

## Environment variables

All optional; the defaults are right for normal use.

- `KQ_CPU_THREADS` - worker-pool size for the CPU ops (default: hardware concurrency; `1` runs them
  inline). `KQ_CPU_SPIN_US` sets a spin-before-park window for the pool (default `0` = park).
- `KQ_CPU_NEON=0` - disable the arm64 NEON int8 GEMV kernels and run the scalar decode-then-dot
  matmul, which is bit-exact (the NEON path is tolerance-level; see [How it works](#how-it-works)).
- `KQ_GPU_CORES` - the GPU core count the decode and verify launches size their grids by (default:
  the IOKit count, `kq.gpu_core_count()`, 0 in a virtual machine). The launch shapes were tuned on a
  40-core GPU: past 40 cores the fill targets follow the count, and at 40 or fewer, or an unknown
  count, they keep the tuned values. The per-codec ceiling on N below which the single-row mat-vec
  takes the fine tiling scales by cores/40 past 40 cores; on a GPU of 40 or fewer it scales only
  when this is set. Read live per call. `kq.qmv_fine_max_n(codec)` reports the ceiling in effect.
  `q6_k` takes the fine tiling only where its split-K mat-vec does not run
  ([kernels.md](docs/kernels.md#quantized-matmul-and-moe-gather-fusions)).
- `KQ_DISABLE_VERIFY_QMV=1` - on Metal, force the plain per-row `qmv` path instead of the
  weight-read-amortizing `verify_qmv` kernel. An A/B debugging lever, not a tuning knob.
- `KQ_DISABLE_GATHER_RHS_ALU=1` - on Metal without NAX, force sorted MoE prefill back to the
  per-row gather path instead of the segment-walking `gather_qmm_rhs` GEMM. A/B lever.
- `KQ_GATHER_RHS_BM` - pin the `gather_qmm_rhs` row tile height (`16`/`32`/`64`) instead of the
  rows-per-expert-adaptive choice. Retuning lever for other GPU generations.
- `KQ_SWITCH_GEMM_MIN_ROWS` - minimum routed rows before `KQuantSwitchLinear` takes the sorted
  per-expert GEMM arm on a prefill batch. Unset, the arm starts at 1.75 rows per expert where
  `gather_qmm_seg` runs its NAX kernel and at `512` rows elsewhere; set, it replaces both (`0`
  disables the arm and keeps the plain gather). Read per call.
- `KQ_GATHER_SEG_NAX=0` - on NAX GPUs, send `KQuantSwitchLinear`'s sorted prefill arm to the
  fixed-tile `gather_qmm_rhs_nax` leaf instead of the expert-major `gather_qmm_seg` walk, from 4
  rows per expert where `gather_qmm` takes that leaf. Read per call. A/B lever.
- `KQ_DISABLE_GATHER_SEG_NAX` - when set, to any value, run `gather_qmm_seg` on its steel
  simdgroup-mma kernel even where the NAX tile kernel is available. Read once per process.
  A/B lever.
- `KQ_SEG_TILE_ROWS=64|128` - pin the tile height `seg_tile_rows` returns, and so the one
  `KQuantSwitchLinear` uses. Read per call. A/B lever.
- `KQ_SEG_BK128=0|1` - K tile of the NAX `gather_qmm_seg` kernel: `1` takes 128 for every codec
  with the kernel, `0` keeps 64. Unset takes 128 for `q3_k` to `q6_k`. Read per call. A/B lever.
- `KQ_SEG_GX` - row tiles per grid-x group of the NAX `gather_qmm_seg` kernel (default `32`; `0`
  lays the grid out by column, then tile). Read per call. A/B lever.
- `KQ_SEG_DR` - the most rows (default `16`, at most `32`, `0` off) at which a 64-row tile of
  `moe_store_seg` or `moe_store_seg_pair` on q5_0, iq4_nl or iq4_xs decodes its weights straight
  into the tensor-op operands instead of a threadgroup slab. Outputs are bit-identical either way.
  Read per call. A/B lever.
- `KQ_SEG_COL_ROWS=1..4` - run wide store tiles of at most that many rows on a per-column path
  (q5_0, iq4_nl, iq3_xxs, iq4_xs). Outputs differ at rounding level. Read per call. A/B lever.
- `KQ_QMM_MULTI_ROWS=0` - run `quantized_matmul_multi` at prefill rows as a dispatch per weight
  instead of one grid. Read once per process. A/B lever.
- `KQ_NAX_BM128_MIN_TPC` - the fewest threadgroups a GPU core the 128-row NAX tile's grid needs
  before `quantized_matmul` takes it (default `3`, `0` no floor). Read once per process. A/B lever.
- `KQ_NAX_BM32_FILL` - the widest 64-row NAX tile grid, in threadgroups, that `quantized_matmul`
  runs on 32-row tiles from 129 rows (`0` never, as with `KQ_NAX_SMALL_BM=0`). Unset: q8_0 on
  GPUs past 40 cores, up to half a threadgroup a core. Outputs are bit-identical either way. Read
  once per process. A/B lever.
- `KQ_MOE_DEDUP=0` - on Metal, run the fused MoE gathers at verify widths (2 to 8 rows per
  step) as one dispatch per (row, expert) pair instead of the default dedupe kernels, which
  dequantize an expert once per pair of rows that select it (2 to 4 rows for a codec whose
  grouped gathers run, `KQ_MOE_GROUP`). Read per call. Outputs are bit-identical either way;
  `KQ_MOE_HALF=1` keeps its own kernels at every width. A/B lever.
- `KQ_MOE_QF=0` - on Metal, run the fused MoE gathers of q2_k, q3_k, q4_k, iq4_xs, q4_0, q4_1,
  q5_0, q5_1, iq4_nl, mxfp4, nvfp4 and q2_0 on the generic kernels instead of the kernels built
  on each codec's matrix-vector loop, which give each row's routed experts the same output at
  every call width. A forced `KQ_MOE_NX` also keeps the generic kernels, and a forced `KQ_MOE_SG`
  does not apply to the qf kernels. Read live once set. A/B lever.
- `KQ_MOE_SHEXP_DENSE=<t>` - on Metal, the fewest tokens (default 4 on GPUs of 40 cores or fewer)
  at which `moe_glu_gather_shexp_kq` and `gather_qmv_mix_kq` compute a quantized shared expert with
  `quantized_matmul_multi`, reading its weights once per call. `0` keeps it in the fused kernels at
  every width. The GLU takes this route when the shared gate and up use one codec that is the
  routed codec, q5_k, q6_k or q8_0, and the mix takes it when it has one shared slot or no scores
  for its shared slots. Half-float (`bf16`, `f16`) shared experts stay fused. Unset on GPUs of 40
  cores or fewer, the route stands down from 7 rows where the grouped gather runs and wherever the
  tiled down runs. Unset on GPUs with more than 40 cores, the fused kernels keep the shared expert
  below 7 rows and the dense route runs from 7 rows (from 8 rows for q5_k half-lane downs of K 512
  or less, and from 9 rows for small qf score-mixed downs with N * K up to 1M unless
  KQ_MOE_GROUP_QF=0). Set explicitly, the lever overrides those defaults. Read per call. A/B lever.
- `KQ_MOE_MIX_FORM=loop|sp|dd` - on Metal, force the kernel form of the score-mixed MoE down
  gathers (`gather_qmv_mix_kq`, `gather_qmv_mix_ns_kq`) where it applies: `loop` runs every expert
  slot in one thread, `sp` gives each slot its own simdgroup pair, `dd` is the dedupe row-pair
  kernel. By default `sp` serves launches under 2048 threadgroups and `dd` serves wider ones at 2
  to 8 rows, below the grouped and tiled downs. A forced form keeps the grouped and tiled downs off.
  Read per call. `loop` and `sp` give identical bytes. A/B lever.
- `KQ_MOE_GROUP` - on Metal, the grouped fused MoE gathers at 5 to 16 rows, which read an expert
  once for up to eight (row, slot) pairs that route to it. Unset, they run on GPUs with the
  tensor-op units; `1` runs them on any GPU and `0` keeps the dedupe and per-row kernels. Of the
  codecs on the qf kernels, iq4_xs and iq4_nl run grouped and the others keep their plain kernels,
  which are faster, all with the same bits; `KQ_MOE_GROUP_QF=1` groups every qf codec and `0` runs
  them on the generic grouped kernels (set it before a compiled function is traced: the shared
  expert's route is chosen when the call is built). The other codecs differ at rounding level.
  `KQ_MOE_GROUP_MIN_T` and `KQ_MOE_GROUP_MIX_MIN_T` (default `5`) move the floors of the GLU and the
  down, and `KQ_MOE_GROUP_MIX_M` (default `4`, a comma list or `none`) names the row counts under
  the floor the down also takes on the codecs it groups. Read live once set. See
  [kernels.md](docs/kernels.md#grouped-and-tiled-gathers-at-verify-widths).
- `KQ_MOE_TILE=0` - on GPUs with the tensor-op units, keep the grouped score-mixed down (the plain
  one for a qf codec that is not grouped) at 8 to 16 rows instead of the tiled one, which sorts the
  pairs by expert into tiles; a tiled row's bits depend on the call's width. Set it before a
  compiled function is traced. `KQ_MOE_TILE_MIN_T` (default `8`) moves its floor. Read per call.
  A/B lever. The expert store's levers (`KQ_MOE_STORE_*`) are in
  [kernels.md](docs/kernels.md#expert-store).
- `KQ_MOE_SX_SPLIT=<n>` - on Metal, run each shared row of `gather_qmv_mix_kq` as n pieces of
  whole blocks, at most the row's block count and 16 simdgroup pairs in all. By default a one-row
  call runs two pieces when the shared expert is in another codec than the routed experts, and
  wider calls run one. `1` restores one piece. Read per call. Every kernel form gives the same
  bits at a given count. A/B lever.
- `KQ_MOE_SHEXP_MULTI=0` - on Metal, decline a shared expert wider than one routed expert in the
  fused shared-expert MoE gathers: `kq.shexp_glu_combo_has_kernel` and
  `kq.shexp_mix_combo_has_kernel` return False for `shared_slots` above 1, and the ops raise an
  error. Read per call. A/B lever.
- `KQ_MOE_QF_HALF=0|1` - on Metal, the slot-parallel `gather_qmv_mix_kq` on q4_k experts of K
  512 or less gives each routed slot one simdgroup in place of a pair from two rows of x, and its
  upper 16 lanes take the rows the second simdgroup would. 1 runs that layout at every row count,
  0 at none. Read per call. Both layouts give the same bytes. A/B lever.
- `KQ_MOE_SP_THREAD_CAP=<n>` - on Metal, lower the thread limit of the slot-parallel score-mixed
  MoE down gathers to n, so a launch of more threads runs the loop kernel. Read per call. Test
  lever.
- `KQ_MOE_HALF=1` - on Metal, run the iq2_xs, iq2_xxs and iq3_xxs fused MoE decode gathers on the
  half-dot kernels (half grid tables and half-staged activations, with each chunk dotted in float;
  shared-expert slots stay on the float path). Read per call. Default off: the outputs differ from
  the float kernels at half rounding level, and an activation past 65504 in magnitude turns to inf.
  A/B lever.
- `KQ_MOE_C32` - on Metal, the 32-weight decode step of the grid-codec (iq1, iq2 and iq3) fused
  MoE gathers at one activation row. By default it runs for every grid codec on M5 and later GPUs
  and for iq2_s on earlier ones. `0` restores the 16-weight kernels, and `1` runs it for every grid
  codec on any GPU, also at wider rows where the dedupe kernels do not apply. The gate/up gathers
  run 16 K-lanes per row on M5 and later GPUs and 8 on earlier ones, and the down gathers run 8.
  `KQ_MOE_NX=8` or `16` forces a width, and `KQ_MOE_NX=32` keeps the 16-weight kernels. Read per
  call. The outputs differ from the 16-weight kernels only in summation order. A/B lever.
- `KQ_MOE_STEP=1`, `KQ_MOE_GLU_STEP=1` - on Metal, decode one 16-weight chunk at a time in the
  fused MoE score-mixed downs and in the GLU, instead of issuing two chunks' loads ahead of their
  products where that ran faster (q6_k, q5_k, q8_0, iq3_xxs and iq2_xxs downs, the q8_0 GLU). `2`
  takes two on each of those forms whose codec compiles the step. Read per call. Outputs are
  bit-identical either way.
  See [kernels.md](docs/kernels.md#two-chunks-ahead). A/B lever.
- `KQ_QMV_C32` - on Metal, the same 32-weight step for the one-row `quantized_matmul` of a grid
  codec, on by default on M5 and later GPUs. `0` restores the per-row kernels, `1` runs it on any
  GPU, and `8` or `16` sets the K-lanes per row. Read per call. A/B lever.
- `KQ_DENSE_ROWS=0` - on GPUs with the tensor-op units, keep `quantized_matmul` at 2 to 16 rows
  on its earlier routes instead of the row-class kernel, which serves each codec from the row count
  in its entry. `KQ_DENSE_ROWS_MIN_M=<m>` serves every codec from m rows. Read per call. See
  [kernels.md](docs/kernels.md). A/B lever.
- `KQ_DENSE_ROWS_SPLIT=<n>` - split K of the row-class kernel into n shares whose float32 partials
  a second dispatch adds. Unset takes 2 on a GPU of more than 40 cores (`KQ_GPU_CORES` sets the
  count) for a weight of K 8192 or more on `q4_k`, `q6_k`, `q8_0`, `q5_k`, `q4_0` and `iq4_nl`, at
  per-codec counts of threadgroups between 48 and 1.2 a core
  ([kernels.md](docs/kernels.md) lists them), and 1 elsewhere; `1` keeps one share. Outputs differ
  at rounding level between counts. Read per call. A/B lever.
- `KQ_QMV_NORM=0` - run `quantized_matmul_rms_norm` as `quantized_matmul` then
  `mx.fast.rms_norm`, with the same bits, in place of one dispatch. `KQ_QMV_NORM_M=<list>` names
  the rows of x, 2 to 8 or `none`, at which the row-class kernel runs the norm (unset: 4). Read
  per call. A/B lever.
- `KQ_QMV_NORM_PAIR=0` - run `quantized_matmul_rms_norm_pair` as its two ops; `1` takes its kernel
  whatever route each weight takes alone, with the bits of the split-K routes.
  `KQ_QMV_NORM_PAIR_M=<list>` names the rows of x, 1 to 8 or `none`, the kernel takes (unset:
  1). Read per call. A/B lever.
- `KQ_SKINNY_MMA` - the simdgroup-matrix form of `skinny_matmul` where K is a multiple of 8, also
  inside `moe_router_matmul_topk`. Unset, it runs on GPUs with the tensor-op units; `1` runs it on
  any GPU, `0` keeps the column kernel. The two differ at rounding level; in either form a row's
  bits do not depend on the row count. Read per call. A/B lever.
- `KQ_SDPA_BS_SPLITS` - pieces each page list of `sdpa_prefill_block_sparse` is split into, with the
  partial results merged: `0` picks from the grid and the lists, `1` runs one pass, n splits n
  ways. Unset, `0` on GPUs with the tensor-op units and `1` elsewhere. Split and one-pass outputs
  differ at rounding level. Read per call. A/B lever.
- `KQ_HC_EPI_LPR=0|4|8|16` - lanes a `hc_lowrank_epilogue` output's up rows are split over (`0` the
  one-lane kernel). Unset, `8` on GPUs with the tensor-op units and `0` elsewhere; the two kernels
  differ at rounding level. `hc_lowrank_mix` folds the norm into its front only when the lanes are
  not `0`. Read per call. A/B lever.
- `KQ_HC_MIX_FN=0|1|2` - `0` runs `hc_lowrank_mix` on float32 streams as its three kernels (norm,
  front, epilogue), with the bits of the three ops, in place of a front that folds the norm in.
  Unset or `1` folds it where the down is q8_0 and the inject float32: for a q8_0 up with other
  bits, for an up of another codec with the bits of the three kernels. `2` gives an up of any
  codec the q8_0 up's fold (other bits). Read per call. A/B lever.
- `KQ_HC_EPI_MMA=<rows>` - the fewest rows (default `2`, up to 16) at which the folded
  `hc_lowrank_mix` runs its epilogue on the simdgroup-matrix kernel; `0` keeps the lane kernel. The
  two differ at rounding level. Read per call. A/B lever.
- `KQ_HC_FRONT_RB`, `KQ_HC_FRONT_FN_RB`, `KQ_HC_FRONT_FN_NO`, `KQ_HC_FRONT_FN_SPS`,
  `KQ_HC_FRONT_MMA` - probe levers of the `hc_lowrank_mix` front: rows a threadgroup takes (a row's
  bits do not depend on them), down outputs and simdgroups a stream (each count gives other bits),
  and `1` for the simdgroup-matrix front up to 16 rows (other bits). Read per call.

- `KQ_SDPA_IDX_NAX=0` - run `sdpa_fa_indexed` on its simdgroup kernel even where the NAX tile
  kernel is available. Read once per process. The simdgroup kernel matches `sdpa_fa_verify` over
  the gathered rows bit for bit; the NAX kernel differs at output rounding level. A/B lever.
- `KQ_SDPA_SPARSE_NAX=0` - run `sdpa_sparse_decode` and `sdpa_sparse_prefill` at a 512 latent on
  their simdgroup kernels even where the NAX tile kernel is available. Read per call. The two
  kernels differ at output rounding level. A/B lever.
- `KQ_SDPA_WINDOW_CB=0` - run `sdpa_prefill_window` at head dim 256 on its row-block kernel, which
  serves the other head dims, GQA and `starts`. Read per call. The two kernels differ at output
  rounding level. A/B lever.
- `KQ_GQA_NAX=0` - run the one-query head-dim-128 and head-dim-512 pass of `sdpa_decode_gqa` on its
  simdgroup kernel even where the NAX kernel is available. Read per call. The two kernels differ at
  rounding level, and in fp16 the NAX kernel's error against a float32 reference is about twice the
  simdgroup kernel's. A/B lever.
- `KQ_GQA_NAX_SPLIT_P=1` - at head dim 128, run the NAX pass's `P @ V` on P split in two parts, which
  brings its error back to the simdgroup kernel's at up to 10% more time below 4096 keys. Read per
  call. Off by default.

The model-specific kernels carry their own tuning levers, documented alongside each kernel in
[docs/kernels.md](https://github.com/asher/mlx-kquant/blob/main/docs/kernels.md).

## Quant recipes

A **preset** is a named mixed-precision recipe. It classifies each tensor by *role* (attention
q/k/v/o, embeddings, `lm_head`, MoE routed vs shared experts, the FFN down-projection) and maps each
role to a codec - spending bits where they move the output most and staying frugal on the bulk
feed-forward weights, to beat a uniform quant at the same byte budget.

```sh
mlx-kquant quantize --model <src> --preset q4_k_m   --mlx-path out   # a mixed recipe
mlx-kquant quantize --model <src> --kquant-type q6_k --mlx-path out  # one codec, every tensor
```

Naming follows the ggml convention: the family (`q4_k`, `q5_k`, ...) sets the baseline codec and the
suffix sets how much extra precision the recipe spends:

- `_s` / `_m` / `_xl` - small / medium / extra: increasing bumps on the sensitive tensors (the value
  and output projections, the down-projection on a subset of layers, the linear-attention
  projections).
- `_moe` - expert-aware: routed experts at the baseline, shared experts a step above.
- bare `q6_k` / `q8` - uniform (every tensor at one codec), equivalent to passing `--kquant-type`.

`mlx-kquant quantize --list-presets` prints the full, authoritative mapping for every preset; it is
generated from the recipe tables, so it never drifts from what the encoder actually does. The recipes
are informed by our analysis of the mixed-precision quants that [Unsloth][unsloth] and
[bartowski][bartowski] publish on Hugging Face, together with llama.cpp's own per-layer
"use more bits" schedule.

[unsloth]: https://huggingface.co/unsloth
[bartowski]: https://huggingface.co/bartowski

## Codec reference

| Codec | Block | Bits | Bytes/block | Notes |
|-------|------:|-----:|------------:|-------|
| q2_k  | 256 | 2 |  84 | K-quant superblock |
| q3_k  | 256 | 3 | 110 | K-quant superblock |
| q4_k  | 256 | 4 | 144 | K-quant superblock |
| q5_k  | 256 | 5 | 176 | K-quant superblock |
| q6_k  | 256 | 6 | 210 | K-quant superblock |
| q4_0  |  32 | 4 |  18 | block scale |
| q4_1  |  32 | 4 |  20 | block scale + min |
| q5_0  |  32 | 5 |  22 | block scale |
| q5_1  |  32 | 5 |  24 | block scale + min |
| q8_0  |  32 | 8 |  34 | block scale |
| iq4_nl  |  32 | 4 |  18 | non-linear LUT |
| iq4_xs  | 256 | 4 | 136 | LUT superblock |
| iq3_s   | 256 | 3 | 110 | grid + signs |
| iq3_xxs | 256 | 3 |  98 | grid + gas words |
| iq2_xxs | 256 | 2 |  66 | grid + scale/sign words |
| iq2_xs  | 256 | 2 |  74 | grid + scales |
| iq2_s   | 256 | 2 |  82 | grid + qh + signs |
| iq1_s   | 256 | 1 |  50 | grid + delta |
| iq1_m   | 256 | 1 |  56 | grid + delta, scattered scale |
| stq1_0  | 256 | 1 |  42 | ternary codebook, one forced zero per 4 (QAT) |
| pq2_0   | 128 | 2 |  34 | Prism four-level 2-bit, fp16 scale per 128 (ggml type 142) |
| ptq1_0  | 128 | 1 |  28 | Prism base-3 ternary, fp16 scale per 128 (ggml type 143) |
| q2_0    |  64 | 2 |  18 | four-level 2-bit, fp16 scale per 64 (ggml type 42) |
| mxfp4   |  32 | 4 |  17 | e8m0 scale, E2M1 values (decode-only) |
| nvfp4   |  64 | 4 |  36 | 4x ue4m3-scaled 16-value groups (decode-only) |
| mxfp8   |  32 | 8 |  33 | e8m0 scale, E4M3 values (gather-only: dequantize, no matmul) |

### GGML type 43

Two unmerged llama.cpp formats use GGML type 43: `stq1_0` (llama.cpp PR #22836) and `mxfp8`
(llama.cpp PR #30817, which stores DeepSeek-V4.1 engram tables in it). `kq.load_gguf` tells them
apart by the bytes the tensor spans in the file, up to the next tensor's data or, for the last
tensor, to the end of the file. An `mxfp8` tensor is 6.3 times the size of an `stq1_0` one with the
same element count. The tensor is `mxfp8` when its span holds the `mxfp8` size and `stq1_0` when it
holds only the `stq1_0` size, and a format whose block size does not divide the element count is
ruled out. The load fails, naming the tensor, its span and both sizes, when the span holds
neither. The last tensor in the file has one more case. When its element count is whole 32-value
blocks and its span is short of the `mxfp8` size, the load fails if the count rules out `stq1_0` or
the span runs at least 1 MiB (or the file alignment, if larger) past the `stq1_0` size: the file
then holds an `mxfp8` table cut short. A count that is not whole 32-value blocks fails as "fits
neither".

The llama.cpp tree for Tencent's Hy4 GGUFs moves `stq1_0` to type 44, since its F8_E4M3 tables
take 43 there. `kq.load_gguf` reads type 44 as `stq1_0`.

## Version pinning

Pinned to `mlx==0.32.5`. The kernels include MLX's steel headers and the extension links `libmlx`,
binding it to that release's ABI and header API. To move to a newer MLX: update the bundled headers
under `metal/mlx/backend/metal/kernels/` for that wheel, rebuild, and re-run the test suite.

## Tests

```sh
python -m pytest tests/
```

## Requirements

- **macOS 26.2 (Tahoe) or later on Apple Silicon** (M-series). Building from source needs the Metal
  toolchain (`xcrun metal`).
- **Linux** (x86_64 or aarch64) is supported CPU-only. Build against `mlx[cpu]==0.32.5`, no Metal
  toolchain required. See [Install](#install) and [Limitations](#limitations).
- **Python >= 3.11**.
- **`mlx==0.32.5`** exactly - the kernels include MLX's steel headers and the extension links
  `libmlx`, so the ABI is version-locked (see [Version pinning](#version-pinning)).

## Limitations

- **GPU path is Apple-Silicon Metal only.** No ROCm or CUDA support. Every op also has a CPU path
  (`stream=mx.cpu`) — decode for all twenty-three codecs, encode for all twenty-three (IQ, stq1_0, Prism and q2_0 encode is CPU-only) — so the extension
  still builds and runs without Metal (see
  [How it works](#how-it-works) and [Install](#install)).
- **Linux model forwards need `MLX_DISABLE_COMPILE=1`.** Stock MLX's CPU compile JIT generates C++
  that redeclares GCC's built-in `_Float32`/`_Float64`/`_Float128` types, which `g++` rejects, so any
  model forward through MLX's compile path fails on Linux+GCC. Disabling the JIT runs those graphs
  eagerly with identical numerics. This is an upstream MLX-on-Linux limitation independent of
  mlx-kquant - the `kq.*` ops have their own `eval_cpu` and never touch the JIT.
- **LoRA, not DoRA.** LoRA adapters train, attach, and fuse on a kquant base (see
  [docs/lora.md](https://github.com/asher/mlx-kquant/blob/main/docs/lora.md)), DoRA is not yet supported. `fuse` re-encodes to kquant or, with
  `--dequantize`, to float; both modes run on CPU or Metal.

## License

MIT - see [LICENSE](https://github.com/asher/mlx-kquant/blob/main/LICENSE).

### Acknowledgements

mlx-kquant builds on the following projects; their license texts ship in the wheel under
[`mlx_kquant/licenses/`](https://github.com/asher/mlx-kquant/tree/main/mlx_kquant/licenses):

- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** - the K-quant, IQ, and legacy block
  codec formats and the quantization / dequantization algorithms that encode and decode them (including
  the IQ codebook / grid tables, transcribed verbatim) are derived from ggml's reference implementation.
- **[gguf-tools](https://github.com/antirez/gguf-tools)** - used to implement a zero-copy GGUF loader
  for downstream projects, statically linked into built wheels.
- **[MLX](https://github.com/ml-explore/mlx)** - the extension links `libmlx`, the kernels compile
  against MLX's bundled headers, and parts of the Metal kernels are adapted from MLX's quantized and
  steel-GEMM kernels.
- **[omlx](https://github.com/jundot/omlx)** (Apache-2.0) - the DeepSeek-V4-Flash DSA kernels
  (`dsa_sparse_attention`, `dsa_indexer_scores`, `dsa_topk_indices`) are ported, with modifications,
  from omlx's `glm_moe_dsa` custom kernels (Copyright OpenAI / Apple Inc., per file).
- [FastVideo](https://github.com/hao-ai-lab/FastVideo) (Apache-2.0): the MiniMax-H3 video sparse
  attention kernel (`vsa_block_sparse`) is ported, with modifications, from FastVideo's NAX VSA
  kernel, which adapts MLX's NAX attention kernel. The whole attention call (`vsa_attention`)
  follows FastVideo's `h3_vsa_attention`, and its routing is copied from it.
- **[beellama.cpp](https://github.com/Anbeeld/beellama.cpp)** (MIT) - the KVarN KV-cache quantizer
  (`kvarn_quantize` / `kvarn_dequant`, `kvarn_rotate`) and the record layout the `*_kvarn` attention
  kernels read are ported to Metal from its `kvarn` implementation, and the parity fixtures are
  generated from its CPU reference. The method is Huawei's KVarN (Muller et al.,
  [arXiv:2606.03458](https://arxiv.org/abs/2606.03458); reference vLLM implementation at
  [huawei-csl/KVarN](https://github.com/huawei-csl/KVarN), Apache-2.0), taken by way of beellama's
  port; no code from the vLLM reference is used.

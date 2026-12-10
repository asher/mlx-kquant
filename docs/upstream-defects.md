# Upstream defects

Defects of stock dependencies that mlx-kquant guards against in its own code. Each entry gives
the dependency and the versions seen, what goes wrong, the smallest repro, the guard and the test
that fails without the guard. An entry stays until no supported version of the dependency has the
defect.

## `mx.addmm` misreads a first argument of one column on the GPU

- Dependency: mlx 0.32.2, 0.32.3 and 0.32.5, GPU streams, measured on 0.32.3 and 0.32.5. The
  CPU stream is right.
- Affected: `mx.addmm(c, a, b)` whose result has one column and more than one row, so c is
  [..., M, 1] with M above 1, when c is a view whose M values are not consecutive in memory: a
  column of a wider array, every second row of a taller one, reversed rows, a transposed row.
  float32, float16 and bfloat16, lazy or evaluated c, with or without batch dims.
- What goes wrong: the op reads c at a fixed step from its first element that is not the row
  stride of c. For a column of a wider array it returns the elements that follow c[0, 0] in its
  row, one per output row. For a transposed row it reads past the buffer. No error is raised, and
  `a @ b` is added to the wrong values.
- Not affected: a c of two or more columns, or of one row, in any view; a dense c, a band of rows
  of a one-column array among them; a bias of one element broadcast to one column, as in
  `nn.Linear` with one output; a c of one column added to a wider product; a and b in any view;
  `a @ b + c`.

Smallest repro:

```python
import mlx.core as mx

wide = mx.arange(21, dtype=mx.float32).reshape(3, 7)
c = wide[:, 3:4]  # [3, 1], the values 3, 10, 17
a, b = mx.zeros((3, 2)), mx.zeros((2, 1))
print(mx.addmm(c, a, b).reshape(-1))  # GPU: [3, 4, 5]
print(mx.addmm(c, a, b, stream=mx.cpu).reshape(-1))  # [3, 10, 17]
print(mx.addmm(mx.contiguous(c), a, b).reshape(-1))  # GPU: [3, 10, 17]
```

- Guard: `lora_addmm` in `src/kquant_matmul_lora.cpp`. The unfused ops of
  `quantized_matmul_lora` add each band of columns with `mx.addmm` on a slice of the base
  product. A slice of one column goes in as `mx.contiguous(c)`, which copies it to dense memory
  and passes a dense c through with no copy. A slice of two or more columns is read in place.
- Test: `test_lora_band_of_one_column` in `tests/test_matmul_lora.py`. It holds every column of
  a call with one-column bands against a float64 sum.

## `mx.take` misreads a strided view that spans more than INT32_MAX elements on the GPU

- Dependency: mlx 0.32.3, GPU streams, measured. The size rule below is the same in the source of
  0.32.1 and 0.32.2. The CPU stream is right. Fixed in mlx 0.32.5, measured with the repro below:
  the gather now also takes 64-bit offsets when the span of x passes INT32_MAX. The guard is kept.
- Affected: `mx.take(x, indices, axis=...)` and the other gathers (`x[indices]`, `x[0]` on an
  array) when x is a strided view of at most INT32_MAX elements whose elements span more than
  INT32_MAX elements of its buffer: a band of columns of a wide array, or one part of a split of
  a fused product, with many rows. Any dtype.
- What goes wrong: `Gather::eval_gpu` picks 32-bit source offsets from the number of elements of
  x, not from the span of its strides. Each element past the 32-bit limit is read at a wrapped
  offset. No error is raised.
- Not affected: a view of more than INT32_MAX elements, which gets 64-bit offsets; a row-major x
  at any offset into its buffer; copies, a first-axis `mx.concatenate` and
  `mx.fast.scaled_dot_product_attention` on the same view.

Smallest repro (a 2 GiB buffer):

```python
import mlx.core as mx

rows, width = 65600, 32768
base = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, width), mx.uint8)
view = base[:, :16]  # [65600, 16], rows 32768 apart
want = (mx.arange(rows) % 251).astype(mx.uint8)
got = mx.take(view, mx.arange(rows), axis=0)[:, 0]
print((got != want).sum())  # GPU: 64, the rows from 65536
got = mx.take(view, mx.arange(rows), axis=0, stream=mx.cpu)[:, 0]
print((got != want).sum())  # 0
got = mx.take(mx.contiguous(view), mx.arange(rows), axis=0)[:, 0]
print((got != want).sum())  # 0
```

- Guard: `vsa_gather_source` in `src/kquant_vsa.cpp`. `vsa_attention` gathers its tiles from q,
  k, v and gate through it. At eval it passes a view as itself unless the view has at most
  INT32_MAX elements and spans more than INT32_MAX, and copies such a view to row-major first.
  The copy is the guard's own output, so a gather in a later command buffer waits for it.
  A FastH3 forward that passes v as the third part of its fused qkv product, rows 3 x 56 x 128
  apart, spans past the limit from about 99,900 packed rows.
- Test: `test_call_on_a_view_past_32_bit_offsets_matches_a_contiguous_call` in
  `tests/test_vsa_attention.py`, which needs `KQUANT_BIG_TESTS=1` (a 4.3 GB buffer). It holds the
  call on v as a view of a wide buffer against the call on a contiguous copy of v, and gathers
  through the guard six times eagerly and six times compiled at cache limit 0, each against the
  copy. `test_call_tiles_its_operands_through_the_gather_guard`, in the default suite, checks
  that the call builds the guard for each operand it tiles.

## `mx.pad` and `mx.concatenate` misplace an input past INT32_MAX output elements on the GPU

- Dependency: mlx 0.32.3, GPU streams, measured. The CPU stream is right. Fixed in mlx 0.32.5,
  measured with the repro below. Both guards are kept.
- Affected: `mx.pad`, and `mx.concatenate` on any axis but the first, when an input holds at most
  INT32_MAX elements and its place in the output reaches past element INT32_MAX: a padded or
  joined axis inside an output of more than INT32_MAX elements, such as [B, T, H, D] padded on T
  with B of 2 or more, or a band of columns joined to the columns around it in an [M, N] output.
  Any dtype.
- What goes wrong: `pad_gpu` and `concatenate_gpu` copy each input into a view of the output that
  keeps the output's strides but records the input's element count, and `copy_gpu_inplace` picks
  32-bit offsets from that count. The input elements whose output offset passes INT32_MAX are
  written at wrapped offsets, over other elements of the output, and their own places keep the
  fill. No error is raised.
- Not affected: an input of more than INT32_MAX elements, which gets 64-bit offsets; a pad or
  concatenate on the first axis of a row-major output, where each input lands in one contiguous
  block; a slice update into the output (`out[:, :16] = x`), which indexes the whole output.

Smallest repro (a 2 GiB output):

```python
import mlx.core as mx

rows, width = 65600, 32768
x = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, 16), mx.uint8)
want = (mx.arange(rows) % 251).astype(mx.uint8)
out = mx.pad(x, [(0, 0), (0, width - 16)])  # [65600, 32768], 2.1e9 elements
print((out[:, 0] != want).sum())  # GPU: 64, the rows from 65536
out = mx.concatenate([x, mx.zeros((rows, width - 16), mx.uint8)], axis=1)
print((out[:, 0] != want).sum())  # GPU: 64
out = mx.zeros((rows, width), mx.uint8)
out[:, :16] = x  # a slice update
print((out[:, 0] != want).sum())  # 0
out = mx.pad(x, [(0, 0), (0, width - 16)], stream=mx.cpu)
print((out[:, 0] != want).sum())  # 0
```

- Guard: `kda_pad_chunks` in `src/kquant_kda.cpp`. `kda_chunk` and `kda_chunk_gated` pad T to
  whole 32-token chunks through it, a slice update into zeros. With `mx.pad` the op misplaced
  inputs when B is 2 or more and B x T x H x 128 is at most INT32_MAX but within
  (B - 1) x (Tp - T) x H x 128 of it, Tp being T padded. One row never misplaces. At 64 heads the
  fewest rows are 3, of 87,361 to 87,381 tokens; at 2,048 tokens a row or fewer it takes 129 rows,
  and at 9,216 or fewer 29 rows, in one call.
- Test: `test_padding_past_int32_max_elements_keeps_every_row` in `tests/test_kda_chunk.py`, which
  needs `KQUANT_BIG_TESTS=1` (two 4.3 GB arrays). It pads [2, 2796202, 3, 128], where `mx.pad`
  misplaces the last 21 tokens of row 1, through the op's padding step: the op itself would hold
  about 36 GB at that shape. `test_padding_builds_slice_updates_and_no_pad`, in the default
  suite, checks that `kda_chunk` pads with slice updates and builds no `mx.pad`.
- Guard: `lora_add` in `src/kquant_matmul_lora.cpp`. Where `quantized_matmul_lora` composes a call
  with bands, it writes each band that takes ranks into the base product by a slice update. Joined
  to the columns around it by `mx.concatenate` on the last axis, a band was misplaced once its
  place in the output passed element INT32_MAX, in a composed call with bands whose M x N output
  holds more than INT32_MAX elements. The kernel never builds the sum this way; the composition
  runs where the kernel does not (other shapes, devices or band edges) and in every vjp, jvp and
  vmap of the op.
- Test: `test_lora_band_past_int32_max_output_elements_keeps_every_row` in
  `tests/test_matmul_lora.py`, which needs `KQUANT_BIG_TESTS=1` (two 4.3 GB arrays). It runs the
  op on 32,769 rows of 65,536 columns with a band off the column tile, where `mx.concatenate`
  writes the 64 band elements of the last row over row 1.
  `test_lora_unfused_bands_build_slice_updates_and_no_concatenate`, in the default suite, checks
  that a composed call with bands builds slice updates and no `mx.concatenate`.

## Matmul and convolution pass parameter structs with unset padding bytes on the GPU

- Dependency: mlx 0.32.3, GPU streams. Measured on Matmul; the convolution struct layout is read
  from the headers the wheel ships.
- Affected: the setBytes calls of a steel GEMM, which Matmul runs at more than one row and more
  than one column, and Convolution runs for its explicit GEMM path: `steel::GEMMParams` at index 4
  is 68 bytes of fields in 72. Convolution also passes `MLXConvParams` at index 2 or 3, with 4
  unset bytes before its 64-bit strides at 2 spatial dims and 3 after `flip` at 1, 2 and 3.
- What goes wrong: mlx builds the structs by aggregate initialization on the stack, which leaves
  the padding as the stack held it, so two evals of one shape hand Metal different bytes. No kernel
  reads them and every result is right. A tool that compares the calls of two evals sees a
  difference: before the guard, `fuse_graph(direct=True)` could refuse a record holding such a
  matmul ("two recordings differ in their Metal calls").
- Not affected: results; Matmul at one row or one column (a GEMV with scalar parameters); the
  split-K GEMM, whose `GEMMSpiltKParams` has no padding.

Repro: the test below records a graph whose Matmul is [8, 512] by [512, 512] bfloat16 once per
input and lists each record's calls with `fused_direct_calls`. Without the guard the last 4 bytes
of the Matmul's setBytes at index 4 read 00000000 in the first record and 02000000 in another on
an M5 Ultra, in each of 8 runs, with every field equal.

- Guard: `direct_zero_padding` in `src/kquant_fused_graph.cpp`. A recording zeroes those bytes,
  found from the structs' field offsets in the mlx headers, in the calls of Matmul and Convolution
  whose index and size match a struct.
- Test: `test_direct_call_list_of_the_listed_mlx_types` in `tests/test_fused_graph.py` at 8 rows
  compares the call lists of records made on four inputs, a Matmul among them.

## A reduction on the CPU misreads past INT32_MAX element offsets

- Dependency: mlx 0.32.3, CPU streams, measured. The GPU stream is right. Fixed in mlx 0.32.5,
  measured with the repro below: offsets and the element count are 64-bit.
- Affected: `mx.sum`, `mx.prod`, `mx.max`, `mx.min`, `mx.any`, `mx.all` and the ops built on them,
  on a CPU stream, in two cases. One: an input that is a strided view, is dense in another axis
  order, or is reduced over axes that do not merge into one run, when an element offset passes
  INT32_MAX. Two: a reduction over every axis of more than INT32_MAX elements. Any dtype.
- What goes wrong: `reduction_op` in `mlx/backend/cpu/reduce.cpp` holds the offset of each
  output's first input element in an `int`, and `nd_loop` adds strides in `int`. An offset past
  INT32_MAX wraps, and the reduction reads other memory: a wrong value, or SIGBUS where the address
  is not mapped. The reduction over every axis passes the element count to `contiguous_reduce` as
  an `int`, so past INT32_MAX elements it returns the initial value. No error is raised.
- Not affected: a row-major input reduced over its last axis or over one other axis, which steps
  through memory by pointer, at any size.

Smallest repro (a 2 GiB buffer):

```python
import mlx.core as mx

rows, width = 65600, 32768
x = (mx.arange(rows) % 251).astype(mx.uint8)[:, None] + mx.zeros((1, width), mx.uint8)
want = (mx.arange(rows) % 251).astype(mx.uint8)
got = mx.max(x[:, 16:], axis=1, stream=mx.cpu)  # a view, rows 32768 apart
print((got != want).sum())  # 64, the rows from 65536
got = mx.max(x[:, 16:], axis=1)  # GPU
print((got != want).sum())  # 0
got = mx.max(mx.contiguous(x[:, 16:]), axis=1, stream=mx.cpu)
print((got != want).sum())  # 0
print(mx.sum(mx.ones((rows, width), mx.uint8), stream=mx.cpu))  # 0, not 2149580800
```

With bfloat16 at the same shape, `mx.any` over such a view read unmapped memory and the process
died of SIGBUS.

- Guard: none. Not reached by mlx-kquant. The reductions it builds on a CPU stream are the CPU
  branches of `qk_norm_rope` (the mean over D of a float32 square) and of the VSA tile sums (the
  sum over the 64 rows of a tile of a float32 copy), `mx.fast.rms_norm` in the add-RMSNorm
  fallback, and checks in `vsa.py` over per-tile counts. Each reduces a fresh array over its last
  axis or one other axis. The copy is row-major unless its input is dense in another axis order,
  and then it would need more than INT32_MAX elements in one q, k or tile-sum call to misread.
  The per-tile counts are far below the limit.
- Test: none, as no mlx-kquant path reaches it.

## mlx binds its GEMM and convolution parameters with padding unset

- Dependency: mlx 0.32.5, GPU streams, measured. The structs and their initializers are the same
  in 0.32.3, not measured there.
- Affected: a matmul that mlx runs on its steel GEMM kernels, alone or behind a convolution,
  which take `steel::GEMMParams` at buffer 4; a convolution, whose kernels take
  `MLXConvParams<1>`, `<2>` or `<3>` at buffer 2 (explicit GEMM, Winograd) or 3 (implicit GEMM,
  depthwise).
- What goes wrong: mlx fills these structs with aggregate initializers and binds them with
  `setBytes`. The initializers leave the padding unset, so it carries whatever the stack held:
  in `steel::GEMMParams` (72 bytes) the 4 after `batch_ndim`; in `MLXConvParams<2>` (176 bytes)
  the 4 between `idil` and `in_strides`, at 68, and the 3 after `flip`, at 173; in
  `MLXConvParams<1>` (120 bytes) and `<3>` (224 bytes) the 3 after `flip`. No kernel reads them
  and every result is right, but a direct record of `fuse_graph` keeps the bytes of each
  `setBytes`, so two records of one key differ there, against what `fused_direct_calls`
  promises, and the debug check `KQ_FUSED_DIRECT_CHECK=1`, which compares two recordings byte
  for byte, can refuse the record.
- Not affected: the values of any eval; the split-K GEMMs and the mat-vec kernels, whose
  parameters have no padding; the other convolution structs (`ImplicitGemmConv2DParams`,
  `ImplicitGemmConv3DParams`, `Conv2DGeneralJumpParams`, `Conv2DGeneralBaseInfo`), which have no
  padding; `steel::AttnParams` and `AttnMaskParams` of attention, which have none either.

Smallest repro: none from Python, as mlx gives no view of the bytes it binds. On a build without
the guard, `test_direct_call_list_of_the_listed_mlx_types[8]` in `tests/test_fused_graph.py`
failed in 3 of 21 runs, at the last 4 bytes of a `Matmul bytes 4` line: 0 in one record, 10 in
another. `test_direct_records_of_a_matmul_carry_the_same_bytes` failed in 20 of 20, with the
padding at 1 or 9. On a build that zeroed only the GEMM padding,
`test_direct_records_of_a_conv_carry_the_same_bytes[conv2d]` failed in 2 of 2 runs, with
`01000000` at bytes 68 to 71 of a `Convolution bytes 3` line.

- Guard: `direct_clear_padding` in `src/kquant_fused_graph.cpp`. A recording zeroes the padding
  of a `setBytes` at buffer 4 of a `Matmul` or `Convolution` whose length is that of
  `steel::GEMMParams`, and at buffer 2 or 3 of a `Convolution` whose length is that of an
  `MLXConvParams`. The offsets come from the structs in mlx's headers, with `static_assert`s on
  each, so a build against headers that move them fails. At the pinned mlx those primitives bind
  no other bytes of those lengths there.
- Test: `test_direct_records_of_a_matmul_carry_the_same_bytes` and
  `test_direct_records_of_a_conv_carry_the_same_bytes` in `tests/test_fused_graph.py`, which hold
  the records of one key, made between other evals for the conv, to one call list and the
  padding to zero, and `test_direct_call_list_of_the_listed_mlx_types`.

## mlx keeps the first default it reads for `MLX_SDPA_PAD_HEAD_DIM`

- Dependency: mlx 0.32.5, GPU streams, measured. mlx 0.32.3 had no `mx.config`: it read the
  environment variable on each call (`env::get_var`) with the same default, and stored nothing.
- Affected: `mx.fast.scaled_dot_product_attention` calls that run on mlx's fused full-attention
  kernel (`sdpa_full_self_attention_metal`, more than 8 queries) with head dim 72 or 80 in float16
  or bfloat16 on a NAX GPU and no logsumexp output, in a process that has not set the key, by the
  environment or `mx.config.update`. Only those calls read the key.
- What goes wrong: such a call pads the head dim to 96 to reach the NAX kernel when the key reads 1.
  It reads the key with `config::get` and a default of its own: 1 for a long unmasked call (512
  queries and 512 keys or more, no causal or array mask, no sinks), 0 for any other. The source
  says "the override is read per call", but `config::get` stores the value it returns for an unset
  key, so the first such call of the process sets the key for every later one: after a short call
  first, a long one runs unpadded, and after a long one first, a short one runs padded. The kernel
  and the bits then depend on which call came first. The added lanes are zero and the scale is
  kept, so either way the attention is right.
- Not affected: a process that sets the key, which reads that value at every call; head dims other
  than 72 and 80, float32, GPUs without NAX, calls with a logsumexp output, calls of 8 queries or
  fewer, and calls mlx composes from other ops instead of the fused kernel (a causal or windowed
  call with more queries than keys, a value head dim unlike the query's, a CPU stream), none of
  which read the key.

Smallest repro (a NAX GPU, the key unset):

```python
import mlx.core as mx

def qkv(n, seed):
    return mx.random.normal((1, 4, n, 80), key=mx.random.key(seed)).astype(mx.float16)

q, k, v = qkv(16, 1), qkv(64, 2), qkv(64, 3)
mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=80**-0.5))
print(mx.config.get("MLX_SDPA_PAD_HEAD_DIM", 1))  # 0: a long call now reads 0, not its default 1
```

- Guard: none, as no result is wrong. A direct record of `fuse_graph` reads the key for each such
  attention node with the default mlx 0.32.5 passes there (`sdpa_pad_default` in
  `src/kquant_fused_graph.cpp`), so the replay runs the kernel a plain run of the graph runs. Those
  reads go through `config::get` and store the key too: `direct_config` runs when the output of a
  `fused_call` is evaluated, before the record runs and again after a recording, and in
  `fused_direct_info`, `fused_bind` and `bound_call`. One of them can be the first read of the
  process. It stores the value mlx's own read of that node would store; only the moment differs.
- Test: `test_mlx_keeps_the_first_default_of_the_sdpa_pad_key` in `tests/test_fused_graph.py`. In a
  fresh process it runs a short call first, or a long one, and reads the key back with either
  default: 0 after the short call, 1 after the long one.
  `test_direct_follows_an_mlx_config_change[sdpa-pad]` runs in a fresh process, so the stored key
  does not reach the other tests.

## mlx leaves the buffers of `allocator::make_buffer` out of its residency sets

- Dependency: mlx 0.32.5 on, measured; mlx commit 1b3744cfb ("Do not wire user provided buffers",
  #4883). mlx 0.32.3 added each such buffer to its residency sets.
- Affected: the zero-copy tensors of `load_gguf`, whose buffers come from `allocator::make_buffer`,
  in a process that raises the wired limit with `mx.set_wired_limit`.
- What goes wrong: `make_buffer` counts the buffer in active memory but adds it to no residency
  set, so a raised wired limit wires none of a zero-copy model. A Dolphin 8B Q6_K GGUF loaded with
  `kq.load_gguf` after `mx.set_wired_limit(max_recommended_working_set_size)` had 6.59 of its
  6.59 GB wired at load with mlx 0.32.3 and mlx-kquant 0.5.16, and 0.00 with mlx 0.32.5 and
  0.6.0. A caller that raises the limit to keep a model resident gets pageable weights. mlx's
  docstring of `set_wired_limit` now says that arrays over caller-owned memory are not wired.
- Not affected: buffers MLX allocates, which `malloc` still adds to the sets;
  `load_gguf(zero_copy=False)`, whose copies are such buffers; tensors named in `untracked`, which
  join no set on any version; the buffers of `arena_alloc`, which the arena keeps in a residency
  set of its own.

Smallest repro, on a build without the guard (the file is any GGUF):

```python
import re, subprocess
import mlx.core as mx
import mlx_kquant as kq

def wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of ([0-9]+) bytes", out).group(1))
    return page * int(re.search(r"Pages wired down: +([0-9]+)", out).group(1))

mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
w0 = wired()
arrays = kq.load_gguf("model.gguf")[0]
mx.eval(*arrays.values())
print((wired() - w0) / 1e9)  # about 0, where mlx 0.32.3 printed the tensors' size
```

- Guard: `kq_residency_join` and `kq_residency_leave` in `src/kquant_cb_mark.cpp`. `load_gguf`
  adds each tracked zero-copy buffer to MLX's residency sets as `malloc` adds a buffer of MLX's
  own: in a set while the wired limit has room, else tracked and placed by a later raise. The
  view's deleter takes it out before the buffer is released and the mapping dropped, so no set
  holds a buffer whose memory is gone. `ResidencySets::insert` and `erase` are hidden in libmlx,
  so the two follow them line by line, set choice and new sets included, through the members of
  `mlx/backend/metal/resident.h` and under its lock. The exact mlx version check at import keeps
  them on the headers they were built against.
- Test: `test_zero_copy_views_join_mlx_residency_sets`, `test_untracked_views_join_no_residency_set`
  and `test_zero_copy_views_fill_new_residency_sets` in `tests/test_gguf.py`. The first two load
  512 MiB in a fresh process under a raised limit: MLX's wired bytes and the machine's rise by the
  load and come back once it is freed, and an untracked load moves neither. The third puts each
  view in a set of its own and reads it on the GPU. On a build without the guard all three fail
  at MLX's wired bytes, which stay flat where the load's should be.

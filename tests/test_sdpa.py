#!/usr/bin/env python3
"""Vector-SDPA validation: kq.sdpa_vector vs an INDEPENDENT f32 materialized
attention reference (matmul -> masked softmax -> matmul, accumulated in float32).

The reference shares no code with the kernel, so a bug in the two-pass online
softmax cannot cancel out of both sides. Covers the head dims stock MLX's fused
vector path excludes (256, 512), both float dtypes, GQA, the decode (qL=1) and
speculative-verify (qL>1, offset-causal) widths, and a strided KV-cache prefix
(head stride > kL*D, the RotatingKVCache layout) which the op must read in place
without a copy.

The kernel is Metal-only (eval_cpu throws), so the module is skipped under
KQUANT_FORCE_CPU.

Usage:
    test_sdpa.py [--d 512] [--ql 1,5] [--kl 2048,8192]
"""

from __future__ import annotations

import argparse
import os
import sys

import mlx.core as mx
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="kq.sdpa_vector is a Metal-only kernel; no CPU path.",
)

# rel-norm bound per dtype: bf16 has ~8 mantissa bits, fp16 ~11.
REL_BOUND = {mx.bfloat16: 5e-3, mx.float16: 2e-3}


def _ref_sdpa(q, k, v, scale, causal):
    """f32 materialized attention. Offset-causal: query row i (of qL) attends
    keys <= kL - qL + i, matching the kernel's mask."""
    g = q.shape[1] // k.shape[1]
    kr = mx.repeat(k, g, axis=1).astype(mx.float32)
    vr = mx.repeat(v, g, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) @ kr.swapaxes(-1, -2)) * scale  # [B,Hq,qL,kL]
    if causal:
        qL, kL = q.shape[2], k.shape[2]
        rows = mx.arange(kL - qL, kL).reshape(qL, 1)
        cols = mx.arange(kL).reshape(1, kL)
        s = mx.where(cols <= rows, s, float("-inf"))
    w = mx.softmax(s, axis=-1)
    return (w @ vr).astype(q.dtype)


def _rel(a, b):
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    return float(mx.linalg.norm(af - bf) / (mx.linalg.norm(bf) + 1e-9))


def _make(B, Hq, Hkv, qL, kL, D, dtype, seed, strided):
    key = mx.random.key(seed)
    k0, k1, k2 = mx.random.split(key, 3)
    q = mx.random.normal((B, Hq, qL, D), key=k0).astype(dtype)
    if strided:
        # Allocate a longer seq dim and slice so the head stride is maxL*D (>
        # kL*D) and the seq stride stays D -- the RotatingKVCache prefix layout.
        maxL = kL + 256
        kf = mx.random.normal((B, Hkv, maxL, D), key=k1).astype(dtype)
        vf = mx.random.normal((B, Hkv, maxL, D), key=k2).astype(dtype)
        mx.eval(kf, vf)
        k, v = kf[:, :, :kL, :], vf[:, :, :kL, :]
    else:
        k = mx.random.normal((B, Hkv, kL, D), key=k1).astype(dtype)
        v = mx.random.normal((B, Hkv, kL, D), key=k2).astype(dtype)
    mx.eval(q, k, v)
    return q, k, v


def _eval_or_skip(*arrays):
    # Materialize op + reference; a device whose pipeline caps the dispatch
    # width raises the informative eval_gpu guard error -> capability skip,
    # never a silent-garbage numerics failure.
    try:
        mx.eval(*arrays)
    except RuntimeError as e:
        if "pipeline limit" in str(e):
            pytest.skip(str(e))
        raise


def _check(D, qL, kL, dtype, Hq=32, Hkv=16, strided=False):
    causal = qL > 1  # qL==1 attends all keys; offset-causal is the verify regime
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, Hq, Hkv, qL, kL, D, dtype, seed=qL * 7 + kL + D, strided=strided)
    got = kq.sdpa_vector(q, k, v, scale, causal=causal)
    ref = _ref_sdpa(q, k, v, scale, causal)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    bound = REL_BOUND[dtype]
    tag = "strided" if strided else "contig"
    print(
        f"  [sdpa] D={D} qL={qL} kL={kL} {str(dtype)[9:]:>9} {tag}: "
        f"rel={rel:.3e} (bound {bound:.0e})"
    )
    assert rel < bound, f"D={D} qL={qL} kL={kL} {dtype} rel {rel:.3e} >= {bound:.0e}"
    assert got.shape == q.shape


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [256, 512])
@pytest.mark.parametrize("qL", [1, 2, 5])
def test_sdpa_vector(D, qL, dtype):
    _check(D, qL, kL=8192, dtype=dtype)


@pytest.mark.parametrize("D", [256, 512])
def test_sdpa_vector_strided_kv(D):
    # The no-copy strided-prefix path at the verify width (offset-causal).
    _check(D, qL=5, kL=4096, dtype=mx.bfloat16, strided=True)


@pytest.mark.parametrize("Hq,Hkv", [(32, 32), (32, 8)])
def test_sdpa_vector_gqa(Hq, Hkv):
    _check(512, qL=4, kL=2048, dtype=mx.bfloat16, Hq=Hq, Hkv=Hkv)


@pytest.mark.parametrize("D", [256, 512])
def test_sdpa_vector_f32_partials_outlier_v(D):
    # Un-normalized pass-1 partials scale with keys-per-block times |v|.
    # A float16 partial store overflows 65504 under flat attention with
    # outlier V channels; f32 partials must stay finite and rounding-level.
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, 8, 2, 1, 16384, D, mx.float16, seed=3, strided=False)
    k = (0.05 * k.astype(mx.float32)).astype(mx.float16)  # flatten attention
    v[:, :, :, ::64] = 2048.0
    mx.eval(k, v)
    got = kq.sdpa_vector(q, k, v, scale, causal=False)
    ref = _ref_sdpa(q, k, v, scale, causal=False)
    _eval_or_skip(got, ref)
    assert bool(mx.all(mx.isfinite(got.astype(mx.float32))).item())
    rel = _rel(got, ref)
    assert rel < REL_BOUND[mx.float16], f"D={D} rel {rel:.3e}"


@pytest.mark.parametrize("D", [256, 512])
def test_sdpa_vector_bf16_partials_outlier_v(D):
    # bfloat16 keeps 16-bit pass-1 partials (range covers the outlier
    # magnitudes that overflow fp16); same stress must stay finite and
    # within the bf16 rounding bound.
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, 8, 2, 1, 16384, D, mx.bfloat16, seed=3, strided=False)
    k = (0.05 * k.astype(mx.float32)).astype(mx.bfloat16)
    v[:, :, :, ::64] = 2048.0
    mx.eval(k, v)
    got = kq.sdpa_vector(q, k, v, scale, causal=False)
    ref = _ref_sdpa(q, k, v, scale, causal=False)
    _eval_or_skip(got, ref)
    assert bool(mx.all(mx.isfinite(got.astype(mx.float32))).item())
    rel = _rel(got, ref)
    assert rel < REL_BOUND[mx.bfloat16], f"D={D} rel {rel:.3e}"


def _ref_sdpa_sinks(q, k, v, scale, sinks):
    """f32 reference with per-q-head sink logits: an extra softmax column
    with no value row (raises the max / adds to the denominator only).
    qL > 1 is offset-causal (query row i attends keys <= kL - qL + i)."""
    g = q.shape[1] // k.shape[1]
    kr = mx.repeat(k, g, axis=1).astype(mx.float32)
    vr = mx.repeat(v, g, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) @ kr.swapaxes(-1, -2)) * scale  # [B,Hq,qL,kL]
    qL, kL = q.shape[2], k.shape[2]
    if qL > 1:
        rows = mx.arange(kL - qL, kL).reshape(qL, 1)
        cols = mx.arange(kL).reshape(1, kL)
        s = mx.where(cols <= rows, s, float("-inf"))
    if sinks is not None:
        col = mx.broadcast_to(
            sinks.astype(mx.float32).reshape(1, -1, 1, 1),
            (*s.shape[:3], 1),
        )
        s = mx.concatenate([s, col], axis=-1)
    w = mx.softmax(s, axis=-1)
    if sinks is not None:
        w = w[..., :-1]
    return (w @ vr).astype(q.dtype)


def _check_gqa(
    D,
    kL,
    dtype,
    Hq=24,
    Hkv=4,
    tile_c=0,
    sinks=False,
    strided=False,
    splits=0,
    qL=1,
):
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, Hq, Hkv, qL, kL, D, dtype, seed=kL + D, strided=strided)
    sk = None
    if sinks:
        sk = mx.random.normal((Hq,), key=mx.random.key(D + 1)).astype(mx.float32)
        mx.eval(sk)
    got = kq.sdpa_decode_gqa(q, k, v, scale, sinks=sk, splits=splits, tile_c=tile_c)
    ref = _ref_sdpa_sinks(q, k, v, scale, sk)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    bound = REL_BOUND[dtype]
    print(
        f"  [gqa] D={D} qL={qL} kL={kL} Hq/Hkv={Hq}/{Hkv} c={tile_c} "
        f"sinks={sinks} {str(dtype)[9:]:>9}: rel={rel:.3e}"
    )
    assert rel < bound, f"D={D} kL={kL} rel {rel:.3e} >= {bound:.0e}"
    assert got.shape == q.shape


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "D,tile_c",
    [(64, 32), (64, 16), (128, 32), (128, 16), (256, 16), (256, 8), (512, 8)],
)
def test_sdpa_decode_gqa(D, tile_c, dtype):
    _check_gqa(D, kL=4096, dtype=dtype, tile_c=tile_c)


@pytest.mark.parametrize("D,tile_c", [(64, 16), (128, 16), (256, 8), (256, 4)])
def test_sdpa_decode_gqa_verify_width_needs_the_default_tile(D, tile_c):
    # Only the default tile has a verify-width kernel. Another tile raises
    # at the call, not at the kernel load.
    q, k, v = _make(1, 8, 2, 2, 256, D, mx.bfloat16, seed=D, strided=False)
    with pytest.raises(ValueError, match="query length > 1 needs tile_c"):
        kq.sdpa_decode_gqa(q, k, v, D**-0.5, tile_c=tile_c)


@pytest.mark.parametrize(
    "B,qL,D,q8,want",
    [
        (1, 1, 128, False, 16),
        (2, 1, 128, False, 32),
        (1, 2, 128, False, 32),
        (1, 1, 128, True, 32),
        (1, 1, 256, False, 16),
    ],
)
def test_sdpa_decode_gqa_default_tile(B, qL, D, q8, want, monkeypatch):
    # The default tile at each side of the head-dim-128 decode bucket. The
    # two tiles round differently at D=128, so the bits name the tile there.
    # The tile is the simdgroup kernel's, so the tensor-op pass 1 stays off.
    monkeypatch.setenv("KQ_GQA_NAX", "0")
    q, k, v = _make(B, 32, 4, qL, 16384, D, mx.float16, seed=7, strided=False)
    kw = {}
    if q8:
        (k, ks, kb), (v, vs, vb) = mx.quantize(k, 64, 8), mx.quantize(v, 64, 8)
        kw = dict(k_scales=ks, k_biases=kb, v_scales=vs, v_biases=vb)
    scale = D**-0.5
    got = kq.sdpa_decode_gqa(q, k, v, scale, **kw)
    pinned = kq.sdpa_decode_gqa(q, k, v, scale, tile_c=want, **kw)
    assert mx.array_equal(got, pinned).item()
    if qL == 1 and D == 128:
        other = 32 if want == 16 else 16
        moved = kq.sdpa_decode_gqa(q, k, v, scale, tile_c=other, **kw)
        assert not mx.array_equal(got, moved).item()


@pytest.mark.parametrize("Hq,Hkv", [(24, 4), (16, 4), (32, 8), (8, 8)])
def test_sdpa_decode_gqa_factors(Hq, Hkv):
    _check_gqa(256, kL=2048, dtype=mx.bfloat16, Hq=Hq, Hkv=Hkv)


@pytest.mark.parametrize("Hq,Hkv,D", [(16, 1, 512), (32, 4, 512)])
def test_sdpa_decode_gqa_wide_factor(Hq, Hkv, D):
    # gemma-4 12b/31b global-layer geometry (gqa 16 / 8 at hd512)
    _check_gqa(D, kL=2048, dtype=mx.bfloat16, Hq=Hq, Hkv=Hkv)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_decode_gqa_sinks(D):
    _check_gqa(D, kL=2048, dtype=mx.bfloat16, sinks=True)


@pytest.mark.parametrize("D", [64, 256, 512])
def test_sdpa_decode_gqa_strided_unaligned(D):
    # strided KV-cache prefix + a key length off every tile/split boundary
    _check_gqa(D, kL=3071, dtype=mx.bfloat16, strided=True, splits=16)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
@pytest.mark.parametrize("qL", [2, 3, 4])
def test_sdpa_gqa_verify(D, qL, dtype):
    # speculative-verify width: offset-causal queries share the staged tiles
    _check_gqa(D, kL=4096, dtype=dtype, qL=qL)


def test_sdpa_gqa_verify_gemma_geometry():
    # gemma-4-31b global layers at verify width (gqa 8 at hd512)
    _check_gqa(512, kL=8192, dtype=mx.bfloat16, Hq=32, Hkv=4, qL=4)


def test_sdpa_gqa_verify_sinks():
    _check_gqa(64, kL=2048, dtype=mx.bfloat16, sinks=True, qL=4)


@pytest.mark.parametrize("D", [64, 512])
def test_sdpa_gqa_verify_strided_unaligned(D):
    _check_gqa(D, kL=3071, dtype=mx.bfloat16, strided=True, splits=16, qL=4)


def test_sdpa_gqa_verify_short_kv():
    # kL small enough that most splits stage zero keys and whole tiles fall
    # beyond a query's causal limit: exercises the empty-split partials and
    # the fully-invalid-tile guard (finite_min max would otherwise poison
    # the sum with exp(0) terms).
    _check_gqa(64, kL=17, dtype=mx.bfloat16, splits=16, qL=4)


# One query at head_dim 512 with gqa <= 8 runs pass 1 on the tensor-op units
# on NAX GPUs once KV heads x batch x keys reaches 3072, and KQ_GQA_NAX=0
# keeps the simdgroup kernel. The op reads the variable at each call, so
# these cases run both kernels against the reference and the simdgroup
# kernel keeps its coverage on NAX machines.
@pytest.fixture(params=["0", "1"], ids=["simdgroup", "nax"])
def gqa_pass1(request, monkeypatch):
    if request.param == "1" and not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_GQA_NAX", request.param)
    return request.param


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("G", [1, 4, 8])
def test_sdpa_decode_gqa_hd512_route(gqa_pass1, G, dtype):
    _check_gqa(512, kL=4300, dtype=dtype, Hq=2 * G, Hkv=2)


@pytest.mark.parametrize("kL", [1, 255, 767, 768, 769, 1023, 1024, 1025, 2047])
def test_sdpa_decode_gqa_hd512_route_edges(gqa_pass1, kL):
    # both sides of the 3072-row switch, partial last tiles, and fewer
    # tiles than splits
    _check_gqa(512, kL=kL, dtype=mx.bfloat16, Hq=32, Hkv=4)


@pytest.mark.parametrize("splits", [1, 3, 8, 64, 128])
def test_sdpa_decode_gqa_hd512_route_splits(gqa_pass1, splits):
    # 3 leaves a short last split, 64 and 128 leave most splits empty
    _check_gqa(512, kL=4300, dtype=mx.bfloat16, Hq=32, Hkv=4, splits=splits)


@pytest.mark.parametrize(
    "Hq,Hkv,kL", [(128, 16, 200), (24, 8, 400), (40, 8, 400), (56, 8, 400)]
)
def test_sdpa_decode_gqa_hd512_route_heads(gqa_pass1, Hq, Hkv, kL):
    # fewer keys than one 256-key tile, and groups of 3, 5 and 7
    _check_gqa(512, kL=kL, dtype=mx.bfloat16, Hq=Hq, Hkv=Hkv)


def test_sdpa_decode_gqa_hd512_route_sinks_strided(gqa_pass1):
    _check_gqa(512, kL=3071, dtype=mx.bfloat16, Hq=16, Hkv=2, sinks=True, strided=True)


@pytest.mark.parametrize("layout", ["batch_major", "batch_major_lazy", "strided"])
def test_sdpa_decode_gqa_hd512_route_batch(gqa_pass1, layout):
    scale = 1.0 / (512**0.5)
    if layout == "strided":
        q, k, v = _make(3, 32, 4, 1, 2000, 512, mx.bfloat16, seed=71, strided=True)
    else:
        lazy = layout == "batch_major_lazy"
        q, k, v = _make_batch_major(3, 32, 4, 1, 2000, 512, mx.bfloat16, 70, lazy)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(3):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


@pytest.mark.parametrize(
    "B,Hq,Hkv,kL", [(4, 32, 4, 200), (16, 32, 4, 300), (2, 8, 1, 1600)]
)
def test_sdpa_decode_gqa_hd512_route_batch_splits(gqa_pass1, B, Hq, Hkv, kL):
    # a tile per split at batch 4, one automatic split at batch 16, and one
    # KV head over two batch rows
    scale = 1.0 / (512**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, kL, 512, mx.bfloat16, seed=B + kL, strided=False)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


def test_sdpa_decode_gqa_hd512_route_lse(gqa_pass1):
    D, kL = 512, 3000
    scale = 1.0 / (D**0.5)
    q, k, v = _make(2, 16, 2, 1, kL, D, mx.float16, seed=72, strided=False)
    got, lse = kq.sdpa_decode_gqa(q, k, v, scale, return_lse=True)
    kr = mx.repeat(k, 8, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) @ kr.swapaxes(-1, -2)) * scale
    lse_ref = mx.logsumexp(s, axis=-1)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, lse, ref, lse_ref)
    assert _rel(got, ref) < REL_BOUND[mx.float16]
    assert float(mx.abs(lse.reshape(lse_ref.shape) - lse_ref).max()) < 1e-3


def _gqa_pass1_pair(monkeypatch, q, k, v, scale):
    # The op reads KQ_GQA_NAX when it evaluates, so each arm evaluates
    # before the next flag is set.
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("KQ_GQA_NAX", flag)
        outs.append(kq.sdpa_decode_gqa(q, k, v, scale))
        _eval_or_skip(outs[-1])
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    mx.eval(ref)
    return outs, ref


def test_sdpa_decode_gqa_hd512_switch(monkeypatch):
    # The two kernels round differently, so KQ_GQA_NAX leaves the output
    # unchanged at 767 keys over 4 KV heads and changes it at 768, where
    # KV heads x keys reaches 3072.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    scale = 1.0 / (512**0.5)
    for kL, same in ((767, True), (768, False)):
        q, k, v = _make(1, 32, 4, 1, kL, 512, mx.bfloat16, seed=kL, strided=False)
        (off, on), ref = _gqa_pass1_pair(monkeypatch, q, k, v, scale)
        assert mx.array_equal(off, on).item() is same, f"kL={kL}"
        assert _rel(on, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize("D", [128, 512])
@pytest.mark.parametrize("pad", ["rows", "k_rows", "batch"])
def test_sdpa_decode_gqa_nax_unaligned_strides(monkeypatch, pad, D):
    # K and V rows, or K rows only, 4 elements past the head dim, or batch
    # rows 4 elements past a multiple of 8. The tensor-op kernels take
    # strides in multiples of 8 elements, so each runs the simdgroup kernel.
    kL, B = 2000, 2
    scale = 1.0 / (D**0.5)
    k0, k1, k2 = mx.random.split(mx.random.key(74), 3)
    q = mx.random.normal((B, 16, 1, D), key=k0).astype(mx.bfloat16)
    if pad in ("rows", "k_rows"):
        kb = mx.random.normal((B, 2, kL, D + 4), key=k1).astype(mx.bfloat16)
        vb = mx.random.normal((B, 2, kL, D + 4), key=k2).astype(mx.bfloat16)
        mx.eval(q, kb, vb)
        k, v = kb[..., :D], vb[..., :D]
        if pad == "k_rows":
            v = mx.contiguous(v)
            mx.eval(v)
    else:
        n = 2 * kL * D
        kb = mx.random.normal((B * (n + 4),), key=k1).astype(mx.bfloat16)
        vb = mx.random.normal((B * (n + 4),), key=k2).astype(mx.bfloat16)
        mx.eval(q, kb, vb)
        shape, strides = (B, 2, kL, D), (n + 4, kL * D, D, 1)
        k = mx.as_strided(kb, shape, strides)
        v = mx.as_strided(vb, shape, strides)
    (off, on), ref = _gqa_pass1_pair(monkeypatch, q, k, v, scale)
    for b in range(B):
        assert _rel(off[b], ref[b]) < REL_BOUND[mx.bfloat16], f"row {b}"
    assert mx.array_equal(off, on).item()


def _ref_sdpa_starts(q, k, v, scale, pads, qL):
    # per-row f32 reference on the visible tail [pads[b], kL)
    outs = []
    for b in range(q.shape[0]):
        p = int(pads[b])
        outs.append(
            _ref_sdpa(
                q[b : b + 1],
                k[b : b + 1, :, p:, :],
                v[b : b + 1, :, p:, :],
                scale,
                causal=qL > 1,
            )
        )
    return mx.concatenate(outs, axis=0)


def _check_gqa_starts(
    D,
    kL,
    dtype,
    B=4,
    Hq=24,
    Hkv=4,
    qL=1,
    pads=None,
    strided=False,
    splits=0,
):
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, qL, kL, D, dtype, seed=kL + D + B, strided=strided)
    if pads is None:
        pads = [(b * (kL - qL)) // B for b in range(B)]
    starts = mx.array(pads, dtype=mx.int32)
    mx.eval(starts)
    got = kq.sdpa_decode_gqa(q, k, v, scale, splits=splits, starts=starts)
    ref = _ref_sdpa_starts(q, k, v, scale, pads, qL)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    bound = REL_BOUND[dtype]
    print(
        f"  [gqa-starts] D={D} qL={qL} kL={kL} B={B} Hq/Hkv={Hq}/{Hkv} "
        f"pads={pads} {str(dtype)[9:]:>9}: rel={rel:.3e}"
    )
    assert rel < bound, f"D={D} kL={kL} pads={pads} rel {rel:.3e} >= {bound:.0e}"
    assert got.shape == q.shape


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_decode_gqa_starts(D, dtype):
    # left-padded batched rows: row b attends keys [pads[b], kL)
    _check_gqa_starts(D, kL=4096, dtype=dtype)


@pytest.mark.parametrize("D", [64, 512])
def test_sdpa_decode_gqa_batched_nostarts(D):
    # B > 1 without starts: the plain batched grid the ragged route
    # degenerates to at pad-0 (and a pin for batched use on its own)
    _check_gqa(D, kL=4096, dtype=mx.bfloat16)
    scale = 1.0 / (D**0.5)
    q, k, v = _make(8, 24, 4, 1, 4096, D, mx.bfloat16, seed=D, strided=False)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


# One query at head_dim 128 with gqa <= 8 takes the same switch from 64
# KV heads x batch x keys, on the fa_verify tensor-op kernel.
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("G", [1, 4, 8])
def test_sdpa_decode_gqa_hd128_route(gqa_pass1, G, dtype):
    _check_gqa(128, kL=4300, dtype=dtype, Hq=4 * G, Hkv=4)


@pytest.mark.parametrize("kL", [1, 15, 16, 17, 31, 33, 1055, 2049])
def test_sdpa_decode_gqa_hd128_route_edges(gqa_pass1, kL):
    # both sides of the 64-row switch, partial 32-key tiles, and both sides
    # of the split rule's 2048-key step
    _check_gqa(128, kL=kL, dtype=mx.bfloat16, Hq=32, Hkv=4)


@pytest.mark.parametrize("splits", [1, 3, 8, 64, 128])
def test_sdpa_decode_gqa_hd128_route_splits(gqa_pass1, splits):
    # 3 leaves a short last split, 128 leaves most splits empty
    _check_gqa(128, kL=4300, dtype=mx.bfloat16, Hq=32, Hkv=4, splits=splits)


@pytest.mark.parametrize(
    "Hq,Hkv,kL", [(128, 16, 200), (24, 8, 400), (40, 8, 400), (56, 8, 400)]
)
def test_sdpa_decode_gqa_hd128_route_heads(gqa_pass1, Hq, Hkv, kL):
    # groups of 8, 3, 5 and 7
    _check_gqa(128, kL=kL, dtype=mx.bfloat16, Hq=Hq, Hkv=Hkv)


def test_sdpa_decode_gqa_hd128_route_sinks_strided(gqa_pass1):
    _check_gqa(128, kL=3071, dtype=mx.bfloat16, Hq=32, Hkv=4, sinks=True, strided=True)


@pytest.mark.parametrize("layout", ["batch_major", "batch_major_lazy", "strided"])
def test_sdpa_decode_gqa_hd128_route_batch(gqa_pass1, layout):
    scale = 1.0 / (128**0.5)
    if layout == "strided":
        q, k, v = _make(3, 32, 4, 1, 2000, 128, mx.bfloat16, seed=81, strided=True)
    else:
        lazy = layout == "batch_major_lazy"
        q, k, v = _make_batch_major(3, 32, 4, 1, 2000, 128, mx.bfloat16, 80, lazy)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(3):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


@pytest.mark.parametrize(
    "B,Hq,Hkv,kL", [(4, 32, 4, 200), (16, 32, 4, 300), (2, 8, 1, 1600)]
)
def test_sdpa_decode_gqa_hd128_route_batch_splits(gqa_pass1, B, Hq, Hkv, kL):
    # fewer keys than splits at batch 4, two automatic splits at batch 16,
    # and one KV head over two batch rows
    scale = 1.0 / (128**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, kL, 128, mx.bfloat16, seed=B + kL, strided=False)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


def test_sdpa_decode_gqa_hd128_route_lse(gqa_pass1):
    D, kL = 128, 3000
    scale = 1.0 / (D**0.5)
    q, k, v = _make(2, 16, 2, 1, kL, D, mx.float16, seed=82, strided=False)
    got, lse = kq.sdpa_decode_gqa(q, k, v, scale, return_lse=True)
    kr = mx.repeat(k, 8, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) @ kr.swapaxes(-1, -2)) * scale
    lse_ref = mx.logsumexp(s, axis=-1)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, lse, ref, lse_ref)
    assert _rel(got, ref) < REL_BOUND[mx.float16]
    assert float(mx.abs(lse.reshape(lse_ref.shape) - lse_ref).max()) < 1e-3


@pytest.mark.parametrize("pads", [[0, 31, 1000, 4095], [4096, 4096, 17, 0]])
def test_sdpa_decode_gqa_hd128_route_starts(gqa_pass1, pads):
    # a start inside a 32-key tile, inside the last key, and rows with no
    # key left
    if 4096 in pads:
        q, k, v = _make(4, 32, 4, 1, 4096, 128, mx.bfloat16, seed=83, strided=False)
        scale = 1.0 / (128**0.5)
        got = kq.sdpa_decode_gqa(q, k, v, scale, starts=mx.array(pads, dtype=mx.int32))
        ref = _ref_sdpa_starts(q[2:], k[2:], v[2:], scale, pads[2:], 1)
        _eval_or_skip(got, ref)
        assert _rel(got[2:], ref) < REL_BOUND[mx.bfloat16]
        assert not mx.isnan(got[2:]).any().item()
        return
    _check_gqa_starts(128, kL=4096, dtype=mx.bfloat16, Hq=32, Hkv=4, pads=pads)


def test_sdpa_decode_gqa_hd128_switch(monkeypatch):
    # KQ_GQA_NAX leaves the output unchanged at 15 keys over 4 KV heads
    # and changes it at 16, where KV heads x keys reaches 64.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    scale = 1.0 / (128**0.5)
    for kL, same in ((15, True), (16, False)):
        q, k, v = _make(1, 32, 4, 1, kL, 128, mx.bfloat16, seed=kL, strided=False)
        (off, on), ref = _gqa_pass1_pair(monkeypatch, q, k, v, scale)
        assert mx.array_equal(off, on).item() is same, f"kL={kL}"
        assert _rel(on, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize(
    "D,Hq,Hkv,qL",
    [(256, 32, 4, 1), (64, 32, 4, 1), (128, 32, 2, 1), (128, 32, 4, 2)],
    ids=["hd256", "hd64", "group16", "two_queries"],
)
def test_sdpa_decode_gqa_hd128_gate_keeps_simdgroup(monkeypatch, D, Hq, Hkv, qL):
    # Other head dims, a group of 16 and two queries stay on the simdgroup
    # kernel, so KQ_GQA_NAX leaves the output unchanged.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, Hq, Hkv, qL, 4096, D, mx.bfloat16, seed=D + Hkv, strided=False)
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("KQ_GQA_NAX", flag)
        outs.append(kq.sdpa_decode_gqa(q, k, v, scale))
        _eval_or_skip(outs[-1])
    assert mx.array_equal(*outs).item()


def _hd128_split_p_runs(monkeypatch, q, k, v, scale):
    # simdgroup kernel, then the tensor-op pass at the default, with
    # KQ_GQA_NAX_SPLIT_P=0 and with =1; each evaluates before the next flag
    outs = []
    for nax, split in (("0", None), ("1", None), ("1", "0"), ("1", "1")):
        monkeypatch.setenv("KQ_GQA_NAX", nax)
        if split is None:
            monkeypatch.delenv("KQ_GQA_NAX_SPLIT_P", raising=False)
        else:
            monkeypatch.setenv("KQ_GQA_NAX_SPLIT_P", split)
        outs.append(kq.sdpa_decode_gqa(q, k, v, scale))
        _eval_or_skip(outs[-1])
    return outs


def test_sdpa_decode_gqa_hd128_split_p(monkeypatch):
    # The tensor op takes a float P at reduced precision, which doubles the
    # float16 error against fp32. KQ_GQA_NAX_SPLIT_P=1 splits P and keeps
    # the simdgroup kernel's error; the default does not split.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    D, kL = 128, 8192
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, 32, 4, 1, kL, D, mx.float16, seed=84, strided=False)
    simd, default, off, on = _hd128_split_p_runs(monkeypatch, q, k, v, scale)
    f32 = [x.astype(mx.float32) for x in (q, k, v)]
    ref = mx.fast.scaled_dot_product_attention(*f32, scale=scale)
    mx.eval(ref)

    def rms(x):
        e = x.astype(mx.float32) - ref
        return float(mx.sqrt((e * e).mean()))

    assert mx.array_equal(default, off).item()
    assert rms(on) <= 1.1 * rms(simd), (rms(on), rms(simd))
    assert rms(off) > 1.5 * rms(simd), (rms(off), rms(simd))
    assert _rel(on, ref.astype(mx.float16)) < REL_BOUND[mx.float16]


def _make_batch_major(B, Hq, Hkv, qL, kL, D, dtype, seed, lazy):
    """q plus K and V as transposed views of [B, kL, Hkv, D] buffers, the
    layout of a projection before any cache: the batch stride is
    kL * Hkv * D, not Hkv times the head stride. lazy leaves the views
    unevaluated, so the op sees them without real strides at build time."""
    key = mx.random.key(seed)
    k0, k1, k2 = mx.random.split(key, 3)
    q = mx.random.normal((B, Hq, qL, D), key=k0).astype(dtype)
    kb = mx.random.normal((B, kL, Hkv, D), key=k1).astype(dtype)
    vb = mx.random.normal((B, kL, Hkv, D), key=k2).astype(dtype)
    mx.eval(q, kb, vb)
    k = kb.transpose(0, 2, 1, 3)
    v = vb.transpose(0, 2, 1, 3)
    if not lazy:
        mx.eval(k, v)
    return q, k, v


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("qL", [1, 3])
@pytest.mark.parametrize("D", [256, 512])
def test_sdpa_vector_batch_major_kv(D, qL, lazy):
    # every batch row reads its own keys when the batch stride is not
    # n_kv_heads * head stride
    scale = 1.0 / (D**0.5)
    q, k, v = _make_batch_major(2, 16, 4, qL, 1500, D, mx.bfloat16, D + qL, lazy)
    got = kq.sdpa_vector(q, k, v, scale, causal=qL > 1)
    ref = _ref_sdpa(q, k, v, scale, qL > 1)
    _eval_or_skip(got, ref)
    for b in range(2):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("qL", [1, 2])
@pytest.mark.parametrize("D", [64, 512])
def test_sdpa_decode_gqa_batch_major_kv(D, qL, lazy):
    scale = 1.0 / (D**0.5)
    q, k, v = _make_batch_major(3, 32, 4, qL, 3000, D, mx.bfloat16, D + qL, lazy)
    got = kq.sdpa_decode_gqa(q, k, v, scale)
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(3):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


def test_sdpa_paged_batch_major_kv():
    # every page selected on a batch-major cache == the dense reference
    import numpy as np

    B, Hq, Hkv, D, S = 2, 16, 4, 128, 2048
    scale = 1.0 / (D**0.5)
    q, k, v = _make_batch_major(B, Hq, Hkv, 1, S, D, mx.bfloat16, 61, False)
    tot = S // 32
    pg = np.broadcast_to(np.arange(tot, dtype=np.int32), (B, Hkv, tot)).copy()
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, mx.array(pg))
    ref = _ref_sdpa_sinks(q, k, v, scale, None)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


def test_sdpa_cascade_batch_major_private_kv():
    # the per-row leg of the cascade reads batch-major private keys
    B, Hq, Hkv, D = 3, 32, 8, 128
    P, Sp = 1023, 257
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=62, strided=False)
    q, k_pr, v_pr = _make_batch_major(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, 63, False)
    k_full = mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    v_full = mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    ref = _ref_sdpa_sinks(q, k_full, v_full, scale, None)
    got = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.bfloat16], f"row {b} rel {rel:.3e}"


def _q8_batch_major(B, Hkv, S, D, seed):
    # q8 wire as batch-major views, plus the reference it dequantizes to
    x = mx.random.normal((B, S, Hkv, D), key=mx.random.key(seed)).astype(mx.float16)
    w, sc, bi = mx.quantize(x, group_size=64, bits=8)
    mx.eval(w, sc, bi)
    ref = mx.dequantize(w, sc, bi, group_size=64, bits=8).transpose(0, 2, 1, 3)

    def t(a):
        return a.transpose(0, 2, 1, 3)

    return t(w), t(sc), t(bi), ref


def test_sdpa_decode_gqa_q8_batch_major():
    # batch-major q8 wire reads the right rows; its scale and bias operands
    # must keep batch and heads contiguous, and a batch-major view of them
    # raises instead of reading another row's groups
    B, Hq, Hkv, S, D = 2, 16, 4, 1024, 128
    scale = 1.0 / (D**0.5)
    q = mx.random.normal((B, Hq, 1, D), key=mx.random.key(64)).astype(mx.float16)
    kw, ks, kb, kref = _q8_batch_major(B, Hkv, S, D, 65)
    vw, vs, vb, vref = _q8_batch_major(B, Hkv, S, D, 66)
    packed = [mx.contiguous(a) for a in (ks, kb, vs, vb)]
    got = kq.sdpa_decode_gqa(
        q,
        kw,
        vw,
        scale,
        k_scales=packed[0],
        k_biases=packed[1],
        v_scales=packed[2],
        v_biases=packed[3],
    )
    ref = _ref_sdpa_sinks(q, kref, vref, scale, None)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.float16], f"row {b} rel {rel:.3e}"
    mx.eval(ks, kb, vs, vb)
    with pytest.raises(RuntimeError, match="batch-contiguous heads"):
        mx.eval(
            kq.sdpa_decode_gqa(
                q,
                kw,
                vw,
                scale,
                k_scales=ks,
                k_biases=kb,
                v_scales=vs,
                v_biases=vb,
            )
        )


def test_sdpa_batch_size_mismatch():
    # K, V or q8 operands with another batch size than q raise instead of
    # reading past the arrays
    q, k, v = _make(2, 16, 4, 1, 256, 128, mx.float16, seed=67, strided=False)
    with pytest.raises(ValueError, match="batch size"):
        kq.sdpa_decode_gqa(q, k[:1], v[:1], 1.0)
    q5, k5, v5 = _make(2, 16, 4, 1, 256, 512, mx.bfloat16, seed=68, strided=False)
    with pytest.raises(ValueError, match="batch size"):
        kq.sdpa_vector(q5, k5, v5[:1], 1.0)
    kw, ks, kb = _q8(k)
    vw, vs, vb = _q8(v)
    with pytest.raises(ValueError, match="scales/biases"):
        kq.sdpa_decode_gqa(
            q, kw, vw, 1.0, k_scales=ks[:1], k_biases=kb, v_scales=vs, v_biases=vb
        )


def test_sdpa_cascade_q8_batch_major_private():
    # the per-row leg reads a batch-major private q8 wire, and batch-major
    # private scales and biases raise at evaluation
    B, Hq, Hkv, D, P, Sp = 2, 16, 4, 128, 511, 257
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.float16, seed=75, strided=False)
    ksh, vsh = _q8(k_sh), _q8(v_sh)
    q = mx.random.normal((B, Hq, 1, D), key=mx.random.key(76)).astype(mx.float16)
    kw, ks, kb, kref = _q8_batch_major(B, Hkv, Sp, D, 77)
    vw, vs, vb, vref = _q8_batch_major(B, Hkv, Sp, D, 78)

    def call(ops):
        return kq.sdpa_decode_gqa_cascade(
            q,
            ksh[0],
            vsh[0],
            kw,
            vw,
            scale,
            k_shared_scales=ksh[1],
            k_shared_biases=ksh[2],
            v_shared_scales=vsh[1],
            v_shared_biases=vsh[2],
            k_priv_scales=ops[0],
            k_priv_biases=ops[1],
            v_priv_scales=ops[2],
            v_priv_biases=ops[3],
        )

    got = call([mx.contiguous(a) for a in (ks, kb, vs, vb)])
    k_sd = mx.dequantize(*ksh, group_size=64, bits=8)
    v_sd = mx.dequantize(*vsh, group_size=64, bits=8)
    k_full = mx.concatenate([mx.broadcast_to(k_sd, (B, Hkv, P, D)), kref], axis=2)
    v_full = mx.concatenate([mx.broadcast_to(v_sd, (B, Hkv, P, D)), vref], axis=2)
    ref = _ref_sdpa_sinks(q, k_full, v_full, scale, None)
    _eval_or_skip(got, ref)
    for b in range(B):
        rel = _rel(got[b], ref[b])
        assert rel < REL_BOUND[mx.float16], f"row {b} rel {rel:.3e}"
    mx.eval(ks, kb, vs, vb)
    with pytest.raises(RuntimeError, match="batch-contiguous heads"):
        mx.eval(call([ks, kb, vs, vb]))


def test_sdpa_decode_gqa_starts_zero_matches_plain(gqa_pass1):
    # all-zero starts must match the no-starts call on the same inputs, on
    # either pass 1. The tensor-op kernel runs the same arithmetic at a
    # start of 0, so its output is bit-identical.
    scale = 1.0 / (512**0.5)
    q, k, v = _make(4, 24, 4, 1, 2048, 512, mx.bfloat16, seed=3, strided=False)
    starts = mx.zeros((4,), dtype=mx.int32)
    a = kq.sdpa_decode_gqa(q, k, v, scale, starts=starts)
    b = kq.sdpa_decode_gqa(q, k, v, scale)
    _eval_or_skip(a, b)
    assert _rel(a, b) < 1e-6
    if gqa_pass1 == "1":
        assert mx.array_equal(a, b).item()


# Left-padded rows at head_dim 512 on both pass 1 kernels: pad 0, a pad on
# a 256-key tile boundary, a pad mid-tile, the maximum in-contract pad (one
# visible key), pads that leave whole splits empty, the serve pads of three
# rows one prefill tick apart, and the gemma-4 31b global layer at batch 8.
@pytest.mark.parametrize(
    "kL,B,Hq,Hkv,pads,splits,dtype",
    [
        (3071, 4, 32, 4, [0, 1024, 1543, 3070], 16, mx.bfloat16),
        (3071, 4, 32, 4, [0, 1024, 1543, 3070], 0, mx.float16),
        (4300, 2, 16, 2, [3000, 4299], 64, mx.bfloat16),
        (4300, 3, 32, 4, [0, 1, 2], 0, mx.bfloat16),
        (8192, 8, 32, 4, None, 0, mx.bfloat16),
    ],
)
def test_sdpa_decode_gqa_hd512_route_starts(
    gqa_pass1, kL, B, Hq, Hkv, pads, splits, dtype
):
    _check_gqa_starts(
        512,
        kL=kL,
        dtype=dtype,
        B=B,
        Hq=Hq,
        Hkv=Hkv,
        pads=pads,
        strided=True,
        splits=splits,
    )


def test_sdpa_decode_gqa_hd512_starts_takes_nax(monkeypatch):
    # With starts the tensor-op pass 1 runs from the same 3072-row switch,
    # so KQ_GQA_NAX changes the output there (the kernels round
    # differently).
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    scale = 1.0 / (512**0.5)
    q, k, v = _make(3, 32, 4, 1, 2000, 512, mx.bfloat16, seed=81, strided=False)
    pads = [0, 1, 2]
    starts = mx.array(pads, dtype=mx.int32)
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("KQ_GQA_NAX", flag)
        outs.append(kq.sdpa_decode_gqa(q, k, v, scale, starts=starts))
        _eval_or_skip(outs[-1])
    ref = _ref_sdpa_starts(q, k, v, scale, pads, 1)
    mx.eval(ref)
    assert not mx.array_equal(outs[0], outs[1]).item()
    for out in outs:
        assert _rel(out, ref) < REL_BOUND[mx.bfloat16]


def test_sdpa_decode_gqa_hd512_starts_skips_pad_rows(monkeypatch):
    # The tensor-op pass 1 never reads K or V below a row's start: NaN in
    # every pad row, including the pad keys of a partly padded tile, leaves
    # the output finite and equal to the reference.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_GQA_NAX", "1")
    D, kL, B = 512, 2000, 3
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, 32, 4, 1, kL, D, mx.bfloat16, seed=82, strided=False)
    pads = [0, 300, 1031]
    pos = mx.arange(kL).reshape(1, 1, kL, 1)
    pad = pos < mx.array(pads).reshape(B, 1, 1, 1)
    nan = mx.array(float("nan"), dtype=mx.bfloat16)
    kn = mx.where(pad, nan, k)
    vn = mx.where(pad, nan, v)
    starts = mx.array(pads, dtype=mx.int32)
    got = kq.sdpa_decode_gqa(q, kn, vn, scale, starts=starts)
    ref = _ref_sdpa_starts(q, k, v, scale, pads, 1)
    _eval_or_skip(got, ref)
    assert mx.isfinite(got.astype(mx.float32)).all().item()
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize("qL", [2, 4])
def test_sdpa_decode_gqa_starts_verify(qL):
    # verify width on left-padded rows: the block occupies the last qL
    # positions of every row regardless of its pad (end-aligned causal)
    _check_gqa_starts(512, kL=4096, dtype=mx.bfloat16, qL=qL)


def test_sdpa_decode_gqa_starts_edges():
    # pad 0, a pad on a tile boundary, a pad mid-tile, and the maximum
    # in-contract pad (one visible key at qL=1: output equals that value row)
    _check_gqa_starts(
        512,
        kL=3071,
        dtype=mx.bfloat16,
        B=4,
        pads=[0, 1024, 1543, 3070],
        strided=True,
        splits=16,
    )


@pytest.mark.parametrize("Hq,Hkv", [(32, 4), (16, 1)])
def test_sdpa_decode_gqa_starts_gemma_geometry(Hq, Hkv):
    # gemma-4 31b (gqa 8) and 12b (gqa 16, single kv head) global layers
    _check_gqa_starts(512, kL=8192, dtype=mx.bfloat16, B=8, Hq=Hq, Hkv=Hkv)


def test_sdpa_decode_gqa_starts_validation():
    q, k, v = _make(4, 24, 4, 1, 512, 64, mx.bfloat16, seed=5, strided=False)
    with pytest.raises(ValueError, match="one element per batch row"):
        kq.sdpa_decode_gqa(q, k, v, 0.125, starts=mx.zeros((3,), mx.int32))
    with pytest.raises(ValueError, match="int32"):
        kq.sdpa_decode_gqa(q, k, v, 0.125, starts=mx.zeros((4,), mx.int64))


def _ref_sdpa_ends(q, k, v, scale, starts, ends, qL):
    # per-row f32 reference on the visible window [starts[b], ends[b]); a
    # row with no visible key reads as empty (zero output)
    outs = []
    for b in range(q.shape[0]):
        s, e = int(starts[b]), int(ends[b])
        if e <= s:
            outs.append(mx.zeros_like(q[b : b + 1]))
            continue
        outs.append(
            _ref_sdpa(
                q[b : b + 1],
                k[b : b + 1, :, s:e, :],
                v[b : b + 1, :, s:e, :],
                scale,
                causal=qL > 1,
            )
        )
    return mx.concatenate(outs, axis=0)


def _check_gqa_ends(
    D,
    kL,
    dtype,
    ends,
    starts=None,
    Hq=24,
    Hkv=4,
    qL=1,
    strided=False,
    splits=0,
):
    B = len(ends)
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, qL, kL, D, dtype, seed=kL + D + B + qL, strided=strided)
    starts = [0] * B if starts is None else list(starts)
    kw = {"ends": mx.array(ends, dtype=mx.int32)}
    if any(starts):
        kw["starts"] = mx.array(starts, dtype=mx.int32)
    got = kq.sdpa_decode_gqa(q, k, v, scale, splits=splits, **kw)
    ref = _ref_sdpa_ends(q, k, v, scale, starts, ends, qL)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    bound = REL_BOUND[dtype]
    print(
        f"  [gqa-ends] D={D} qL={qL} kL={kL} B={B} starts={starts} ends={ends} "
        f"{str(dtype)[9:]:>9}: rel={rel:.3e}"
    )
    assert rel < bound, f"D={D} kL={kL} ends={ends} rel {rel:.3e} >= {bound:.0e}"
    assert got.shape == q.shape


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_decode_gqa_ends(D, dtype):
    # ragged batched rows over one capacity: a row at capacity, a row whose
    # end lands mid-chunk, a row with a start and a row with one key
    _check_gqa_ends(
        D, kL=4096, dtype=dtype, starts=[0, 0, 300, 0], ends=[4096, 2999, 1537, 1]
    )


@pytest.mark.parametrize("qL", [2, 4])
def test_sdpa_decode_gqa_ends_verify(qL):
    # verify width on ragged rows: the causal block occupies the last qL
    # positions before each row's own end, and a row with exactly qL keys
    # above its start is the shortest in-contract row
    _check_gqa_ends(
        512,
        kL=4096,
        dtype=mx.bfloat16,
        qL=qL,
        starts=[0, 100, 2048, 0],
        ends=[4096, 3500, 2048 + qL, 4000],
    )


@pytest.mark.parametrize("start", [0, 10])
def test_sdpa_decode_gqa_ends_short_bodies(start):
    # body lengths 0, 1, C - 1, C and C + 1 (C = 32 at head dim 128) in one
    # batch, at pad 0 and straddling a tile boundary; the empty row reads as
    # zero output and the others as one or two partially valid tiles
    lens = [0, 1, 31, 32, 33, 1024 - start]
    _check_gqa_ends(
        128,
        kL=1024,
        dtype=mx.float16,
        starts=[start] * len(lens),
        ends=[start + n for n in lens],
        splits=8,
    )


def test_sdpa_decode_gqa_ends_at_capacity_matches_plain(monkeypatch):
    # ends at kL on every row must match the no-ends call on the same
    # inputs, with and without starts. A call with ends keeps the simdgroup
    # pass 1, so the plain call is pinned to it too.
    monkeypatch.setenv("KQ_GQA_NAX", "0")
    scale = 1.0 / (512**0.5)
    q, k, v = _make(4, 24, 4, 1, 2048, 512, mx.bfloat16, seed=7, strided=False)
    ends = mx.full((4,), 2048, dtype=mx.int32)
    starts = mx.array([0, 700, 1024, 2047], dtype=mx.int32)
    a = kq.sdpa_decode_gqa(q, k, v, scale, ends=ends)
    b = kq.sdpa_decode_gqa(q, k, v, scale)
    c = kq.sdpa_decode_gqa(q, k, v, scale, starts=starts, ends=ends)
    d = kq.sdpa_decode_gqa(q, k, v, scale, starts=starts)
    _eval_or_skip(a, b, c, d)
    assert _rel(a, b) < 1e-6
    assert _rel(c, d) < 1e-6


def test_sdpa_decode_gqa_ends_lse_matches_per_row():
    # the lse a ragged batch returns is each row's own normalizer: it must
    # match a single-row call over that row's window
    D, kL = 128, 2048
    scale = 1.0 / (D**0.5)
    starts, ends = [0, 64, 1000, 0], [2048, 1500, 1033, 40]
    q, k, v = _make(4, 8, 2, 1, kL, D, mx.float16, seed=11, strided=False)
    got, lse = kq.sdpa_decode_gqa(
        q,
        k,
        v,
        scale,
        starts=mx.array(starts, dtype=mx.int32),
        ends=mx.array(ends, dtype=mx.int32),
        return_lse=True,
    )
    _eval_or_skip(got, lse)
    for b, (s, e) in enumerate(zip(starts, ends, strict=True)):
        ref, lse_ref = kq.sdpa_decode_gqa(
            q[b : b + 1],
            k[b : b + 1, :, s:e],
            v[b : b + 1, :, s:e],
            scale,
            return_lse=True,
        )
        _eval_or_skip(ref, lse_ref)
        assert _rel(got[b : b + 1], ref) < REL_BOUND[mx.float16]
        assert float(mx.abs(lse[b : b + 1] - lse_ref).max()) < 1e-3


def test_sdpa_decode_gqa_ends_validation():
    q, k, v = _make(4, 24, 4, 1, 512, 64, mx.bfloat16, seed=5, strided=False)
    with pytest.raises(ValueError, match="one element per batch row"):
        kq.sdpa_decode_gqa(q, k, v, 0.125, ends=mx.full((3,), 512, mx.int32))
    with pytest.raises(ValueError, match="int32"):
        kq.sdpa_decode_gqa(q, k, v, 0.125, ends=mx.full((4,), 512, mx.int64))


def _ref_sdpa_fold(q, k, v, scale, q_len):
    """f32 reference for the GQA-folded verify layout: q [B, Hkv, G*qL, D]
    attends its own kv head directly; folded row r is causally clamped to
    key <= kL - qL + (r % qL)."""
    s = (q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)) * scale
    n_rows, kL = q.shape[2], k.shape[2]
    lims = (kL - q_len + mx.arange(n_rows) % q_len).reshape(n_rows, 1)
    cols = mx.arange(kL).reshape(1, kL)
    s = mx.where(cols <= lims, s, float("-inf"))
    w = mx.softmax(s, axis=-1)
    return (w @ v.astype(mx.float32)).astype(q.dtype)


def _check_fa(D, qL, kL, dtype, Hkv=4, G=6, strided=False, splits=0):
    n_rows = G * qL
    scale = 1.0 / (D**0.5)
    q, k, v = _make(
        1, Hkv, Hkv, n_rows, kL, D, dtype, seed=qL * 13 + kL + D, strided=strided
    )
    got = kq.sdpa_fa_verify(q, k, v, scale, q_len=qL, splits=splits)
    ref = _ref_sdpa_fold(q, k, v, scale, qL)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    bound = REL_BOUND[dtype]
    tag = "strided" if strided else "contig"
    print(
        f"  [fa] D={D} qL={qL} G={G} kL={kL} Hkv={Hkv} {str(dtype)[9:]:>9} "
        f"{tag}: rel={rel:.3e}"
    )
    assert rel < bound, f"D={D} qL={qL} G={G} kL={kL} rel {rel:.3e} >= {bound:.0e}"
    assert got.shape == q.shape


# At head_dim 128 and 256 with up to 64 folded rows, sdpa_fa_verify runs
# pass 1 on the tensor-op units on NAX GPUs, and KQ_FA_VERIFY_NAX=0 keeps
# the simdgroup-matrix kernel. The op reads the variable at each call, so
# these cases run both kernels against the reference.
@pytest.fixture(params=["0", "1"], ids=["simdgroup", "nax"])
def fa_pass1(request, monkeypatch):
    if request.param == "1" and not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_FA_VERIFY_NAX", request.param)
    return request.param


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
@pytest.mark.parametrize("qL", [2, 3, 4, 5, 6, 7, 8])
def test_sdpa_fa_verify(D, qL, dtype, fa_pass1):
    _check_fa(D, qL, kL=4096, dtype=dtype, G=4)


def test_sdpa_fa_verify_qwen_geometry():
    # qwen3.5/3.6 full-attn fold: 24 rows = G6 x qL4 at hd256
    _check_fa(256, 4, kL=8192, dtype=mx.bfloat16, Hkv=4, G=6)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_decode(D, dtype, fa_pass1):
    # q_len == 1: plain GQA decode on the matrix units (every folded row
    # attends the full KV). 122b shape: G16 x qL1 at hd256, 2 kv heads;
    # same fold on the hd512 d-split kernel.
    _check_fa(D, 1, kL=8192, dtype=dtype, Hkv=2, G=16)


def test_sdpa_fa_verify_gemma_geometry():
    # gemma-4-31b global layers: 32 rows = G8 x qL4 at hd512 (d-split kernel)
    _check_fa(512, 4, kL=8192, dtype=mx.bfloat16, Hkv=4, G=8)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_full_tile(D, fa_pass1):
    # n_rows == 32 fills the tile exactly (no padding rows), qL at the cap
    _check_fa(D, 8, kL=4096, dtype=mx.bfloat16, Hkv=2, G=4)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_partial_warp(D, fa_pass1):
    # n_rows == 18: the third row strip covers rows 16..17 plus padding
    _check_fa(D, 6, kL=2048, dtype=mx.bfloat16, G=3)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_strided_unaligned(D, dtype, fa_pass1):
    # strided KV-cache prefix + a key length off every tile/split boundary
    _check_fa(D, 4, kL=3071, dtype=dtype, strided=True, splits=16)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_short_kv(D, fa_pass1):
    # kL small enough that most splits stage zero keys: their empty partials
    # (max = finite_min, sum = 0) must merge as weight zero
    _check_fa(D, 4, kL=17, dtype=mx.bfloat16, splits=16, G=6)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_min_kv(D, fa_pass1):
    # kL == qL floor: row 0 attends exactly one key, every row masked hard
    _check_fa(D, 4, kL=4, dtype=mx.bfloat16, G=6)


@pytest.mark.parametrize("D", [64, 128, 256, 512])
def test_sdpa_fa_verify_causal_split_straddle(D, fa_pass1):
    # the last qL keys straddle a split boundary (splits=128, kL=4098 puts
    # keys 4096..4097 alone in the final split): that split is entirely past
    # the low rows' causal limits, exercising the dead-row guard in a
    # non-empty split
    _check_fa(D, 4, kL=4098, dtype=mx.bfloat16, splits=128, G=6)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_sdpa_fa_verify_bq64_full_tile(dtype, fa_pass1):
    # gqa16 x qL4 = 64 rows (qwen3.5-122b-a10b verify fold): fills the BQ=64
    # tile exactly
    _check_fa(256, 4, kL=4096, dtype=dtype, Hkv=2, G=16)


@pytest.mark.parametrize("G,qL", [(10, 6), (7, 7), (14, 4)])
def test_sdpa_fa_verify_bq64_padded(G, qL, fa_pass1):
    # 49..63 rows: BQ=64 with padding rows in the upper simdgroups
    _check_fa(256, qL, kL=2048, dtype=mx.bfloat16, Hkv=2, G=G)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sdpa_fa_verify_bq48_full_tile(D, dtype, fa_pass1):
    # gqa6 x qL8 = 48 rows (qwen3.x full attention at a DFlash 2 block of
    # 8): fills the BQ=48 tile exactly
    _check_fa(D, 8, kL=4096, dtype=dtype, Hkv=4, G=6)


@pytest.mark.parametrize("G,qL", [(8, 5), (6, 6), (6, 7), (12, 4)])
def test_sdpa_fa_verify_bq48_padded(G, qL, fa_pass1):
    # 33..48 rows: BQ=48, padding rows in the top simdgroup below 48
    _check_fa(256, qL, kL=2048, dtype=mx.bfloat16, Hkv=2, G=G)


def test_sdpa_fa_verify_bq48_strided_split_straddle(fa_pass1):
    # the last qL keys alone in the final split, over a strided cache view
    _check_fa(256, 8, kL=4098, dtype=mx.bfloat16, Hkv=4, G=6, strided=True, splits=128)


def test_sdpa_fa_verify_bq64_strided_kv(fa_pass1):
    _check_fa(256, 4, kL=3071, dtype=mx.bfloat16, Hkv=2, G=16, strided=True, splits=16)


@pytest.mark.parametrize(
    "D,Hkv,G,qL,kL,want",
    [
        (256, 2, 12, 2, 4096, 64),  # fills 512 simdgroups at 2 kv heads
        (256, 4, 6, 8, 16384, 32),  # 48-row fold at 16k keys keeps the bucket
        (256, 4, 6, 8, 16385, 128),  # 48-row fold past 16k keys
        (512, 2, 4, 8, 2048, 32),  # d-split kernel, 8 simdgroups each
        (128, 4, 8, 4, 1040, 32),  # at most one split per 32 keys
        (256, 2, 12, 2, 700, 16),  # under 1024 keys the cap stays at 16
        (64, 8, 4, 8, 8192, 32),  # 1024 simdgroups at head_dim <= 128
    ],
)
def test_sdpa_fa_verify_default_splits(D, Hkv, G, qL, kL, want, monkeypatch):
    # On the large GPU classes splits=0 raises the count past the decode
    # bucket to fill the GPU; elsewhere it keeps the bucket. Counts of the
    # simdgroup-matrix pass 1 at 40 cores (test_core_count_launch.py has 80).
    monkeypatch.setenv("KQ_FA_VERIFY_NAX", "0")
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    if mx.device_info()["architecture"][-1] not in "scd":
        want = 16 if kL <= 8192 else 32
    _check_default_splits(D, Hkv, G, qL, kL, want)


def _check_default_splits(D, Hkv, G, qL, kL, want):
    q, k, v = _make(1, Hkv, Hkv, G * qL, kL, D, mx.bfloat16, seed=kL + D, strided=False)
    scale = 1.0 / (D**0.5)
    got = kq.sdpa_fa_verify(q, k, v, scale, q_len=qL)
    pinned = kq.sdpa_fa_verify(q, k, v, scale, q_len=qL, splits=want)
    ref = _ref_sdpa_fold(q, k, v, scale, qL)
    _eval_or_skip(got, pinned, ref)
    assert mx.array_equal(got, pinned)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize(
    "D,Hkv,G,qL,kL,want",
    [
        (256, 1, 8, 4, 8192, 64),  # 64 threadgroups on one kv head
        (256, 2, 12, 2, 4096, 32),
        (256, 4, 6, 8, 16385, 16),  # no rise past 16k keys
        (128, 8, 4, 4, 4096, 8),
        (128, 16, 2, 4, 4096, 4),  # never under 4
        (128, 32, 1, 8, 4096, 4),
        (256, 4, 6, 4, 1023, 8),  # at least 64 keys per split
        (256, 2, 12, 2, 700, 8),
        (256, 4, 6, 6, 17, 4),
        (128, 3, 8, 2, 4096, 16),  # 3 kv heads count as 4
    ],
)
def test_sdpa_fa_verify_nax_default_splits(D, Hkv, G, qL, kL, want, monkeypatch):
    # splits=0 on the tensor-op pass 1 aims at about 64 threadgroups at 40
    # cores.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    _check_default_splits(D, Hkv, G, qL, kL, want)


# KQ_FA_VERIFY_NAX_WN sets the simdgroups across the head dim of the
# tensor-op pass 1: every value it takes, over row strips 1 to 4, partial
# strips, split counts that leave splits without keys, and a strided cache
# view with a key count off every tile.
@pytest.mark.parametrize(
    "D,wn", [(128, "1"), (128, "2"), (256, "2"), (256, "4")], ids=str
)
@pytest.mark.parametrize(
    "G,qL,kL,splits,strided",
    [
        (6, 1, 3071, 0, True),
        (6, 4, 3071, 16, True),
        (6, 6, 4098, 128, False),
        (6, 8, 300, 1, False),
        (16, 4, 2048, 2, True),
        (3, 7, 17, 16, False),
        (1, 5, 5, 0, False),
        (64, 1, 4300, 0, True),
    ],
)
def test_sdpa_fa_verify_nax_wn(D, wn, G, qL, kL, splits, strided, monkeypatch):
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_FA_VERIFY_NAX", "1")
    monkeypatch.setenv("KQ_FA_VERIFY_NAX_WN", wn)
    for dtype in (mx.bfloat16, mx.float16):
        _check_fa(D, qL, kL=kL, dtype=dtype, Hkv=2, G=G, strided=strided, splits=splits)


# A KQ_FA_VERIFY_NAX_WN value outside the head dim's set warns once on
# stderr and keeps the default split: the same bits as the lever unset.
@pytest.mark.parametrize("D,bad", [(128, "4"), (256, "1"), (256, "3"), (128, "x")])
def test_sdpa_fa_verify_nax_wn_out_of_set(D, bad, monkeypatch, capfd):
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    monkeypatch.setenv("KQ_FA_VERIFY_NAX", "1")
    q, k, v = _make(1, 2, 2, 6 * 4, 1000, D, mx.bfloat16, seed=D, strided=False)
    scale = 1.0 / (D**0.5)
    out = {}
    for value in (None, bad):
        if value is None:
            monkeypatch.delenv("KQ_FA_VERIFY_NAX_WN", raising=False)
        else:
            monkeypatch.setenv("KQ_FA_VERIFY_NAX_WN", value)
        out[value] = kq.sdpa_fa_verify(q, k, v, scale, q_len=4, splits=8)
        _eval_or_skip(out[value])
    assert mx.array_equal(out[None], out[bad]).item()
    err = capfd.readouterr().err
    assert f"KQ_FA_VERIFY_NAX_WN={bad} is not" in err, err


@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("qL", [1, 2, 3, 4, 5, 6, 7, 8])
def test_sdpa_fa_verify_nax_matches_simdgroup(D, qL, monkeypatch):
    # Both pass 1 kernels write the same partials layout to the same merge:
    # at one split count they agree to bfloat16 rounding of the output.
    if not kq.nax_available():
        pytest.skip("the tensor-op pass 1 needs NAX")
    G = 6
    q, k, v = _make(1, 4, 4, G * qL, 4300, D, mx.bfloat16, seed=qL + D, strided=True)
    scale = 1.0 / (D**0.5)
    out = {}
    for lever in ("0", "1"):
        monkeypatch.setenv("KQ_FA_VERIFY_NAX", lever)
        out[lever] = kq.sdpa_fa_verify(q, k, v, scale, q_len=qL, splits=16)
        _eval_or_skip(out[lever])
    assert _rel(out["1"], out["0"]) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("G", [32, 64])
def test_sdpa_fa_verify_cascade_fold(D, G, fa_pass1):
    # shared-prefix cascade: B batch rows folded kv-head-major into the row
    # axis at q_len 1 (every row attends the full prefix); G=64 fills the
    # BQ=64 tile at the register-resident head dims
    _check_fa(D, 1, kL=6144, dtype=mx.bfloat16, Hkv=2, G=G)


@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize(
    "lo,hi", [(7, 2062), (0, 2055), (3, 2058), (40, 1500), (None, 2050), (5, None)]
)
def test_sdpa_fa_verify_bounds(D, lo, hi, fa_pass1):
    # A sliding-window draft over a ring buffer: the keys run [starts, ends)
    # of a capacity view and the causal block ends at ends, both on the GPU.
    # It matches the unbounded op's reference over the slice.
    qL, G, N = 8, 4, 2062
    q, k, v = _make(
        1, 8, 8, G * qL, N, D, mx.bfloat16, seed=D + (lo or 0), strided=True
    )
    scale = 1.0 / (D**0.5)
    starts = None if lo is None else mx.array([lo], dtype=mx.int32)
    ends = None if hi is None else mx.array([hi], dtype=mx.int32)
    got = kq.sdpa_fa_verify(q, k, v, scale, qL, starts=starts, ends=ends)
    a, b = lo or 0, N if hi is None else hi
    ref = _ref_sdpa_fold(q, k[:, :, a:b], v[:, :, a:b], scale, qL)
    _eval_or_skip(got, ref)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "lo,hi,win",
    [
        (None, None, 2048),
        (None, None, 64),
        (None, None, 4096),
        (0, 2055, 2048),
        (7, 2062, 2048),
        (3, 2058, 128),
        (0, 120, 2048),
        (5, 200, 1),
    ],
)
def test_sdpa_fa_verify_window(D, dtype, lo, hi, win, fa_pass1):
    # Causal sliding-window draft over a ring buffer: folded row r (query
    # index i = r % qL) attends keys in [max(start, lim - win + 1), lim],
    # where lim = end - qL + i. Covers both NAX and simdgroup pass 1, window
    # shorter and longer than the key span, and GPU starts/ends bounds.
    qL, G, N = 8, 4, 2062
    q, k, v = _make(
        1, 2, 2, G * qL, N, D, dtype, seed=D + win + (lo or 0), strided=True
    )
    scale = 1.0 / (D**0.5)
    starts = None if lo is None else mx.array([lo], dtype=mx.int32)
    ends = None if hi is None else mx.array([hi], dtype=mx.int32)
    got = kq.sdpa_fa_verify(q, k, v, scale, qL, starts=starts, ends=ends, window=win)
    a, b = lo or 0, N if hi is None else hi
    qf = q.astype(mx.float32).reshape(1, 2, G, qL, D)
    kf = k[:, :, a:b].astype(mx.float32)
    vf = v[:, :, a:b].astype(mx.float32)
    L_sub = b - a
    pos_q = mx.arange(L_sub - qL, L_sub)[:, None]
    pos_k = mx.arange(L_sub)[None, :]
    mask = (pos_k <= pos_q) & (pos_k >= pos_q - win + 1)
    outs = []
    for g in range(G):
        scores = (qf[:, :, g] @ kf.transpose(0, 1, 3, 2)) * scale
        scores = mx.where(mask[None, None], scores, -1e30)
        p = mx.softmax(scores, axis=-1)
        outs.append(p @ vf)
    ref = mx.stack(outs, axis=2).reshape(1, 2, G * qL, D).astype(dtype)
    _eval_or_skip(got, ref)
    assert _rel(got, ref) < REL_BOUND[dtype]


def test_sdpa_fa_verify_window_guards(fa_pass1):
    q = mx.zeros((1, 2, 8, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 2, 32, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="window must be >= 0"):
        kq.sdpa_fa_verify(q, k, k, 0.1, 4, window=-1)
    q512 = mx.zeros((1, 1, 4, 512), dtype=mx.bfloat16)
    k512 = mx.zeros((1, 1, 32, 512), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="window needs head_dim"):
        kq.sdpa_fa_verify(q512, k512, k512, 0.1, 4, window=16)

    # Also cover return_lse=True with sliding window and large / active windows
    # with ends < q_len (no signed int32 underflow).
    qL, G, N, D = 8, 2, 128, 128
    q2, k2, v2 = _make(1, 2, 2, G * qL, N, D, mx.bfloat16, seed=901, strided=True)
    scale = 1.0 / (D**0.5)
    out, lse = kq.sdpa_fa_verify(q2, k2, v2, scale, qL, window=32, return_lse=True)
    out_only = kq.sdpa_fa_verify(q2, k2, v2, scale, qL, window=32)
    ends_short = mx.array([4], dtype=mx.int32)
    out_w64 = kq.sdpa_fa_verify(q2, k2, v2, scale, qL, ends=ends_short, window=64)
    out_maxw = kq.sdpa_fa_verify(
        q2, k2, v2, scale, qL, ends=ends_short, window=(1 << 31) - 1
    )
    out_unb = kq.sdpa_fa_verify(q2, k2, v2, scale, qL, ends=ends_short, window=0)
    _eval_or_skip(out, lse, out_only, out_w64, out_maxw, out_unb)
    assert lse.shape == (1, 2, G * qL) and lse.dtype == mx.float32
    assert mx.all(mx.isfinite(lse))
    assert _rel(out, out_only) < 1e-4
    assert _rel(out_w64, out_unb) < 1e-4
    assert _rel(out_maxw, out_unb) < 1e-4


def test_sdpa_fa_verify_lazy_strided_q():
    # Regression: an UNEVALUATED strided q view (here a chunk of a folded
    # tile) must not be trusted as row-contiguous at op-build time; the op
    # wraps q in mx.contiguous unconditionally, which resolves at eval.
    # Each chunk is checked against an evaluated contiguous copy of the same
    # rows, so both calls take the same split count at any core count.
    D, qL, kL = 256, 4, 4096
    scale = 1.0 / (D**0.5)
    q, k, v = _make(1, 2, 2, 32, kL, D, mx.bfloat16, seed=7, strided=False)
    qc = q.reshape(1, 2, 2, 16, D)
    flat = [mx.contiguous(qc[:, :, i]) for i in range(2)]
    mx.eval(flat)
    want = mx.concatenate(
        [kq.sdpa_fa_verify(c, k, v, scale, q_len=qL) for c in flat], axis=2
    )
    lazy_chunks = [qc[:, :, i] for i in range(2)]  # NOT evaluated
    got = mx.concatenate(
        [kq.sdpa_fa_verify(c, k, v, scale, q_len=qL) for c in lazy_chunks],
        axis=2,
    )
    _eval_or_skip(want, got)
    rel = _rel(got, want)
    print(f"  [fa] lazy strided q chunks: rel={rel:.3e}")
    assert rel < 1e-6, f"lazy strided q gave rel {rel:.3e}"


@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_sdpa_fa_verify_batched_q_chunks(D, dtype, fa_pass1):
    # Batched B > 1, q_len up to 16, q_chunks > 1 (single-dispatch GQA chunks),
    # non-contiguous batch strides (exercises the ALU batch-stride copy guard),
    # and per-row starts/ends with sliding window.
    B, Hq, Hkv, qL, kL, win = 4, 32, 2, 16, 300, 128
    G = Hq // Hkv
    q_chunks = 4
    n_rows = (G // q_chunks) * qL  # 64
    scale = 1.0 / (D**0.5)
    q, k_raw, v_raw = _make(B, Hq, Hkv, qL, kL, D, dtype, seed=D + 71, strided=False)
    # Non-contiguous batch stride: [B, kL, Hkv, D] transposed to [B, Hkv, kL, D]
    k = mx.contiguous(k_raw.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    v = mx.contiguous(v_raw.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    starts = mx.array([0, 17, 53, 99], dtype=mx.int32)
    ends = mx.array([300, 275, 240, 210], dtype=mx.int32)
    q_fold = q.reshape(B, Hkv * q_chunks, n_rows, D)
    got, lse = kq.sdpa_fa_verify(
        q_fold, k, v, scale, qL, starts=starts, ends=ends, window=win, return_lse=True
    )
    got_u = got.reshape(B, Hq, qL, D)
    _eval_or_skip(got_u, lse)
    assert lse.shape == (B, Hkv * q_chunks, n_rows) and lse.dtype == mx.float32
    assert mx.all(mx.isfinite(lse))

    # Float32 reference per batch row (output and logsumexp)
    qf = q.astype(mx.float32)
    kf = mx.repeat(k.astype(mx.float32), G, axis=1)
    vf = mx.repeat(v.astype(mx.float32), G, axis=1)
    refs = []
    lse_refs = []
    for b in range(B):
        lo, hi = int(starts[b].item()), int(ends[b].item())
        L_sub = hi - lo
        pos_q = mx.arange(L_sub - qL, L_sub)[:, None]
        pos_k = mx.arange(L_sub)[None, :]
        mask = (pos_k <= pos_q) & (pos_k >= pos_q - win + 1)
        sc = (qf[b : b + 1] @ kf[b : b + 1, :, lo:hi].transpose(0, 1, 3, 2)) * scale
        sc = mx.where(mask[None, None], sc, -1e30)
        refs.append(mx.softmax(sc, axis=-1) @ vf[b : b + 1, :, lo:hi])
        lse_refs.append(mx.logsumexp(sc, axis=-1))
    ref = mx.concatenate(refs, axis=0).astype(dtype)
    lse_ref = mx.concatenate(lse_refs, axis=0).reshape(B, Hkv * q_chunks, n_rows)
    mx.eval(ref, lse_ref)
    assert _rel(got_u, ref) < REL_BOUND[dtype]
    lse_bound = 2e-3 if dtype == mx.float16 else 2e-2
    assert float(mx.abs(lse - lse_ref).max()) < lse_bound


def test_sdpa_fa_verify_q_chunks_d512_and_guards(fa_pass1):
    # D=512 dsplit kernel with q_chunks > 1, plus negative host guards.
    B, Hq, Hkv, qL, kL, D = 2, 16, 2, 8, 128, 512
    G = Hq // Hkv
    q_chunks = 2  # 4 heads x 8 = 32 rows per chunk
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, qL, kL, D, mx.bfloat16, seed=512, strided=False)
    got = kq.sdpa_fa_verify(q.reshape(B, Hkv * q_chunks, 32, D), k, v, scale, qL)
    got_u = got.reshape(B, Hq, qL, D)
    _eval_or_skip(got_u)
    kf = mx.repeat(k.astype(mx.float32), G, axis=1)
    vf = mx.repeat(v.astype(mx.float32), G, axis=1)
    pos_q = mx.arange(kL - qL, kL)[:, None]
    pos_k = mx.arange(kL)[None, :]
    sc = (q.astype(mx.float32) @ kf.transpose(0, 1, 3, 2)) * scale
    sc = mx.where((pos_k <= pos_q)[None, None], sc, -1e30)
    ref = (mx.softmax(sc, axis=-1) @ vf).astype(mx.bfloat16)
    mx.eval(ref)
    assert _rel(got_u, ref) < REL_BOUND[mx.bfloat16]

    # Also cover B>1, q_chunks>1 at D=64 (with starts/ends/window) and at
    # n_kv_heads=1, plus widened q_len above 16 (q_len=32 at D=512 and
    # q_len=64 at D=128/256) and v-only non-contiguous batch stride.
    for Hkv_c, D_c, use_bounds in ((2, 64, True), (1, 128, False)):
        Hq_c, qL_c, kL_c = Hkv_c * 8, 4, 160
        qc_c = 2
        sc_c = 1.0 / (D_c**0.5)
        q_c, k_c, v_c = _make(
            2,
            Hq_c,
            Hkv_c,
            qL_c,
            kL_c,
            D_c,
            mx.bfloat16,
            seed=D_c + Hkv_c,
            strided=False,
        )
        # Keep k contiguous and make only v non-contiguous along batch.
        if Hkv_c == 2:
            v_c = mx.contiguous(v_c.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
        st_c = mx.array([11, 29], dtype=mx.int32) if use_bounds else None
        en_c = mx.array([150, 130], dtype=mx.int32) if use_bounds else None
        win_c = 64 if use_bounds else 0
        got_c = kq.sdpa_fa_verify(
            q_c.reshape(2, Hkv_c * qc_c, 16, D_c),
            k_c,
            v_c,
            sc_c,
            qL_c,
            starts=st_c,
            ends=en_c,
            window=win_c,
        ).reshape(2, Hq_c, qL_c, D_c)
        _eval_or_skip(got_c)
        kf_c = mx.repeat(k_c.astype(mx.float32), 8, axis=1)
        vf_c = mx.repeat(v_c.astype(mx.float32), 8, axis=1)
        refs_c = []
        for b in range(2):
            lo = int(st_c[b].item()) if st_c is not None else 0
            hi = int(en_c[b].item()) if en_c is not None else kL_c
            L_sub = hi - lo
            pq = mx.arange(L_sub - qL_c, L_sub)[:, None]
            pk = mx.arange(L_sub)[None, :]
            msk = pk <= pq
            if win_c > 0:
                msk = msk & (pk >= pq - win_c + 1)
            s_c = (
                q_c[b : b + 1].astype(mx.float32)
                @ kf_c[b : b + 1, :, lo:hi].transpose(0, 1, 3, 2)
            ) * sc_c
            s_c = mx.where(msk[None, None], s_c, -1e30)
            refs_c.append(mx.softmax(s_c, axis=-1) @ vf_c[b : b + 1, :, lo:hi])
        ref_c = mx.concatenate(refs_c, axis=0).astype(mx.bfloat16)
        mx.eval(ref_c)
        assert _rel(got_c, ref_c) < REL_BOUND[mx.bfloat16]

    for D_w, qL_w, kL_w in ((512, 32, 96), (128, 64, 128), (256, 64, 128)):
        sc_w = 1.0 / (D_w**0.5)
        q_w, k_w, v_w = _make(
            2, 2, 2, qL_w, kL_w, D_w, mx.bfloat16, seed=D_w + qL_w, strided=False
        )
        got_w = kq.sdpa_fa_verify(q_w, k_w, v_w, sc_w, qL_w)
        _eval_or_skip(got_w)
        pq = mx.arange(kL_w - qL_w, kL_w)[:, None]
        pk = mx.arange(kL_w)[None, :]
        s_w = (
            q_w.astype(mx.float32) @ k_w.astype(mx.float32).transpose(0, 1, 3, 2)
        ) * sc_w
        s_w = mx.where((pk <= pq)[None, None], s_w, -1e30)
        ref_w = (mx.softmax(s_w, axis=-1) @ v_w.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(ref_w)
        assert _rel(got_w, ref_w) < REL_BOUND[mx.bfloat16]

    q_bad = mx.zeros((2, 3, 16, 128), dtype=mx.bfloat16)
    k2 = mx.zeros((2, 2, 32, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="multiple of kv heads"):
        kq.sdpa_fa_verify(q_bad, k2, k2, 0.1, 4)
    q_lt = mx.zeros((2, 1, 16, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="multiple of kv heads"):
        kq.sdpa_fa_verify(q_lt, k2, k2, 0.1, 4)
    q_ok = mx.zeros((2, 2, 16, 128), dtype=mx.bfloat16)
    k_b1 = mx.zeros((1, 2, 32, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="batch size"):
        kq.sdpa_fa_verify(q_ok, k_b1, k_b1, 0.1, 4)
    q_b0 = mx.zeros((0, 2, 16, 128), dtype=mx.bfloat16)
    k_b0 = mx.zeros((0, 2, 32, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="batch size"):
        kq.sdpa_fa_verify(q_b0, k_b0, k_b0, 0.1, 4)
    with pytest.raises(ValueError, match="starts and ends must be int32"):
        kq.sdpa_fa_verify(q_ok, k2, k2, 0.1, 4, starts=mx.zeros((1,), dtype=mx.int32))
    with pytest.raises(ValueError, match="starts and ends must be int32"):
        kq.sdpa_fa_verify(q_ok, k2, k2, 0.1, 4, ends=mx.zeros((1,), dtype=mx.int32))
    with pytest.raises(ValueError, match="starts and ends must be int32"):
        kq.sdpa_fa_verify(q_ok, k2, k2, 0.1, 4, starts=mx.zeros((2, 1), dtype=mx.int32))
    with pytest.raises(ValueError, match="q_len must be in"):
        kq.sdpa_fa_verify(q_ok, k2, k2, 0.1, 65)
    q_512 = mx.zeros((1, 2, 32, 512), dtype=mx.bfloat16)
    k_512 = mx.zeros((1, 2, 64, 512), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="q_len must be in"):
        kq.sdpa_fa_verify(q_512, k_512, k_512, 0.1, 33)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ql", default="1,2,5")
    ap.add_argument("--kl", default="2048,8192")
    args = ap.parse_args()
    for dtype in (mx.bfloat16, mx.float16):
        for qL in (int(x) for x in args.ql.split(",")):
            for kL in (int(x) for x in args.kl.split(",")):
                _check(args.d, qL, kL, dtype)
    _check(args.d, qL=5, kL=4096, dtype=mx.bfloat16, strided=True)
    print("ok")


if __name__ == "__main__":
    sys.exit(main())


def test_sdpa_return_lse_matches_reference():
    B, Hq, Hkv, D, S = 2, 32, 8, 128, 3001
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.bfloat16, seed=11, strided=False)
    scale = 1.0 / (D**0.5)
    o, lse = kq.sdpa_decode_gqa(q, k, v, scale, return_lse=True)
    o0 = kq.sdpa_decode_gqa(q, k, v, scale)
    kr = mx.repeat(k, Hq // Hkv, axis=1).astype(mx.float32)
    s_ref = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    lse_ref = mx.logsumexp(s_ref[:, :, 0, :], axis=-1)[..., None]
    _eval_or_skip(o, lse, o0, lse_ref)
    assert lse.shape == (B, Hq, 1) and lse.dtype == mx.float32
    assert float(mx.abs(o - o0).max()) == 0.0
    assert float(mx.abs(lse - lse_ref).max()) < 2e-2


def test_sdpa_fa_verify_return_lse():
    q, k, v = _make(1, 8, 8, 32, 2048, 128, mx.bfloat16, seed=12, strided=False)
    scale = 1.0 / (128**0.5)
    o, lse = kq.sdpa_fa_verify(q, k, v, scale, 1, return_lse=True)
    o0 = kq.sdpa_fa_verify(q, k, v, scale, 1)
    s_ref = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
    lse_ref = mx.logsumexp(s_ref, axis=-1)
    _eval_or_skip(o, lse, o0, lse_ref)
    assert lse.shape == (1, 8, 32) and lse.dtype == mx.float32
    assert float(mx.abs(o - o0).max()) == 0.0
    assert float(mx.abs(lse - lse_ref).max()) < 2e-2


def test_sdpa_cascade_lse_merge():
    # shared-prefix cascade: fa fold over the shared block plus a per-row
    # private call, LSE-merged, must match one call over the concatenated KV
    B, Hq, Hkv, D = 4, 32, 8, 128
    gqa = Hq // Hkv
    P, Sp = 4096, 384
    scale = 1.0 / (D**0.5)
    q, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=13, strided=False)
    q = mx.random.normal((B, Hq, 1, D)).astype(mx.bfloat16) * 0.5
    _, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, seed=14, strided=False)
    k_full = mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    v_full = mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    ref = kq.sdpa_decode_gqa(q, mx.contiguous(k_full), mx.contiguous(v_full), scale)
    qf = mx.contiguous(
        q[:, :, 0, :]
        .reshape(B, Hkv, gqa, D)
        .transpose(1, 0, 2, 3)
        .reshape(1, Hkv, B * gqa, D)
    )
    o_f, l_f = kq.sdpa_fa_verify(qf, k_sh, v_sh, scale, 1, return_lse=True)
    o_sh = o_f.reshape(1, Hkv, B, gqa, D)[0].transpose(1, 0, 2, 3).reshape(B, Hq, 1, D)
    l_sh = l_f.reshape(1, Hkv, B, gqa)[0].transpose(1, 0, 2).reshape(B, Hq, 1)
    o_pr, l_pr = kq.sdpa_decode_gqa(q, k_pr, v_pr, scale, return_lse=True)
    m = mx.maximum(l_sh, l_pr)
    w_sh = mx.exp(l_sh - m)[..., None]
    w_pr = mx.exp(l_pr - m)[..., None]
    merged = (
        (o_sh.astype(mx.float32) * w_sh + o_pr.astype(mx.float32) * w_pr)
        / (w_sh + w_pr)
    ).astype(q.dtype)
    _eval_or_skip(merged, ref)
    rel = _rel(merged, ref)
    assert rel < REL_BOUND[mx.bfloat16], f"cascade merge rel {rel:.3e}"


@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_sdpa_cascade_fused_matches_concat(D, dtype):
    # fused cascade op == one sdpa_decode_gqa call over the concatenated KV
    B, Hq, Hkv = 4, 32, 8
    P, Sp = 3071, 257
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, dtype, seed=21, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, dtype, seed=22, strided=False)
    k_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    )
    v_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    )
    ref = kq.sdpa_decode_gqa(q, k_full, v_full, scale)
    got = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    print(f"  [cascade] fused D={D} {dtype}: rel={rel:.3e}")
    assert rel < REL_BOUND[dtype], f"fused cascade rel {rel:.3e}"


def test_sdpa_cascade_fused_bq48():
    # B * G = 48 folded rows: the cascade's shared-prefix pass on the BQ=48
    # tile
    B, Hq, Hkv, D = 12, 32, 8, 128
    P, Sp = 3071, 257
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=25, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, seed=26, strided=False)
    k_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    )
    v_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    )
    ref = kq.sdpa_decode_gqa(q, k_full, v_full, scale)
    got = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    assert rel < REL_BOUND[mx.bfloat16], f"bq48 cascade rel {rel:.3e}"


@pytest.mark.parametrize(
    "B,Hq,Hkv,D,P,want",
    [
        (4, 16, 2, 256, 4096, 64),  # 32 shared rows at 2 kv heads
        (8, 32, 8, 128, 4096, 32),  # 32 shared rows at head_dim 128
        (4, 8, 2, 512, 4096, 32),  # d-split kernel, 8 simdgroups each
        (8, 24, 4, 256, 16385, 128),  # 48 shared rows past 16k keys
    ],
)
def test_sdpa_cascade_default_shared_splits(B, Hq, Hkv, D, P, want, monkeypatch):
    # The shared-prefix pass takes sdpa_fa_verify's split count on the
    # large GPU classes (here at 40 cores); elsewhere it keeps the decode
    # bucket.
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    if mx.device_info()["architecture"][-1] not in "scd":
        want = 16 if P <= 8192 else 32
    Sp = 257
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=27, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, seed=28, strided=False)
    k_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    )
    v_full = mx.contiguous(
        mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    )
    ref = kq.sdpa_decode_gqa(q, k_full, v_full, scale)
    got = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale)
    pinned = kq.sdpa_decode_gqa_cascade(
        q, k_sh, v_sh, k_pr, v_pr, scale, splits_shared=want
    )
    _eval_or_skip(got, pinned, ref)
    assert mx.array_equal(got, pinned)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


def test_sdpa_cascade_fused_starts():
    # per-row private left-pad: keys below starts[b] in the PRIVATE region
    # are excluded; the shared prefix is always fully attended
    B, Hq, Hkv, D = 4, 32, 8, 128
    P, Sp = 2048, 384
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=23, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, seed=24, strided=False)
    starts = mx.array([0, 7, 133, Sp - 1], dtype=mx.int32)
    got = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale, starts=starts)
    k_full = mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    v_full = mx.concatenate([mx.broadcast_to(v_sh, (B, Hkv, P, D)), v_pr], axis=2)
    pos = mx.arange(P + Sp)[None, :]
    keep = pos >= (starts[:, None] + P)
    keep = mx.logical_or(pos < P, keep)
    bias = mx.where(keep, mx.zeros(keep.shape), mx.full(keep.shape, -mx.inf))
    kr = mx.repeat(k_full, Hq // Hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v_full, Hq // Hkv, axis=1).astype(mx.float32)
    s_ref = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    s_ref = s_ref + bias[:, None, None, :]
    ref = mx.softmax(s_ref, axis=-1) @ vr
    _eval_or_skip(got, ref)
    rel = _rel(got.astype(mx.float32), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"cascade starts rel {rel:.3e}"


def test_sdpa_cascade_fused_return_lse():
    B, Hq, Hkv, D = 2, 16, 8, 128
    P, Sp = 1023, 65
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.bfloat16, seed=25, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, Sp, D, mx.bfloat16, seed=26, strided=False)
    o, lse = kq.sdpa_decode_gqa_cascade(
        q, k_sh, v_sh, k_pr, v_pr, scale, return_lse=True
    )
    o0 = kq.sdpa_decode_gqa_cascade(q, k_sh, v_sh, k_pr, v_pr, scale)
    k_full = mx.concatenate([mx.broadcast_to(k_sh, (B, Hkv, P, D)), k_pr], axis=2)
    kr = mx.repeat(k_full, Hq // Hkv, axis=1).astype(mx.float32)
    s_ref = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    lse_ref = mx.logsumexp(s_ref[:, :, 0, :], axis=-1)[..., None]
    _eval_or_skip(o, lse, o0, lse_ref)
    assert lse.shape == (B, Hq, 1) and lse.dtype == mx.float32
    assert float(mx.abs(o - o0).max()) == 0.0
    assert float(mx.abs(lse - lse_ref).max()) < 2e-2


def test_sdpa_cascade_fused_validation():
    B, Hq, Hkv, D = 2, 16, 8, 128
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, 512, D, mx.bfloat16, seed=27, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, 64, D, mx.bfloat16, seed=28, strided=False)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_cascade(q, k_pr, v_pr, k_pr, v_pr, scale)  # shared B != 1
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_cascade(
            q, k_sh, v_sh, k_pr[:, :, :0, :], v_pr[:, :, :0, :], scale
        )  # empty private region
    q9 = mx.concatenate([q] * 9, axis=2)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_cascade(q9, k_sh, v_sh, k_pr, v_pr, scale)  # qL > 8
    # over the folded-row cap: B2 * gqa8 * qL5 = 80 > 64
    qw, k_w, v_w = _make(B, 64, Hkv, 5, 64, D, mx.bfloat16, seed=29, strided=False)
    _, ksw, vsw = _make(1, 64, Hkv, 1, 512, D, mx.bfloat16, seed=30, strided=False)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_cascade(qw, ksw, vsw, k_w, v_w, scale)


def _cascade_verify_ref(q, k, v, pads, scale, qL):
    # f32 masked reference: per-row left pad + end-aligned causal block
    B, Hq, _, D = q.shape
    Hkv, L = k.shape[1], k.shape[2]
    kr = mx.repeat(k, Hq // Hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, Hq // Hkv, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    pos = mx.arange(L)[None, None, None, :]
    end = (L - qL) + mx.arange(qL)[None, None, :, None]
    pad = mx.array(pads)[:, None, None, None]
    keep = (pos >= pad) & (pos <= end)
    s = mx.where(keep, s, mx.array(-mx.inf))
    return mx.softmax(s, axis=-1) @ vr


@pytest.mark.parametrize(
    "B,Hq,Hkv,D,qL,pads",
    [
        (2, 4, 2, 256, 8, [0, 64]),  # gemma-31b assistant geometry
        (2, 12, 2, 256, 5, [0, 64]),  # qwen nextn geometry at cap-2
        (2, 8, 4, 512, 3, [0, 16]),  # hd512 d-split walk
        (4, 16, 8, 128, 8, [0, 3, 511, 64]),  # 64 folded rows exactly
        (1, 8, 8, 64, 5, [0]),
    ],
)
def test_sdpa_cascade_fused_verify_width(B, Hq, Hkv, D, qL, pads):
    # qL > 1: end-aligned causal on the private suffix, full shared
    # visibility, per-row starts honored
    P, sp = 2048, 96
    scale = 1.0 / (D**0.5)
    mx.random.seed(41)
    L = max(pads) + P + sp
    kb = mx.random.normal((B, Hkv, L, D)).astype(mx.float16)
    vb = mx.random.normal((B, Hkv, L, D)).astype(mx.float16)
    pk = kb[0:1, :, pads[0] : pads[0] + P]
    pv = vb[0:1, :, pads[0] : pads[0] + P]
    rk, rv = [], []
    for b in range(B):
        rk.append(
            mx.concatenate(
                [kb[b : b + 1, :, : pads[b]], pk, kb[b : b + 1, :, pads[b] + P :]],
                axis=2,
            )
        )
        rv.append(
            mx.concatenate(
                [vb[b : b + 1, :, : pads[b]], pv, vb[b : b + 1, :, pads[b] + P :]],
                axis=2,
            )
        )
    k = mx.concatenate(rk, axis=0)
    v = mx.concatenate(rv, axis=0)
    q = mx.random.normal((B, Hq, qL, D)).astype(mx.float16)
    c0 = min(pads) + P
    starts = None
    if any(pads):
        starts = mx.array([p + P - c0 for p in pads], dtype=mx.int32)
    got, lse = kq.sdpa_decode_gqa_cascade(
        q, pk, pv, k[:, :, c0:], v[:, :, c0:], scale, starts=starts, return_lse=True
    )
    ref = _cascade_verify_ref(q, k, v, pads, scale, qL)
    _eval_or_skip(got, ref)
    assert lse.shape == (B, Hq, qL)
    rel = _rel(got, ref)
    print(f"  [cascade] verify D={D} qL={qL} B={B}: rel={rel:.3e}")
    assert rel < REL_BOUND[mx.float16], f"cascade verify rel {rel:.3e}"


def _q8(a):
    # mlx affine wire the batch quantized caches produce (group 64, bits 8)
    return mx.quantize(a, group_size=64, bits=8)


@pytest.mark.parametrize(
    "B,Hq,Hkv,D,qL",
    [
        (4, 32, 8, 128, 1),  # plain batch decode
        (4, 16, 8, 256, 1),  # hd256 decode
        (2, 12, 2, 256, 5),  # qwen verify geometry (60 rows)
        (2, 8, 2, 128, 8),  # 64 folded rows exactly
    ],
)
def test_sdpa_cascade_fused_kv_q8(B, Hq, Hkv, D, qL):
    # q8 operands == the fp16 cascade run on the dequantized arrays,
    # bit-exact: both stage the same T values, the math after the stage
    # is identical
    P, Sp = 2047, 193 + qL
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, P, D, mx.float16, seed=51, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, qL, Sp, D, mx.float16, seed=52, strided=False)
    starts = mx.array([(7 * b) % 64 for b in range(B)], dtype=mx.int32)

    ksh_w, ksh_s, ksh_b = _q8(k_sh)
    vsh_w, vsh_s, vsh_b = _q8(v_sh)
    kpr_w, kpr_s, kpr_b = _q8(k_pr)
    vpr_w, vpr_s, vpr_b = _q8(v_pr)

    got = kq.sdpa_decode_gqa_cascade(
        q,
        ksh_w,
        vsh_w,
        kpr_w,
        vpr_w,
        scale,
        starts=starts,
        k_shared_scales=ksh_s,
        k_shared_biases=ksh_b,
        v_shared_scales=vsh_s,
        v_shared_biases=vsh_b,
        k_priv_scales=kpr_s,
        k_priv_biases=kpr_b,
        v_priv_scales=vpr_s,
        v_priv_biases=vpr_b,
    )

    def dq(w, s, b):
        return mx.dequantize(w, s, b, group_size=64, bits=8)

    ref = kq.sdpa_decode_gqa_cascade(
        q,
        dq(ksh_w, ksh_s, ksh_b).astype(mx.float16),
        dq(vsh_w, vsh_s, vsh_b).astype(mx.float16),
        dq(kpr_w, kpr_s, kpr_b).astype(mx.float16),
        dq(vpr_w, vpr_s, vpr_b).astype(mx.float16),
        scale,
        starts=starts,
    )
    _eval_or_skip(got, ref)
    diff = float(mx.abs(got - ref).max())
    print(f"  [cascade] kv_q8 D={D} qL={qL}: max|d|={diff:.3e}")
    assert diff == 0.0, f"cascade kv_q8 not bit-exact: {diff:.3e}"


def test_sdpa_cascade_fused_kv_q8_validation():
    B, Hq, Hkv, D = 2, 16, 8, 128
    scale = 1.0 / (D**0.5)
    _, k_sh, v_sh = _make(1, Hq, Hkv, 1, 512, D, mx.float16, seed=53, strided=False)
    q, k_pr, v_pr = _make(B, Hq, Hkv, 1, 64, D, mx.float16, seed=54, strided=False)
    ksh_w, ksh_s, ksh_b = _q8(k_sh)
    with pytest.raises(ValueError):
        # partial q8 set (scales without biases)
        kq.sdpa_decode_gqa_cascade(
            q, ksh_w, v_sh, k_pr, v_pr, scale, k_shared_scales=ksh_s
        )
    # D=512 rejects q8
    _, k5, v5 = _make(1, 8, 4, 1, 512, 512, mx.float16, seed=55, strided=False)
    q5, kp5, vp5 = _make(2, 8, 4, 1, 64, 512, mx.float16, seed=56, strided=False)
    args = {}
    for name, arr in (
        ("k_shared", k5),
        ("v_shared", v5),
        ("k_priv", kp5),
        ("v_priv", vp5),
    ):
        w, s, b = _q8(arr)
        args[name] = w
        args[name + "_scales"] = s
        args[name + "_biases"] = b
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_cascade(
            q5,
            args["k_shared"],
            args["v_shared"],
            args["k_priv"],
            args["v_priv"],
            1.0 / (512**0.5),
            k_shared_scales=args["k_shared_scales"],
            k_shared_biases=args["k_shared_biases"],
            v_shared_scales=args["v_shared_scales"],
            v_shared_biases=args["v_shared_biases"],
            k_priv_scales=args["k_priv_scales"],
            k_priv_biases=args["k_priv_biases"],
            v_priv_scales=args["v_priv_scales"],
            v_priv_biases=args["v_priv_biases"],
        )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sdpa_paged_matches_selected_reference(D, dtype):
    # page-gather decode == f32 attention over exactly the selected pages
    import numpy as np

    np.random.seed(31)
    B, Hq, Hkv, S, npages = 2, 16, 8, 4093, 24
    page = 32 if D <= 128 else 16
    tot = (S + page - 1) // page
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, S, D, dtype, seed=32, strided=False)
    pg = np.stack(
        [
            np.stack(
                [
                    np.sort(np.random.choice(tot, size=npages, replace=False))
                    for _ in range(Hkv)
                ]
            )
            for _ in range(B)
        ]
    ).astype(np.int32)
    pages = mx.array(pg)
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, pages)
    kr = mx.repeat(k, Hq // Hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, Hq // Hkv, axis=1).astype(mx.float32)
    sc = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    mask = np.zeros((B, Hkv, S), dtype=bool)
    for b in range(B):
        for h in range(Hkv):
            for pp in pg[b, h]:
                mask[b, h, pp * page : min((pp + 1) * page, S)] = True
    mask = np.repeat(mask, Hq // Hkv, axis=1)[:, :, None, :]
    bias = mx.array(np.where(mask, 0.0, -np.inf).astype(np.float32))
    ref = mx.softmax(sc + bias, axis=-1) @ vr
    _eval_or_skip(got, ref)
    err = float(mx.abs(got.astype(mx.float32) - ref).max())
    assert err < 2e-2, f"paged vs selected ref err={err}"


def test_sdpa_paged_all_pages_is_dense():
    # selecting every page must reproduce the dense decode call
    import numpy as np

    B, Hq, Hkv, D, S = 2, 32, 8, 128, 2048
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.bfloat16, seed=33, strided=False)
    tot = S // 32
    pg = np.broadcast_to(np.arange(tot, dtype=np.int32), (B, Hkv, tot)).copy()
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, mx.array(pg))
    ref = kq.sdpa_decode_gqa(q, k, v, scale)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    assert rel < REL_BOUND[mx.bfloat16], f"all-pages vs dense rel {rel:.3e}"


def test_sdpa_paged_starts():
    # left-padded rows: pad positions inside selected pages score -inf
    import numpy as np

    np.random.seed(41)
    B, Hq, Hkv, D, S, npages = 3, 16, 8, 128, 4096, 20
    page, scale = 32, 1.0 / (D**0.5)
    pads = [0, 37, 511]
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.float16, seed=42, strided=False)
    pg = np.stack(
        [
            np.stack(
                [
                    np.sort(np.random.choice(S // page, size=npages, replace=False))
                    for _ in range(Hkv)
                ]
            )
            for _ in range(B)
        ]
    ).astype(np.int32)
    # force the pad-boundary page resident so masking inside it is exercised
    for b in range(B):
        pg[b, :, 0] = pads[b] // page
    starts = mx.array(pads, dtype=mx.int32)
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, mx.array(pg), starts=starts)
    kr = mx.repeat(k, Hq // Hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, Hq // Hkv, axis=1).astype(mx.float32)
    sc = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    mask = np.zeros((B, Hkv, S), dtype=bool)
    for b in range(B):
        for h in range(Hkv):
            for pp in pg[b, h]:
                mask[b, h, pp * page : (pp + 1) * page] = True
        mask[b, :, : pads[b]] = False
    mask = np.repeat(mask, Hq // Hkv, axis=1)[:, :, None, :]
    bias = mx.array(np.where(mask, 0.0, -np.inf).astype(np.float32))
    ref = mx.softmax(sc + bias, axis=-1) @ vr
    _eval_or_skip(got, ref)
    err = float(mx.abs(got.astype(mx.float32) - ref).max())
    assert err < 2e-2, f"paged+starts vs masked ref err={err}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_sdpa_paged_c4_matches_selected_reference(dtype):
    # 4-row pages at head_dim 256 (block-sparse selection unit of 4 tokens,
    # qwen4exp QSA shape: 24 q heads / 2 kv heads / topk 512 + tail block)
    import numpy as np

    np.random.seed(51)
    B, Hq, Hkv, D, S, npages = 1, 24, 2, 256, 2051, 513
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, S, D, dtype, seed=52, strided=False)
    tot = (S + 3) // 4
    pg = np.stack(
        [
            np.stack(
                [
                    np.sort(np.random.choice(tot, size=npages, replace=False))
                    for _ in range(Hkv)
                ]
            )
            for _ in range(B)
        ]
    ).astype(np.int32)
    # force the tail (partial) page resident so the S clamp is exercised
    pg[0, :, -1] = tot - 1
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, mx.array(pg), tile_c=4)
    kr = mx.repeat(k, Hq // Hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, Hq // Hkv, axis=1).astype(mx.float32)
    sc = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    mask = np.zeros((B, Hkv, S), dtype=bool)
    for h in range(Hkv):
        for pp in pg[0, h]:
            mask[0, h, pp * 4 : min((pp + 1) * 4, S)] = True
    mask = np.repeat(mask, Hq // Hkv, axis=1)[:, :, None, :]
    bias = mx.array(np.where(mask, 0.0, -np.inf).astype(np.float32))
    ref = mx.softmax(sc + bias, axis=-1) @ vr
    _eval_or_skip(got, ref)
    err = float(mx.abs(got.astype(mx.float32) - ref).max())
    assert err < 2e-2, f"paged c4 vs selected ref err={err}"


def test_sdpa_paged_c4_all_pages_is_dense():
    # every 4-row page selected must reproduce the dense decode call
    import numpy as np

    B, Hq, Hkv, D, S = 1, 24, 2, 256, 2048
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.bfloat16, seed=53, strided=False)
    tot = S // 4
    pg = np.broadcast_to(np.arange(tot, dtype=np.int32), (B, Hkv, tot)).copy()
    got = kq.sdpa_decode_gqa_paged(q, k, v, scale, mx.array(pg), tile_c=4)
    ref = kq.sdpa_decode_gqa(q, k, v, scale)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    assert rel < REL_BOUND[mx.bfloat16], f"c4 all-pages vs dense rel {rel:.3e}"


def test_sdpa_paged_c4_bad_head_dim():
    # tile_c=4 is instantiated at head_dim 256 only
    B, Hq, Hkv, D, S = 1, 16, 8, 128, 1024
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.bfloat16, seed=54, strided=False)
    good = mx.zeros((B, Hkv, 4), dtype=mx.int32)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(q, k, v, 1.0 / (D**0.5), good, tile_c=4)


def _bs_prefill_lists(sel, offset, S, r=4):
    # builder mirror: per 4-query window union + tail span, membership bits
    import numpy as np

    L, _ = sel.shape
    n_qt = L // 4
    nbt = (S + r - 1) // r
    plists, masks = [], []
    for w in range(n_qt):
        w4 = offset + w * 4
        span = {w4 // r, min((w4 + 4) // r, nbt - 1)}
        u = sorted(set(sel[w * 4 : (w + 1) * 4].ravel().tolist()) | span)
        pm = []
        for pg in u:
            b = 0
            for qi in range(4):
                if pg in sel[w * 4 + qi]:
                    b |= 1 << qi
            pm.append(b)
        plists.append(u)
        masks.append(pm)
    maxp = max(len(u) for u in plists)
    pages = np.full((n_qt, maxp), -1, dtype=np.int32)
    pmask = np.zeros((n_qt, maxp), dtype=np.uint16)
    counts = np.zeros(n_qt, dtype=np.int32)
    for w, (u, pm) in enumerate(zip(plists, masks, strict=True)):
        pages[w, : len(u)] = u
        pmask[w, : len(u)] = pm
        counts[w] = len(u)
    return pages, pmask, counts


@pytest.mark.parametrize("splits", [None, "0", "1", "3", "32"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(4099, 64, 16), (4096, 64, 16), (12290, 128, 512)])
def test_sdpa_bs_prefill_matches_masked_reference(shape, dtype, splits, monkeypatch):
    # block-sparse prefill == f32 attention under the QSA token mask
    # (selected block members plus the causal incomplete tail), in one pass
    # and split over the page lists (32 leaves some splits with no tile)
    import numpy as np

    if splits is None:
        monkeypatch.delenv("KQ_SDPA_BS_SPLITS", raising=False)
    else:
        monkeypatch.setenv("KQ_SDPA_BS_SPLITS", splits)
    S, L, topk = shape
    B, Hq, Hkv, D, r = 1, 24, 2, 256, 4
    offset = S - L
    scale = 1.0 / (D**0.5)
    np.random.seed(S % 97)
    q, k, v = _make(B, Hq, Hkv, L, S, D, dtype, seed=S % 89, strided=False)
    sel = np.zeros((L, topk), dtype=np.int64)
    for t in range(L):
        comp = (offset + t + 1) // r
        sel[t] = np.random.choice(comp, size=topk, replace=False)
    pages, pmask, counts = _bs_prefill_lists(sel, offset, S)
    got = kq.sdpa_prefill_block_sparse(
        q, k, v, scale, mx.array(pages), mx.array(pmask), mx.array(counts), offset
    )
    m = np.zeros((L, S), dtype=bool)
    for t in range(L):
        for pg in sel[t]:
            m[t, pg * r : (pg + 1) * r] = True
        pos = offset + t
        m[t, ((pos + 1) // r) * r : pos + 1] = True
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask=mx.array(m)[None, None],
    )
    _eval_or_skip(got, ref)
    err = float(mx.abs(got.astype(mx.float32) - ref).max())
    assert err < 2e-2, f"bs prefill vs masked ref err={err}"


def test_sdpa_bs_prefill_validation():
    q, k, v = _make(1, 24, 2, 64, 4096, 256, mx.bfloat16, seed=9, strided=False)
    n_qt = 64 // 4
    pages = mx.zeros((n_qt, 8), dtype=mx.int32)
    pmask = mx.zeros((n_qt, 8), dtype=mx.uint16)
    counts = mx.ones((n_qt,), dtype=mx.int32)
    sc = 0.0625
    with pytest.raises(ValueError):  # bad gqa factor
        q2, k2, v2 = _make(1, 16, 2, 64, 4096, 256, mx.bfloat16, seed=9, strided=False)
        kq.sdpa_prefill_block_sparse(q2, k2, v2, sc, pages, pmask, counts, 4096 - 64)
    with pytest.raises(ValueError):  # pages dtype
        kq.sdpa_prefill_block_sparse(
            q, k, v, sc, pages.astype(mx.float32), pmask, counts, 4096 - 64
        )
    with pytest.raises(ValueError):  # ragged L
        q3 = q[:, :, :63]
        kq.sdpa_prefill_block_sparse(q3, k, v, sc, pages, pmask, counts, 4096 - 63)
    with pytest.raises(ValueError):  # offset out of range
        kq.sdpa_prefill_block_sparse(q, k, v, sc, pages, pmask, counts, 4090)


def _ref_sdpa_window(q, k, v, scale, window, sinks, starts=None):
    """f32 reference for sliding-window prefill: query row i sits at key
    position p = kL - qL + i and attends keys c with p - window < c <= p
    (and c >= starts[b] in batch row b), plus an optional sink column with
    no value row."""
    g = q.shape[1] // k.shape[1]
    kr = mx.repeat(k, g, axis=1).astype(mx.float32)
    vr = mx.repeat(v, g, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) @ kr.swapaxes(-1, -2)) * scale
    qL, kL = q.shape[2], k.shape[2]
    rows = mx.arange(kL - qL, kL).reshape(qL, 1)
    cols = mx.arange(kL).reshape(1, kL)
    keep = (cols <= rows) & (cols > rows - window)
    if starts is not None:
        keep = keep & (cols >= starts.reshape(-1, 1, 1, 1))
    s = mx.where(keep, s, float("-inf"))
    if sinks is not None:
        col = mx.broadcast_to(sinks.reshape(1, -1, 1, 1), (*s.shape[:3], 1))
        s = mx.concatenate([s, col.astype(mx.float32)], axis=-1)
    w = mx.softmax(s, axis=-1)
    if sinks is not None:
        w = w[..., :-1]
    return (w @ vr).astype(q.dtype)


# (B, Hq, Hkv, qL, kL, D, window, dtype, sinks)
_WINDOW_CASES = {
    # Flint sliding layer: a 2048 chunk over a rotating cache of 512 keys
    "flint_chunk": (1, 32, 4, 2048, 2560, 128, 513, mx.bfloat16, True),
    "flint_first_chunk": (1, 32, 4, 2048, 2048, 128, 513, mx.bfloat16, True),
    "prompt_inside_window": (1, 32, 4, 100, 100, 128, 513, mx.bfloat16, True),
    "partial_blocks": (1, 32, 4, 1000, 1512, 128, 513, mx.float16, False),
    "window_under_block": (1, 16, 2, 300, 350, 128, 20, mx.bfloat16, True),
    "few_rows": (1, 32, 4, 3, 515, 128, 513, mx.bfloat16, True),
    "hd64_gqa8": (1, 64, 8, 777, 1800, 64, 1024, mx.float16, True),
    "hd256_gqa2": (1, 8, 4, 640, 1151, 256, 512, mx.bfloat16, False),
    "batch2": (2, 16, 4, 513, 1025, 128, 513, mx.bfloat16, True),
    # Head dim 256 with a key head per query head: the column-block kernel.
    # Hy4-flash window layer: a 2048 chunk and the 511 rows before it.
    "hd256_chunk": (1, 64, 64, 2048, 2559, 256, 512, mx.bfloat16, True),
    "hd256_first_chunk": (1, 8, 8, 700, 700, 256, 512, mx.bfloat16, True),
    "hd256_few_rows": (1, 8, 8, 3, 515, 256, 512, mx.float16, False),
    "hd256_window_under_tile": (1, 4, 4, 300, 350, 256, 20, mx.bfloat16, True),
    "hd256_window_of_one": (1, 4, 4, 77, 90, 256, 1, mx.float16, True),
    "hd256_batch2": (2, 4, 4, 513, 1025, 256, 513, mx.bfloat16, False),
}


def _rel_rows(a, b):
    """Largest relative error of one output row."""
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    err = mx.linalg.norm(af - bf, axis=-1)
    return float((err / (mx.linalg.norm(bf, axis=-1) + 1e-9)).max())


@pytest.fixture(params=["column blocks", "row blocks"])
def window_kernel(request, monkeypatch):
    """Both window kernels of head dim 256; other calls have the one."""
    if request.param == "row blocks":
        monkeypatch.setenv("KQ_SDPA_WINDOW_CB", "0")
    return request.param


@pytest.mark.parametrize("case", list(_WINDOW_CASES), ids=list(_WINDOW_CASES))
def test_sdpa_prefill_window(case, window_kernel):
    if not kq.nax_available():
        pytest.skip("sdpa_prefill_window needs NAX")
    B, Hq, Hkv, qL, kL, D, window, dtype, with_sinks = _WINDOW_CASES[case]
    if window_kernel == "row blocks" and not case.startswith("hd256_"):
        pytest.skip("one kernel serves this call")
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, qL, kL, D, dtype, seed=qL + kL + D, strided=False)
    sk = None
    if with_sinks:
        sk = mx.random.normal((Hq,), key=mx.random.key(D)).astype(mx.float32)
    got = kq.sdpa_prefill_window(q, k, v, scale, window, sinks=sk)
    ref = _ref_sdpa_window(q, k, v, scale, window, sk)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    assert got.shape == q.shape
    assert rel < REL_BOUND[dtype], f"{case}: rel {rel:.3e}"
    # A row at a mask edge that reads a key too many or too few is far off
    # and still under the bound on the whole output.
    rows = _rel_rows(got, ref)
    assert rows < 8 * REL_BOUND[dtype], f"{case}: worst row {rows:.3e}"


@pytest.mark.parametrize(
    "D, with_sinks",
    [(128, True), (128, False), (256, False)],
    ids=["hd128_sinks", "hd128", "hd256"],
)
def test_sdpa_prefill_window_starts(D, with_sinks):
    # A left-padded batch: rows start at 0, inside the window, past a whole
    # query block, and past every query of the chunk. Valid query rows match
    # the reference; rows below their start read zeros.
    if not kq.nax_available():
        pytest.skip("sdpa_prefill_window needs NAX")
    B, Hq, Hkv, qL, kL, window = 4, 16, 4, 300, 811, 513
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, qL, kL, D, mx.bfloat16, seed=21, strided=False)
    starts = mx.array([0, 37, 600, 900], dtype=mx.int32)
    sk = mx.random.normal((Hq,), key=mx.random.key(4)) if with_sinks else None
    got = kq.sdpa_prefill_window(q, k, v, scale, window, sinks=sk, starts=starts)
    ref = _ref_sdpa_window(q, k, v, scale, window, sk, starts=starts)
    _eval_or_skip(got, ref)
    pos = mx.arange(kL - qL, kL).reshape(1, 1, qL, 1)
    valid = pos >= mx.minimum(starts, kL).reshape(-1, 1, 1, 1)
    assert mx.isfinite(got.astype(mx.float32)).all().item()
    assert not mx.where(valid, 0, got).any().item(), "rows below their start"
    for b in range(B):
        n = int(mx.sum(valid[b]).item())
        if n:
            rel = _rel(got[b, :, qL - n :], ref[b, :, qL - n :])
            assert rel < REL_BOUND[mx.bfloat16], f"row {b}: rel {rel:.3e}"


@pytest.mark.parametrize(
    "Hq, Hkv, D", [(32, 4, 128), (8, 8, 256)], ids=["hd128_gqa8", "hd256"]
)
def test_sdpa_prefill_window_model_layout(Hq, Hkv, D):
    # Queries as the transpose of [B, L, H, D] projections and keys and
    # values as the prefix of a longer cache are read in place.
    if not kq.nax_available():
        pytest.skip("sdpa_prefill_window needs NAX")
    B, qL, kL, window = 1, 1000, 1512, 513
    scale = 1.0 / (D**0.5)
    _, k, v = _make(B, Hq, Hkv, 1, kL, D, mx.bfloat16, seed=5, strided=True)
    q = mx.random.normal((B, qL, Hq, D), key=mx.random.key(6)).astype(mx.bfloat16)
    mx.eval(q)
    q = q.transpose(0, 2, 1, 3)
    sk = mx.random.normal((Hq,), key=mx.random.key(7))
    got = kq.sdpa_prefill_window(q, k, v, scale, window, sinks=sk)
    want = kq.sdpa_prefill_window(
        mx.contiguous(q), mx.contiguous(k), mx.contiguous(v), scale, window, sinks=sk
    )
    _eval_or_skip(got, want)
    assert mx.array_equal(got, want).item()
    assert _rel(got, _ref_sdpa_window(q, k, v, scale, window, sk)) < 5e-3


def test_sdpa_prefill_window_validation():
    q, k, v = _make(1, 32, 4, 64, 600, 128, mx.bfloat16, seed=3, strided=False)
    sc = 128**-0.5
    with pytest.raises(ValueError):  # head dim
        kq.sdpa_prefill_window(q[..., :96], k[..., :96], v[..., :96], sc, 513)
    with pytest.raises(ValueError):  # window
        kq.sdpa_prefill_window(q, k, v, sc, 0)
    with pytest.raises(ValueError):  # more queries than keys
        kq.sdpa_prefill_window(q, k[:, :, :32], v[:, :, :32], sc, 513)
    with pytest.raises(ValueError):  # kv heads do not divide q heads
        kq.sdpa_prefill_window(q, k[:, :3], v[:, :3], sc, 513)
    with pytest.raises(ValueError):  # dtype mismatch
        kq.sdpa_prefill_window(q, k.astype(mx.float16), v, sc, 513)
    with pytest.raises(ValueError):  # one sink per query head
        kq.sdpa_prefill_window(q, k, v, sc, 513, sinks=mx.zeros((4,)))
    with pytest.raises(ValueError):  # one int32 start per batch row
        kq.sdpa_prefill_window(q, k, v, sc, 513, starts=mx.zeros((2,), mx.int32))


def test_sdpa_paged_validation():
    B, Hq, Hkv, D, S = 2, 16, 8, 128, 1024
    scale = 1.0 / (D**0.5)
    q, k, v = _make(B, Hq, Hkv, 1, S, D, mx.bfloat16, seed=34, strided=False)
    good = mx.zeros((B, Hkv, 4), dtype=mx.int32)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(q, k, v, scale, good.astype(mx.float32))
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(
            q, k, v, scale, mx.zeros((B, Hkv + 1, 4), dtype=mx.int32)
        )
    q2 = mx.concatenate([q, q], axis=2)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(q2, k, v, scale, good)
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(
            q, k, v, scale, good, starts=mx.zeros((B + 1,), dtype=mx.int32)
        )
    with pytest.raises(ValueError):
        kq.sdpa_decode_gqa_paged(
            q, k, v, scale, good, starts=mx.zeros((B,), dtype=mx.float32)
        )


# --- sdpa_fa_indexed: index-gathered attention over a shared latent -------


def _ref_sdpa_indexed(q, kv, idx, scale):
    """f32 reference: query j attends the kv rows idx[j] lists, padded slots
    (negative or >= N) dropped."""
    Q = q.shape[2]
    lat = kv[0, 0].astype(mx.float32)
    outs = []
    for j in range(Q):
        rows = [int(g) for g in idx[j].tolist() if 0 <= g < lat.shape[0]]
        k = lat[mx.array(rows, dtype=mx.int32)]
        sc = (q[0, :, j].astype(mx.float32) @ k.T) * scale
        outs.append(mx.softmax(sc, axis=-1) @ k)
    return mx.stack(outs, axis=1)[None].astype(q.dtype)


def _make_indexed(n_heads, Q, N, M, pad, dtype, seed):
    key = mx.random.key(seed)
    k0, k1, k2 = mx.random.split(key, 3)
    q = (mx.random.normal((1, n_heads, Q, 512), key=k0) * 0.3).astype(dtype)
    kv = (mx.random.normal((1, 1, N, 512), key=k1) * 0.5).astype(dtype)
    rows = []
    for j in range(Q):
        sel = mx.sort(
            mx.random.permutation(N, key=mx.random.split(k2, Q)[j])[: M - pad]
        )
        rows.append(
            mx.concatenate([sel, mx.full((pad,), -1, mx.int32)]).astype(mx.int32)
        )
    idx = mx.stack(rows)
    mx.eval(q, kv, idx)
    return q, kv, idx


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "shape",
    [
        (64, 1, 2051, 2051, 0),  # glm-5.3-flash S=1: 64 heads, 512 pools x 4 + tail
        (64, 2, 4307, 2051, 3),  # S=2 with padded slots
        (40, 3, 700, 300, 5),  # partial 32-head strip, several queries
        (8, 1, 100, 64, 0),  # one short strip
        (64, 1, 9000, 8500, 1),  # crosses the splits 16 -> 32 default
    ],
)
def test_sdpa_fa_indexed(shape, dtype):
    n_heads, Q, N, M, pad = shape
    q, kv, idx = _make_indexed(n_heads, Q, N, M, pad, dtype, seed=N + M)
    scale = 512**-0.5
    got = kq.sdpa_fa_indexed(q, kv, idx, scale)
    ref = _ref_sdpa_indexed(q, kv, idx, scale)
    _eval_or_skip(got, ref)
    rel = _rel(got, ref)
    assert got.shape == (1, n_heads, Q, 512)
    assert rel < REL_BOUND[dtype], f"{shape} rel {rel:.3e}"


@pytest.mark.parametrize("splits", [1, 4, 32])
def test_sdpa_fa_indexed_splits(splits):
    q, kv, idx = _make_indexed(64, 2, 2051, 2051, 0, mx.bfloat16, seed=7)
    scale = 512**-0.5
    got = kq.sdpa_fa_indexed(q, kv, idx, scale, splits)
    ref = _ref_sdpa_indexed(q, kv, idx, scale)
    _eval_or_skip(got, ref)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


@pytest.mark.parametrize("Q,want", [(1, 16), (3, 8), (8, 4), (16, 2)])
def test_sdpa_fa_indexed_default_splits(Q, want, monkeypatch):
    # The NAX kernel on the large GPU classes drops the split count as the
    # queries grow, since each split writes float32 partials (here at 40
    # cores); elsewhere the decode bucket stays.
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    if not kq.nax_available() or mx.device_info()["architecture"][-1] not in "scd":
        want = 16
    q, kv, idx = _make_indexed(64, Q, 4096, 2051, 0, mx.bfloat16, seed=Q)
    scale = 512**-0.5
    got = kq.sdpa_fa_indexed(q, kv, idx, scale)
    pinned = kq.sdpa_fa_indexed(q, kv, idx, scale, want)
    ref = _ref_sdpa_indexed(q, kv, idx, scale)
    _eval_or_skip(got, pinned, ref)
    assert mx.array_equal(got, pinned)
    assert _rel(got, ref) < REL_BOUND[mx.bfloat16]


def test_sdpa_fa_indexed_all_padded_row():
    # a query whose list is all pads yields zeros, not NaN
    q, kv, idx = _make_indexed(64, 2, 300, 128, 0, mx.float16, seed=3)
    idx = mx.concatenate([idx[:1], mx.full((1, 128), -1, mx.int32)])
    got = kq.sdpa_fa_indexed(q, kv, idx, 512**-0.5)
    ref = _ref_sdpa_indexed(q[:, :, :1], kv, idx[:1], 512**-0.5)
    _eval_or_skip(got, ref)
    assert _rel(got[:, :, :1], ref) < REL_BOUND[mx.float16]
    assert float(mx.abs(got[:, :, 1:]).max()) == 0.0


_SIMDGROUP_BITEQ = """
import mlx.core as mx, mlx_kquant as kq
mx.random.seed(11)
for dtype in (mx.bfloat16, mx.float16):
    q = (mx.random.normal((1, 64, 1, 512)) * 0.3).astype(dtype)
    kv = (mx.random.normal((1, 1, 2051, 512)) * 0.5).astype(dtype)
    idx = mx.sort(mx.random.permutation(2051)[:1800]).astype(mx.int32)[None]
    got = kq.sdpa_fa_indexed(q, kv, idx, 512**-0.5, 16)
    g = kv[:, :, idx[0]]
    ref = mx.concatenate(
        [kq.sdpa_fa_verify(mx.contiguous(q[:, h:h + 32].reshape(1, 1, 32, 512)),
                           g, g, 512**-0.5, 1, 16).reshape(1, 32, 1, 512)
         for h in (0, 32)], axis=1)
    mx.eval(got, ref)
    print("BITEQ", int(mx.array_equal(got, ref)))
"""


def test_sdpa_fa_indexed_simdgroup_bit_equal_fa_verify():
    # KQ_SDPA_IDX_NAX is read once per process: run the simdgroup kernel in
    # a child and check it reproduces sdpa_fa_verify over the gathered rows.
    import subprocess

    env = dict(os.environ, KQ_SDPA_IDX_NAX="0")
    r = subprocess.run(
        [sys.executable, "-c", _SIMDGROUP_BITEQ],
        env=env,
        capture_output=True,
        text=True,
    )
    if "pipeline limit" in r.stderr:
        pytest.skip(r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("BITEQ 1") == 2, r.stdout


def test_sdpa_fa_indexed_validation():
    q, kv, idx = _make_indexed(64, 2, 300, 128, 0, mx.bfloat16, seed=5)
    sc = 512**-0.5
    with pytest.raises(ValueError):  # head dim
        kq.sdpa_fa_indexed(q[..., :256], kv[..., :256], idx, sc)
    with pytest.raises(ValueError):  # idx dtype
        kq.sdpa_fa_indexed(q, kv, idx.astype(mx.int64), sc)
    with pytest.raises(ValueError):  # idx rows != Q
        kq.sdpa_fa_indexed(q, kv, idx[:1], sc)
    with pytest.raises(ValueError):  # dtype mismatch
        kq.sdpa_fa_indexed(q, kv.astype(mx.float16), idx, sc)
    with pytest.raises(ValueError):  # kv heads
        kq.sdpa_fa_indexed(q, mx.concatenate([kv, kv], axis=1), idx, sc)
    with pytest.raises(ValueError):  # splits range
        kq.sdpa_fa_indexed(q, kv, idx, sc, 256)

"""Fused low-rank hyper-connection ops vs the eager op-chain reference.

The reference reproduces the gmlx qwen4exp HyperConnection eager path on
dequantized weights, including its rounding points (the down/up qmv
outputs round to the half dtype before their activations). The kernels
accumulate in f32 with different reduction orders, so comparisons carry a
half-grid tolerance rather than bit-exactness.

Metal-only kernels (eval_cpu throws): skipped under KQUANT_FORCE_CPU.

Usage: test_hc_lowrank.py
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest
from gguf import GGMLQuantizationType, quants
from kqref import is_synth, synth_wire

import mlx_kquant as kq
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

HC = 4
EPS = 1e-6

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="hc lowrank ops are Metal-only kernels; no CPU path.",
)


def _wire(w):
    """f32 [N, K] -> (q8_0 wire uint8 [N, K // 32 * 34], dequantized f32)."""
    n, k = w.shape
    raw = quants.quantize(w.astype(np.float32), GGMLQuantizationType.Q8_0)
    packed = np.ascontiguousarray(raw, dtype=np.uint8).reshape(n, k // 32 * 34)
    deq = quants.dequantize(raw, GGMLQuantizationType.Q8_0).reshape(n, k)
    return mx.array(packed), mx.array(deq.astype(np.float32))


def _mk(seed, R, D, LR, h_dtype, half_dtype):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    h = (mx.random.normal((R, HC, D)) * 1.5).astype(h_dtype)
    if h_dtype != mx.float32:
        h = h.astype(h_dtype)
    gamma = (mx.random.normal((HC * D,)) * 0.3 + 1.0).astype(half_dtype)
    wd, wd_deq = _wire(rng.standard_normal((LR, HC * D)) * 0.05)
    wu, wu_deq = _wire(rng.standard_normal((HC * D, LR)) * 0.2)
    wi = mx.array(rng.standard_normal((HC, HC * D)).astype(np.float32) * 0.02)
    return h, gamma, wd, wd_deq, wu, wu_deq, wi


def _ref(h, gamma, wd_deq, wu_deq, wi, half_dtype):
    """Eager chain on dequantized weights, mirroring gmlx rounding points."""
    R, _, D = h.shape
    xn = mx.fast.rms_norm(h, None, EPS) * gamma.reshape(HC, D)
    xf = xn.reshape(R, HC * D)
    down = (xf.astype(mx.float32) @ wd_deq.T).astype(half_dtype)
    t = down * 0.25
    lo = t * mx.sigmoid(t)
    up = (lo.astype(mx.float32) @ wu_deq.T).astype(half_dtype)
    gate = mx.sigmoid(up).reshape(R, HC, D)
    mixed = (gate.astype(h.dtype) * xn).mean(axis=1)
    inj = 2.0 * mx.sigmoid((xf.astype(mx.float32) @ wi.T) * 0.25)
    return lo, mixed, inj, xn


CASES = [
    (1, 256, 64, mx.float32, mx.bfloat16),
    (4, 256, 64, mx.float32, mx.bfloat16),
    (1, 256, 64, mx.bfloat16, mx.bfloat16),
    (1, 256, 64, mx.float32, mx.float16),
    (1, 256, 64, mx.float16, mx.float16),
    (2, 2560, 320, mx.float32, mx.bfloat16),  # production geometry
    (8, 2560, 320, mx.float32, mx.bfloat16),  # max verify width
    (9, 256, 512, mx.float32, mx.bfloat16),  # max LR
]


# Epilogue forms by lever: the simdgroup kernel at 4, 8 and 16 lanes and 1
# or 8 rows a threadgroup, the one-lane kernel, and the default pick.
EPI_ARMS = {
    "default": {},
    "lpr4": {"KQ_HC_EPI_LPR": "4"},
    "lpr8_rb1": {"KQ_HC_EPI_LPR": "8", "KQ_HC_EPI_RB": "1"},
    "lpr8_rb8": {"KQ_HC_EPI_LPR": "8", "KQ_HC_EPI_RB": "8"},
    "lpr16": {"KQ_HC_EPI_LPR": "16"},
    "serial": {"KQ_HC_EPI_LPR": "0"},
}


@pytest.mark.parametrize("R,D,LR,h_dtype,half_dtype", CASES)
def test_hc_lowrank_front(R, D, LR, h_dtype, half_dtype):
    h, gamma, wd, wd_deq, wu, wu_deq, wi = _mk(3, R, D, LR, h_dtype, half_dtype)
    ref_lo, _, ref_inj, ref_xn = _ref(h, gamma, wd_deq, wu_deq, wi, half_dtype)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    assert xn.dtype == h.dtype and xn.shape == (R, HC, D)
    lo, inj = kq.hc_lowrank_front(xn, wd, wi, half_dtype)
    assert lo.dtype == half_dtype and lo.shape == (R, LR)
    assert inj.dtype == mx.float32 and inj.shape == (R, HC)
    np.testing.assert_allclose(
        np.array(inj),
        np.array(ref_inj),
        rtol=5e-4,
        atol=5e-5,
    )
    # lo rounds to the half grid in both paths; different f32 reduction
    # orders can move a value one ulp.
    np.testing.assert_allclose(
        np.array(lo.astype(mx.float32)),
        np.array(ref_lo.astype(mx.float32)),
        rtol=2e-2 if half_dtype == mx.bfloat16 else 3e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("arm", list(EPI_ARMS))
@pytest.mark.parametrize("R,D,LR,h_dtype,half_dtype", CASES)
def test_hc_lowrank_epilogue(R, D, LR, h_dtype, half_dtype, arm, monkeypatch):
    for k, v in EPI_ARMS[arm].items():
        monkeypatch.setenv(k, v)
    h, gamma, wd, wd_deq, wu, wu_deq, wi = _mk(7, R, D, LR, h_dtype, half_dtype)
    ref_lo, ref_mixed, _, ref_xn = _ref(h, gamma, wd_deq, wu_deq, wi, half_dtype)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, inj = kq.hc_lowrank_front(xn, wd, wi, half_dtype)
    mixed = kq.hc_lowrank_epilogue(lo, wu, xn)
    assert mixed.dtype == h.dtype and mixed.shape == (R, D)
    # Both paths round the up dot to the half grid before the sigmoid
    # gate; different f32 reduction orders (and the reference's TF32 GEMM)
    # flip near-boundary roundings, each worth up to one gate ulp times
    # xn / 4. Bound the tail and the bulk separately.
    d = np.abs(
        np.array(mixed.astype(mx.float32)) - np.array(ref_mixed.astype(mx.float32))
    )
    scale = float(np.abs(np.array(ref_mixed.astype(mx.float32))).mean())
    assert float(d.max()) < 1e-2 * max(scale, 1.0)
    assert float(np.quantile(d, 0.99)) < 5e-3 * max(scale, 1.0)
    assert float(d.mean()) < 1.5e-3 * max(scale, 1.0)


@pytest.mark.parametrize("arm", list(EPI_ARMS))
@pytest.mark.parametrize("R", [2, 4, 5, 8, 16])
def test_hc_lowrank_epilogue_batch_bit_exact(R, arm, monkeypatch):
    """A batched epilogue call matches per-row calls exactly: a row's sums
    take the same order at every row count, in each epilogue form."""
    for k, v in EPI_ARMS[arm].items():
        monkeypatch.setenv(k, v)
    h, gamma, wd, _, wu, _, wi = _mk(17, R, 2560, 320, mx.float32, mx.bfloat16)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, _ = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
    mixed = kq.hc_lowrank_epilogue(lo, wu, xn)
    per_row = mx.concatenate(
        [kq.hc_lowrank_epilogue(lo[r : r + 1], wu, xn[r : r + 1]) for r in range(R)]
    )
    assert mx.array_equal(mixed, per_row)


def test_hc_lowrank_leading_dims():
    """[B, T, 4, D] leading shape round-trips like [R, 4, D]."""
    h, gamma, wd, wd_deq, wu, wu_deq, wi = _mk(11, 4, 256, 64, mx.float32, mx.bfloat16)
    h4 = h.reshape(2, 2, HC, 256)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    xn4 = kq.hc_lowrank_norm(h4, gamma, EPS)
    assert xn4.shape == (2, 2, HC, 256)
    assert mx.array_equal(xn4.reshape(4, HC, 256), xn)
    lo, inj = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
    lo4, inj4 = kq.hc_lowrank_front(xn4, wd, wi, mx.bfloat16)
    assert lo4.shape == (2, 2, 64) and inj4.shape == (2, 2, HC)
    assert mx.array_equal(lo4.reshape(4, 64), lo)
    mixed = kq.hc_lowrank_epilogue(lo, wu, xn)
    mixed4 = kq.hc_lowrank_epilogue(lo4, wu, xn4)
    assert mixed4.shape == (2, 2, 256)
    assert mx.array_equal(mixed4.reshape(4, 256), mixed)


def test_hc_lowrank_bad_shapes():
    h, gamma, wd, _, wu, _, wi = _mk(13, 1, 256, 64, mx.float32, mx.bfloat16)
    with pytest.raises(ValueError):
        kq.hc_lowrank_norm(h[:, :3], gamma, EPS)  # 3 streams
    with pytest.raises(ValueError):
        kq.hc_lowrank_norm(h, gamma[:-1], EPS)  # short gamma
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    with pytest.raises(ValueError):
        kq.hc_lowrank_front(xn, wd[:, :-1], wi, mx.bfloat16)  # bad wire
    with pytest.raises(ValueError):
        kq.hc_lowrank_front(xn, wd, wi[:3], mx.bfloat16)  # 3 inject rows
    with pytest.raises(ValueError):
        kq.hc_lowrank_front(xn, wd, wi, mx.float32)  # non-half lo dtype
    lo, _ = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
    with pytest.raises(ValueError):
        kq.hc_lowrank_epilogue(lo[:, :-2], wu, xn)  # LR mismatch


def _chain(h, gamma, wd, wi, wu):
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, inj = kq.hc_lowrank_front(xn, wd, wi, gamma.dtype)
    return kq.hc_lowrank_epilogue(lo, wu, xn), inj


MIX_CASES = CASES + [
    (3, 2560, 320, mx.float32, mx.bfloat16),
    (5, 2560, 320, mx.float32, mx.float16),
    (16, 2560, 320, mx.float32, mx.bfloat16),
    (13, 2560, 320, mx.bfloat16, mx.bfloat16),
    (2, 192, 32, mx.float32, mx.bfloat16),  # D not a multiple of 256
    (7, 320, 96, mx.float16, mx.float16),
]


@pytest.mark.parametrize("arm", list(EPI_ARMS))
@pytest.mark.parametrize("R,D,LR,h_dtype,half_dtype", MIX_CASES)
def test_hc_lowrank_mix_bits(R, D, LR, h_dtype, half_dtype, arm, monkeypatch):
    """The one-op mixer without the folded norm gives the bits of the three
    ops at each row count, under each epilogue form."""
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    for k, v in EPI_ARMS[arm].items():
        monkeypatch.setenv(k, v)
    h, gamma, wd, _, wu, _, wi = _mk(23, R, D, LR, h_dtype, half_dtype)
    want_mixed, want_inj = _chain(h, gamma, wd, wi, wu)
    mx.eval(want_mixed, want_inj)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    assert mixed.dtype == h_dtype and mixed.shape == (R, D)
    assert inj.dtype == mx.float32 and inj.shape == (R, HC)
    assert mx.array_equal(mixed, want_mixed)
    assert mx.array_equal(inj, want_inj)


MMA_ARMS = {
    "lanes": {"KQ_HC_FRONT_MMA": "0", "KQ_HC_EPI_MMA": "0"},
    "front": {"KQ_HC_FRONT_MMA": "1", "KQ_HC_EPI_MMA": "0"},
    "epilogue": {"KQ_HC_FRONT_MMA": "0", "KQ_HC_EPI_MMA": "1"},
    "both": {"KQ_HC_FRONT_MMA": "1", "KQ_HC_EPI_MMA": "1"},
}


@pytest.mark.parametrize("sps", ["1", "2", "4"])
@pytest.mark.parametrize("mma", list(MMA_ARMS))
@pytest.mark.parametrize("R", [1, 2, 5, 8, 9, 16])
def test_hc_lowrank_mix_folded_rows_keep_bits(R, mma, sps, monkeypatch):
    """A row of the folded-norm mixer keeps its bits at every row count up
    to 16, with the MMA front and epilogue and with the lane kernels, at
    each count of lane front simdgroups a stream."""
    for k, v in MMA_ARMS[mma].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("KQ_HC_FRONT_FN_SPS", sps)
    h, gamma, wd, _, wu, _, wi = _mk(53, 16, 2560, 320, mx.float32, mx.bfloat16)
    want = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(want)
    for r0 in (0, 16 - R):
        m, i = kq.hc_lowrank_mix(h[r0 : r0 + R], gamma, wd, wi, wu, EPS)
        assert mx.array_equal(m, want[0][r0 : r0 + R])
        assert mx.array_equal(i, want[1][r0 : r0 + R])


@pytest.mark.parametrize("mma", list(MMA_ARMS))
@pytest.mark.parametrize("arm", list(EPI_ARMS))
@pytest.mark.parametrize("R,D,LR,h_dtype,half_dtype", MIX_CASES)
def test_hc_lowrank_mix_folded_norm(
    R, D, LR, h_dtype, half_dtype, arm, mma, monkeypatch
):
    """The default mixer (the norm folded into the front for float32
    streams) against the three kernels, which the tests above hold to the
    eager reference, under each epilogue form. The folded sums differ in
    the last float32 bit, which can flip a gate's half rounding."""
    for k, v in EPI_ARMS[arm].items():
        monkeypatch.setenv(k, v)
    for k, v in MMA_ARMS[mma].items():
        monkeypatch.setenv(k, v)
    h, gamma, wd, _, wu, _, wi = _mk(7, R, D, LR, h_dtype, half_dtype)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(mixed, inj)
    assert mixed.dtype == h_dtype and mixed.shape == (R, D)
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    want, want_inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(want, want_inj)
    if h_dtype == mx.float32:
        np.testing.assert_allclose(
            np.array(inj), np.array(want_inj), rtol=1e-5, atol=1e-6
        )
    else:
        # On half streams front_fn skips the intermediate half-rounding of xn.
        np.testing.assert_allclose(
            np.array(inj), np.array(want_inj), rtol=2e-3, atol=2e-3
        )
    d = np.abs(np.array(mixed.astype(mx.float32)) - np.array(want.astype(mx.float32)))
    scale = float(np.abs(np.array(want.astype(mx.float32))).mean())
    assert float(d.max()) < (2e-2 if h_dtype != mx.float32 else 1e-2) * max(scale, 1.0)
    assert float(d.mean()) < (2e-3 if h_dtype != mx.float32 else 1e-4) * max(scale, 1.0)


@pytest.mark.parametrize("sps", ["2", "4"])
@pytest.mark.parametrize(
    "R,D,LR",
    [
        (1, 2560, 320),
        (3, 2560, 320),
        (8, 2560, 320),
        (16, 2560, 320),
        (2, 192, 32),
        (5, 320, 96),
    ],
)
def test_hc_lowrank_mix_front_split(R, D, LR, sps, monkeypatch):
    """The lane front with two or four simdgroups a stream against the
    three kernels, as test_hc_lowrank_mix_folded_norm holds the default."""
    monkeypatch.setenv("KQ_HC_FRONT_MMA", "0")
    monkeypatch.setenv("KQ_HC_FRONT_FN_SPS", sps)
    h, gamma, wd, _, wu, _, wi = _mk(19, R, D, LR, mx.float32, mx.bfloat16)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(mixed, inj)
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    want, want_inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(want, want_inj)
    np.testing.assert_allclose(np.array(inj), np.array(want_inj), rtol=1e-5, atol=1e-6)
    d = np.abs(np.array(mixed) - np.array(want))
    scale = float(np.abs(np.array(want)).mean())
    assert float(d.max()) < 1e-2 * max(scale, 1.0)
    assert float(d.mean()) < 1e-4 * max(scale, 1.0)


@pytest.mark.parametrize("no", ["4", "8"])
@pytest.mark.parametrize("rb", ["1", "2", "4", "8"])
@pytest.mark.parametrize("R", [1, 3, 5, 8, 16])
def test_hc_lowrank_mix_folded_rows_a_group_keep_bits(R, rb, no, monkeypatch):
    """The rows and outputs a folded-norm front threadgroup takes leave a
    row's bits as they are, and a row alone gets them too."""
    monkeypatch.setenv("KQ_HC_EPI_MMA", "0")
    monkeypatch.setenv("KQ_HC_FRONT_MMA", "0")
    monkeypatch.setenv("KQ_HC_FRONT_FN_SPS", "1")
    h, gamma, wd, _, wu, _, wi = _mk(43, R, 2560, 320, mx.float32, mx.bfloat16)
    want = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(want)
    monkeypatch.setenv("KQ_HC_FRONT_FN_RB", rb)
    monkeypatch.setenv("KQ_HC_FRONT_FN_NO", no)
    got = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    assert mx.array_equal(got[0], want[0]) and mx.array_equal(got[1], want[1])
    m1, i1 = kq.hc_lowrank_mix(h[R - 1 :], gamma, wd, wi, wu, EPS)
    assert mx.array_equal(m1[0], want[0][R - 1])
    assert mx.array_equal(i1[0], want[1][R - 1])


@pytest.mark.parametrize("sps", ["1", "2"])
@pytest.mark.parametrize("epi_mma", ["0", "1"])
@pytest.mark.parametrize("R", [1, 2, 3, 5, 8, 16])
def test_hc_lowrank_mix_rows_keep_bits(R, epi_mma, sps, monkeypatch):
    """A row's bits do not depend on the rows of the call, with one
    epilogue form and one front split at every row count (the default
    takes the MMA epilogue from 2 rows and two front simdgroups a stream
    at 1 row, whose bits differ from the other counts')."""
    monkeypatch.setenv("KQ_HC_EPI_MMA", epi_mma)
    monkeypatch.setenv("KQ_HC_FRONT_FN_SPS", sps)
    h, gamma, wd, _, wu, _, wi = _mk(29, R, 2560, 320, mx.float32, mx.bfloat16)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(mixed, inj)
    for r in range(R):
        m1, i1 = kq.hc_lowrank_mix(h[r : r + 1], gamma, wd, wi, wu, EPS)
        assert mx.array_equal(m1[0], mixed[r]), r
        assert mx.array_equal(i1[0], inj[r]), r


@pytest.mark.parametrize("fn", ["1", "0"])
def test_hc_lowrank_mix_operand_views(fn, monkeypatch):
    """Streams that are a broadcast of one stream, a slice of a wider
    batch and a [B, T, 4, D] shape give the bits of their dense copies."""
    monkeypatch.setenv("KQ_HC_MIX_FN", fn)
    h, gamma, wd, _, wu, _, wi = _mk(31, 6, 256, 64, mx.float32, mx.bfloat16)

    def _chain(h, gamma, wd, wi, wu):
        return kq.hc_lowrank_mix(mx.contiguous(h), gamma, wd, wi, wu, EPS)

    want, want_inj = _chain(h, gamma, wd, wi, wu)
    mixed, inj = kq.hc_lowrank_mix(h.reshape(2, 3, HC, 256), gamma, wd, wi, wu, EPS)
    assert mixed.shape == (2, 3, 256) and inj.shape == (2, 3, HC)
    assert mx.array_equal(mixed.reshape(6, 256), want)
    assert mx.array_equal(inj.reshape(6, HC), want_inj)
    mixed, inj = kq.hc_lowrank_mix(h[1:4], gamma, wd, wi, wu, EPS)
    assert mx.array_equal(mixed, want[1:4]) and mx.array_equal(inj, want_inj[1:4])
    one = h[:, :1]
    wide = mx.broadcast_to(one, (6, HC, 256))
    want, want_inj = _chain(mx.contiguous(wide), gamma, wd, wi, wu)
    mixed, inj = kq.hc_lowrank_mix(wide, gamma, wd, wi, wu, EPS)
    assert mx.array_equal(mixed, want) and mx.array_equal(inj, want_inj)


@pytest.mark.parametrize("operand", ["h", "gamma", "w_inject"])
def test_hc_lowrank_mix_mma_front_on_an_unaligned_view(operand, monkeypatch):
    """The MMA front loads h, gamma and the inject in 16-byte vectors: an
    operand that is a view starting one element past a boundary takes the
    lane front, with its bits."""
    # The folded mixer, where the front runs, on any GPU.
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    h, gamma, wd, _, wu, _, wi = _mk(37, 4, 256, 64, mx.float32, mx.bfloat16)
    ops = {"h": h, "gamma": gamma, "w_inject": wi}
    mx.eval(list(ops.values()))
    monkeypatch.setenv("KQ_HC_FRONT_MMA", "0")
    lane = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mx.eval(lane)
    monkeypatch.setenv("KQ_HC_FRONT_MMA", "1")
    mma = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    # The lever is live: the MMA front gives other bits on aligned operands.
    assert not mx.array_equal(mma[0], lane[0])
    a = ops[operand]
    flat = mx.concatenate([mx.zeros((1,), a.dtype), a.flatten()])
    ops[operand] = flat[1:].reshape(a.shape)
    got = kq.hc_lowrank_mix(ops["h"], ops["gamma"], wd, ops["w_inject"], wu, EPS)
    assert mx.array_equal(got[0], lane[0]) and mx.array_equal(got[1], lane[1])


def test_hc_lowrank_mix_bad_shapes():
    h, gamma, wd, _, wu, _, wi = _mk(13, 1, 256, 64, mx.float32, mx.bfloat16)
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h[:, :3], gamma, wd, wi, wu, EPS)  # 3 streams
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma[:-1], wd, wi, wu, EPS)  # short gamma
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd[:, :-1], wi, wu, EPS)  # bad down wire
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi[:3], wu, EPS)  # 3 inject rows
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu[:-1], EPS)  # short up wire


@pytest.mark.parametrize("L", ["4", "8", "16"])
@pytest.mark.parametrize("R", [1, 3, 4, 7, 16])
def test_hc_lowrank_epilogue_rows_a_group_keep_bits(R, L, monkeypatch):
    """The rows a threadgroup takes, which a call picks by its rows, leave a
    row's bits as they are."""
    h, gamma, wd, _, wu, _, wi = _mk(37, R, 2560, 320, mx.float32, mx.bfloat16)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, _ = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
    monkeypatch.setenv("KQ_HC_EPI_LPR", L)
    outs = []
    for rb in ("1", "2", "4", "8"):
        monkeypatch.setenv("KQ_HC_EPI_RB", rb)
        outs.append(kq.hc_lowrank_epilogue(lo, wu, xn))
    mx.eval(outs)
    for o in outs[1:]:
        assert mx.array_equal(outs[0], o)


@pytest.mark.parametrize("R", [1, 3, 5, 9, 16])
def test_hc_lowrank_front_rows_a_group_keep_bits(R, monkeypatch):
    """The rows of xn a front threadgroup takes, which a call picks by its
    rows, leave a row's bits as they are, and a row alone gets them too."""
    h, gamma, wd, _, _, _, wi = _mk(47, R, 2560, 320, mx.float32, mx.bfloat16)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    outs = []
    for rb in ("1", "2", "4"):
        monkeypatch.setenv("KQ_HC_FRONT_RB", rb)
        outs.append(kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16))
    mx.eval(outs)
    for lo, inj in outs[1:]:
        assert mx.array_equal(outs[0][0], lo)
        assert mx.array_equal(outs[0][1], inj)
    monkeypatch.setenv("KQ_HC_FRONT_RB", "4")
    lo1, inj1 = kq.hc_lowrank_front(xn[R - 1 : R], wd, wi, mx.bfloat16)
    assert mx.array_equal(lo1[0], outs[0][0][R - 1])
    assert mx.array_equal(inj1[0], outs[0][1][R - 1])


# The front's sums as the 64-thread form had them (two simdgroups of four
# down rows, two inject rows a simdgroup, the qmv_fast mapping), one row of
# xn a threadgroup: the kernel's rows keep these bits.
_FRONT_REF_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x % 32;
    const uint sg = thread_position_in_threadgroup.x / 32;
    const int K = 4 * DD;
    const int row = int(threadgroup_position_in_grid.y);
    const device XT* xr = xn + int64_t(row) * K;
    const uint ndown = uint(LRR) / 8;
    const uint tgx = threadgroup_position_in_grid.x;
    if (tgx < ndown) {
        const int row_bytes = K / 32 * 34;
        const int out0 = int(tgx) * 8 + int(sg) * 4;
        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < K; k += 256) {
            const int kg = k + int(lane) * 8;
            float x[8];
            for (int i = 0; i < 8; i++) x[i] = float(xr[kg + i]);
            const int blk = kg / 32;
            const int within = kg - blk * 32;
            for (int r = 0; r < 4; r++) {
                const device uint8_t* b =
                    w + int64_t(out0 + r) * row_bytes + blk * 34;
                const float d = float(*(const device half*)b);
                const device char* qp = (const device char*)(b + 2 + within);
                float partial = 0.0f;
                for (int i = 0; i < 8; i++)
                    partial = metal::fma(x[i], float(qp[i]), partial);
                result[r] = metal::fma(d, partial, result[r]);
            }
        }
        for (int r = 0; r < 4; r++) {
            const float v = simd_sum(result[r]);
            if (lane == 0) {
                const float t = float(HT(v)) * 0.25f;
                const float sig = float(HT(1.0f / (1.0f + metal::precise::exp(-t))));
                lo[int64_t(row) * LRR + out0 + r] = HT(t * sig);
            }
        }
    } else {
        float result[2] = {0.0f, 0.0f};
        for (int k = 0; k < K; k += 256) {
            const int kg = k + int(lane) * 8;
            float x[8];
            for (int i = 0; i < 8; i++) x[i] = float(xr[kg + i]);
            for (int r = 0; r < 2; r++) {
                const device float* wr = wi + int64_t(int(sg) * 2 + r) * K + kg;
                float partial = 0.0f;
                for (int i = 0; i < 8; i++) partial = metal::fma(x[i], wr[i], partial);
                result[r] += partial;
            }
        }
        for (int r = 0; r < 2; r++) {
            const float v = simd_sum(result[r]);
            if (lane == 0)
                inj[row * 4 + int(sg) * 2 + r] =
                    2.0f * (1.0f / (1.0f + metal::precise::exp(-(v * 0.25f))));
        }
    }
"""


def _front_ref(xn, wd, wi, half_dtype):
    R, _, D = xn.shape
    LR = wd.shape[0]
    k = mx.fast.metal_kernel(
        name="hc_front_ref",
        input_names=["xn", "w", "wi"],
        output_names=["lo", "inj"],
        source=_FRONT_REF_SRC,
    )
    return k(
        inputs=[xn, wd, wi],
        template=[("XT", xn.dtype), ("HT", half_dtype), ("DD", D), ("LRR", LR)],
        grid=(64 * (LR // 8 + 1), R, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(R, LR), (R, HC)],
        output_dtypes=[half_dtype, mx.float32],
    )


@pytest.mark.parametrize("rb", ["1", "2", "4"])
@pytest.mark.parametrize(
    "R,D,LR,h_dtype,half_dtype",
    CASES
    + [
        (1, 2048, 256, mx.float32, mx.bfloat16),  # Qwen4-35B-A3B
        (3, 2048, 256, mx.float32, mx.bfloat16),
        (5, 512, 96, mx.float32, mx.float16),
    ],
)
def test_hc_lowrank_front_keeps_the_qmv_fast_bits(
    R, D, LR, h_dtype, half_dtype, rb, monkeypatch
):
    """Every row of every rows-a-threadgroup form, with the streams'
    dtypes and LR past a whole number of loads ahead, has the bits of the
    two-simdgroup qmv_fast sums."""
    h, gamma, wd, _, _, _, wi = _mk(61, R, D, LR, h_dtype, half_dtype)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    monkeypatch.setenv("KQ_HC_FRONT_RB", rb)
    lo, inj = kq.hc_lowrank_front(xn, wd, wi, half_dtype)
    want_lo, want_inj = _front_ref(xn, wd, wi, half_dtype)
    assert mx.array_equal(lo, want_lo), (R, D, LR, rb)
    assert mx.array_equal(inj, want_inj), (R, D, LR, rb)


# Mixer weights of every codec hc_lowrank_mix reads. A test puts one weight
# in the codec and keeps q8_0 down and up and a float32 inject for the
# other two, the shipped mix.
FLOATS = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16}
MIX_CODECS = kq.hc_lowrank_mix_codecs()


def _codec_weight(seed, codec, n, k, rms):
    """[n, k] weights of a codec with about the given rms, and their
    dequantized float32 values."""
    rng = np.random.default_rng(seed)
    if codec in FLOATS:
        w = mx.array((rng.standard_normal((n, k)) * rms).astype(np.float32))
        w = w.astype(FLOATS[codec])
        return w, w.astype(mx.float32)
    bpb, wpb = CODEC_GEOMETRY[codec][2:]

    def deq(w):
        return kq.dequantize(w, mx.zeros((1,), mx.uint8), codec, dtype=mx.float32)

    if not (is_synth(codec) or codec == "mxfp4"):
        w = mx.array((rng.standard_normal((n, k)) * rms).astype(np.float32))
        wq, _ = kq.quantize(w, codec)
        return wq, deq(wq).reshape(n, k)
    nb = n * (k // wpb)

    def synth(f):
        raw = synth_wire(
            np.random.default_rng(seed), codec, bpb, nb, d_range=(0.004 * f, 0.01 * f)
        )
        return raw

    raw = synth(1.0)
    got = float(np.std(np.array(deq(mx.array(raw)))))
    if codec == "mxfp4":
        # e8m0 block scale: one step halves the values.
        raw[:, 0] -= np.uint8(max(0, round(np.log2(got / rms))))
    else:
        raw = synth(rms / got)
    wq = mx.array(raw.reshape(n, k // wpb * bpb))
    return wq, deq(wq).reshape(n, k)


def _mk_codecs(seed, R, D, LR, h_dtype, half_dtype, down, inject, up):
    mx.random.seed(seed)
    h = (mx.random.normal((R, HC, D)) * 1.5).astype(h_dtype)
    gamma = (mx.random.normal((HC * D,)) * 0.3 + 1.0).astype(half_dtype)
    wd, wd_deq = _codec_weight(seed + 1, down, LR, HC * D, 0.05)
    wi, wi_deq = _codec_weight(seed + 2, inject, HC, HC * D, 0.02)
    wu, wu_deq = _codec_weight(seed + 3, up, HC * D, LR, 0.2)
    return h, gamma, (wd, wi, wu), (wd_deq, wi_deq, wu_deq)


def _types(down, inject, up):
    return {
        "down_type": "" if down in FLOATS else down,
        "inject_type": "" if inject in FLOATS else inject,
        "up_type": "" if up in FLOATS else up,
    }


def _ref_codecs(h, gamma, deqs, half_dtype, inj_dtype):
    """_ref with any inject: the eager matmul rounds to its result dtype
    and the gate runs in it. The inject dot runs in float64, clear of the
    GEMM's reduced-precision forms."""
    wd_deq, wi_deq, wu_deq = deqs
    R, _, D = h.shape
    _, mixed, _, xn = _ref(h, gamma, wd_deq, wu_deq, wi_deq, half_dtype)
    xf = np.array(xn.reshape(R, HC * D).astype(mx.float32), dtype=np.float64)
    dot = xf @ np.array(wi_deq, dtype=np.float64).T
    inj = mx.array(dot.astype(np.float32)).astype(inj_dtype)
    return mixed, 2.0 * mx.sigmoid(inj * 0.25)


def _check_mixed(mixed, want):
    """test_hc_lowrank_epilogue's bounds, with the tail at 2.5e-2: over
    thousands of rows a flipped rounding of the up dot meets a large xn."""
    d = np.abs(np.array(mixed.astype(mx.float32)) - np.array(want.astype(mx.float32)))
    scale = max(float(np.abs(np.array(want.astype(mx.float32))).mean()), 1.0)
    assert float(d.max()) < 2.5e-2 * scale
    assert float(np.quantile(d, 0.99)) < 5e-3 * scale


INJ_TOL = {mx.float32: 5e-4, mx.float16: 2e-3, mx.bfloat16: 2.0**-7}


def _mix_codec_case(R, D, LR, h_dtype, half_dtype, down, inject, up):
    h, gamma, ws, deqs = _mk_codecs(41, R, D, LR, h_dtype, half_dtype, down, inject, up)
    kw = _types(down, inject, up)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, *ws, EPS, **kw)
    inj_dtype = h_dtype
    if inject in FLOATS:
        inj_dtype = (mx.zeros((1,), h_dtype) + mx.zeros((1,), FLOATS[inject])).dtype
    assert mixed.dtype == h_dtype and mixed.shape == (R, D)
    assert inj.dtype == inj_dtype and inj.shape == (R, HC)
    want_mixed, want_inj = _ref_codecs(h, gamma, deqs, half_dtype, inj_dtype)
    _check_mixed(mixed, want_mixed)
    np.testing.assert_allclose(
        np.array(inj.astype(mx.float32)),
        np.array(want_inj.astype(mx.float32)),
        rtol=INJ_TOL[inj_dtype],
        atol=1e-5,
    )
    # A row's bits do not depend on the rows of the call from 2 rows within
    # a front split band (one row takes another epilogue; on >40-core GPUs
    # sps=2 runs through 6 rows and sps=1 past that, else sps=1 from 2 rows).
    sps2_rows = 6 if kq.gpu_core_count() > 40 else 1
    if R <= sps2_rows:
        n = min(R, 2)
        for r in (0, R - n):
            m1, i1 = kq.hc_lowrank_mix(h[r : r + n], gamma, *ws, EPS, **kw)
            assert mx.array_equal(m1, mixed[r : r + n]), r
            assert mx.array_equal(i1, inj[r : r + n]), r
    else:
        span = sps2_rows + 1
        for r in (0, R - span):
            m1, i1 = kq.hc_lowrank_mix(h[r : r + span], gamma, *ws, EPS, **kw)
            assert mx.array_equal(m1, mixed[r : r + span]), r
            assert mx.array_equal(i1, inj[r : r + span]), r


@pytest.mark.parametrize("role", ["down", "inject", "up"])
@pytest.mark.parametrize("codec", MIX_CODECS)
def test_hc_lowrank_mix_codecs(codec, role):
    """Each codec in each weight, at 6 rows, against the eager chain on the
    dequantized weights. LR 256 takes the up rows of a 256-value block."""
    w = {"down": "q8_0", "inject": "f32", "up": "q8_0", role: codec}
    _mix_codec_case(
        6, 256, 256, mx.float32, mx.bfloat16, w["down"], w["inject"], w["up"]
    )


# The published quants of the model: down and inject of a k-quant, up of a
# 32-value block (its 320 columns), at the production geometry.
PUBLISHED = [
    ("q4_k", "q4_k", "q5_0"),
    ("q6_k", "q4_k", "q5_0"),
    ("q8_0", "f32", "q8_0"),
    ("iq4_xs", "iq4_xs", "iq4_nl"),
    ("q3_k", "q3_k", "q4_0"),
    ("q5_k", "q5_k", "q5_1"),
    ("bf16", "bf16", "bf16"),
    ("f16", "f32", "f16"),
]


@pytest.mark.parametrize("R", [1, 8, 16])
@pytest.mark.parametrize("down,inject,up", PUBLISHED)
def test_hc_lowrank_mix_published(down, inject, up, R):
    _mix_codec_case(R, 2560, 320, mx.float32, mx.bfloat16, down, inject, up)


@pytest.mark.parametrize(
    "h_dtype,half_dtype", [(mx.bfloat16, mx.bfloat16), (mx.float16, mx.float16)]
)
@pytest.mark.parametrize("down,inject,up", PUBLISHED[:2] + PUBLISHED[-2:])
def test_hc_lowrank_mix_codecs_half_streams(down, inject, up, h_dtype, half_dtype):
    _mix_codec_case(5, 2560, 320, h_dtype, half_dtype, down, inject, up)


def test_hc_lowrank_mix_codec_refusals():
    h, gamma, ws, _ = _mk_codecs(
        43, 1, 256, 64, mx.float32, mx.bfloat16, "q8_0", "f32", "q8_0"
    )
    wd, wi, wu = ws
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, down_type="nvfp4")
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, up_type="q4_k")  # 256 > LR
    wu_k, _ = _codec_weight(5, "q4_k", HC * 256, 64 * 4, 0.2)
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu_k, EPS, up_type="q4_k")  # 1024 != LR


@pytest.mark.parametrize("mixed_dtype", [None, mx.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("up", ["f16", "q5_0", "q4_0"])
@pytest.mark.parametrize("R", [1, 2, 3, 8, 13, 16])
def test_hc_lowrank_mix_fold_for_codec_up(R, up, mixed_dtype, monkeypatch):
    """q8_0 down and a float32 inject with an up of another codec: unset,
    the front folds the norm in with the three kernels' bits (two
    dispatches, not three) at every row count, the rows a front
    threadgroup takes included; KQ_HC_MIX_FN=2 takes the q8_0 up's folded
    front instead, within the bound test_hc_lowrank_mix_folded_norm holds
    that fold to; from 2 rows within a front split band (one row takes
    another epilogue; sps=2 through 6 rows on >40-core GPUs, else sps=1
    from 2 rows), a row keeps its bits."""
    h, gamma, ws, _ = _mk_codecs(
        83, R, 2560, 320, mx.float32, mx.bfloat16, "q8_0", "f32", up
    )
    kw = dict(_types("q8_0", "f32", up), mixed_dtype=mixed_dtype)

    def mix(hh=h):
        return list(kq.hc_lowrank_mix(hh, gamma, *ws, EPS, **kw))

    plain = mix()
    mx.eval(plain)
    assert _dispatches(mix) == 2
    for r in (0, R - 1):
        m1, i1 = mix(h[r : r + 1])
        assert mx.array_equal(m1[0], plain[0][r]), r
        assert mx.array_equal(i1[0], plain[1][r]), r
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    three = mix()
    assert _dispatches(mix) == 3
    for a, b in zip(plain, three, strict=True):
        assert mx.array_equal(a, b)
    monkeypatch.setenv("KQ_HC_MIX_FN", "2")
    folded = mix()
    mx.eval(folded)
    assert _dispatches(mix) == 2
    np.testing.assert_allclose(
        np.array(folded[1]), np.array(three[1]), rtol=1e-5, atol=1e-6
    )
    want = np.array(three[0].astype(mx.float32))
    d = np.abs(np.array(folded[0].astype(mx.float32)) - want)
    scale = max(float(np.abs(want).mean()), 1.0)
    assert float(d.max()) < 1e-2 * scale and float(d.mean()) < 1e-4 * scale
    # From 2 rows within the same front split band (one row takes another
    # epilogue; sps=2 through 6 rows on >40-core GPUs, else sps=1 from 2
    # rows), a row keeps its bits.
    sps2_rows = 6 if kq.gpu_core_count() > 40 else 1
    n = min(R, 2) if R <= sps2_rows else sps2_rows + 1
    for r in (0, R - n):
        m1, i1 = mix(h[r : r + n])
        assert mx.array_equal(m1, folded[0][r : r + n]), r
        assert mx.array_equal(i1, folded[1][r : r + n]), r


@pytest.mark.parametrize("rb", ["1", "2", "4"])
def test_hc_lowrank_mix_exact_fold_front_rows(rb, monkeypatch):
    """The exact folded front at each count of rows a threadgroup takes,
    against the three kernels, with the last threadgroup's rows partial."""
    h, gamma, ws, _ = _mk_codecs(
        89, 7, 2048, 256, mx.float32, mx.bfloat16, "q8_0", "f32", "f16"
    )
    monkeypatch.setenv("KQ_HC_FRONT_RB", rb)
    got = kq.hc_lowrank_mix(h, gamma, *ws, EPS)
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    want = kq.hc_lowrank_mix(h, gamma, *ws, EPS)
    assert mx.array_equal(got[0], want[0]) and mx.array_equal(got[1], want[1])


@pytest.mark.parametrize("mixed_dtype", [None, mx.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("up", ["f16", "q5_0"])
@pytest.mark.parametrize("R", [1, 5, 17])
@pytest.mark.parametrize("D", [64, 320, 8192])
def test_hc_lowrank_mix_exact_fold_widths(D, R, up, mixed_dtype, monkeypatch):
    """The exact folded front at the smallest stream width, one that is not
    a multiple of the front's 256 threads, and the largest: two dispatches,
    the three kernels' bits."""
    h, gamma, ws, _ = _mk_codecs(
        97, R, D, 64, mx.float32, mx.bfloat16, "q8_0", "f32", up
    )
    kw = dict(_types("q8_0", "f32", up), mixed_dtype=mixed_dtype)

    def mix():
        return list(kq.hc_lowrank_mix(h, gamma, *ws, EPS, **kw))

    got = mix()
    mx.eval(got)
    assert _dispatches(mix) == 2
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    want = mix()
    for a, b in zip(got, want, strict=True):
        assert mx.array_equal(a, b)


# The mixed row in the half dtype (mixed_dtype): every epilogue form.
MIXED_ARMS = {
    "default": {},
    "three kernels": {"KQ_HC_MIX_FN": "0"},
    "lane epilogue": {"KQ_HC_EPI_MMA": "0"},
    "lpr4": {"KQ_HC_EPI_LPR": "4", "KQ_HC_EPI_MMA": "0"},
    "lpr16": {"KQ_HC_EPI_LPR": "16", "KQ_HC_EPI_MMA": "0"},
    "serial": {"KQ_HC_EPI_LPR": "0"},
}


def _bits16(a):
    mx.eval(a)
    return a.view(mx.uint16)


@pytest.mark.parametrize("arm", list(MIXED_ARMS))
@pytest.mark.parametrize("half_dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize("R", [1, 2, 5, 8, 9, 16, 24])
def test_hc_lowrank_mix_mixed_dtype_is_the_cast(R, half_dtype, arm, monkeypatch):
    """Float32 streams with the mixed row written in the half dtype: the
    bits of a cast of the float32 row, and the same inject."""
    for k, v in MIXED_ARMS[arm].items():
        monkeypatch.setenv(k, v)
    h, gamma, wd, _, wu, _, wi = _mk(61, R, 2048, 256, mx.float32, half_dtype)
    want, want_inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=half_dtype)
    assert mixed.dtype == half_dtype and mixed.shape == (R, 2048)
    assert mx.array_equal(_bits16(mixed), _bits16(want.astype(half_dtype)))
    assert mx.array_equal(inj, want_inj)


@pytest.mark.parametrize("R", [1, 8])
@pytest.mark.parametrize("down,inject,up", PUBLISHED)
def test_hc_lowrank_mix_mixed_dtype_codecs(down, inject, up, R):
    h, gamma, ws, _ = _mk_codecs(
        71, R, 2560, 320, mx.float32, mx.bfloat16, down, inject, up
    )
    kw = _types(down, inject, up)
    want, want_inj = kq.hc_lowrank_mix(h, gamma, *ws, EPS, **kw)
    mixed, inj = kq.hc_lowrank_mix(h, gamma, *ws, EPS, mixed_dtype=mx.bfloat16, **kw)
    assert mixed.dtype == mx.bfloat16
    assert mx.array_equal(_bits16(mixed), _bits16(want.astype(mx.bfloat16)))
    assert inj.dtype == want_inj.dtype and mx.array_equal(inj, want_inj)


def _dispatches(build):
    mx.eval(build())
    y = build()
    mx.synchronize()
    kq.encoder_trace_begin()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    return sum(1 for line in lines if line.split()[0] in ("groups", "threads"))


@pytest.mark.parametrize("R", [1, 4])
def test_hc_lowrank_mix_mixed_dtype_adds_no_dispatch(R):
    h, gamma, wd, _, wu, _, wi = _mk(63, R, 2048, 256, mx.float32, mx.bfloat16)
    mx.eval(h)

    def plain():
        return list(kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS))

    def half():
        return list(
            kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=mx.bfloat16)
        )

    def cast():
        mixed, inj = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
        return [mixed.astype(mx.bfloat16), inj]

    n = _dispatches(plain)
    assert _dispatches(half) == n
    assert _dispatches(cast) == n + 1


def test_hc_lowrank_mix_mixed_dtype_leading_dims():
    h, gamma, wd, _, wu, _, wi = _mk(73, 6, 256, 64, mx.float32, mx.bfloat16)
    want, want_inj = kq.hc_lowrank_mix(
        h, gamma, wd, wi, wu, EPS, mixed_dtype=mx.bfloat16
    )
    mixed, inj = kq.hc_lowrank_mix(
        h.reshape(2, 3, HC, 256), gamma, wd, wi, wu, EPS, mixed_dtype=mx.bfloat16
    )
    assert mixed.dtype == mx.bfloat16 and mixed.shape == (2, 3, 256)
    assert mx.array_equal(_bits16(mixed.reshape(6, 256)), _bits16(want))
    assert mx.array_equal(inj.reshape(want_inj.shape), want_inj)


def test_hc_lowrank_mix_mixed_dtype_beside_the_plain_call_compiled():
    """One compiled graph with the plain and the mixed_dtype call on one
    input, each feeding a later op: compile keeps the two calls apart."""
    h, gamma, wd, _, wu, _, wi = _mk(75, 2, 256, 64, mx.float32, mx.bfloat16)

    def both(h, gamma, wd, wi, wu):
        plain = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
        half = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=mx.bfloat16)
        return plain[0] + 1.0, half[0] + 1.0

    want_plain, want_half = both(h, gamma, wd, wi, wu)
    plain, half = mx.compile(both)(h, gamma, wd, wi, wu)
    assert plain.dtype == mx.float32 and half.dtype == mx.bfloat16
    assert mx.array_equal(plain, want_plain)
    assert mx.array_equal(_bits16(half), _bits16(want_half))


def test_hc_lowrank_mix_mixed_dtype_of_the_streams():
    """mixed_dtype naming the streams' own dtype changes nothing."""
    for h_dtype, half_dtype in ((mx.float32, mx.bfloat16), (mx.float16, mx.float16)):
        h, gamma, wd, _, wu, _, wi = _mk(65, 3, 256, 64, h_dtype, half_dtype)
        want = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS)
        got = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=h_dtype)
        assert got[0].dtype == h_dtype
        assert mx.array_equal(got[0], want[0]) and mx.array_equal(got[1], want[1])


def test_hc_lowrank_mix_mixed_dtype_refusals():
    h, gamma, wd, _, wu, _, wi = _mk(67, 1, 256, 64, mx.float32, mx.bfloat16)
    with pytest.raises(ValueError):  # not the gamma dtype
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=mx.float16)
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, mixed_dtype=mx.int32)
    hb = h.astype(mx.bfloat16)
    with pytest.raises(ValueError):  # half streams keep their dtype
        kq.hc_lowrank_mix(hb, gamma, wd, wi, wu, EPS, mixed_dtype=mx.float32)


@pytest.mark.parametrize(
    "down,inject,up,half_dtype",
    [
        ("q8_0", "f32", "q8_0", mx.bfloat16),
        ("q8_0", "f32", "bf16", mx.bfloat16),
        ("bf16", "f32", "bf16", mx.bfloat16),
        ("bf16", "bf16", "bf16", mx.bfloat16),
        ("f16", "f32", "f16", mx.float16),
        ("q8_0", "f32", "q5_0", mx.bfloat16),
        ("q4_k", "q4_k", "q5_0", mx.bfloat16),
    ],
    ids=[
        "q8_q8",
        "q8_bf16",
        "bf16_f32_bf16",
        "bf16_bf16_bf16",
        "f16_f32_f16",
        "q8_q5",
        "q4k_q5",
    ],
)
@pytest.mark.parametrize("out_f32", [False, True], ids=["out_half", "out_f32"])
@pytest.mark.parametrize("R", [1, 4, 16])
def test_hc_lowrank_mix_combine_fold(down, inject, up, half_dtype, out_f32, R):
    """Folding h + combine_out * combine_inj into hc_lowrank_mix matches the
    separate combine + hc_lowrank_mix across front_fn, exact folded front, and
    the general norm path, for both half and float32 combine_out."""
    D, LR = 256, 64
    h, gamma, ws, _ = _mk_codecs(
        101, R, D, LR, mx.float32, half_dtype, down, inject, up
    )
    kw = _types(down, inject, up)
    mx.random.seed(102)
    out_dt = mx.float32 if out_f32 else half_dtype
    prev_out = (mx.random.normal((R, D)) * 0.5).astype(out_dt)
    prev_inj = (mx.random.normal((R, HC)) * 0.5 + 1.0).astype(mx.float32)
    hn_ref = h + prev_out[:, None, :].astype(mx.float32) * prev_inj[..., None]
    want_m, want_i = kq.hc_lowrank_mix(hn_ref, gamma, *ws, EPS, **kw)
    got_m, got_i, got_hn = kq.hc_lowrank_mix(
        h, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj, **kw
    )
    mx.eval(want_m, want_i, hn_ref, got_m, got_i, got_hn)
    assert got_hn.dtype == mx.float32 and got_hn.shape == h.shape
    assert mx.array_equal(got_hn, hn_ref)
    assert mx.array_equal(got_i, want_i)
    assert mx.array_equal(got_m, want_m)
    # Also with mixed_dtype=half_dtype
    got_mh, got_ih, got_hnh = kq.hc_lowrank_mix(
        h,
        gamma,
        *ws,
        EPS,
        mixed_dtype=half_dtype,
        combine_out=prev_out,
        combine_inj=prev_inj,
        **kw,
    )
    mx.eval(got_mh, got_ih, got_hnh)
    assert got_mh.dtype == half_dtype
    assert mx.array_equal(_bits16(got_mh), _bits16(got_m.astype(half_dtype)))
    assert mx.array_equal(got_ih, got_i)
    assert mx.array_equal(got_hnh, got_hn)


@pytest.mark.parametrize("D,LR", [(2560, 320), (4096, 32)], ids=["wide", "wrap"])
@pytest.mark.parametrize("h_f32", [True, False], ids=["h_f32", "h_half"])
@pytest.mark.parametrize("R", [3, 4, 6, 8])
def test_hc_lowrank_mix_combine_fold_wide_hn(D, LR, h_f32, R):
    """Distributed hn_out writes across tg.x chunks (including wrap-around
    when D / 256 > LR / NO + 1) match separate combine + hc_lowrank_mix for
    both float32 and half streams across the r2_o4_s2 short-row band."""
    h_dt = mx.float32 if h_f32 else mx.float16
    h, gamma, ws, _ = _mk_codecs(131, R, D, LR, h_dt, mx.float16, "f16", "f16", "f16")
    kw = _types("f16", "f16", "f16")
    mx.random.seed(132)
    prev_out = (mx.random.normal((R, D)) * 0.5).astype(mx.float16)
    prev_inj = (mx.random.normal((R, HC)) * 0.5 + 1.0).astype(mx.float32)
    hn_ref = (
        h.astype(mx.float32)
        + prev_out[:, None, :].astype(mx.float32) * prev_inj[..., None]
    ).astype(h_dt)
    want_m, want_i = kq.hc_lowrank_mix(hn_ref, gamma, *ws, EPS, **kw)
    got_m, got_i, got_hn = kq.hc_lowrank_mix(
        h, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj, **kw
    )
    mx.eval(want_m, want_i, hn_ref, got_m, got_i, got_hn)
    assert got_hn.dtype == h_dt and got_hn.shape == h.shape
    assert mx.array_equal(got_hn, hn_ref)
    assert mx.array_equal(got_i, want_i)
    assert mx.array_equal(got_m, want_m)


def test_hc_lowrank_mix_front_cutoffs_core_count_gate():
    """On <=40-core GPUs, front_fn keeps main's row cutoffs (r2_o4 from 7
    rows, sps=1 from 2 rows); on >40-core GPUs, it uses r2_o4 from 3 rows
    and sps=2 through 6 rows."""
    import subprocess
    import sys

    script = r"""
import os, sys, mlx.core as mx, mlx_kquant as kq
mx.random.seed(141)
h = mx.random.normal((8, 4, 2560)).astype(mx.float32) * 0.2
g = mx.random.normal((4 * 2560,)).astype(mx.bfloat16) * 0.2
wd, _ = kq.quantize(mx.random.normal((320, 4 * 2560)) * 0.05, "q8_0")
wi = mx.random.normal((4, 4 * 2560)).astype(mx.float32) * 0.05
wu, _ = kq.quantize(mx.random.normal((4 * 2560, 320)) * 0.05, "q8_0")
mx.eval(h, g, wd, wi, wu)
def first_pso(r):
    kq.hc_lowrank_mix(h[:r], g, wd, wi, wu, 1e-6)
    mx.synchronize()
    kq.encoder_trace_begin()
    out = kq.hc_lowrank_mix(h[:r], g, wd, wi, wu, 1e-6)
    mx.async_eval(*out)
    lines = kq.encoder_trace_end()
    mx.eval(*out)
    return next(ln[4:] for ln in lines if ln.startswith("pso "))
for r in (2, 3, 6, 7):
    print(f"{r}:{first_pso(r)}")
"""
    for cores, want in (
        ("40", {2: "_r1_o4_", 3: "_r1_o4_", 6: "_r1_o4_", 7: "_r2_o4_"}),
        ("80", {2: "_r1_o4_s2_", 3: "_r2_o4_s2_", 6: "_r2_o4_s2_", 7: "_r2_o4_"}),
    ):
        env = {
            **os.environ,
            "KQ_GPU_CORES": cores,
            # Force the folded front on non-NAX GPUs (CI's paravirtual GPU).
            "KQ_HC_EPI_LPR": "8",
            "KQ_HC_MIX_FN": "1",
        }
        for k in (
            "KQ_HC_FRONT_FN_RB",
            "KQ_HC_FRONT_FN_NO",
            "KQ_HC_FRONT_FN_SPS",
            "KQ_HC_FRONT_MMA",
        ):
            env.pop(k, None)
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        got = dict(ln.split(":", 1) for ln in r.stdout.strip().splitlines())
        for rows, sub in want.items():
            name = got[str(rows)]
            assert sub in name, (cores, rows, sub, name)
            if sub == "_r2_o4_":
                assert "_s2_" not in name, (cores, rows, name)


@pytest.mark.parametrize("R", [1, 4, 16])
def test_hc_lowrank_mix_half_fast_path_dispatches_and_unaligned_guard(R, monkeypatch):
    """Half-float down/up/inject weights take the 2-dispatch front_fn +
    epilogue_mma fast path when aligned, and fall back safely when a weight
    view starts off an 8-byte boundary."""
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    D, LR = 256, 64
    h, gamma, ws, deqs = _mk_codecs(
        107, R, D, LR, mx.float32, mx.bfloat16, "bf16", "bf16", "bf16"
    )
    wd, wi, wu = ws

    def mix():
        return list(kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS))

    assert _dispatches(mix) == 2
    want = mix()
    mx.eval(want)
    # Shift each weight by 1 bf16 element (2 bytes, off 8-byte boundary).
    for idx in (0, 1, 2):
        w_cur = ws[idx]
        pad = mx.zeros((w_cur.size + 1,), dtype=w_cur.dtype)
        pad[1:] = w_cur.reshape(-1)
        unaligned = pad[1:].reshape(w_cur.shape)
        mx.eval(unaligned)
        w_list = list(ws)
        w_list[idx] = unaligned
        got = kq.hc_lowrank_mix(h, gamma, *w_list, EPS)
        mx.eval(got)
        _check_mixed(got[0], want[0])
        np.testing.assert_allclose(
            np.array(got[1]), np.array(want[1]), rtol=1e-4, atol=1e-5
        )


def test_hc_lowrank_mix_combine_direct_and_cache_limit_zero():
    """Combined hc_lowrank_mix works under direct Metal replay and repeated
    calls with cache_limit=0 (eager and compiled)."""
    D, LR, R = 256, 64, 4
    h, gamma, ws, _ = _mk_codecs(
        109, R, D, LR, mx.float32, mx.bfloat16, "q8_0", "f32", "bf16"
    )
    kw = _types("q8_0", "f32", "bf16")
    prev_out = mx.random.normal((R, D)).astype(mx.bfloat16)
    prev_inj = mx.random.normal((R, HC)).astype(mx.float32)
    mx.eval(h, gamma, ws, prev_out, prev_inj)

    def build(h_in, o_in, i_in):
        return list(
            kq.hc_lowrank_mix(
                h_in,
                gamma,
                *ws,
                EPS,
                mixed_dtype=mx.bfloat16,
                combine_out=o_in,
                combine_inj=i_in,
                **kw,
            )
        )

    want = build(h, prev_out, prev_inj)
    mx.eval(want)
    was_ec = kq.env_cache(True)
    rec_out = build(h, prev_out, prev_inj)
    handle = kq.fuse_graph([h, prev_out, prev_inj], rec_out, direct=True, level=2)
    try:
        for scale in (0.5, 0.75):
            h2 = h * scale + 0.1
            o2 = prev_out * scale
            i2 = prev_inj * scale
            mx.eval(h2, o2, i2)
            ref2 = build(h2, o2, i2)
            got2 = kq.fused_call(handle, [h2, o2, i2])
            mx.eval(ref2, got2)
            for a, b in zip(got2, ref2, strict=True):
                assert mx.array_equal(a, b)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        assert info["replays"] >= 1
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was_ec)

    prev_lim = mx.set_cache_limit(0)
    try:
        comp = mx.compile(build)
        for _ in range(3):
            e = build(h, prev_out, prev_inj)
            c = comp(h, prev_out, prev_inj)
            mx.eval(e, c)
            for a, b in zip(e, want, strict=True):
                assert mx.array_equal(a, b)
            for a, b in zip(c, want, strict=True):
                assert mx.array_equal(a, b)
    finally:
        mx.set_cache_limit(prev_lim)


@pytest.mark.parametrize("half_dtype", [mx.bfloat16, mx.float16], ids=["bf16", "f16"])
@pytest.mark.parametrize(
    "down,inject,up",
    [
        ("q8_0", "f32", "q8_0"),
        ("bf16", "bf16", "bf16"),
        ("q8_0", "f32", "bf16"),
        ("q4_k", "f32", "q5_0"),
    ],
    ids=["q8_q8", "half_all", "q8_half", "q4k_q5_0"],
)
@pytest.mark.parametrize("out_f32", [False, True], ids=["out_half", "out_f32"])
@pytest.mark.parametrize("R", [1, 4, 16, 24])
def test_hc_lowrank_mix_half_streams_and_combine_fold(
    down, inject, up, half_dtype, out_f32, R, monkeypatch
):
    """Half-float streams h use front_fn + epilogue_mma/fn_mr (with and without
    combine_out/combine_inj), match eager combine + hc_lowrank_mix, and return
    hn in the h dtype. R=24 also guards inv == nullptr on the NAX epilogue."""
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    D, LR = 256, 64
    d_c = "f16" if (down == "bf16" and half_dtype == mx.float16) else down
    i_c = "f16" if (inject == "bf16" and half_dtype == mx.float16) else inject
    u_c = "f16" if (up == "bf16" and half_dtype == mx.float16) else up
    h, gamma, ws, _ = _mk_codecs(111, R, D, LR, half_dtype, half_dtype, d_c, i_c, u_c)
    kw = _types(d_c, i_c, u_c)
    # Without combine: compare against KQ_HC_MIX_FN=0 reference.
    got_m0, got_i0 = kq.hc_lowrank_mix(h, gamma, *ws, EPS, **kw)
    mx.eval(got_m0, got_i0)
    assert got_m0.dtype == half_dtype
    want_inj_dt = half_dtype if i_c in ("bf16", "f16") else mx.float32
    assert got_i0.dtype == want_inj_dt
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    ref_m0, ref_i0 = kq.hc_lowrank_mix(h, gamma, *ws, EPS, **kw)
    mx.eval(ref_m0, ref_i0)
    monkeypatch.delenv("KQ_HC_MIX_FN")
    _check_mixed(got_m0, ref_m0)
    np.testing.assert_allclose(
        np.array(got_i0.astype(mx.float32)),
        np.array(ref_i0.astype(mx.float32)),
        rtol=2e-2 if want_inj_dt != mx.float32 else 5e-3,
        atol=2e-2 if want_inj_dt != mx.float32 else 2e-3,
    )
    # With combine_out + combine_inj: bit-exact match vs pre-combined half hn.
    mx.random.seed(112)
    out_dt = mx.float32 if out_f32 else half_dtype
    prev_out = (mx.random.normal((R, D)) * 0.5).astype(out_dt)
    prev_inj = (mx.random.normal((R, HC)) * 0.5 + 1.0).astype(mx.float32)
    hn_ref = (
        h.astype(mx.float32)
        + prev_out[:, None, :].astype(mx.float32) * prev_inj[..., None]
    ).astype(half_dtype)
    want_m, want_i = kq.hc_lowrank_mix(hn_ref, gamma, *ws, EPS, **kw)
    got_m, got_i, got_hn = kq.hc_lowrank_mix(
        h, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj, **kw
    )
    mx.eval(want_m, want_i, hn_ref, got_m, got_i, got_hn)
    assert got_hn.dtype == half_dtype and got_hn.shape == h.shape
    assert got_m.dtype == half_dtype and got_i.dtype == want_inj_dt
    assert mx.array_equal(_bits16(got_hn), _bits16(hn_ref))
    assert mx.array_equal(_bits16(got_m), _bits16(want_m))
    if want_inj_dt == mx.float32:
        assert mx.array_equal(got_i, want_i)
    else:
        assert mx.array_equal(_bits16(got_i), _bits16(want_i))


@pytest.mark.parametrize("R", [1, 4, 16])
def test_hc_lowrank_mix_half_h_dispatches_and_unaligned_guard(R, monkeypatch):
    """Aligned half-float streams take the 2-dispatch front_fn + epilogue fast
    path (with and without combine_out), and unaligned h views (offset % 8 != 0)
    fall back cleanly without misreading."""
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    D, LR = 256, 64
    h, gamma, ws, _ = _mk_codecs(
        115, R, D, LR, mx.bfloat16, mx.bfloat16, "q8_0", "f32", "q8_0"
    )
    prev_out = mx.random.normal((R, D)).astype(mx.bfloat16)
    prev_inj = mx.random.normal((R, HC)).astype(mx.float32)
    mx.eval(h, gamma, ws, prev_out, prev_inj)

    assert _dispatches(lambda: list(kq.hc_lowrank_mix(h, gamma, *ws, EPS))) == 2
    assert (
        _dispatches(
            lambda: list(
                kq.hc_lowrank_mix(
                    h, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj
                )
            )
        )
        == 2
    )
    want_m, want_i, want_hn = kq.hc_lowrank_mix(
        h, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj
    )
    mx.eval(want_m, want_i, want_hn)
    # Shift h by 1 bfloat16 element (2 bytes, off 8-byte boundary).
    pad = mx.zeros((h.size + 1,), dtype=mx.bfloat16)
    pad[1:] = h.reshape(-1)
    h_unaligned = pad[1:].reshape(h.shape)
    # Shift combine_out by 1 bfloat16 element (2 bytes, off 8-byte boundary).
    po_pad = mx.zeros((prev_out.size + 1,), dtype=mx.bfloat16)
    po_pad[1:] = prev_out.reshape(-1)
    po_unaligned = po_pad[1:].reshape(prev_out.shape)
    mx.eval(h_unaligned, po_unaligned)
    for h_in, po_in in [(h_unaligned, prev_out), (h, po_unaligned)]:
        got_m, got_i, got_hn = kq.hc_lowrank_mix(
            h_in, gamma, *ws, EPS, combine_out=po_in, combine_inj=prev_inj
        )
        mx.eval(got_m, got_i, got_hn)
        assert mx.array_equal(_bits16(got_hn), _bits16(want_hn))
        _check_mixed(got_m, want_m)
        np.testing.assert_allclose(
            np.array(got_i), np.array(want_i), rtol=5e-3, atol=2e-3
        )

    # Float32 streams h with unaligned half combine_out also guard offset % 8.
    h_f32 = h.astype(mx.float32)
    mx.eval(h_f32)
    want_mf, want_if, want_hnf = kq.hc_lowrank_mix(
        h_f32, gamma, *ws, EPS, combine_out=prev_out, combine_inj=prev_inj
    )
    got_mf, got_if, got_hnf = kq.hc_lowrank_mix(
        h_f32, gamma, *ws, EPS, combine_out=po_unaligned, combine_inj=prev_inj
    )
    mx.eval(want_mf, want_if, want_hnf, got_mf, got_if, got_hnf)
    assert mx.array_equal(got_hnf, want_hnf)
    _check_mixed(got_mf, want_mf)
    np.testing.assert_allclose(
        np.array(got_if), np.array(want_if), rtol=5e-3, atol=2e-3
    )


def test_hc_lowrank_mix_half_combine_direct_and_cache_limit_zero():
    """Half-stream combined hc_lowrank_mix works under direct Metal replay and
    repeated calls with cache_limit=0 (eager and compiled)."""
    D, LR, R = 256, 64, 16
    h, gamma, ws, _ = _mk_codecs(
        117, R, D, LR, mx.bfloat16, mx.bfloat16, "q8_0", "f32", "q8_0"
    )
    prev_out = mx.random.normal((R, D)).astype(mx.bfloat16)
    prev_inj = mx.random.normal((R, HC)).astype(mx.float32)
    mx.eval(h, gamma, ws, prev_out, prev_inj)

    def build(h_in, o_in, i_in):
        return list(
            kq.hc_lowrank_mix(h_in, gamma, *ws, EPS, combine_out=o_in, combine_inj=i_in)
        )

    want = build(h, prev_out, prev_inj)
    mx.eval(want)
    was_ec = kq.env_cache(True)
    rec_out = build(h, prev_out, prev_inj)
    handle = kq.fuse_graph([h, prev_out, prev_inj], rec_out, direct=True, level=2)
    try:
        for scale in (0.5, 0.75):
            h2 = (h.astype(mx.float32) * scale + 0.1).astype(mx.bfloat16)
            o2 = (prev_out.astype(mx.float32) * scale).astype(mx.bfloat16)
            i2 = prev_inj * scale
            mx.eval(h2, o2, i2)
            ref2 = build(h2, o2, i2)
            got2 = kq.fused_call(handle, [h2, o2, i2])
            mx.eval(ref2, got2)
            for a, b in zip(got2, ref2, strict=True):
                assert mx.array_equal(a, b)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        assert info["replays"] >= 1
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was_ec)

    prev_lim = mx.set_cache_limit(0)
    try:
        comp = mx.compile(build)
        for _ in range(3):
            e = build(h, prev_out, prev_inj)
            c = comp(h, prev_out, prev_inj)
            mx.eval(e, c)
            for a, b in zip(e, want, strict=True):
                assert mx.array_equal(a, b)
            for a, b in zip(c, want, strict=True):
                assert mx.array_equal(a, b)
    finally:
        mx.set_cache_limit(prev_lim)


def test_hc_lowrank_mix_combine_refusals():
    D, LR, R = 256, 64, 2
    h, gamma, wd, _, wu, _, wi = _mk(113, R, D, LR, mx.float32, mx.bfloat16)
    po = mx.zeros((R, D), dtype=mx.bfloat16)
    pi = mx.zeros((R, HC), dtype=mx.float32)
    with pytest.raises(ValueError):  # only one of pair
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, combine_out=po)
    with pytest.raises(ValueError):
        kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, combine_inj=pi)
    with pytest.raises(ValueError):  # mismatched half h vs gamma
        kq.hc_lowrank_mix(
            h.astype(mx.float16),
            gamma,
            wd,
            wi,
            wu,
            EPS,
            combine_out=po,
            combine_inj=pi,
        )
    with pytest.raises(ValueError):  # mismatched combine_out dtype
        kq.hc_lowrank_mix(
            h,
            gamma,
            wd,
            wi,
            wu,
            EPS,
            combine_out=po.astype(mx.float16),
            combine_inj=pi,
        )
    with pytest.raises(ValueError):  # bad combine_out shape
        kq.hc_lowrank_mix(
            h, gamma, wd, wi, wu, EPS, combine_out=po[:, :-1], combine_inj=pi
        )
    with pytest.raises(ValueError):  # bad combine_inj dtype
        kq.hc_lowrank_mix(
            h,
            gamma,
            wd,
            wi,
            wu,
            EPS,
            combine_out=po,
            combine_inj=pi.astype(mx.bfloat16),
        )
    with pytest.raises(ValueError):  # bad combine_inj shape
        kq.hc_lowrank_mix(
            h, gamma, wd, wi, wu, EPS, combine_out=po, combine_inj=pi[:, :3]
        )


@pytest.mark.parametrize("bm", ["64", "128"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("R", [17, 25, 64, 128, 130])
def test_hc_lowrank_epilogue_nax_prefill(R, dtype, bm, monkeypatch):
    """Prefill NAX hc_lowrank_epilogue matches the lane epilogue and eager
    reference across aligned and tail row counts, both half dtypes, and both
    BM=64 and BM=128 tiles."""
    h, gamma, wd, wd_deq, wu, wu_deq, wi = _mk(131 + R, R, 256, 64, dtype, dtype)
    _, ref_mixed, _, _ = _ref(h, gamma, wd_deq, wu_deq, wi, dtype)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, _ = kq.hc_lowrank_front(xn, wd, wi, dtype)
    mx.eval(xn, lo, ref_mixed)

    monkeypatch.setenv("KQ_HC_EPI_NAX", "0")
    lane = kq.hc_lowrank_epilogue(lo, wu, xn)
    mx.eval(lane)

    monkeypatch.setenv("KQ_HC_EPI_NAX", "1")
    monkeypatch.setenv("KQ_HC_EPI_BM", bm)
    got = kq.hc_lowrank_epilogue(lo, wu, xn)
    mx.eval(got)

    assert got.dtype == dtype and got.shape == (R, 256)
    got_f = np.array(got.astype(mx.float32))
    lane_f = np.array(lane.astype(mx.float32))
    ref_f = np.array(ref_mixed.astype(mx.float32))
    scale = max(float(np.abs(ref_f).mean()), 1.0)
    tol_max = 2e-2 if dtype == mx.bfloat16 else 4e-3
    tol_mean = 2e-3 if dtype == mx.bfloat16 else 5e-4
    assert float(np.abs(got_f - ref_f).max()) < tol_max * scale
    assert float(np.abs(got_f - ref_f).mean()) < tol_mean * scale
    assert float(np.abs(got_f - lane_f).max()) < tol_max * scale


def test_hc_lowrank_epilogue_nax_host_guards_and_cache_zero(monkeypatch):
    """Host guards (R<=16, D%64!=0, LR%64!=0, f32 xn, unaligned lo/xn views,
    KQ_DISABLE_NAX=1) and cache_limit=0 eager + compiled calls."""
    import subprocess
    import sys

    # Guard cases that must decline NAX and match KQ_HC_EPI_NAX=0 exactly.
    for R, D, LR, h_dt in [
        (16, 256, 64, mx.bfloat16),  # rows <= 16
        (24, 256, 32, mx.bfloat16),  # LR % 64 != 0
        (24, 256, 64, mx.float32),  # xn.dtype != lo.dtype
    ]:
        h, gamma, wd, _, wu, _, wi = _mk(149 + R + D, R, D, LR, h_dt, mx.bfloat16)
        xn = kq.hc_lowrank_norm(h, gamma, EPS)
        lo, _ = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
        mx.eval(xn, lo)
        monkeypatch.setenv("KQ_HC_EPI_NAX", "0")
        want = kq.hc_lowrank_epilogue(lo, wu, xn)
        mx.eval(want)
        monkeypatch.setenv("KQ_HC_EPI_NAX", "1")
        got = kq.hc_lowrank_epilogue(lo, wu, xn)
        mx.eval(got)
        assert mx.array_equal(got, want), (R, D, LR, h_dt)

    # Unaligned lo and xn views (shifted by 1 bf16 element off 16B alignment)
    # must match aligned inputs bit-for-bit.
    h, gamma, wd, _, wu, _, wi = _mk(157, 70, 256, 64, mx.bfloat16, mx.bfloat16)
    xn = kq.hc_lowrank_norm(h, gamma, EPS)
    lo, _ = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
    mx.eval(xn, lo)
    want = kq.hc_lowrank_epilogue(lo, wu, xn)
    mx.eval(want)

    lo_pad = mx.concatenate([mx.zeros((1,), mx.bfloat16), lo.reshape(-1)])
    xn_pad = mx.concatenate([mx.zeros((1,), mx.bfloat16), xn.reshape(-1)])
    lo_off = lo_pad[1:].reshape(lo.shape)
    xn_off = xn_pad[1:].reshape(xn.shape)
    mx.eval(lo_off, xn_off)
    got_off = kq.hc_lowrank_epilogue(lo_off, wu, xn_off)
    mx.eval(got_off)
    assert mx.array_equal(got_off, want)

    # Repeated calls under cache_limit=0 (eager and compiled).
    prev_lim = mx.set_cache_limit(0)
    try:
        comp = mx.compile(lambda a, b: kq.hc_lowrank_epilogue(a, wu, b))
        for _ in range(3):
            e = kq.hc_lowrank_epilogue(lo, wu, xn)
            c = comp(lo, xn)
            mx.eval(e, c)
            assert mx.array_equal(e, want)
            assert mx.array_equal(c, want)
    finally:
        mx.set_cache_limit(prev_lim)

    # Child process with KQ_DISABLE_NAX=1 falls back to the lane epilogue.
    code = """
import mlx.core as mx, mlx_kquant as kq, numpy as np
from gguf import GGMLQuantizationType, quants
rng = np.random.default_rng(163)
R, D, LR = 70, 256, 64
h = mx.array((rng.standard_normal((R, 4, D)) * 0.5).astype(np.float32))
h = h.astype(mx.bfloat16)
g = mx.array((rng.standard_normal((4 * D,)) * 0.2 + 1.0).astype(np.float32))
g = g.astype(mx.bfloat16)
raw_u = quants.quantize(
    (rng.standard_normal((4 * D, LR)) * 0.2).astype(np.float32),
    GGMLQuantizationType.Q8_0,
)
wu = mx.array(
    np.ascontiguousarray(raw_u, dtype=np.uint8).reshape(4 * D, LR // 32 * 34)
)
lo = mx.array((rng.standard_normal((R, LR)) * 0.5).astype(np.float32))
lo = lo.astype(mx.bfloat16)
xn = kq.hc_lowrank_norm(h, g, 1e-6)
y = kq.hc_lowrank_epilogue(lo, wu, xn)
mx.eval(y)
assert y.shape == (R, D) and y.dtype == mx.bfloat16
assert bool(mx.all(mx.isfinite(y)).item())
print("OK")
"""
    env = dict(os.environ, KQ_DISABLE_NAX="1")
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "OK" in res.stdout


@pytest.mark.parametrize("h_dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("with_combine", [False, True])
@pytest.mark.parametrize("R", [17, 32, 64, 128, 256, 257])
def test_hc_lowrank_mix_tiled_mma_rows(R, with_combine, h_dtype, monkeypatch):
    """Tiled MMA epilogue (rows <= 256), rb=4/8 front_fn, and R=257 fallback
    match row-by-row results bit-for-bit (at sps=1) and agree with MMA=0."""
    if R == 257 and (h_dtype == mx.float16 or with_combine):
        return
    monkeypatch.setenv("KQ_HC_FRONT_FN_SPS", "1")
    act_dt = mx.float16 if h_dtype == mx.float16 else mx.bfloat16
    h, gamma, wd, _, wu, _, wi = _mk(173 + R, R, 256, 64, h_dtype, act_dt)
    rng = np.random.default_rng(179 + R)
    kw = {}
    if with_combine:
        po = mx.array((rng.standard_normal((R, 256)) * 0.2).astype(np.float32)).astype(
            act_dt
        )
        pi = mx.array(rng.uniform(0.1, 0.9, size=(R, HC)).astype(np.float32))
        mx.eval(po, pi)
        kw = {"combine_out": po, "combine_inj": pi}

    monkeypatch.setenv("KQ_HC_EPI_MMA", "1")
    got = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, **kw)
    mx.eval(got)

    monkeypatch.setenv("KQ_HC_EPI_MMA", "0")
    lane = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, EPS, **kw)
    mx.eval(lane)

    assert len(got) == (3 if with_combine else 2)
    assert got[0].shape == (R, 256) and got[0].dtype == h_dtype
    got_f = np.array(got[0].astype(mx.float32))
    lane_f = np.array(lane[0].astype(mx.float32))
    scale = max(float(np.abs(lane_f).mean()), 1.0)
    tol = 2e-2 if h_dtype == mx.bfloat16 else 1e-2
    assert float(np.abs(got_f - lane_f).max()) < tol * scale
    assert mx.array_equal(got[1], lane[1])
    if with_combine:
        assert mx.array_equal(got[2], lane[2])

    if R > 256:
        assert mx.array_equal(got[0], lane[0])

    # Spot-check bit-exactness of first, mid, and last row against single-row.
    monkeypatch.setenv("KQ_HC_EPI_MMA", "1" if R <= 256 else "0")
    for r in (0, R // 2, R - 1):
        rkw = (
            {
                "combine_out": kw["combine_out"][r : r + 1],
                "combine_inj": kw["combine_inj"][r : r + 1],
            }
            if with_combine
            else {}
        )
        one = kq.hc_lowrank_mix(h[r : r + 1], gamma, wd, wi, wu, EPS, **rkw)
        mx.eval(one)
        assert mx.array_equal(one[0][0], got[0][r]), (R, r)
        assert mx.array_equal(one[1][0], got[1][r]), (R, r)
        if with_combine:
            assert mx.array_equal(one[2][0], got[2][r]), (R, r)


def test_hc_lowrank_front_shape_fc_parity():
    """KQ_SHAPE_FC=0 and KQ_SHAPE_FC=1 give identical bits for
    hc_lowrank_front and hc_lowrank_mix (checked in a child process because
    KQ_SHAPE_FC is read once per process)."""
    code = """
import os, mlx.core as mx, mlx_kquant as kq, numpy as np
mx.random.seed(71)
R, D, LR = 4, 256, 64
h = mx.random.normal((R, 4, D)).astype(mx.float32)
gamma = (1.0 + 0.1 * mx.random.normal((4 * D,))).astype(mx.bfloat16)
w = mx.random.normal((LR, 4 * D)).astype(mx.float32)
wd, _ = kq.quantize(w, "q8_0")
wu_f = mx.random.normal((4 * D, LR)).astype(mx.float32)
wu, _ = kq.quantize(wu_f, "q8_0")
wi = (mx.random.normal((4, 4 * D)) * 0.02).astype(mx.float32)
xn = kq.hc_lowrank_norm(h, gamma, 1e-6)
lo, inj = kq.hc_lowrank_front(xn, wd, wi, mx.bfloat16)
m, mi = kq.hc_lowrank_mix(h, gamma, wd, wi, wu, 1e-6)
mx.eval(lo, inj, m, mi)
out = [
    np.asarray(lo.astype(mx.float32)).tobytes().hex(),
    np.asarray(inj).tobytes().hex(),
    np.asarray(m).tobytes().hex(),
    np.asarray(mi).tobytes().hex(),
]
print("|".join(out))
"""
    import subprocess
    import sys

    outs = {}
    for flag in ("0", "1"):
        env = {**os.environ, "KQ_SHAPE_FC": flag}
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outs[flag] = res.stdout.strip().splitlines()[-1]
    assert outs["0"] == outs["1"]

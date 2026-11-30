"""The iq2_xxs 32-weight steps of the c32 kernels give every weight exactly:
with one-hot activations the one-token gather (KqIq2_xxsC32Ext, which signs
the grid bytes with staged byte masks) and the one-row mat-vec (KqIq2_xxsExt)
return columns of the weights equal to kq.dequantize.

KQ_MOE_C32 and KQ_QMV_C32 force the c32 kernels, so the cases run on any
Metal GPU. By default M5 and later take them at one token or row, and earlier
GPUs keep the 16-weight kernels (test_moe_c32_class). Under KQUANT_FORCE_CPU
the cases skip.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")), reason="Metal kernels"
)

N, K, E, S = 64, 1024, 4, 4
# Columns with every position of a 32-weight group and of a 256-weight block.
COLS = list(range(0, 256)) + list(range(256, K, 37)) + [K - 1]


def _weights(shape, seed):
    rng = np.random.default_rng(seed)
    w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
    wq, s = kq.quantize(w, "iq2_xxs", mx.ones((shape[-1],), dtype=mx.float32))
    mx.eval(wq)
    return wq, s


def _ref(wq, s, dtype):
    """The weights from kq.dequantize, rounded to dtype, as float32."""
    w = kq.dequantize(wq, s, "iq2_xxs", dtype=mx.float32)
    return np.array(w.astype(dtype).astype(mx.float32))


def _kernels(fn):
    """The kernel names one call of fn encodes."""
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    return [line[4:] for line in lines if line.startswith("pso ")]


def _onehot(k, dtype):
    x = np.zeros((K,), dtype=np.float32)
    x[k] = 1.0
    return mx.array(x).astype(dtype)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_c32_mat_vec_gives_each_weight(dtype, monkeypatch):
    monkeypatch.setenv("KQ_QMV_C32", "1")
    dt = getattr(mx, dtype)
    wq, s = _weights((N, K), 41)
    ref = _ref(wq, s, dt)
    z = mx.zeros((1,), dtype=mx.uint8)

    def mv(k):
        x = _onehot(k, dt)[None]
        return kq.quantized_matmul(x, wq, z, "iq2_xxs", transpose=True)

    names = _kernels(lambda: mv(0))
    assert any(n.startswith("kq_iq2_xxs_qmv_c32") for n in names), names
    got = mx.concatenate([mv(k) for k in COLS], axis=0).T
    np.testing.assert_array_equal(np.array(got.astype(mx.float32)), ref[:, COLS])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_c32_gather_gives_each_weight(dtype, monkeypatch):
    monkeypatch.setenv("KQ_MOE_C32", "1")
    dt = getattr(mx, dtype)
    wq, s = _weights((E, N, K), 43)
    ref = _ref(wq, s, dt)
    inds = mx.array(np.array([[3, 0, 2, 1]], dtype=np.uint32))
    h0 = mx.stack([_onehot(0, dt)] * S)[None]
    names = _kernels(lambda: kq.gather_qmv_kq(h0, wq, "iq2_xxs", inds))
    assert any(n.startswith("kq_iq2_xxs_gather_qmv_c32") for n in names), names
    for i in range(0, len(COLS), S):
        ks = (COLS[i : i + S] * S)[:S]
        h = mx.stack([_onehot(k, dt) for k in ks])[None]
        got = np.array(kq.gather_qmv_kq(h, wq, "iq2_xxs", inds).astype(mx.float32))[0]
        for j, (e, k) in enumerate(zip(np.array(inds)[0], ks, strict=True)):
            np.testing.assert_array_equal(got[j], ref[e, :, k])

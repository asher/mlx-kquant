"""Index-free gathered mat-vec for per-head indices.

kq.gather_qmm(..., identity_indices=True) is the caller's word that
lhs_indices is an arange over x's batch dims and rhs_indices an arange over
w's batch dims broadcast over the leading ones, as KQuantMultiLinear passes
for a per-head x. The gather_qmv and row-per-thread kernels then take entry
b's x and weight matrix b % heads without loading the indices. The output
is the gathered one bit for bit. KQ_GATHER_ID=0 keeps the index loads.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or mx.default_device() != mx.gpu,
    reason="Metal kernel routing",
)

LEVER = "KQ_GATHER_ID"
SC = mx.zeros((1,), dtype=mx.uint8)
# codec, N, K: the row-per-thread kernel (an absorbed MLA's query
# projection), the fast tile, and the general tile (N off the tile).
SHAPES = [
    ("q8_0", 512, 192),
    ("q8_0", 64, 512),
    ("q8_0", 66, 512),
    ("q4_k", 64, 512),
    ("q4_k", 66, 512),
    ("q6_k", 64, 256),
]


@pytest.fixture(autouse=True)
def _lever(monkeypatch):
    monkeypatch.delenv(LEVER, raising=False)
    yield
    os.environ.pop(LEVER, None)


def _heads(codec, h, n, k):
    rng = np.random.default_rng(n + k)
    ws = []
    for _ in range(h):
        wf = (rng.standard_normal((n, k)) * 0.1).astype(np.float32)
        ws.append(kq.quantize(mx.array(wf), codec)[0])
    w = mx.stack(ws)
    mx.eval(w)
    return w


def _bits(y):
    mx.eval(y)
    return np.array(y.view(mx.uint16))


def _indices(b, h):
    lhs = mx.arange(b * h, dtype=mx.uint32).reshape(b, h)
    rhs = mx.broadcast_to(mx.arange(h, dtype=mx.uint32).reshape(1, h), (b, h))
    mx.eval(lhs, rhs)
    return lhs, rhs


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}-{s[1]}x{s[2]}")
def test_identity_matches_the_gather(shape, m, dtype, strided):
    codec, n, k = shape
    b, h = 2, 4
    w = _heads(codec, h, n, k)
    rng = np.random.default_rng(m)
    if strided:
        # A per-head view: heads at twice the head stride.
        xf = rng.standard_normal((b, 2 * h, m, k)).astype(np.float32)
        x = mx.array(xf).astype(dtype)[:, ::2]
    else:
        x = mx.array(rng.standard_normal((b, h, m, k)).astype(np.float32))
        x = x.astype(dtype)
    lhs, rhs = _indices(b, h)

    def run(identity):
        return _bits(
            kq.gather_qmm(
                x,
                w,
                SC,
                codec,
                lhs_indices=lhs,
                rhs_indices=rhs,
                identity_indices=identity,
            )
        )

    plain = run(False)
    assert np.array_equal(run(True), plain)
    os.environ[LEVER] = "0"
    assert np.array_equal(run(True), plain)


def test_identity_needs_per_head_shapes():
    w = _heads("q8_0", 4, 64, 128)
    lhs, rhs = _indices(1, 4)
    # One x shared by the heads: its batch is not the output's.
    x = mx.zeros((1, 1, 1, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="identity_indices"):
        kq.gather_qmm(
            x,
            w,
            SC,
            "q8_0",
            lhs_indices=lhs,
            rhs_indices=rhs,
            identity_indices=True,
        )


_CHILD = r"""
import json, os, sys
import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant.nn import KQuantMultiLinear
lever, k, m = json.loads(sys.argv[1])
if lever is not None:
    os.environ["KQ_GATHER_ID"] = lever
h, n = 4, 64
wf = mx.random.normal((h, n, k), key=mx.random.key(k)) * 0.1
lin = KQuantMultiLinear(k, n, h, "q8_0")
lin.weight = mx.stack([kq.quantize(wf[e], "q8_0")[0] for e in range(h)])
x = mx.random.normal((1, h, m, k), key=mx.random.key(1)).astype(mx.bfloat16)
mx.eval(lin.weight, x)
y = lin(x)
mx.eval(y)
print(json.dumps([key for key in kq.kernel_keys() if "gather_qmv" in key]))
"""


# KQuantMultiLinear on a per-head x takes the index-free pipeline, the row
# kernel at K 192 and the fast tile at K 512; KQ_GATHER_ID=0 does not.
@pytest.mark.parametrize(
    "lever,k,kernel,identity",
    [
        (None, 192, "gather_qmv_rows", True),
        ("0", 192, "gather_qmv_rows", False),
        (None, 512, "gather_qmv_fast", True),
        ("0", 512, "gather_qmv_fast", False),
    ],
)
def test_multilinear_takes_the_index_free_pipeline(lever, k, kernel, identity):
    env = dict(os.environ)
    env.pop(LEVER, None)
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps([lever, k, 2])],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    keys = json.loads(out.stdout.strip().splitlines()[-1])
    assert len(keys) == 1 and kernel in keys[0]
    assert keys[0].endswith("_id") == identity

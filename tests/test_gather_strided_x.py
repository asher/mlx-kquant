"""kq.gather_qmm reads a per-head x in place.

The q_nope of an absorbed MLA query is a view: the heads sit a full head
width apart in the projection's output, so the view is not row-contiguous.
Without a sorted rhs every gather leaf walks x's batch strides, so the op
asks x for dense matrix rows only, and a one-row matrix has no row stride.
At one row the view goes to the kernel with no copy. Several rows a head
are not dense and are copied as before. Either way the output equals the
output of the contiguous copy, bit for bit.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

GPU = not os.environ.get("KQUANT_FORCE_CPU") and mx.default_device() == mx.gpu

# An absorbed MLA's query: heads of 192 (128 nope + 64 rope), 128 wide nope.
HEAD, NOPE = 192, 128


def _experts(e, n, k, kind):
    rng = np.random.default_rng(n + k)
    ws = []
    for _ in range(e):
        wf = (rng.standard_normal((n, k)) * 0.1).astype(np.float32)
        wq, _ = kq.quantize(mx.array(wf), kind)
        ws.append(wq)
    w = mx.stack(ws)
    mx.eval(w)
    return w


def _q_nope(b, h, rows, dtype, seed=0, head=HEAD, nope=NOPE):
    """The nope part of a query [b, rows, h * head], as the model splits
    it: a view [b, h, rows, nope] whose heads are head apart."""
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((b, rows, h * head)).astype(np.float32) * 0.5)
    q = q.astype(dtype)
    mx.eval(q)
    view = q.reshape(b, rows, h, head).transpose(0, 2, 1, 3)
    return mx.split(view, [nope], axis=-1)[0]


def _indices(h, b):
    """The per-head indices and the scales placeholder, evaluated."""
    rhs = mx.broadcast_to(mx.arange(h, dtype=mx.uint32).reshape(1, h), (b, h))
    lhs = mx.arange(b * h, dtype=mx.uint32).reshape(b, h)
    scales = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(lhs, rhs, scales)
    return lhs, rhs, scales


def _gather(x, w, h, b, kind, idx=None):
    lhs, rhs, scales = _indices(h, b) if idx is None else idx
    return kq.gather_qmm(
        x,
        w,
        scales,
        kind,
        lhs_indices=lhs,
        rhs_indices=rhs,
        transpose=True,
    )


def _launches(fn):
    """The kernels one evaluation of fn() encodes, by pipeline name."""
    mx.eval(fn())
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    return [line[4:] for line in lines if line.startswith("pso ")]


@pytest.mark.parametrize("kind", ["q8_0", "q4_k"])
@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("b,h", [(1, 8), (2, 3)])
def test_view_equals_its_copy(kind, rows, dtype, b, h):
    # q4_k needs K a multiple of 256: a 256-wide nope in a 320-wide head.
    head, nope = (320, 256) if kind == "q4_k" else (HEAD, NOPE)
    w = _experts(h, 64, nope, kind)
    x = _q_nope(b, h, rows, dtype, seed=rows, head=head, nope=nope)
    got = _gather(x, w, h, b, kind)
    ref = _gather(mx.contiguous(x), w, h, b, kind)
    mx.eval(got, ref)
    assert got.shape == ref.shape == (b, h, rows, 64)
    assert mx.array_equal(got, ref).item()


@pytest.mark.skipif(not GPU, reason="Metal kernel trace")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_one_row_view_is_not_copied(dtype):
    b, h = 1, 8
    w = _experts(h, 512, NOPE, "q8_0")
    x = _q_nope(b, h, 1, dtype)
    idx = _indices(h, b)
    names = _launches(lambda: _gather(x, w, h, b, "q8_0", idx))
    # One kernel: the gather. No copy of x before it.
    assert len(names) == 1 and "gather_qmv" in names[0], names


@pytest.mark.skipif(not GPU, reason="Metal kernel trace")
def test_several_rows_a_head_are_copied():
    b, h = 1, 8
    w = _experts(h, 512, NOPE, "q8_0")
    x = _q_nope(b, h, 4, mx.bfloat16)
    idx = _indices(h, b)
    names = _launches(lambda: _gather(x, w, h, b, "q8_0", idx))
    # The copy of x, then the gather.
    assert len(names) == 2 and "copy" in names[0] and "gather_qmv" in names[1], names


def test_misaligned_view_is_copied():
    # Heads 2 elements apart in bfloat16 are 4 bytes apart: under the
    # 16-byte binding, so the gather reads an aligned copy, same output.
    b, h, k = 1, 4, 32
    w = _experts(h, 16, k, "q8_0")
    rng = np.random.default_rng(5)
    q = mx.array(rng.standard_normal((b, 1, h * k + 2)).astype(np.float32))
    q = q.astype(mx.bfloat16)
    mx.eval(q)
    x = q[..., 2:].reshape(b, 1, h, k).transpose(0, 2, 1, 3)
    got = _gather(x, w, h, b, "q8_0")
    ref = _gather(mx.contiguous(x), w, h, b, "q8_0")
    assert mx.array_equal(got, ref).item()

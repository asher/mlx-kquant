"""fuse_graph and fused_call against the lazy graph they were recorded from.

A recorded graph runs the primitives of the graph it was built from, in
their order, on the same operands, so its outputs carry the bits of the
plain graph on any input of the recorded shapes. The cases here record a
small layer of two quantized matmuls of different codecs with shape glue,
a dtype round trip and a residual between them, at 1 and 8 rows.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from qmm_probe import no_metal

import mlx_kquant as kq

K = 512
# (codec of the first weight, codec of the second): the quant mixes.
MIXES = [
    ("q4_k", "q8_0"),
    ("iq4_xs", "q6_k"),
    ("q4_0", "q3_k"),
    ("q5_k", "q4_1"),
    ("q2_k", "iq4_nl"),
]
DTYPES = [mx.bfloat16, mx.float16]
ROWS = [1, 8]

_W = {}


def _weight(codec, seed):
    key = (codec, seed)
    if key not in _W:
        wf = mx.random.normal((K, K), key=mx.random.key(31 * seed + 5)) * 0.1
        w, s = kq.quantize(wf, codec)
        mx.eval(w, s)
        _W[key] = w
    return _W[key]


def _x(m, dtype, seed):
    return mx.random.normal((m, K), key=mx.random.key(seed + 11 * m)).astype(dtype)


def _layer(x, w1, c1, w2, c2):
    """(output, an inner array): two matmuls with glue between them."""
    m = x.shape[0]
    sc = mx.zeros((1,), mx.uint8)
    a = kq.quantized_matmul(x, w1, sc, c1, transpose=True)
    b = a.astype(mx.float32).reshape(m, 2, K // 2).transpose(0, 2, 1)
    b = mx.contiguous(b).reshape(m, K).astype(x.dtype)
    c = kq.quantized_matmul(b, w2, sc, c2, transpose=True)
    return c + x, a


def _bits(a):
    mx.eval(a)
    if a.dtype == mx.bool_:
        return a.astype(mx.uint8)
    return a.view({1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[a.dtype.size])


def _same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and bool(mx.array_equal(_bits(a), _bits(b)).item())
    )


def _record(c1, c2, m, dtype, **kw):
    w1, w2 = _weight(c1, 0), _weight(c2, 1)
    x0 = _x(m, dtype, 0)
    handle = kq.fuse_graph([x0], list(_layer(x0, w1, c1, w2, c2)), **kw)
    return handle, w1, w2


@pytest.mark.parametrize("mix", MIXES, ids=lambda m: "+".join(m))
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("m", ROWS)
def test_bits_match_the_plain_graph(mix, dtype, m):
    c1, c2 = mix
    handle, w1, w2 = _record(c1, c2, m, dtype)
    try:
        for seed in (1, 2):
            x = _x(m, dtype, seed)
            want = _layer(x, w1, c1, w2, c2)
            got = kq.fused_call(handle, [x])
            assert len(got) == 2
            assert _same(got[0], want[0])
            assert _same(got[1], want[1])
    finally:
        kq.fuse_release(handle)


@pytest.mark.parametrize("m", ROWS)
def test_calls_chained_in_one_graph(m):
    # Each call reads the one before it, all in one eval.
    c1, c2 = "q4_k", "q8_0"
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16)
    try:
        x = _x(m, mx.bfloat16, 3)
        want = got = x
        for _ in range(3):
            want = _layer(want, w1, c1, w2, c2)[0]
            got = kq.fused_call(handle, [got])[0]
        assert _same(got, want)
    finally:
        kq.fuse_release(handle)


def test_weights_are_held_not_passed():
    handle, _, _ = _record("q4_k", "q8_0", 8, mx.bfloat16)
    try:
        names, constants, used = kq.fused_info(handle)
        assert names.count("KQuantMatmul") == 2
        # The two weights at least; the caller passes the input alone.
        assert constants >= 2
        assert list(used) == [True]
    finally:
        kq.fuse_release(handle)


def test_an_input_the_graph_does_not_read_is_reported():
    c1, c2 = "q4_k", "q8_0"
    w1, w2 = _weight(c1, 0), _weight(c2, 1)
    x0 = _x(8, mx.bfloat16, 0)
    spare = _x(8, mx.bfloat16, 9)
    handle = kq.fuse_graph([x0, spare], list(_layer(x0, w1, c1, w2, c2)))
    try:
        assert list(kq.fused_info(handle)[2]) == [True, False]
    finally:
        kq.fuse_release(handle)


def test_an_input_of_another_shape_or_dtype_is_refused():
    handle, _, _ = _record("q4_k", "q8_0", 8, mx.bfloat16)
    try:
        with pytest.raises(ValueError, match="shape or dtype"):
            kq.fused_call(handle, [_x(4, mx.bfloat16, 1)])
        with pytest.raises(ValueError, match="shape or dtype"):
            kq.fused_call(handle, [_x(8, mx.float16, 1)])
        with pytest.raises(ValueError, match="input count"):
            kq.fused_call(handle, [])
    finally:
        kq.fuse_release(handle)


def test_a_graph_with_no_work_is_refused():
    x = _x(8, mx.bfloat16, 0)
    y = x + 1
    mx.eval(y)
    with pytest.raises(ValueError, match="no output has work"):
        kq.fuse_graph([x], [y])
    with pytest.raises(ValueError, match="needs an output"):
        kq.fuse_graph([x], [])


def test_release_drops_the_record_and_spares_arrays_already_made():
    c1, c2 = "q4_k", "q8_0"
    handle, w1, w2 = _record(c1, c2, 8, mx.bfloat16)
    x = _x(8, mx.bfloat16, 4)
    got = kq.fused_call(handle, [x])
    kq.fuse_release(handle)
    # A released handle serves no further call, and a second release is quiet.
    with pytest.raises(ValueError, match="bad handle"):
        kq.fused_call(handle, [x])
    with pytest.raises(ValueError, match="bad handle"):
        kq.fused_info(handle)
    kq.fuse_release(handle)
    # The array made before the release still evaluates: it holds the record.
    assert _same(got[0], _layer(x, w1, c1, w2, c2)[0])


@pytest.mark.parametrize("mix", MIXES[:2], ids=lambda m: "+".join(m))
@pytest.mark.parametrize("m", ROWS)
def test_cpu_stream(mix, m):
    c1, c2 = mix
    with mx.stream(mx.cpu):
        handle, w1, w2 = _record(c1, c2, m, mx.bfloat16)
        try:
            x = _x(m, mx.bfloat16, 5)
            want = _layer(x, w1, c1, w2, c2)
            got = kq.fused_call(handle, [x])
            assert _same(got[0], want[0])
            assert _same(got[1], want[1])
        finally:
            kq.fuse_release(handle)


@pytest.mark.skipif(no_metal(), reason="the serial encoder is a Metal lever")
@pytest.mark.parametrize("m", ROWS)
def test_serial_encoder_bits(m):
    c1, c2 = "iq4_xs", "q6_k"
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, serial=True)
    try:
        x = _x(m, mx.bfloat16, 6)
        want = got = x
        for _ in range(2):
            want = _layer(want, w1, c1, w2, c2)[0]
            got = kq.fused_call(handle, [got])[0]
        # Ops before and after the serial encoder share its command buffer.
        assert _same(got + 1, want + 1)
    finally:
        kq.fuse_release(handle)


@pytest.mark.skipif(no_metal(), reason="needs two devices")
def test_a_graph_on_two_streams_is_refused():
    x = _x(8, mx.float32, 0)
    a = mx.add(x, x, stream=mx.cpu)
    b = mx.multiply(a, a, stream=mx.gpu)
    with pytest.raises(ValueError, match="more than one stream"):
        kq.fuse_graph([x], [b])


# Direct replay: a record made with direct=True writes down the Metal calls
# of its primitives on its first eval and replays them from the second.

metal = pytest.mark.skipif(no_metal(), reason="direct replay is a Metal path")


@pytest.fixture
def lever_cache():
    was = kq.env_cache(True)
    yield
    kq.env_cache(was)


def _learn(handle, w1, c1, w2, c2, m, dtype):
    """Two evals on different inputs: the recording and one replay."""
    for seed in (20, 21):
        x = _x(m, dtype, seed)
        got = kq.fused_call(handle, [x])
        assert _same(got[0], _layer(x, w1, c1, w2, c2)[0])
    assert kq.fused_direct_info(handle)["state"] == "replay"


@metal
@pytest.mark.parametrize("mix", MIXES, ids=lambda m: "+".join(m))
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("m", ROWS)
def test_direct_bits_match_the_plain_graph(mix, dtype, m, lever_cache):
    c1, c2 = mix
    handle, w1, w2 = _record(c1, c2, m, dtype, direct=True)
    try:
        assert kq.fused_direct_info(handle)["state"] == "new"
        for seed in range(1, 6):
            x = _x(m, dtype, seed)
            want = _layer(x, w1, c1, w2, c2)
            got = kq.fused_call(handle, [x])
            assert _same(got[0], want[0])
            assert _same(got[1], want[1])
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        assert info["replays"] == 4
        assert info["dispatches"] >= 2
        assert 0 < info["calls"] <= info["calls_recorded"]
    finally:
        kq.fuse_release(handle)


@metal
@pytest.mark.parametrize("m", ROWS)
def test_direct_outputs_of_two_calls_are_both_read_after_the_second(m, lever_cache):
    # A caller keeps outputs across calls (cache and state arrays): a later
    # call must not write into what an earlier one returned.
    c1, c2 = "q4_k", "q8_0"
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
        xa, xb, xc = (_x(m, mx.bfloat16, s) for s in (30, 31, 32))
        ga = kq.fused_call(handle, [xa])
        mx.eval(ga)
        gb = kq.fused_call(handle, [xb])
        mx.eval(gb)
        # A third call, left lazy and evaluated with the reads below.
        gc = kq.fused_call(handle, [xc])
        for g, x in ((gc, xc), (ga, xa), (gb, xb)):
            want = _layer(x, w1, c1, w2, c2)
            assert _same(g[0], want[0])
            assert _same(g[1], want[1])
        assert kq.fused_direct_info(handle)["replays"] == 4
    finally:
        kq.fuse_release(handle)


@metal
@pytest.mark.parametrize(
    "caps", [(2, 100000), (1000000, 1000000)], ids=["2 ops", "one"]
)
def test_direct_among_other_ops_and_across_command_buffers(caps, lever_cache):
    # Replays chained through plain mlx ops in one eval. At 2 ops a buffer
    # every replay lands in its own command buffer, so the order between
    # them is mlx's order between encoders.
    c1, c2, m = "iq4_xs", "q6_k", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    held = kq.set_cb_caps(*caps)
    try:
        _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
        x = _x(m, mx.bfloat16, 40)
        want = got = x * 0.5
        for i in range(6):
            want = mx.tanh(_layer(want, w1, c1, w2, c2)[0]) + i
            got = mx.tanh(kq.fused_call(handle, [got])[0]) + i
        assert _same(mx.sum(got, axis=0), mx.sum(want, axis=0))
        assert kq.fused_direct_info(handle)["replays"] == 7
    finally:
        kq.set_cb_caps(int(held[0]), int(held[1]))
        kq.fuse_release(handle)


@metal
def test_a_replay_takes_a_barrier_only_where_mlx_would(lever_cache):
    # mlx puts a memory barrier ahead of a kernel that reads what a kernel
    # wrote since the last one, or writes what one read. A replay opens by
    # the same rule: after an independent record it opens with none, ahead
    # of one that reads the record before it it opens with one.
    c1, c2, m = "q4_k", "q8_0", 8
    two, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    x0 = _x(m, mx.bfloat16, 0)
    one = kq.fuse_graph([x0], [mx.sigmoid(x0) * 2], direct=True)
    try:
        _learn(two, w1, c1, w2, c2, m, mx.bfloat16)
        for seed in (1, 2):
            mx.eval(kq.fused_call(one, [_x(m, mx.bfloat16, seed)]))
        xs = [_x(m, mx.bfloat16, s) for s in (60, 61)]
        mx.eval(xs)

        def opened():
            return (
                kq.fused_direct_info(one)["opened"],
                kq.fused_direct_info(two)["opened"],
            )

        before = opened()
        ya, yb = (kq.fused_call(one, [x])[0] for x in xs)
        ga, gb = (kq.fused_call(two, [x]) for x in xs)
        mx.eval(ya, yb, ga, gb)
        assert opened() == before
        for y, g, x in ((ya, ga, xs[0]), (yb, gb, xs[1])):
            assert _same(y, mx.sigmoid(x) * 2)
            want = _layer(x, w1, c1, w2, c2)
            assert _same(g[0], want[0])
            assert _same(g[1], want[1])
        before = opened()
        yc = kq.fused_call(one, [kq.fused_call(one, [xs[0]])[0]])[0]
        mx.eval(yc)
        assert opened() == (before[0] + 1, before[1])
        assert _same(yc, mx.sigmoid(mx.sigmoid(xs[0]) * 2) * 2)
    finally:
        kq.fuse_release(one)
        kq.fuse_release(two)
    _barrier_after_an_mlx_write()
    _barrier_after_a_pool_read()
    _barrier_after_a_cache_read()
    _barrier_after_one_group_replays()


def _f32(n, seed):
    x = mx.random.normal((n,), key=mx.random.key(seed))
    mx.eval(x)
    return x


def _learned(handle, inputs_of):
    for seed in (500, 501):
        mx.eval(kq.fused_call(handle, inputs_of(seed)))
    assert kq.fused_direct_info(handle)["state"] == "replay"


def _barrier_after_an_mlx_write():
    # A replay whose first group reads what an mlx kernel just wrote.
    x0 = _f32(1 << 16, 50)
    one = kq.fuse_graph([x0], [mx.sigmoid(x0) * 2], direct=True)
    try:
        _learned(one, lambda seed: [_f32(1 << 16, seed)])
        x = _f32(1 << 16, 51)
        before = kq.fused_direct_info(one)["opened"]
        y = kq.fused_call(one, [x * 3])[0]
        mx.eval(y)
        assert kq.fused_direct_info(one)["opened"] == before + 1
        assert _same(y, mx.sigmoid(x * 3) * 2)
    finally:
        kq.fuse_release(one)


def _barrier_after_a_pool_read():
    # Records share the pool's buffers between nodes, and a group that
    # binds one counts as writing it. P's last group reads its buffer
    # between nodes. R's first group writes one three times the size, on a
    # pool buffer of its own, and Q's one of the same size, on the same pool
    # buffer: whichever of P and Q runs second opens.
    n = 1 << 16

    def cmp(n, lo, hi, seed):
        a = _f32(n, seed)
        t = mx.sigmoid(a)
        return kq.fuse_graph([a], [t > lo, t > hi], direct=True)

    p, q, r = cmp(n, 0.5, 0.7, 10), cmp(n, 0.3, 0.9, 11), cmp(3 * n, 0.3, 0.9, 12)
    try:
        _learned(p, lambda s: [_f32(n, s)])
        _learned(q, lambda s: [_f32(n, s)])
        _learned(r, lambda s: [_f32(3 * n, s)])
        for other, m, opens in ((r, 3 * n, 0), (q, n, 1)):
            before = [kq.fused_direct_info(x)["opened"] for x in (p, other)]
            xp, xo = _f32(n, 20), _f32(m, 21)
            gp = kq.fused_call(p, [xp])
            go = kq.fused_call(other, [xo])
            mx.eval(gp, go)
            after = [kq.fused_direct_info(x)["opened"] for x in (p, other)]
            assert after[0] - before[0] + after[1] - before[1] == opens
            assert _same(gp[0], mx.sigmoid(xp) > 0.5)
            assert _same(gp[1], mx.sigmoid(xp) > 0.7)
            assert _same(go[0], mx.sigmoid(xo) > 0.3)
    finally:
        for x in (p, q, r):
            kq.fuse_release(x)


def _barrier_after_a_cache_read():
    # A write into a buffer read since the last barrier takes one too: a
    # record appends to its cache input in place after an mlx kernel read
    # the cache (the third input, read by no kernel of the record, runs that
    # read ahead of the append).
    hb, h, cap, d = 1, 2, 64, 32

    def k_ins(seed):
        buf = mx.zeros((hb, h, cap, d), mx.float16)
        x = mx.full((hb, h, 4, d), float(seed % 7), mx.float16)
        mx.eval(buf, x)
        return [buf, x, mx.zeros((4,), mx.float16)]

    k0 = k_ins(0)
    k = kq.fuse_graph(k0, [kq.kv_append(k0[0], k0[1], 8)], direct=True)
    try:
        _learned(k, k_ins)
        buf, x, _ = k_ins(3)
        before = kq.fused_direct_info(k)["opened"]
        out = kq.fused_call(k, [buf, x, buf[0, 0, 0, :4] * 1])[0]
        mx.eval(out)
        assert kq.fused_direct_info(k)["opened"] == before + 1
        assert _same(out[:, :, 8:12], x)
    finally:
        kq.fuse_release(k)


def _barrier_after_one_group_replays():
    # A replay of one barrier group leaves the encoder's sets as an mlx
    # dispatch does, with the group added to them: a replay after two such
    # replays takes a barrier ahead of reading what the first one wrote.
    s0, a0, b0 = _f32(1 << 16, 30), _f32(1 << 16, 31), _f32(1 << 16, 32)
    s = kq.fuse_graph([s0], [mx.sigmoid(s0)], direct=True)
    ra = kq.fuse_graph([a0, b0], [mx.sigmoid(a0) * 3], direct=True)
    rb = kq.fuse_graph([a0, b0], [mx.sigmoid(b0) * 3], direct=True)
    two_ins = lambda seed: [_f32(1 << 16, seed), _f32(1 << 16, seed + 1)]  # noqa: E731
    try:
        _learned(s, lambda seed: [_f32(1 << 16, seed)])
        _learned(ra, two_ins)
        _learned(rb, two_ins)
        for rec, pick in ((ra, 0), (rb, 1)):
            x1, x2 = _f32(1 << 16, 40), _f32(1 << 16, 41)
            before = kq.fused_direct_info(rec)["opened"]
            y1 = kq.fused_call(s, [x1])[0]
            y2 = kq.fused_call(s, [x2])[0]
            z = kq.fused_call(rec, [y1, y2])[0]
            mx.eval(z)
            assert kq.fused_direct_info(rec)["opened"] == before + 1
            assert _same(z, mx.sigmoid(mx.sigmoid((x1, x2)[pick])) * 3)
    finally:
        for x in (s, ra, rb):
            kq.fuse_release(x)


@metal
def test_direct_input_views_and_layouts(lever_cache):
    c1, c2, m = "q4_k", "q8_0", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
        # A row block of a larger buffer: the same layout at an offset.
        big = mx.stack([_x(m, mx.bfloat16, s) for s in (50, 51, 52)])
        mx.eval(big)
        # (A slice shares the buffer; an integer index would copy the row.)
        before = kq.fused_direct_info(handle)
        x = big[1:2].reshape(m, K)
        assert _same(kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0])
        assert kq.fused_direct_info(handle)["replays"] == before["replays"] + 1
        # Other strides: the call runs the primitives.
        before = kq.fused_direct_info(handle)
        wide = mx.random.normal((m, 2 * K), key=mx.random.key(53)).astype(mx.bfloat16)
        mx.eval(wide)
        x = wide[:, ::2]
        assert _same(kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0])
        after = kq.fused_direct_info(handle)
        assert after["replays"] == before["replays"]
        assert after["plain_runs"] == before["plain_runs"] + 1
        assert after["state"] == "replay"
    finally:
        kq.fuse_release(handle)


def _layer2(x, s, w1, c1, w2, c2):
    return _layer(x, w1, c1, w2, c2)[0] + s.astype(x.dtype)


@metal
@pytest.mark.parametrize("learn_shared", [False, True], ids=["apart", "shared"])
def test_direct_inputs_on_one_buffer(learn_shared, lever_cache):
    c1, c2, m = "q4_0", "q3_k", 8
    w1, w2 = _weight(c1, 0), _weight(c2, 1)

    def pair(seed, shared):
        if shared:
            both = mx.stack([_x(m, mx.bfloat16, seed), _x(m, mx.bfloat16, seed + 1)])
            mx.eval(both)
            return both[0:1].reshape(m, K), both[1:2].reshape(m, K)
        return _x(m, mx.bfloat16, seed), _x(m, mx.bfloat16, seed + 1)

    x0, s0 = pair(60, False)
    handle = kq.fuse_graph([x0, s0], [_layer2(x0, s0, w1, c1, w2, c2)], direct=True)
    try:
        for seed in (62, 64):
            x, s = pair(seed, learn_shared)
            assert _same(
                kq.fused_call(handle, [x, s])[0], _layer2(x, s, w1, c1, w2, c2)
            )
        assert kq.fused_direct_info(handle)["state"] == "replay"
        for seed, shared in ((66, False), (68, True), (70, False)):
            x, s = pair(seed, shared)
            assert _same(
                kq.fused_call(handle, [x, s])[0], _layer2(x, s, w1, c1, w2, c2)
            )
        info = kq.fused_direct_info(handle)
        # Learned apart, inputs on one buffer still replay. Learned on one
        # buffer, inputs apart run the primitives.
        assert info["plain_runs"] == (2 if learn_shared else 0)
        assert info["replays"] == (2 if learn_shared else 4)
    finally:
        kq.fuse_release(handle)


@metal
def test_direct_learns_again_after_a_lever_cache_call(lever_cache):
    c1, c2, m = "q5_k", "q4_1", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
        kq.env_cache(True)
        assert kq.fused_direct_info(handle)["state"] == "new"
        _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
        # With the cache off a lever may change between any two calls, so
        # every call runs the primitives.
        kq.env_cache(False)
        assert kq.fused_direct_info(handle)["state"] == "waiting"
        x = _x(m, mx.bfloat16, 71)
        assert _same(kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0])
        info = kq.fused_direct_info(handle)
        assert info["state"] == "waiting"
        assert info["plain_runs"] == 1
    finally:
        kq.fuse_release(handle)


# mlx config a listed primitive reads each time it is encoded: a replay
# learned under one value must not stand in for the kernels of another.
# Each graph returns (build, inputs_of, fuse_graph keywords).


def _cfg_matmul():
    # float32: TF32 picks the kernel.
    w = mx.random.normal((K, 256), key=mx.random.key(3))
    mx.eval(w)

    def inputs_of(seed):
        x = mx.random.normal((64, K), key=mx.random.key(seed))
        mx.eval(x)
        return [x]

    return (lambda x: [x @ w]), inputs_of, {}


def _cfg_sdpa():
    # One query, four query heads a KV head, 4096 keys: the two-pass vector
    # kernel on any GPU, whose partial count MLX_SDPA_BLOCKS sets.
    k = mx.random.normal((1, 2, 4096, 128), key=mx.random.key(4)).astype(mx.float16)
    v = mx.random.normal((1, 2, 4096, 128), key=mx.random.key(5)).astype(mx.float16)
    mx.eval(k, v)

    def inputs_of(seed):
        q = mx.random.normal((1, 8, 1, 128), key=mx.random.key(seed))
        q = q.astype(mx.float16)
        mx.eval(q)
        return [q]

    def build(q):
        return [mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5)]

    return build, inputs_of, {}


def _cfg_sdpa_pad():
    # Full attention of head dim 80 in half precision: on NAX, padded to 96
    # while MLX_SDPA_PAD_HEAD_DIM is 1. Its default for 16 queries is 0.
    k = mx.random.normal((1, 4, 64, 80), key=mx.random.key(7)).astype(mx.float16)
    v = mx.random.normal((1, 4, 64, 80), key=mx.random.key(8)).astype(mx.float16)
    mx.eval(k, v)

    def inputs_of(seed):
        q = mx.random.normal((1, 4, 16, 80), key=mx.random.key(seed))
        q = q.astype(mx.float16)
        mx.eval(q)
        return [q]

    def build(q):
        return [mx.fast.scaled_dot_product_attention(q, k, v, scale=80**-0.5)]

    return build, inputs_of, {}


def _cfg_conv():
    # A 3x3 conv of stride one over 64x64 with 128 channels in and out: the
    # Winograd path while MLX_CONV_WINOGRAD allows it.
    w = mx.random.normal((128, 3, 3, 128), key=mx.random.key(6)) * 0.05
    w = w.astype(mx.float16)
    mx.eval(w)

    def inputs_of(seed):
        x = mx.random.normal((1, 64, 64, 128), key=mx.random.key(seed))
        x = x.astype(mx.float16)
        mx.eval(x)
        return [x]

    return (lambda x: [mx.conv2d(x, w, padding=1)]), inputs_of, {"bound": True}


@metal
@pytest.mark.parametrize(
    ("key", "default", "other", "graph", "name"),
    [
        ("MLX_ENABLE_TF32", 1, 0, _cfg_matmul, "Matmul"),
        ("MLX_SDPA_BLOCKS", 0, 96, _cfg_sdpa, "ScaledDotProductAttention"),
        pytest.param(
            "MLX_SDPA_PAD_HEAD_DIM",
            0,
            1,
            _cfg_sdpa_pad,
            "ScaledDotProductAttention",
            marks=pytest.mark.skipif(
                no_metal() or not kq.nax_available(),
                reason="mlx pads head dims on NAX GPUs only",
            ),
        ),
        ("MLX_CONV_WINOGRAD", 1, 0, _cfg_conv, "Convolution"),
    ],
    ids=["tf32", "sdpa", "sdpa-pad", "conv"],
)
def test_direct_follows_an_mlx_config_change(
    key, default, other, graph, name, lever_cache
):
    if key == _PAD_KEY:
        # mlx stores the first value it reads for this key, whose default
        # depends on the call: a fresh process keeps that out of this one
        # (test_mlx_keeps_the_first_default_of_the_sdpa_pad_key).
        _in_child(
            f"t._follow_config({key!r}, {default}, {other}, t.{graph.__name__},"
            f" {name!r})"
        )
        return
    _follow_config(key, default, other, graph, name)


def _follow_config(key, default, other, graph, name):
    build, inputs_of, kw = graph()
    was = mx.config.get(key, default)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, build(*ins), direct=True, **kw)
    try:
        assert name in kq.fused_info(handle)[0]
        for value in (default, other, default):
            mx.config.update(key, value)
            for seed in (1, 2, 3):
                again = inputs_of(seed)
                got = kq.fused_call(handle, again)
                assert _same(got[0], build(*again)[0]), (value, seed)
            assert kq.fused_direct_info(handle)["state"] == "replay"
    finally:
        mx.config.update(key, was)
        kq.fuse_release(handle)


_PAD_KEY = "MLX_SDPA_PAD_HEAD_DIM"


def _in_child(code):
    """stdout of `code` run in a fresh process, with this module as t and
    the lever cache on, for mlx config a run would leave stored here."""
    here = os.path.dirname(os.path.abspath(__file__))
    prelude = (
        f"import sys; sys.path.insert(0, {here!r})\n"
        "import json\nimport mlx.core as mx\nimport mlx_kquant as kq\n"
        "import test_fused_graph as t\nkq.env_cache(True)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != _PAD_KEY}
    r = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    return r.stdout


@metal
@pytest.mark.skipif(
    no_metal() or not kq.nax_available(), reason="mlx pads head dims on NAX GPUs only"
)
@pytest.mark.parametrize(("q_len", "k_len"), [(16, 64), (512, 512)])
def test_mlx_reads_sdpa_pad_key_with_auto_default(q_len, k_len):
    # mlx 0.33.0 fixed the 0.32.5 default-latch defect: full attention of head
    # dim 72 or 80 in half precision on NAX now reads the key with default -1
    # (auto), so neither a short nor a long first call latches 0 or 1.
    out = _in_child(
        f"""
        def qkv(n, seed):
            x = mx.random.normal((1, 4, n, 80), key=mx.random.key(seed))
            return x.astype(mx.float16)

        q, k, v = qkv({q_len}, 1), qkv({k_len}, 2), qkv({k_len}, 3)
        mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=80**-0.5))
        print(json.dumps([mx.config.get({_PAD_KEY!r}, d) for d in (0, 1)]))
        """
    )
    assert json.loads(out.strip().splitlines()[-1]) == [-1, -1]


@metal
def test_an_mlx_config_scope_stays_on_its_thread(lever_cache):
    # A ScopedUpdate holds on its own thread: a replay learned there under
    # TF32 off is not what another thread replays, nor the reverse.
    s = mx.new_thread_unsafe_stream(mx.gpu)
    build, inputs_of, _ = _cfg_matmul()
    was = mx.config.get("MLX_ENABLE_TF32", 1)
    mx.config.update("MLX_ENABLE_TF32", 1)
    with mx.stream(s):
        ins = inputs_of(0)
        handle = kq.fuse_graph(ins, build(*ins), direct=True)
    learned, main_done = threading.Event(), threading.Event()
    errors = []

    def calls(seeds):
        with mx.stream(s):
            for seed in seeds:
                again = inputs_of(seed)
                got = kq.fused_call(handle, again)
                assert _same(got[0], build(*again)[0]), seed
            assert kq.fused_direct_info(handle)["state"] == "replay"
            mx.synchronize(s)

    def scoped():
        try:
            with mx.config.scoped_update(MLX_ENABLE_TF32=0):
                calls((3, 4, 5))
                learned.set()
                assert main_done.wait(timeout=120)
                calls((8, 9))
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            learned.set()

    try:
        calls((1, 2))
        worker = threading.Thread(target=scoped)
        worker.start()
        try:
            assert learned.wait(timeout=120)
            # The worker holds its scope: this thread still reads TF32 on.
            if not errors:
                calls((6, 7))
        finally:
            main_done.set()
            worker.join(timeout=120)
        assert not errors, errors
        calls((10, 11))
    finally:
        mx.config.update("MLX_ENABLE_TF32", was)
        kq.fuse_release(handle)


@metal
def test_bound_replays_follow_an_mlx_config_change(lever_cache):
    # fused_bind and bound_call take the program only under the mlx config
    # it was learned under; fused_call learns it again.
    build, inputs_of, _ = _cfg_matmul()
    was = mx.config.get("MLX_ENABLE_TF32", 1)
    mx.config.update("MLX_ENABLE_TF32", 1)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, build(*ins), direct=True)
    ses = kq.bound_session()

    def bound(x):
        got = kq.bound_call(ses, handle, x)
        if isinstance(got, list):
            assert kq.bound_commit(ses)
            kq.bound_wait(ses)
        return got

    try:
        mx.eval(kq.fused_call(handle, inputs_of(1)))
        assert kq.fused_direct_info(handle)["state"] == "replay"
        x = inputs_of(5)
        assert _same(bound(x)[0], build(*x)[0])
        binding, _ = kq.fused_bind(handle, x)
        kq.fused_unbind(binding)
        mx.config.update("MLX_ENABLE_TF32", 0)
        assert bound(x) == 4
        with pytest.raises(RuntimeError, match="no program"):
            kq.fused_bind(handle, x)
        for seed in (6, 7):
            again = inputs_of(seed)
            assert _same(kq.fused_call(handle, again)[0], build(*again)[0])
        assert kq.fused_direct_info(handle)["state"] == "replay"
        assert _same(bound(x)[0], build(*x)[0])
    finally:
        mx.config.update("MLX_ENABLE_TF32", was)
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


def _keeps_or_learns(build, inputs_of, key, default, other, **kw):
    # Replays before and after a change of `key`: True when the program
    # learned before the change still replays after it.
    was = mx.config.get(key, default)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, build(*ins), direct=True, **kw)
    try:
        mx.config.update(key, default)
        for seed in (1, 2, 3):
            again = inputs_of(seed)
            assert _same(kq.fused_call(handle, again)[0], build(*again)[0])
        before = kq.fused_direct_info(handle)["replays"]
        mx.config.update(key, other)
        again = inputs_of(4)
        assert _same(kq.fused_call(handle, again)[0], build(*again)[0])
        return kq.fused_direct_info(handle)["replays"] == before + 1
    finally:
        mx.config.update(key, was)
        kq.fuse_release(handle)


@metal
def test_direct_keys_only_the_config_a_node_reads(lever_cache):
    # A key whose value cannot change a node's kernels does not drop its
    # program: TF32 on a bfloat16 matmul, Winograd on a 1-D conv, the SDPA
    # partial count on attention of more than 8 queries. A key it reads
    # still does.
    w = (mx.random.normal((K, 256), key=mx.random.key(3)) * 0.05).astype(mx.bfloat16)
    wc = (mx.random.normal((24, 3, 6), key=mx.random.key(4)) * 0.2).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, 64, 128), key=mx.random.key(5)).astype(mx.bfloat16)
    mx.eval(w, wc, k)

    def rows(shape):
        def inputs_of(seed):
            x = mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)
            mx.eval(x)
            return [x]

        return inputs_of

    matmul = (lambda x: [x @ w]), rows((64, K))
    conv1d = (lambda x: [mx.conv1d(x, wc, padding=1)]), rows((1, 40, 6))
    sdpa = (
        (lambda q: [mx.fast.scaled_dot_product_attention(q, k, k, scale=0.1)]),
        rows((1, 2, 16, 128)),
    )
    assert _keeps_or_learns(*matmul, "MLX_ENABLE_TF32", 1, 0)
    assert _keeps_or_learns(*conv1d, "MLX_CONV_WINOGRAD", 1, 0, bound=True)
    assert not _keeps_or_learns(*conv1d, "MLX_CONV_UNFOLD_TILE_ROWS", 0, 7, bound=True)
    assert _keeps_or_learns(*sdpa, "MLX_SDPA_BLOCKS", 0, 96)


@metal
def test_a_bound_chain_reads_the_mlx_config_it_runs_under(lever_cache):
    # A chain reads the config once for its steps, and refuses a program
    # learned under another value as a single bound call does.
    build, inputs_of, _ = _cfg_matmul()
    was = mx.config.get("MLX_ENABLE_TF32", 1)
    mx.config.update("MLX_ENABLE_TF32", 1)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, build(*ins), direct=True, bound=True)
    ses = kq.bound_session()
    try:
        for seed in (1, 2):
            mx.eval(kq.fused_call(handle, inputs_of(seed)))
        assert kq.fused_direct_info(handle)["state"] == "replay"
        x = inputs_of(5)
        want = build(*x)[0]
        # [64, K] @ [K, 256]: one step, as the output is not the input's shape.
        done, rc, _, extras = kq.bound_call_chain(ses, [handle], x, [[]], [0], [])
        assert (done, rc) == (1, 0)
        assert kq.bound_commit(ses)
        kq.bound_wait(ses)
        assert _same(extras[0][0], want)
        mx.config.update("MLX_ENABLE_TF32", 0)
        done, rc, _, _ = kq.bound_call_chain(ses, [handle], x, [[]], [0], [])
        assert (done, rc) == (0, 4)
    finally:
        mx.config.update("MLX_ENABLE_TF32", was)
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


@metal
def test_direct_info_under_another_mlx_config_changes_nothing(lever_cache):
    # fused_direct_info reads a record as a call on this thread would find
    # it and leaves it as it was: under another config it reads new, and
    # the program learned under the first config still replays after.
    build, inputs_of, _ = _cfg_matmul()
    was = mx.config.get("MLX_ENABLE_TF32", 1)
    mx.config.update("MLX_ENABLE_TF32", 1)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, build(*ins), direct=True)
    try:
        for seed in (1, 2):
            again = inputs_of(seed)
            assert _same(kq.fused_call(handle, again)[0], build(*again)[0])
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        assert info["program_bytes"] > 0
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):
            stale = kq.fused_direct_info(handle)
            assert stale["state"] == "new"
            # The program still holds its memory until a call drops it.
            for k in ("program_bytes", "kept_bytes", "scratch_bytes"):
                assert stale[k] == info[k], k
        after = kq.fused_direct_info(handle)
        assert after["state"] == "replay"
        assert after["replays"] == info["replays"]
        x = inputs_of(3)
        assert _same(kq.fused_call(handle, x)[0], build(*x)[0])
        assert kq.fused_direct_info(handle)["replays"] == info["replays"] + 1
    finally:
        mx.config.update("MLX_ENABLE_TF32", was)
        kq.fuse_release(handle)


def _pad_key_after_first_call(direct):
    # Two attentions that read the pad key with different defaults: one
    # over x (1) and a causal one over x * 0.5 (0). The walk meets the
    # causal one first; barrier groups run the other first, since it reads
    # nothing written in the eval. A plain run stores the first default it
    # reads, and a direct call reads the key as the plain run does.
    return _in_child(
        f"""
        def qkv(seed):
            x = mx.random.normal((1, 4, 512, 80), key=mx.random.key(seed))
            return x.astype(mx.float16)

        k, v = qkv(2), qkv(3)
        mx.eval(k, v)

        def build(x):
            causal = mx.fast.scaled_dot_product_attention(
                x * 0.5, k, v, scale=80**-0.5, mask="causal")
            plain = mx.fast.scaled_dot_product_attention(x, k, v, scale=80**-0.5)
            return [causal, plain]

        x = qkv(1)
        mx.eval(x)
        handle = kq.fuse_graph([x], build(x), direct={direct}, level=2)
        nodes = kq.fused_info(handle)[0]
        mx.eval(kq.fused_call(handle, [qkv(4)]))
        print(json.dumps([nodes, [mx.config.get({_PAD_KEY!r}, d) for d in (0, 1)]]))
        """
    )


@metal
@pytest.mark.skipif(
    no_metal() or not kq.nax_available(), reason="mlx pads head dims on NAX GPUs only"
)
def test_direct_reads_the_sdpa_pad_key_in_the_order_the_nodes_run():
    plain_nodes, plain = json.loads(
        _pad_key_after_first_call(False).strip().splitlines()[-1]
    )
    direct_nodes, direct = json.loads(
        _pad_key_after_first_call(True).strip().splitlines()[-1]
    )
    assert direct_nodes == plain_nodes
    attn = [n for n in plain_nodes if n == "ScaledDotProductAttention"]
    assert len(attn) == 2, plain_nodes
    # mlx 0.33.0 reads the pad key with default -1 (auto), and a direct call
    # stores the same auto default as a plain run.
    assert plain == [-1, -1]
    assert direct == plain


@metal
@pytest.mark.skipif(
    no_metal() or not kq.nax_available(), reason="mlx pads head dims on NAX GPUs only"
)
@pytest.mark.parametrize(
    ("cache_on", "ask"),
    [
        (True, "info"),
        (False, "info"),
        (True, "bind"),
        (False, "bind"),
        (True, "bound"),
        (False, "bound"),
        (True, "call"),
    ],
)
def test_asking_a_record_before_its_first_call_leaves_the_pad_key_unset(cache_on, ask):
    # Code that pins the pad key only while nobody has set it reads it with
    # a default no run stores, as gmlx does. A call reads the key, and
    # stores its default 1.
    out = _in_child(
        f"""
        kq.env_cache({cache_on})
        x = mx.random.normal((1, 4, 512, 80), key=mx.random.key(1))
        x = x.astype(mx.float16)
        mx.eval(x)
        out = mx.fast.scaled_dot_product_attention(x, x, x, scale=80**-0.5)
        handle = kq.fuse_graph([x], [out], direct=True)
        if {ask!r} == "bind":
            try:
                kq.fused_bind(handle, [x])
                raise AssertionError("bound a record with no program")
            except RuntimeError:
                pass
        elif {ask!r} == "bound":
            assert kq.bound_call(kq.bound_session(), handle, [x]) == 4
        elif {ask!r} == "call":
            mx.eval(kq.fused_call(handle, [x]))
        state = kq.fused_direct_info(handle)["state"]
        print(json.dumps([state, mx.config.get({_PAD_KEY!r}, 2)]))
        """
    )
    state, held = json.loads(out.strip().splitlines()[-1])
    if ask == "call":
        assert held == -1
        return
    assert state == ("new" if cache_on else "waiting")
    assert held == 2


@metal
def test_programs_dropped_at_config_switches_leave_the_pool(lever_cache):
    # A record called by turns under two configs learns again at each
    # switch and drops the program it held. A dropped program leaves the
    # buffer pool of its thread and stream as it goes, so the pool holds the
    # live program and at most one still held by a replay in flight.
    from mlx_kquant._ext import _direct_pool_programs

    s = mx.new_stream(mx.gpu)
    build, inputs_of, _ = _cfg_matmul()
    was = mx.config.get("MLX_ENABLE_TF32", 1)

    def learn(handle, first):
        # A recording, then a replay.
        for seed in (first, first + 1):
            again = inputs_of(seed)
            assert _same(kq.fused_call(handle, again)[0], build(*again)[0])
        assert kq.fused_direct_info(handle)["replays"] == 1
        mx.synchronize(s)

    with mx.stream(s):
        ins = inputs_of(0)
        handle = kq.fuse_graph(ins, build(*ins), direct=True)
        other = kq.fuse_graph(ins, build(*ins), direct=True)
    try:
        with mx.stream(s):
            for turn in range(8):
                mx.config.update("MLX_ENABLE_TF32", turn % 2)
                learn(handle, 2 * turn + 1)
                assert _direct_pool_programs(s)[0] <= 2, turn
            kq.fuse_release(handle)
            # Metal's completion handler of the last replay holds its
            # program until it has run.
            deadline = time.monotonic() + 10
            while _direct_pool_programs(s)[1] and time.monotonic() < deadline:
                time.sleep(0.01)
            assert _direct_pool_programs(s) == (0, 0)
            learn(other, 30)
            assert _direct_pool_programs(s) == (1, 1)
    finally:
        mx.config.update("MLX_ENABLE_TF32", was)
        kq.fuse_release(handle)
        kq.fuse_release(other)


@metal
def test_direct_check_lever_compares_two_recordings(monkeypatch):
    monkeypatch.setenv("KQ_FUSED_DIRECT_CHECK", "1")
    was = kq.env_cache(True)
    c1, c2, m = "q4_k", "q8_0", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        states = []
        for seed in (76, 77, 78):
            x = _x(m, mx.bfloat16, seed)
            assert _same(kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0])
            states.append(kq.fused_direct_info(handle)["state"])
        assert states == ["recorded", "replay", "replay"]
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_direct_check_lever_refuses_recordings_that_differ(monkeypatch):
    # The self-test lever stands in for a primitive that passes a value of
    # its input data to a kernel: the bytes of two recordings differ.
    monkeypatch.setenv("KQ_FUSED_DIRECT_CHECK", "1")
    monkeypatch.setenv("KQ_FUSED_DIRECT_SELFTEST", "1")
    was = kq.env_cache(True)
    c1, c2, m = "q2_k", "iq4_nl", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        for seed in (80, 81, 82, 83):
            x = _x(m, mx.bfloat16, seed)
            assert _same(kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0])
        info = kq.fused_direct_info(handle)
        assert info["state"] == "refused"
        assert "Metal calls" in info["reason"]
        assert info["primitives"]
        assert info["replays"] == 0
        assert info["plain_runs"] == 2
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_direct_runs_the_primitives_of_a_type_off_the_list(monkeypatch):
    c1, c2, m = "q4_k", "q8_0", 8
    w1, w2 = _weight(c1, 0), _weight(c2, 1)

    def layer(x):
        return mx.erf(_layer(x, w1, c1, w2, c2)[0])

    def run(handle):
        for seed in (84, 85, 86):
            x = _x(m, mx.bfloat16, seed)
            assert _same(kq.fused_call(handle, [x])[0], layer(x))
        return kq.fused_direct_info(handle)

    was = kq.env_cache(True)
    x0 = _x(m, mx.bfloat16, 0)
    handle = kq.fuse_graph([x0], [layer(x0)], direct=True)
    try:
        info = run(handle)
        assert info["state"] == "refused"
        assert "not on the direct list" in info["reason"]
        assert info["primitives"] == ["Erf"]
        assert info["replays"] == 0
        # The probing lever lets such a record learn.
        monkeypatch.setenv("KQ_FUSED_DIRECT_ANY", "1")
        kq.env_cache(True)
        info = run(handle)
        assert info["state"] == "replay"
        assert info["replays"] == 2
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_a_kernel_bound_before_its_pipeline_takes_mlx_s_barrier(monkeypatch):
    # mlx's quantize kernels bind their buffers before they set their
    # pipeline, and mlx counts every buffer bound since the dispatch
    # before. A replay of one (off the direct list, under the probing
    # lever) opens with a barrier when an mlx kernel of the same eval wrote
    # its input.
    monkeypatch.setenv("KQ_FUSED_DIRECT_ANY", "1")
    was = kq.env_cache(True)
    wf = mx.random.normal((512, 512), key=mx.random.key(1))
    w, sc, bi = mx.quantize(wf, group_size=64, bits=4)
    mx.eval(w, sc, bi)
    want = mx.dequantize(w, sc, bi, group_size=64, bits=4)
    handle = kq.fuse_graph(
        [w, sc, bi], [mx.dequantize(w, sc, bi, group_size=64, bits=4)], direct=True
    )
    try:
        assert any("Quantize" in n for n in kq.fused_info(handle)[0])
        for _ in range(2):
            assert _same(kq.fused_call(handle, [w, sc, bi])[0], want)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        zero = mx.array(0, dtype=mx.uint32)
        for _ in range(4):
            y = kq.fused_call(handle, [w + zero, sc, bi])[0]
            assert _same(y, want)
        assert kq.fused_direct_info(handle)["opened"] == info["opened"] + 4
    finally:
        kq.fuse_release(handle)
        kq.env_cache(was)


@metal
def test_a_cache_input_given_as_another_input_too_runs_plain(lever_cache):
    # A record appends to its cache input in place and reads another input.
    # Given the cache as both, where the recording had two buffers, it runs
    # its primitives one by one: the recorded barriers order the two only as
    # separate buffers.
    hb, h, cap, d = 1, 2, 64, 32

    def ins(seed):
        buf = mx.zeros((hb, h, cap, d), mx.float16)
        x = mx.full((hb, h, 4, d), float(seed % 7 + 1), mx.float16)
        s = mx.random.normal((hb, h, cap, d), key=mx.random.key(seed))
        mx.eval(buf, x, s)
        return [buf, x, s.astype(mx.float16)]

    k0 = ins(0)
    graph = [kq.kv_append(k0[0], k0[1], 8), k0[2] * 2]
    k = kq.fuse_graph(k0, graph, direct=True)
    plain = kq.fuse_graph(k0, graph)
    try:
        _learned(k, ins)
        before = kq.fused_direct_info(k)
        buf, x, _ = ins(3)
        got = kq.fused_call(k, [buf, x, buf])
        mx.eval(got)
        after = kq.fused_direct_info(k)
        assert after["replays"] == before["replays"]
        assert after["plain_runs"] == before["plain_runs"] + 1
        buf, x, _ = ins(3)
        want = kq.fused_call(plain, [buf, x, buf])
        assert _same(got[0], want[0])
        assert _same(got[1], want[1])
        # Separate buffers again: the record replays.
        mx.eval(kq.fused_call(k, ins(4)))
        assert kq.fused_direct_info(k)["replays"] == after["replays"] + 1
    finally:
        kq.fuse_release(k)
        kq.fuse_release(plain)


@metal
@pytest.mark.parametrize("held", ["written", "read"])
def test_a_held_array_given_as_an_input_runs_plain(lever_cache, held):
    # A record that appends into an array it holds is given that array as
    # the input it reads ("written"), or a record that appends into an input
    # is given an array it holds as that input ("read"). It runs its
    # primitives one by one: the recording refuses an input on a held
    # buffer, so the recorded barriers never order the two.
    hb, h, cap, d = 1, 2, 64, 32

    def f16(seed):
        a = mx.random.normal((hb, h, cap, d), key=mx.random.key(seed))
        a = a.astype(mx.float16)
        mx.eval(a)
        return a

    def x_of(seed):
        x = mx.full((hb, h, 4, d), float(seed % 7 + 1), mx.float16)
        mx.eval(x)
        return x

    def arm(direct):
        kept = f16(900)
        if held == "written":

            def ins(seed):
                return [x_of(seed), f16(seed)]

            k0 = ins(0)
            graph = [kq.kv_append(kept, k0[0], 8), k0[1] * 2]
            aliased = [x_of(3), kept]
        else:

            def ins(seed):
                return [f16(seed), x_of(seed)]

            k0 = ins(0)
            graph = [kq.kv_append(k0[0], k0[1], 8), kept * 2]
            aliased = [kept, x_of(3)]
        return kq.fuse_graph(k0, graph, direct=direct), ins, aliased

    k, ins, aliased = arm(True)
    plain, plain_ins, plain_aliased = arm(False)
    try:
        _learned(k, ins)
        for seed in (500, 501):
            mx.eval(kq.fused_call(plain, plain_ins(seed)))
        before = kq.fused_direct_info(k)
        got = kq.fused_call(k, aliased)
        mx.eval(got)
        after = kq.fused_direct_info(k)
        assert after["replays"] == before["replays"]
        assert after["plain_runs"] == before["plain_runs"] + 1
        want = kq.fused_call(plain, plain_aliased)
        assert _same(got[0], want[0])
        assert _same(got[1], want[1])
        # Inputs on buffers of their own again: the record replays.
        mx.eval(kq.fused_call(k, ins(4)))
        assert kq.fused_direct_info(k)["replays"] == after["replays"] + 1
    finally:
        kq.fuse_release(k)
        kq.fuse_release(plain)


def _calls_of(build, inputs_of, seeds, **kw):
    """The call list of one record per seed, each made and learned on its
    own inputs."""
    lists = []
    for seed in seeds:
        ins = inputs_of(seed)
        handle = kq.fuse_graph(ins, build(*ins), direct=True, **kw)
        try:
            for k in (0, 1):
                again = inputs_of(1000 + 7 * seed + k)
                got = kq.fused_call(handle, again)
                for a, b in zip(got, build(*again), strict=True):
                    assert _same(a, b)
            assert kq.fused_direct_info(handle)["state"] == "replay"
            lists.append(kq.fused_direct_calls(handle))
        finally:
            kq.fuse_release(handle)
    return lists


@metal
@pytest.mark.parametrize("mix", MIXES, ids=lambda m: "+".join(m))
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("view", [False, True], ids=["own buffer", "row block"])
def test_direct_call_list_depends_on_the_key_alone(mix, dtype, m, view, lever_cache):
    # One key (graph, shapes, dtype, input layout, levers) and many input
    # values and buffers: every record must show the same Metal calls,
    # buffers by role. A primitive that let anything else reach its calls
    # fails here.
    c1, c2 = mix
    w1, w2 = _weight(c1, 0), _weight(c2, 1)

    def inputs_of(seed):
        if not view:
            return [_x(m, dtype, seed) * (1.0 + seed % 5)]
        # The middle row block of a larger buffer.
        big = mx.stack([_x(m, dtype, seed + i) for i in range(3)]).reshape(3 * m, K)
        mx.eval(big)
        return [big[m : 2 * m]]

    lists = _calls_of(lambda x: list(_layer(x, w1, c1, w2, c2)), inputs_of, range(6))
    assert lists[0]
    assert any("groups" in c or "threads" in c for c in lists[0])
    for other in lists[1:]:
        assert other == lists[0]


def _glue(x, s):
    """The listed mlx types around one kernel op: views, copies,
    elementwise ops, a norm, a matmul and a compiled body."""
    m = x.shape[0]
    a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
    g = mx.fast.rms_norm(a, None, 1e-5) * mx.sigmoid(b)
    g = mx.concatenate([g, b[:, : K // 4], mx.full((m, K // 4), 0.5)], axis=-1)
    g = mx.contiguous(g.reshape(m, 2, K // 2).transpose(0, 2, 1))
    g = mx.flatten(g, 1, 2) + mx.broadcast_to(s[:, :1].astype(mx.float32), (m, K))
    g = mx.squeeze(mx.expand_dims(g, 1) @ _GLUE_W, axis=1)
    return _GLUE_F(g.astype(x.dtype), x), mx.unflatten(g, 1, (2, K // 2))


_GLUE_W = mx.random.normal((K, K), key=mx.random.key(404)) * 0.05
_GLUE_F = mx.compile(lambda a, b: a * 0.5 + b)


@metal
@pytest.mark.parametrize("m", [1, 8])
def test_direct_call_list_of_the_listed_mlx_types(m, lever_cache, compile_on):
    mx.eval(_GLUE_W)

    def inputs_of(seed):
        return [_x(m, mx.bfloat16, seed), _x(m, mx.bfloat16, seed + 50) * 3.0]

    x0, s0 = inputs_of(0)
    probe = kq.fuse_graph([x0, s0], list(_glue(x0, s0)))
    names = set(kq.fused_info(probe)[0])
    kq.fuse_release(probe)
    assert {
        "Split",
        "RMSNorm",
        "Sigmoid",
        "Multiply",
        "Concatenate",
        "Slice",
        "Full",
        "Reshape",
        "Transpose",
        "Contiguous",
        "Flatten",
        "Add",
        "Broadcast",
        "ExpandDims",
        "Matmul",
        "Squeeze",
        "AsType",
        "Unflatten",
    } <= names
    assert any(n.startswith("Compiled") for n in names)
    lists = _calls_of(lambda x, s: list(_glue(x, s)), inputs_of, range(4))
    assert lists[0]
    for other in lists[1:]:
        assert other == lists[0]


@metal
@pytest.mark.parametrize("m", [8, 64])
def test_direct_records_of_a_matmul_carry_the_same_bytes(m, lever_cache):
    # mlx binds its GEMM parameters with the struct's tail padding unset, so
    # two evals of one key pass different bytes there. A record zeroes them.
    w = _GLUE_W.astype(mx.bfloat16)
    mx.eval(w)

    def inputs_of(seed):
        return [_x(m, mx.bfloat16, seed)]

    lists = _calls_of(lambda x: [x @ w], inputs_of, range(16))
    for other in lists[1:]:
        assert other == lists[0]
    for c in lists[0]:
        h = c.split()[-1]
        if " Matmul bytes 4 " in c and len(h) == 2 * 72:
            # steel::GEMMParams: 68 bytes of fields, then 4 of padding.
            assert h[2 * 68 :] == "00000000"


# The padding of MLXConvParams<1>, <2> and <3> by struct length: the byte
# ranges no field holds.
_CONV_PADDING = {120: [(117, 120)], 176: [(68, 72), (173, 176)], 224: [(221, 224)]}


def _other_kernels(i):
    # Evals between two records, so mlx builds the next record's parameters
    # over other values.
    rng = np.random.default_rng(500 + i)
    a = mx.array(rng.standard_normal((2, 9, 8)).astype(np.float32))
    b = mx.array(rng.standard_normal((8, 3, 8)).astype(np.float32))
    c = mx.array(rng.standard_normal((33, 70)).astype(np.float16))
    mx.eval(mx.conv1d(a, b, padding=1), c @ c.T, mx.softmax(c, axis=-1))


@metal
@pytest.mark.parametrize(
    ("x_shape", "w_shape", "conv", "size"),
    [
        # explicit GEMM: MLXConvParams<1> at buffer 2
        ((1, 20, 6), (5, 3, 6), lambda x, w: mx.conv1d(x, w), 120),
        # depthwise, dilated: MLXConvParams<2> at buffer 3
        (
            (1, 7, 16),
            (16, 3, 1),
            lambda x, w: mx.conv1d(x, w, dilation=2, groups=16),
            176,
        ),
        # implicit GEMM: MLXConvParams<2> at buffer 3
        ((1, 9, 9, 16), (16, 3, 3, 16), lambda x, w: mx.conv2d(x, w, stride=2), 176),
        # implicit GEMM, two batches (one would run per-frame 2D convs):
        # MLXConvParams<3> at buffer 3
        ((2, 4, 6, 6, 16), (16, 3, 3, 3, 16), lambda x, w: mx.conv3d(x, w), 224),
    ],
    ids=["conv1d", "conv1d-depthwise", "conv2d", "conv3d"],
)
def test_direct_records_of_a_conv_carry_the_same_bytes(
    x_shape, w_shape, conv, size, lever_cache
):
    w = mx.random.normal(w_shape, key=mx.random.key(9)) * 0.2
    mx.eval(w)

    def inputs_of(seed):
        x = mx.random.normal(x_shape, key=mx.random.key(seed))
        mx.eval(x)
        return [x]

    lists = []
    for seed in range(8):
        _other_kernels(seed)
        lists += _calls_of(lambda x: [conv(x, w)], inputs_of, [seed], bound=True)
    for other in lists[1:]:
        assert other == lists[0]
    seen = 0
    for c in lists[0]:
        h = c.split()[-1]
        if " Convolution bytes " in c and len(h) // 2 in _CONV_PADDING:
            for lo, hi in _CONV_PADDING[len(h) // 2]:
                assert h[2 * lo : 2 * hi] == "00" * (hi - lo), c
            seen += len(h) // 2 == size
    assert seen, lists[0]


@metal
@pytest.mark.skipif(
    no_metal() or kq.nax_available(),
    reason="mlx runs the blocked attention on GPUs without NAX only",
)
def test_direct_records_of_blocked_attention_carry_the_same_bytes(lever_cache):
    # Causal attention of head dim 512 over 1024 queries in half precision:
    # mlx runs it as blocks of two steel GEMMs each, which bind
    # steel::GEMMParams at buffer 4 under ScaledDotProductAttention.
    def inputs_of(seed):
        q, k, v = (
            mx.random.normal((1, 2, 1024, 512), key=mx.random.key(seed + i)).astype(
                mx.bfloat16
            )
            for i in range(3)
        )
        mx.eval(q, k, v)
        return [q, k, v]

    def build(q, k, v):
        return [
            mx.fast.scaled_dot_product_attention(
                q, k, v, scale=512**-0.5, mask="causal"
            )
        ]

    lists = []
    for seed in range(4):
        _other_kernels(seed)
        lists += _calls_of(build, inputs_of, [10 * seed])
    for other in lists[1:]:
        assert other == lists[0]
    gemm = [
        c.split()[-1]
        for c in lists[0]
        if " ScaledDotProductAttention bytes 4 " in c and len(c.split()[-1]) == 2 * 72
    ]
    assert gemm, lists[0]
    for h in gemm:
        # steel::GEMMParams: 68 bytes of fields, then 4 of padding.
        assert h[2 * 68 :] == "00000000"


@metal
def test_direct_call_list_of_the_indexer_scores(lever_cache, monkeypatch):
    # The simdgroup score kernel takes steel::GEMMParams at index 4; the
    # struct's tail padding (bytes 68 to 71) goes out zeroed, so records of
    # one key show the same bytes. The type is off the direct list.
    monkeypatch.setenv("KQ_DISABLE_INDEXER_MMA", "1")
    monkeypatch.setenv("KQ_FUSED_DIRECT_ANY", "1")
    B, H, M, N, D = 1, 16, 64, 256, 128

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        q = mx.array(rng.standard_normal((B, H, M, D)) * 0.4).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((B, 1, N, D)) * 0.4).astype(mx.bfloat16)
        w = mx.array(np.abs(rng.standard_normal((B, M, H))) * 0.2).astype(mx.bfloat16)
        mx.eval(q, k, w)
        return [q, k, w]

    def build(q, k, w):
        return [kq.dsa_indexer_scores(q, k, w, causal=False)]

    lists = _calls_of(build, inputs_of, range(4))
    params = [
        c.split()[4]
        for c in lists[0]
        if c.split()[1:4] == ["KQDsaIndexerScores", "bytes", "4"]
    ]
    assert len(params) == 1, lists[0]
    assert len(params[0]) == 2 * 72 and params[0][2 * 68 :] == "00" * 4, params
    for other in lists[1:]:
        assert other == lists[0]


@metal
def test_direct_release_with_a_call_pending(lever_cache):
    c1, c2, m = "q4_k", "q8_0", 8
    handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    _learn(handle, w1, c1, w2, c2, m, mx.bfloat16)
    x = _x(m, mx.bfloat16, 90)
    got = kq.fused_call(handle, [x])
    mx.async_eval(got)
    more = kq.fused_call(handle, [got[0]])
    kq.fuse_release(handle)
    want = _layer(x, w1, c1, w2, c2)
    assert _same(got[1], want[1])
    assert _same(more[0], _layer(want[0], w1, c1, w2, c2)[0])


@metal
def test_direct_records_share_the_buffers_between_nodes(lever_cache):
    c1, c2, m = "q4_k", "q8_0", 8
    first, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
    second, _, _ = _record(c1, c2, m, mx.bfloat16, direct=True)
    try:
        _learn(first, w1, c1, w2, c2, m, mx.bfloat16)
        x = _x(m, mx.bfloat16, 95)
        assert _same(kq.fused_call(first, [x])[0], _layer(x, w1, c1, w2, c2)[0])
        one = kq.fused_direct_info(first)
        assert one["scratch_bytes"] > 0
        _learn(second, w1, c1, w2, c2, m, mx.bfloat16)
        # Calls of the two records, interleaved in one eval.
        want = got = x
        for h in (first, second, second, first):
            want = _layer(want, w1, c1, w2, c2)[0]
            got = kq.fused_call(h, [got])[0]
        assert _same(got, want)
        two = kq.fused_direct_info(second)
        # The second record needs the same buffers and adds none.
        assert two["scratch_bytes"] == one["scratch_bytes"]
        assert two["pool_bytes"] == one["pool_bytes"]
    finally:
        kq.fuse_release(first)
        kq.fuse_release(second)


def _settled(read):
    """read() once mlx is drained and its value holds for 50 ms (5 s at
    most): a dropped record leaves its pool from the completion handler of
    its last replay, which can run after an earlier test returned."""
    mx.synchronize()
    end = time.monotonic() + 5
    last, since = read(), time.monotonic()
    while time.monotonic() < end:
        time.sleep(0.005)
        now = read()
        if now != last:
            last, since = now, time.monotonic()
        elif time.monotonic() - since >= 0.05:
            break
    return last


def _back_to(read, want):
    """read() once it is `want`, or after 5 s."""
    end = time.monotonic() + 5
    while read() != want and time.monotonic() < end:
        time.sleep(0.001)
    return read()


@metal
def test_direct_pool_gives_back_a_dropped_records_buffers(lever_cache):
    # Records of other shapes made, run and dropped in turn, as a server
    # that records a new width or another model: the pool keeps what the
    # records still held need, not the buffers of every record made.
    c1, c2, dtype = "q4_k", "q8_0", mx.bfloat16
    keep, w1, w2 = _record(c1, c2, 2, dtype, direct=True)
    try:
        _learn(keep, w1, c1, w2, c2, 2, dtype)

        def pool():
            return kq.fused_direct_info(keep)["pool_bytes"]

        base = _settled(pool)
        for m in (8, 32, 128):
            h, _, _ = _record(c1, c2, m, dtype, direct=True)
            _learn(h, w1, c1, w2, c2, m, dtype)
            assert pool() > base
            kq.fuse_release(h)
            mx.synchronize()
            assert _back_to(pool, base) == base
        x = _x(2, dtype, 40)
        assert _same(kq.fused_call(keep, [x])[0], _layer(x, w1, c1, w2, c2)[0])
    finally:
        kq.fuse_release(keep)


@metal
def test_direct_record_dropped_in_flight_keeps_its_buffers(lever_cache):
    # A record dropped while its replays run: its buffers go back with the
    # last replay's completion handler, not at the drop. The replays wait on
    # a shared event, so they stay in flight until the test sets it.
    c1, c2, dtype, m = "q4_k", "q8_0", mx.bfloat16, 32
    keep, w1, w2 = _record(c1, c2, 2, dtype, direct=True)
    h, _, _ = _record(c1, c2, m, dtype, direct=True)
    gate = kq.shared_event_create()
    try:
        _learn(keep, w1, c1, w2, c2, 2, dtype)

        def pool():
            return kq.fused_direct_info(keep)["pool_bytes"]

        base = _settled(pool)
        _learn(h, w1, c1, w2, c2, m, dtype)
        x = _x(m, dtype, 50)
        mx.eval(x)
        with mx.stream(mx.gpu):
            got = kq.event_wait(x, gate, 1)
        for _ in range(8):
            got = kq.fused_call(h, [got])[0]
        mx.async_eval(got)
        kq.fuse_release(h)
        h = None
        # Dropped, its replays held at the gate: the buffers stay.
        assert pool() > base
        fill = [mx.full((m, K), 7.0 + i, mx.float32) for i in range(16)]
        mx.async_eval(fill)
        kq.shared_event_set(gate, 1)
        want = x
        for _ in range(8):
            want = _layer(want, w1, c1, w2, c2)[0]
        assert _same(got, want)
        assert all(bool(mx.all(f == 7.0 + i).item()) for i, f in enumerate(fill))
        mx.synchronize()
        assert _back_to(pool, base) == base
    finally:
        kq.shared_event_set(gate, 2**64 - 1)
        kq.shared_event_destroy(gate)
        kq.fuse_release(keep)
        if h is not None:
            kq.fuse_release(h)


@metal
def test_bound_session_pool_gives_back_a_dropped_records_buffers(lever_cache):
    # A session held for the life of a thread runs records of other shapes,
    # dropped in turn: its own pool keeps what the records still held need.
    c1, c2, dtype = "q4_k", "q8_0", mx.bfloat16
    keep, w1, w2 = _record(c1, c2, 2, dtype, direct=True)
    ses = kq.bound_session()

    def pool():
        return kq.bound_session_info(ses)["pool_bytes"]

    def run(handle, m, seed):
        x = _x(m, dtype, seed)
        mx.eval(x)
        out = kq.bound_call(ses, handle, [x])
        assert isinstance(out, list)
        assert kq.bound_commit(ses)
        kq.bound_wait(ses)
        assert _same(out[0], _layer(x, w1, c1, w2, c2)[0])

    try:
        _learn(keep, w1, c1, w2, c2, 2, dtype)
        run(keep, 2, 40)
        base = _settled(pool)
        assert base > 0
        for m in (8, 32, 128):
            h, _, _ = _record(c1, c2, m, dtype, direct=True)
            _learn(h, w1, c1, w2, c2, m, dtype)
            run(h, m, 41)
            assert pool() > base
            kq.fuse_release(h)
            assert _back_to(pool, base) == base
        run(keep, 2, 42)
        assert pool() == base
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(keep)


def test_direct_on_a_cpu_stream_runs_the_primitives():
    c1, c2, m = "q4_k", "q8_0", 8
    with mx.stream(mx.cpu):
        handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
        try:
            for seed in (1, 2, 3):
                x = _x(m, mx.bfloat16, seed)
                assert _same(
                    kq.fused_call(handle, [x])[0], _layer(x, w1, c1, w2, c2)[0]
                )
            assert kq.fused_direct_info(handle)["state"] == ""
        finally:
            kq.fuse_release(handle)


def test_serial_and_direct_together_are_refused():
    x = _x(8, mx.bfloat16, 0)
    with pytest.raises(ValueError, match="serial or direct"):
        kq.fuse_graph([x], [x + 1], serial=True, direct=True)


def _branches(x, w1, c1, w2, c2):
    """Two independent branches of two kernels each off one input, then
    their sum: a walk from the output runs one branch to its end before
    the other starts."""
    sc = mx.zeros((1,), mx.uint8)
    a = mx.sigmoid(kq.quantized_matmul(x, w1, sc, c1, transpose=True))
    b = mx.sigmoid(kq.quantized_matmul(x, w2, sc, c2, transpose=True))
    return a * x + b


@metal
@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("direct", [False, True])
def test_level_order_runs_the_same_kernels_with_fewer_barriers(m, direct, lever_cache):
    c1, c2 = MIXES[0]
    w1, w2 = _weight(c1, 1), _weight(c2, 2)
    x0 = _x(m, mx.bfloat16, 0)
    y0 = _branches(x0, w1, c1, w2, c2)
    walk = kq.fuse_graph([x0], [y0], direct=direct, level=0)
    level = kq.fuse_graph([x0], [y0], direct=direct, level=True)
    group = kq.fuse_graph([x0], [y0], direct=direct, level=2)
    default = kq.fuse_graph([x0], [y0], direct=direct)
    try:
        # A record runs in barrier groups unless asked otherwise.
        assert kq.fused_info(default)[0] == kq.fused_info(group)[0]
        assert sorted(kq.fused_info(walk)[0]) == sorted(kq.fused_info(level)[0])
        assert sorted(kq.fused_info(walk)[0]) == sorted(kq.fused_info(group)[0])
        for seed in range(1, 5):
            x = _x(m, mx.bfloat16, seed)
            want = _branches(x, w1, c1, w2, c2)
            assert _same(kq.fused_call(walk, [x])[0], want)
            assert _same(kq.fused_call(level, [x])[0], want)
            assert _same(kq.fused_call(group, [x])[0], want)
        if direct:
            a, b = kq.fused_direct_info(walk), kq.fused_direct_info(level)
            g = kq.fused_direct_info(group)
            assert a["state"] == b["state"] == g["state"] == "replay"
            assert a["dispatches"] == b["dispatches"] == g["dispatches"]
            assert b["barriers"] < a["barriers"]
            assert g["barriers"] <= b["barriers"]
    finally:
        kq.fuse_release(walk)
        kq.fuse_release(level)
        kq.fuse_release(group)
        kq.fuse_release(default)


@metal
def test_the_encoder_trace_lists_the_calls_of_an_eval(lever_cache):
    c1, c2 = MIXES[0]
    w1, w2 = _weight(c1, 1), _weight(c2, 2)
    x = _x(ROWS[0], mx.bfloat16, 0)
    mx.eval(_branches(x, w1, c1, w2, c2))
    y = _branches(x, w1, c1, w2, c2)
    mx.synchronize()
    kq.encoder_trace_begin()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    kinds = [line.split()[0] for line in lines]
    assert kinds.count("groups") + kinds.count("threads") >= 2
    assert "pso" in kinds and "buf" in kinds
    assert kq.encoder_trace_end() == []
    assert _same(y, _branches(x, w1, c1, w2, c2))


# Parameter blocks: values that change between replays of one record.

CAP = 24


def _p(*vals):
    p = mx.array(list(vals), dtype=mx.int32)
    mx.eval(p)
    return p


def _append_layer(x, buf, p, off, w, codec):
    """(the buffer with the new rows, a read of it after the write): a
    matmul whose rows go into buf at off, the offset taken from slot 1 of
    p when p is given."""
    m = x.shape[0]
    sc = mx.zeros((1,), mx.uint8)
    y = kq.quantized_matmul(x, w, sc, codec, transpose=True).reshape(1, 1, m, K)
    if p is None:
        out = kq.kv_append(buf, y, off)
    else:
        out = kq.kv_append(buf, y, off, params=p, offset_slot=1)
    return out, out[:, :, : CAP // 2, :] + x[:1]


def _buf(dtype):
    b = mx.zeros((1, 1, CAP, K), dtype)
    mx.eval(b)
    return b


@metal
@pytest.mark.parametrize("m", [1, 3, 8])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_param_block_moves_an_append_under_one_record(m, dtype, lever_cache):
    w = _weight("q4_k", 0)
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        mx.eval(ref)
        offs = [m, 2 * m, 0, CAP - m, 1, 5, CAP - m]
        for seed, off in enumerate(offs):
            x = _x(m, dtype, seed + 1)
            got = kq.fused_call(handle, [x, buf, _p(7, off)])
            want = _append_layer(x, ref, None, off, w, "q4_k")
            assert _same(got[0], want[0]), off
            assert _same(got[1], want[1]), off
            buf, ref = got[0], want[0]
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay"
        assert info["replays"] == len(offs) - 1
        # A value the record does not cover, and a slot nobody declared.
        with pytest.raises(ValueError, match="outside the range"):
            kq.fused_call(handle, [x0, buf, _p(7, CAP - m + 1)])
        with pytest.raises(ValueError, match="outside the range"):
            kq.fused_call(handle, [x0, buf, _p(8, 0)])
        assert kq.fused_direct_info(handle)["replays"] == len(offs) - 1
    finally:
        kq.fuse_release(handle)


@metal
def test_param_block_ranges_are_checked_at_record():
    w = _weight("q4_k", 0)
    buf, x0, p0 = _buf(mx.bfloat16), _x(2, mx.bfloat16, 0), _p(7, 4)
    out = list(_append_layer(x0, buf, p0, 4, w, "q4_k"))
    with pytest.raises(ValueError, match="leaves out the recorded value"):
        kq.fuse_graph(
            [x0, buf, p0], out, direct=True, params=2, param_ranges=[(1, 5, 9)]
        )
    with pytest.raises(ValueError, match="names no input"):
        kq.fuse_graph([x0, buf, p0], out, direct=True, params=3)
    with pytest.raises(ValueError, match="needs params"):
        kq.fuse_graph([x0, buf, p0], out, direct=True, param_ranges=[(1, 0, 9)])
    with pytest.raises(ValueError, match="int32 vector"):
        kq.fuse_graph([x0, buf, p0], out, direct=True, params=0)


@metal
@pytest.mark.parametrize("direct", [False, True], ids=["tape", "direct"])
def test_params_read_from_an_undeclared_input_are_refused(direct, lever_cache):
    # kv_append reads its block on the host as it is encoded. Only the
    # declared params input (checked at every fused_call) and a held block
    # (evaluated at record) hold their values then: any other input could be
    # an array a kernel of the same eval has not written yet.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    x0, p0, q0 = _x(m, dtype, 0), _p(7, 4), _p(7, 6)
    out = _append_layer(x0, _buf(dtype), p0, 0, w, "q4_k")
    with pytest.raises(ValueError, match="other than params"):
        kq.fuse_graph([x0, _buf(dtype), p0], list(out), direct=direct)
    buf = _buf(dtype)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    with pytest.raises(ValueError, match="other than params"):
        kq.fuse_graph([x0, buf, q0, p0], list(out), direct=direct, params=2)
    # A held block stays fixed: every call appends at its offset.
    buf, ref = _buf(dtype), _buf(dtype)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph([x0, buf], list(out), direct=direct)
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 4, w, "q4_k")[0]
        for seed in range(3):
            x = _x(m, dtype, seed + 1)
            got = kq.fused_call(handle, [x, buf])
            want = _append_layer(x, ref, None, 4, w, "q4_k")
            assert _same(got[0], want[0])
            assert _same(got[1], want[1])
            buf, ref = got[0], want[0]
    finally:
        kq.fuse_release(handle)


def _host_param_reader(op, p):
    """(an input, the output of op reading p on the host): the indexer's
    q_offset 3 from slot 0, kv_append's offset 4 from slot 1, paged rows'
    base_len 32 from slot 2."""
    dtype = mx.bfloat16
    if op == "kv_append":
        x = mx.zeros((1, 1, 2, K), dtype)
        mx.eval(x)
        return x, kq.kv_append(_buf(dtype), x, 4, params=p, offset_slot=1)
    if op == "dsa_indexer_score_decode":
        q, keys = mx.zeros((1, 4, 2, 128), dtype), mx.zeros((1, 64, 128), dtype)
        wts = mx.zeros((1, 2, 4), dtype)
        mx.eval(q, keys, wts)
        return q, kq.dsa_indexer_score_decode(
            q, keys, wts, 3, 4, params=p, q_offset_slot=0
        )
    q, kb = mx.zeros((1, 4, 2, 256), dtype), mx.zeros((1, 2, 64, 256), dtype)
    kt, pages = mx.zeros((1, 2, 16, 256), dtype), mx.zeros((1, 2, 4), mx.int32)
    ends = mx.array([[47, 48]], mx.int32)
    mx.eval(q, kb, kt, pages, ends)
    return q, kq.sdpa_paged_rows(
        q,
        kb,
        kb,
        0.0625,
        pages,
        ends,
        kt,
        kt,
        32,
        page_rows=4,
        params=p,
        base_len_slot=2,
    )


@pytest.mark.parametrize(
    "op", ["kv_append", "sdpa_paged_rows", "dsa_indexer_score_decode"]
)
@pytest.mark.parametrize("direct", [False, True], ids=["tape", "direct"])
def test_each_host_reader_of_a_block_takes_it_from_params(op, direct):
    # Every op that reads its block on the host: fuse_graph refuses the
    # block as an undeclared input, or as an input params does not name.
    # The check is on the host, before any kernel runs.
    p, q = _p(3, 4, 32), _p(3, 4, 32)
    x, out = _host_param_reader(op, p)
    with pytest.raises(ValueError, match="other than params"):
        kq.fuse_graph([x, p], [out], direct=direct)
    with pytest.raises(ValueError, match="other than params"):
        kq.fuse_graph([x, q, p], [out], direct=direct, params=1)
    # The declared block, and a block the tape holds.
    for ins, params in (([x, p], 1), ([x], -1)):
        kq.fuse_release(kq.fuse_graph(ins, [out], direct=direct, params=params))


@metal
def test_param_block_under_the_check_lever(monkeypatch):
    # Two recordings at different offsets are the same record.
    monkeypatch.setenv("KQ_FUSED_DIRECT_CHECK", "1")
    prev = kq.env_cache(True)
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        for seed, off in enumerate([3, 11, 6, 20]):
            x = _x(m, dtype, seed + 1)
            got = kq.fused_call(handle, [x, buf, _p(7, off)])
            want = _append_layer(x, ref, None, off, w, "q4_k")
            assert _same(got[0], want[0])
            buf, ref = got[0], want[0]
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["replays"] == 2
    finally:
        kq.fuse_release(handle)
        kq.env_cache(prev)


@metal
def test_bound_replay_from_a_thread_with_no_eval(lever_cache):
    # The record replayed by fused_commit_detached: a thread of its own, no
    # GIL, a command buffer of its own, patched offsets, outputs read with
    # no eval.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        mx.eval(ref)
        with pytest.raises(RuntimeError, match="no program yet"):
            kq.fused_bind(handle, [x0, buf, p0])
        x = _x(m, dtype, 1)
        got = kq.fused_call(handle, [x, buf, _p(7, 2)])
        ref = _append_layer(x, ref, None, 2, w, "q4_k")[0]
        mx.eval(got, ref)
        buf = got[0]
        assert kq.fused_direct_info(handle)["state"] == "replay"
        # Two stages in flight, each with its own block and its own input.
        xa, xb = _x(m, dtype, 2), _x(m, dtype, 3)
        pa, pb = _p(7, 0), _p(7, 0)
        mx.eval(xa, xb)
        ba, outs_a = kq.fused_bind(handle, [xa, buf, pa])
        bb, outs_b = kq.fused_bind(handle, [xb, buf, pb])
        assert kq.fused_patch(ba, 1, 4) and kq.fused_patch(bb, 1, 6)
        assert not kq.fused_patch(ba, 1, CAP)
        assert not kq.fused_patch(ba, 0, 8)
        assert not kq.fused_patch(ba, 5, 0)
        mx.synchronize()
        assert kq.fused_commit_detached([ba, bb]) == [True, True]
        wa = _append_layer(xa, ref, None, 4, w, "q4_k")
        mx.eval(wa)
        wb = _append_layer(xb, wa[0], None, 6, w, "q4_k")
        mx.eval(wb)
        # outs_a[1] read the buffer before stage b wrote its rows.
        assert _same(outs_a[1], wa[1])
        assert _same(outs_b[1], wb[1])
        assert _same(outs_b[0], wb[0])
        # The same bindings again, patched from here.
        assert kq.fused_patch(ba, 1, 10) and kq.fused_patch(bb, 1, 12)
        assert kq.fused_commit_detached([ba, bb]) == [True, True]
        wa = _append_layer(xa, wb[0], None, 10, w, "q4_k")
        mx.eval(wa)
        wb = _append_layer(xb, wa[0], None, 12, w, "q4_k")
        mx.eval(wb)
        assert _same(outs_b[0], wb[0])
        assert _same(outs_b[1], wb[1])
        info = kq.fused_binding_info(ba)
        assert info["param_bytes"] == 8
        assert info["output_bytes"] > 0
        kq.fused_unbind(ba)
        kq.fused_unbind(bb)
    finally:
        kq.fuse_release(handle)


def _score_layer(q, keys, wts, tail, p, off):
    if p is None:
        return kq.dsa_indexer_score_decode(q, keys, wts, off, 4, keys_tail=tail)
    return kq.dsa_indexer_score_decode(
        q, keys, wts, off, 4, keys_tail=tail, params=p, q_offset_slot=0
    )


IP, IPT = 640, 64


def _indexer_case(L):
    """(keys, key tail, weights, q of a seed) of an indexer over IP keys
    and an IPT-key tail at L queries."""
    dtype = mx.bfloat16
    keys = mx.random.normal((1, IP, 128), key=mx.random.key(3)).astype(dtype)
    tail = mx.random.normal((1, IPT, 128), key=mx.random.key(4)).astype(dtype)
    wts = mx.ones((1, L, 4), dtype) * 0.09
    mx.eval(keys, tail, wts)

    def q_of(seed):
        q = mx.random.normal((1, 4, L, 128), key=mx.random.key(seed)).astype(dtype)
        mx.eval(q)
        return q

    return keys, tail, wts, q_of


@metal
@pytest.mark.parametrize("L", [2, 5, 8])
def test_param_block_offset_of_the_indexer_scores(L, lever_cache):
    keys, tail, wts, q_of = _indexer_case(L)
    off0 = 4 * IP + 3
    q0, p0 = q_of(0), _p(off0)
    out = _score_layer(q0, keys, wts, tail, p0, off0)
    handle = kq.fuse_graph(
        [q0, p0],
        [out],
        direct=True,
        params=1,
        param_ranges=[(0, 4 * 520, 4 * (IP + IPT))],
    )
    try:
        mx.eval(out)
        for seed, off in enumerate(
            [off0 + 1, 4 * 600, 4 * 520, 4 * (IP + IPT) - L, 4 * IP + 17, 4 * IP + 18]
        ):
            q = q_of(seed + 1)
            got = kq.fused_call(handle, [q, _p(off)])[0]
            assert _same(got, _score_layer(q, keys, wts, tail, None, off)), off
        assert kq.fused_direct_info(handle)["state"] == "replay"
        assert kq.fused_direct_info(handle)["replays"] == 5
    finally:
        kq.fuse_release(handle)


@metal
@pytest.mark.parametrize(
    "case", ["negative range", "block passed twice"], ids=["negative", "twice"]
)
def test_an_indexer_record_the_replay_cannot_patch_is_refused(case, lever_cache):
    # q_offset is a position: a range that lets its slot go below 0 is past
    # what the indexer takes. And a call that also passes the block as an
    # earlier input has the record find the block's buffer at an input it
    # does not declare. Either record is refused; the calls run their
    # primitives.
    L = 2
    keys, tail, wts, q_of = _indexer_case(L)
    off0 = 4 * IP + 3
    q0, p0, a0 = q_of(0), _p(off0), _p(0)
    out = _score_layer(q0, keys, wts, tail, p0, off0)
    if case == "negative range":
        ins, params, lo = [q0, p0], 1, -1
    else:
        ins, params, lo = [q0, a0, p0], 2, 4 * 520
    handle = kq.fuse_graph(
        ins, [out], direct=True, params=params, param_ranges=[(0, lo, 4 * (IP + IPT))]
    )
    try:
        for seed, off in enumerate([off0 + 1, 4 * 600, 4 * IP + 17]):
            q, p = q_of(seed + 1), _p(off)
            got = kq.fused_call(handle, [q, p] if params == 1 else [q, p, p])[0]
            assert _same(got, _score_layer(q, keys, wts, tail, None, off)), off
        info = kq.fused_direct_info(handle)
        assert info["state"] == "refused", info
        want = "past the values" if params == 1 else "does not declare"
        assert want in info["reason"], info
    finally:
        kq.fuse_release(handle)


@metal
@pytest.mark.parametrize("L", [2, 8])
def test_param_block_base_length_of_paged_rows(L, lever_cache):
    dtype, D, Hq, Hkv, PR = mx.bfloat16, 256, 4, 2, 4
    nb, nt, n_sel = 512, 64, 16
    kb = mx.random.normal((1, Hkv, nb, D), key=mx.random.key(1)).astype(dtype)
    vb = mx.random.normal((1, Hkv, nb, D), key=mx.random.key(2)).astype(dtype)
    kt = mx.random.normal((1, Hkv, nt, D), key=mx.random.key(3)).astype(dtype)
    vt = mx.random.normal((1, Hkv, nt, D), key=mx.random.key(4)).astype(dtype)
    mx.eval(kb, vb, kt, vt)

    def call(q, pages, ends, base_len, p):
        kw = {} if p is None else {"params": p, "base_len_slot": 2}
        return kq.sdpa_paged_rows(
            q,
            kb,
            vb,
            0.0625,
            pages,
            ends,
            kt,
            vt,
            base_len,
            page_rows=PR,
            tail_page=True,
            **kw,
        )

    def inputs(seed, base_len, used):
        q = mx.random.normal((1, Hq, L, D), key=mx.random.key(10 + seed)).astype(dtype)
        end0 = base_len + used - L
        pages = mx.random.randint(
            0, end0 // PR, (1, L, n_sel), key=mx.random.key(20 + seed)
        ).astype(mx.int32)
        ends = (end0 + 1 + mx.arange(L, dtype=mx.int32))[None]
        mx.eval(q, pages, ends)
        return q, pages, ends

    q0, pg0, e0 = inputs(0, 400, 20)
    p0 = _p(0, 0, 400)
    out = call(q0, pg0, e0, 400, p0)
    handle = kq.fuse_graph(
        [q0, pg0, e0, p0], [out], direct=True, params=3, param_ranges=[(2, 0, nb)]
    )
    try:
        mx.eval(out)
        for seed, (bl, used) in enumerate([(400, 30), (512, 9), (37, 64), (300, 12)]):
            q, pg, e = inputs(seed + 1, bl, used)
            got = kq.fused_call(handle, [q, pg, e, _p(0, 0, bl)])[0]
            assert _same(got, call(q, pg, e, bl, None)), bl
        assert kq.fused_direct_info(handle)["state"] == "replay"
        assert kq.fused_direct_info(handle)["replays"] == 3
    finally:
        kq.fuse_release(handle)


@metal
@pytest.mark.parametrize("L", [2, 8])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_key_tail_at_capacity_selects_the_same_blocks(L, dtype):
    # Block keys past the live count are not visible to the scorer, and the
    # top-k over the longer row gives the same ids in the same order: what
    # lets a record keep its block key tail at a fixed capacity.
    P, cap = 640, 66
    keys = mx.random.normal((1, P, 128), key=mx.random.key(3)).astype(dtype)
    full = mx.random.normal((1, cap, 128), key=mx.random.key(4)).astype(dtype)
    q = mx.random.normal((1, 4, L, 128), key=mx.random.key(5)).astype(dtype)
    wts = mx.ones((1, L, 4), dtype) * 0.09
    for live in (0, 1, 7, 40, 64):
        # the rows end where block P + live ends, as on the real path
        off = 4 * (P + live) - L
        if live:
            exact = kq.dsa_indexer_score_decode(
                q, keys, wts, off, 4, keys_tail=full[:, :live]
            )
        else:
            exact = kq.dsa_indexer_score_decode(q, keys, wts, off, 4)
        padded = kq.dsa_indexer_score_decode(q, keys, wts, off, 4, keys_tail=full)
        a = kq.dsa_topk_indices(exact, 512, True)
        b = kq.dsa_topk_indices(padded, 512, True)
        assert bool(mx.array_equal(a, b).item()), live
        assert _same(exact, padded[..., : P + live])


def _rope_layer(x, p, off):
    y = mx.fast.rope(
        x,
        64,
        traditional=False,
        base=10000.0,
        scale=1.0,
        offset=off if p is None else p[1:2].squeeze(),
    )
    return y * 2.0


@metal
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_param_block_offset_of_rope(dtype, monkeypatch):
    # mx.fast.rope reads an array offset on the GPU: under the check lever
    # two recordings at different offsets are one record, and replays at
    # other offsets carry the bits of the int offset.
    monkeypatch.setenv("KQ_FUSED_DIRECT_CHECK", "1")
    prev = kq.env_cache(True)

    def x_of(seed):
        x = mx.random.normal((1, 4, 5, 128), key=mx.random.key(seed)).astype(dtype)
        mx.eval(x)
        return x

    x0, p0 = x_of(0), _p(3, 100)
    out = _rope_layer(x0, p0, None)
    handle = kq.fuse_graph(
        [x0, p0], [out], direct=True, params=1, param_ranges=[(1, 0, 1 << 20)]
    )
    try:
        mx.eval(out)
        for seed, off in enumerate([101, 0, 77777, 2052, 2053]):
            x = x_of(seed + 1)
            got = kq.fused_call(handle, [x, _p(3, off)])[0]
            assert _same(got, _rope_layer(x, None, off)), off
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["replays"] == 3
    finally:
        kq.fuse_release(handle)
        kq.env_cache(prev)


# Outputs, keepalive, parameter checks and ordering of the records.


@pytest.mark.parametrize("direct", [False, True])
def test_an_evaluated_output_is_returned_as_itself(direct, lever_cache):
    # An output the walk does not enter (an evaluated array that is not an
    # input) is held as a constant, numbered apart from the node outputs.
    if direct and no_metal():
        pytest.skip("direct replay is a Metal path")
    held = mx.arange(7, dtype=mx.float32) * 3.0
    x0 = _x(2, mx.bfloat16, 0)
    mx.eval(held, x0)
    handle = kq.fuse_graph([x0], [x0 + 1, held], direct=direct)
    try:
        for seed in (1, 2, 3):
            x = _x(2, mx.bfloat16, seed)
            got = kq.fused_call(handle, [x])
            assert _same(got[0], x + 1)
            assert _same(got[1], held)
    finally:
        kq.fuse_release(handle)


def _chain(x):
    a = x @ x
    b = a * 2.0 + 1.0
    return b - a


def test_cpu_stream_holds_the_arrays_between_nodes_until_they_ran():
    # The tasks a CPU eval queues read the arrays between nodes after the
    # record's eval has returned; arrays allocated and filled on the host
    # in the meantime must not take their memory.
    n = 768
    with mx.stream(mx.cpu):
        x0 = mx.random.normal((n, n), key=mx.random.key(0))
        mx.eval(x0)
        handle = kq.fuse_graph([x0], [_chain(x0)])
        try:
            for seed in range(1, 7):
                x = mx.random.normal((n, n), key=mx.random.key(seed))
                mx.eval(x)
                got = kq.fused_call(handle, [x])[0]
                mx.async_eval(got)
                fill = [mx.array(np.full((n, n), 7.0, np.float32)) for _ in range(6)]
                mx.eval(got, *fill)
                assert _same(got, _chain(x)), seed
        finally:
            kq.fuse_release(handle)


@metal
def test_a_lazy_parameter_block_is_refused_at_build():
    # The ops read the block on the host as they encode: a block a kernel
    # of the same command buffer writes would be read before it is written.
    p = _p(0, 3) + 0
    buf, y = _buf(mx.bfloat16), mx.zeros((1, 1, 2, K), mx.bfloat16)
    with pytest.raises(ValueError, match="evaluated"):
        kq.kv_append(buf, y, 0, params=p, offset_slot=1)
    q = mx.zeros((1, 4, 2, 128), mx.bfloat16)
    keys = mx.zeros((1, 64, 128), mx.bfloat16)
    wts = mx.zeros((1, 2, 4), mx.bfloat16)
    with pytest.raises(ValueError, match="evaluated"):
        kq.dsa_indexer_score_decode(q, keys, wts, 3, 4, params=p, q_offset_slot=1)
    kb = mx.zeros((1, 2, 64, 256), mx.bfloat16)
    qp = mx.zeros((1, 4, 2, 256), mx.bfloat16)
    pages = mx.zeros((1, 2, 4), mx.int32)
    ends = mx.full((1, 2), 60, mx.int32)
    with pytest.raises(ValueError, match="evaluated"):
        kq.sdpa_paged_rows(
            qp,
            kb,
            kb,
            0.0625,
            pages,
            ends,
            kb,
            kb,
            32,
            page_rows=4,
            params=p,
            base_len_slot=1,
        )


@metal
def test_a_parameter_range_past_what_the_append_takes_keeps_the_primitives(
    lever_cache,
):
    # The record may take offsets up to CAP, past the last one the rows fit
    # at: a replay would write past the buffer, so the record runs its
    # primitives, and the append's own check refuses that offset.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP)]
    )
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        for seed, off in enumerate([3, 9, CAP - m]):
            x = _x(m, dtype, seed + 1)
            got = kq.fused_call(handle, [x, buf, _p(7, off)])
            want = _append_layer(x, ref, None, off, w, "q4_k")
            assert _same(got[0], want[0])
            buf, ref = got[0], want[0]
        info = kq.fused_direct_info(handle)
        assert info["state"] == "refused", info
        assert "past the values" in info["reason"]
        with pytest.raises(ValueError, match="within buf"):
            mx.eval(kq.fused_call(handle, [x0, buf, _p(7, CAP - m + 1)]))
    finally:
        kq.fuse_release(handle)


@metal
def test_params_read_from_a_view_of_the_block(lever_cache):
    # A view of the block built lazily is refused by the op: its values
    # would be read on the host before the view is made.
    with pytest.raises(ValueError, match="evaluated"):
        kq.kv_append(
            _buf(mx.bfloat16),
            _buf(mx.bfloat16)[:, :, :2],
            0,
            params=_p(5, 5)[1:],
            offset_slot=0,
        )
    # An evaluated view passed beside the block is an input other than
    # params: the record is refused.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    sc = mx.zeros((1,), mx.uint8)
    x0, buf0 = _x(m, dtype, 0), _buf(dtype)
    p0 = _p(5, 5)
    v0 = p0[1:]
    mx.eval(v0)
    y = kq.quantized_matmul(x0, w, sc, "q4_k", transpose=True).reshape(1, 1, m, K)
    out = kq.kv_append(buf0, y, 5, params=v0, offset_slot=0)
    with pytest.raises(ValueError, match="other than params"):
        kq.fuse_graph(
            [x0, buf0, p0, v0],
            [out],
            direct=True,
            params=2,
            param_ranges=[(0, 0, CAP - m)],
        )


@metal
def test_a_replay_that_writes_a_held_buffer_orders_the_reads_after_it(lever_cache):
    # The cache is held by the record and the append writes it in place: the
    # op that reads the new rows after the replay gets a barrier.
    w = _weight("q4_k", 0)
    dtype, m, off = mx.bfloat16, 2, 4
    held = _buf(dtype)
    sc = mx.zeros((1,), mx.uint8)

    def rows(x):
        return kq.quantized_matmul(x, w, sc, "q4_k", transpose=True).reshape(1, 1, m, K)

    x0 = _x(m, dtype, 0)
    handle = kq.fuse_graph([x0], [kq.kv_append(held, rows(x0), off)], direct=True)
    try:
        for seed in (1, 2):
            mx.eval(kq.fused_call(handle, [_x(m, dtype, seed)])[0])
        assert kq.fused_direct_info(handle)["state"] == "replay"
        x = _x(m, dtype, 3)
        mx.eval(x, sc)
        z = kq.fused_call(handle, [x])[0][:, :, off : off + m, :] * 2.0
        mx.synchronize()
        kq.encoder_trace_begin()
        mx.async_eval(z)
        lines = kq.encoder_trace_end()
        mx.eval(z)
        disp = [i for i, s in enumerate(lines) if s.split()[0] in ("groups", "threads")]
        assert len(disp) >= 2, lines
        between = lines[disp[-2] + 1 : disp[-1]]
        assert any(s.startswith("barrier") for s in between), lines
        assert _same(z, rows(x) * 2.0)
    finally:
        kq.fuse_release(handle)


@metal
def test_bound_replays_hold_their_own_buffers_between_kernels(lever_cache):
    # Two stages in flight on two command buffers run at the same time: a
    # binding shares no buffer between kernels with another.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf = _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    try:
        mx.eval(out)
        buf = out[0]
        mx.eval(kq.fused_call(handle, [_x(m, dtype, 1), buf, _p(7, 2)]))
        assert kq.fused_direct_info(handle)["state"] == "replay"
        mx.synchronize()
        before = kq.fused_direct_info(handle)["pool_bytes"]
        xa, xb = _x(m, dtype, 2), _x(m, dtype, 3)
        mx.eval(xa, xb)
        ba, _ = kq.fused_bind(handle, [xa, buf, _p(7, 0)])
        bb, _ = kq.fused_bind(handle, [xb, buf, _p(7, 0)])
        ia, ib = kq.fused_binding_info(ba), kq.fused_binding_info(bb)
        assert ia["scratch_bytes"] > 0
        assert ia["pool_bytes"] >= ia["scratch_bytes"]
        assert ib["pool_bytes"] >= ib["scratch_bytes"]
        after = kq.fused_direct_info(handle)["pool_bytes"]
        assert after == before + ia["pool_bytes"] + ib["pool_bytes"]
        kq.fused_unbind(ba)
        kq.fused_unbind(bb)
        assert kq.fused_direct_info(handle)["pool_bytes"] == before
    finally:
        kq.fuse_release(handle)


@metal
def test_bound_session_runs_a_chain_with_no_eval(lever_cache):
    # Records encoded as they are called, onto command buffers of the
    # session: a chain of two calls (the second reads the first's outputs)
    # and a commit between rounds, against the same calls through an eval.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    ses = kq.bound_session()
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        mx.eval(ref)
        # No program yet: refused, nothing open.
        assert kq.bound_call(ses, handle, [x0, buf, p0]) == 4
        assert not kq.bound_commit(ses)
        x = _x(m, dtype, 1)
        got = kq.fused_call(handle, [x, buf, _p(7, 2)])
        ref = _append_layer(x, ref, None, 2, w, "q4_k")[0]
        mx.eval(got, ref)
        buf = got[0]
        assert kq.fused_direct_info(handle)["state"] == "replay"
        off = 4
        for rnd in range(3):
            xa, xb = _x(m, dtype, 10 + rnd), _x(m, dtype, 20 + rnd)
            mx.eval(xa, xb)
            # A lazy input is refused with its own code.
            assert kq.bound_call(ses, handle, [xa + 0, buf, _p(7, off)]) == 3
            # A parameter outside its range.
            assert kq.bound_call(ses, handle, [xa, buf, _p(7, CAP)]) == 7
            a = kq.bound_call(ses, handle, [xa, buf, _p(7, off)])
            assert isinstance(a, list)
            # The second call reads the first's output with no eval between.
            b = kq.bound_call(ses, handle, [xb, a[0], _p(7, off + m)])
            assert isinstance(b, list)
            assert kq.bound_session_info(ses)["open_calls"] == 2
            assert kq.bound_commit(ses)
            assert not kq.bound_commit(ses)
            # An mlx eval after the commit reads the bound outputs in order.
            total = (b[1].astype(mx.float32) + a[1].astype(mx.float32)).sum()
            mx.eval(total)
            # The reference one append at a time: the second writes the
            # buffer the first's read is taken from.
            wa = _append_layer(xa, ref, None, off, w, "q4_k")
            mx.eval(wa)
            wb = _append_layer(xb, wa[0], None, off + m, w, "q4_k")
            want = (wb[1].astype(mx.float32) + wa[1].astype(mx.float32)).sum()
            mx.eval(wb, want)
            assert total.item() == want.item()
            kq.bound_wait(ses)
            assert _same(a[1], wa[1])
            assert _same(b[1], wb[1])
            assert _same(b[0], wb[0])
            buf, ref, off = b[0], wb[0], off + 2 * m
        info = kq.bound_session_info(ses)
        assert info["calls"] == 6 and info["commits"] == 3
        assert info["encoders"] >= 3
        assert info["pool_bytes"] > 0
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


@metal
def test_bound_copy_gives_a_record_its_own_buffer(lever_cache):
    # A record that appends in place into a copy made on the session's
    # buffer leaves the source as it was, and reads what the source held.
    w = _weight("q4_k", 0)
    dtype, m = mx.bfloat16, 2
    buf, ref = _buf(dtype), _buf(dtype)
    x0, p0 = _x(m, dtype, 0), _p(7, 0)
    out = _append_layer(x0, buf, p0, 0, w, "q4_k")
    handle = kq.fuse_graph(
        [x0, buf, p0], list(out), direct=True, params=2, param_ranges=[(1, 0, CAP - m)]
    )
    ses = kq.bound_session()
    try:
        mx.eval(out)
        buf = out[0]
        ref = _append_layer(x0, ref, None, 0, w, "q4_k")[0]
        off = m
        for i in range(2):
            x = _x(m, dtype, 1 + i)
            got = kq.fused_call(handle, [x, buf, _p(7, off)])
            ref = _append_layer(x, ref, None, off, w, "q4_k")[0]
            mx.eval(got, ref)
            buf, off = got[0], off + m
        assert kq.fused_direct_info(handle)["state"] == "replay"
        assert kq.bound_copy(ses, [buf + 0]) == 3
        half = buf[:, :, ::2]
        mx.eval(half)
        assert kq.bound_copy(ses, [half]) == 2
        for rnd in range(3):
            xa, xb = _x(m, dtype, 10 + rnd), _x(m, dtype, 20 + rnd)
            mx.eval(xa, xb)
            # The first call writes rows in place into buf's buffer; the
            # copy is taken from its output while that is in flight.
            a = kq.bound_call(ses, handle, [xa, buf, _p(7, off)])
            c = kq.bound_copy(ses, [a[0]])
            assert isinstance(c, list) and c[0].shape == a[0].shape
            b = kq.bound_call(ses, handle, [xb, c[0], _p(7, off + m)])
            assert isinstance(b, list)
            assert kq.bound_commit(ses)
            wa = _append_layer(xa, ref, None, off, w, "q4_k")
            mx.eval(wa)
            keep = wa[0] + 0
            mx.eval(keep)
            wb = _append_layer(xb, wa[0], None, off + m, w, "q4_k")
            mx.eval(wb)
            kq.bound_wait(ses)
            assert _same(b[0], wb[0]) and _same(b[1], wb[1])
            # The source of the copy does not hold the second append.
            assert _same(a[0], keep)
            buf, ref, off = b[0], wb[0], off + 2 * m
        info = kq.bound_session_info(ses)
        assert info["copies"] == 3
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


def _rand(shape, seed):
    a = mx.array(np.random.default_rng(seed).standard_normal(shape).astype(np.float32))
    mx.eval(a)
    return a


def _affine_record(n):
    """A direct record of y = x @ w * 0.5 + 1 over x [n, n] float32."""
    w = _rand((n, n), 3) / n
    mx.eval(w)

    def f(x):
        return (x @ w) * 0.5 + 1.0

    x = _rand((n, n), 49)
    handle = kq.fuse_graph([x], [f(x)], direct=True)
    for s in range(2):
        mx.eval(kq.fused_call(handle, [_rand((n, n), 50 + s)]))
    assert kq.fused_direct_info(handle)["state"] == "replay"
    return handle, f


@metal
def test_bound_call_waits_for_an_input_mlx_has_in_flight(lever_cache):
    # The producer's encoder is still running when the record is encoded:
    # the session encoder waits for its fence (the path of a lazy input
    # submitted with async_eval, then bound).
    n = 1024
    handle, f = _affine_record(n)
    w2 = _rand((n, n), 9) / n
    mx.eval(w2)
    ses = kq.bound_session()
    try:
        x = _rand((n, n), 1)
        p = x
        for _ in range(8):
            p = p @ w2 + x
        mx.async_eval(p)
        before = kq.bound_session_info(ses)["fence_waits"]
        got = kq.bound_call(ses, handle, [p])
        assert isinstance(got, list)
        assert kq.bound_session_info(ses)["fence_waits"] > before
        assert kq.bound_commit(ses)
        kq.bound_wait(ses)
        want = kq.fused_call(handle, [p])
        mx.eval(want)
        assert _same(got[0], want[0])
        assert _same(want[0], f(p))
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


_FAIL_WHY = "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
# mlx's words for a failed command buffer (CommandEncoder::commit in 0.32).
_FAIL_TEXT = f"[METAL] Command buffer execution failed: {_FAIL_WHY}."


@metal
def test_a_failed_bound_buffer_raises_on_the_calling_thread_then_refuses(lever_cache):
    # A buffer of the session that fails (the test hook marks it as it is
    # committed). As mlx does for its own: the completion handler keeps the
    # error and does not throw (that ends the process), the wait raises it
    # on this thread in mlx's words, and the session refuses every later
    # call with it. mlx's evals go on, the one queued behind the failed
    # buffer included.
    from mlx_kquant._ext import _bound_fail

    n = 256
    handle, f = _affine_record(n)
    ses = kq.bound_session()
    try:
        x = _rand((n, n), 1)
        a = kq.bound_call(ses, handle, [x])
        _bound_fail(ses, _FAIL_WHY)
        assert kq.bound_commit(ses)
        mx.eval(a[0] + 0)
        with pytest.raises(RuntimeError) as e:
            kq.bound_wait(ses)
        assert str(e.value) == _FAIL_TEXT
        for refused in (
            lambda: kq.bound_call(ses, handle, [x]),
            lambda: kq.bound_copy(ses, [x]),
            lambda: kq.bound_commit(ses),
            lambda: kq.bound_wait(ses),
        ):
            with pytest.raises(RuntimeError) as e:
                refused()
            assert str(e.value) == _FAIL_TEXT
        info = kq.bound_session_info(ses)
        assert info["calls"] == 1 and info["commits"] == 1
        want = f(x)
        mx.eval(want)
        ses2 = kq.bound_session()
        try:
            b = kq.bound_call(ses2, handle, [x])
            assert kq.bound_commit(ses2)
            kq.bound_wait(ses2)
            assert _same(b[0], want)
        finally:
            kq.bound_session_close(ses2)
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


@metal
def test_a_bound_buffer_open_at_a_failure_is_still_committed(lever_cache):
    # The failure is known while the session holds an open buffer whose
    # encoders are closed: their outputs are in mlx's map under fences of
    # that buffer. bound_commit raises and commits it all the same, as mlx
    # commits what it encoded before an error; an mlx eval that reads those
    # outputs would otherwise wait for fences nothing updates. Closing a
    # session with a buffer open commits it too.
    from mlx_kquant._ext import _bound_fail

    n = 256
    handle, f = _affine_record(n)
    x = _rand((n, n), 1)
    want = f(x)
    mx.eval(want)
    try:
        ses = kq.bound_session()
        try:
            a = kq.bound_call(ses, handle, [x])
            c = kq.bound_copy(ses, [a[0]])
            _bound_fail(ses, _FAIL_WHY, next=False)
            with pytest.raises(RuntimeError) as e:
                kq.bound_call(ses, handle, [x])
            assert str(e.value) == _FAIL_TEXT
            with pytest.raises(RuntimeError) as e:
                kq.bound_commit(ses)
            assert str(e.value) == _FAIL_TEXT
            y = c[0] + 0
            mx.eval(y)
            assert _same(y, want)
        finally:
            kq.bound_session_close(ses)
        ses = kq.bound_session()
        try:
            a = kq.bound_call(ses, handle, [x])
            c = kq.bound_copy(ses, [a[0]])
        finally:
            kq.bound_session_close(ses)
        y = c[0] + 0
        mx.eval(y)
        assert _same(y, want)
    finally:
        kq.fuse_release(handle)


# Every mlx_kquant primitive type is on the direct list or named here with
# the reason it is not, so a new primitive fails this test until someone
# decides. A record that holds an unlisted type runs the per-primitive loop.
# It reads the source only, so it runs off Metal too.

_NOT_REVIEWED = "not reviewed for direct replay"
DIRECT_EXCLUDED = {
    "KQuantCbCommitMark": "a commit boundary of the command buffer",
    "KQuantCbProbe": "logs the evaluating thread's commits on the host at its eval",
    "KQuantEventSignal": "ends the encoder and encodes an event signal",
    "KQuantEventWait": "ends the encoder and encodes an event wait",
    "KQuantFileRows": "reads file rows on the host",
    "KQuantFusedGraph": "a record itself",
    **{
        n: _NOT_REVIEWED
        for n in (
            "KQDsaIndexerQatPack",
            "KQDsaIndexerQatQuant",
            "KQDsaIndexerScores",
            "KQDsaIndexerScoresQ",
            "KQDsaIndexerTopK",
            "KQDsaSparseAttention",
            "KQKvarnDequant",
            "KQKvarnQuantize",
            "KQLatentFp4Pack",
            "KQLatentFp4Unpack",
            "KQQsaBatchSparseSelect",
            "KQSdpaSparsePrefill",
            "KQuantConv3x3",
            "KQuantDequantRoute",
            "KQuantDequantize",
            "KQuantExpertTileMap",
            "KQuantGatherQMMSeg",
            "KQuantGatherQMVBias",
            "KQuantGatherQMVMixBias",
            "KQuantGdpChunk",
            "KQuantGdnChunk",
            "KQuantGluHadamard",
            "KQuantHadamard",
            "KQuantHcLowrankEpilogue",
            "KQuantHcLowrankFront",
            "KQuantHcLowrankNorm",
            "KQuantInt8Matmul",
            "KQuantInt8QuantizeRows",
            "KQuantKdaChunk",
            "KQuantKdaConv",
            "KQuantKVAppendBatch",
            "KQuantKVPoolCopyRows",
            "KQuantKVPoolFill",
            "KQuantKVPoolGather",
            "KQuantKVPoolScatter",
            "KQuantKVPoolView",
            "KQuantLoraBandedInput",
            "KQuantMatmulFused",
            "KQuantMatmulLora",
            "KQuantMatmulResid",
            "KQuantMoEGLU",
            "KQuantMoeStorePack",
            "KQuantMoeStoreSeg",
            "KQuantPlanarInt8Dequant",
            "KQuantQmvBias",
            "KQuantQSABatchDenseAttend",
            "KQuantQSABatchSparseAttend",
            "KQuantQuantize",
            "KQuantRMSNorm2Add",
            "KQuantRMSNormGate",
            "KQuantRMSNormMulti3",
            "KQuantRouteShed",
            "KQuantSDPA",
            "KQuantSDPABSPrefill",
            "KQuantSDPACascade",
            "KQuantSDPAFAIndexed",
            "KQuantSDPAQK8",
            "KQuantSDPAQK8Inputs",
            "KQuantSDPAWindow",
            "KQuantVSABlockSparse",
            "KQuantVSAFixedShapes",
            "KQuantVSAGatherSource",
            "KQuantVSATileSums",
        )
    },
}

_SRC = Path(__file__).resolve().parent.parent / "src"


# A class or struct definition: its name and its base list, if any. An
# attribute, alignas or an upper-case macro may stand ahead of the name.
_CLASS_HEAD = re.compile(
    r"\b(?:class|struct)\s+"
    r"(?:(?:\[\[[^\]]*\]\]\s*|alignas\s*\([^)]*\)\s*|[A-Z][A-Z0-9_]*\s+))*"
    r"(\w+)\s*(?:final\s*)?(?::([^{;]*))?\{"
)
# A declaration or out-of-class definition of eval_gpu, not a call.
_EVAL_DECL = re.compile(r"\bvoid\s+eval_gpu\s*\(")
_EVAL_OUTSIDE = re.compile(r"\bvoid\s+(?:\w+\s*::\s*)*?(\w+)\s*::\s*eval_gpu\s*\(")
_PRIMITIVE_BASES = {"Primitive", "UnaryPrimitive"}
_SOURCE_SUFFIXES = {".h", ".hpp", ".cpp", ".cc", ".mm"}
_TOKEN_CHARS = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.")


def _code_only(s):
    """s with comments, string and char literals blanked, offsets kept."""
    out = list(s)
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if s.startswith("//", i):
            j = s.find("\n", i)
            j = n if j < 0 else j
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif c in "\"'":
            k = i
            while k > 0 and s[k - 1] in _TOKEN_CHARS:
                k -= 1
            token = s[k:i]
            if c == "'" and token[:1].isdigit():
                # A digit separator (1'000), not a char literal.
                i += 1
                continue
            if c == '"' and token in ("R", "u8R", "uR", "UR", "LR"):
                # A raw string: R"delim( ... )delim".
                p = s.find("(", i)
                close = ")" + s[i + 1 : p] + '"'
                end = s.find(close, p) if p >= 0 else -1
                j = n if end < 0 else end + len(close)
            else:
                j = i + 1
                while j < n and s[j] != c:
                    j += 2 if s[j] == "\\" else 1
                j += 1
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def _base_names(bases):
    """The class names of a base list, with access, virtual and namespaces
    dropped (public ::mlx::core::Primitive is Primitive)."""
    names, depth, cur = [], 0, ""
    for ch in (bases or "") + ",":
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "," and depth == 0:
            words = re.sub(r"\b(?:public|private|protected|virtual)\b", " ", cur)
            words = words.split()
            if words:
                names.append(words[-1].split("::")[-1])
            cur = ""
            continue
        if depth == 0 and ch not in "<>":
            cur += ch
    return names


def _block(code, start):
    """Span of the brace block that opens at the first { from start."""
    i = code.index("{", start)
    depth = 0
    for j in range(i, len(code)):
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return i, j + 1
    raise AssertionError(f"unbalanced braces from offset {start}")


def _sources():
    """The C++ sources of the extension: src/** and bindings.cpp."""
    files = [
        f
        for f in sorted(_SRC.rglob("*"))
        if f.suffix in _SOURCE_SUFFIXES and f.is_file()
    ]
    root = _SRC.parent / "bindings.cpp"
    return files + ([root] if root.is_file() else [])


def _own_level(code):
    """A class body with every nested brace block blanked: what is left is
    the class's own declarations, not its method bodies or nested types."""
    out, depth = list(code), 0
    for i, ch in enumerate(code):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth > 1 and ch != "\n":
            out[i] = " "
    return "".join(out)


def _class_defs():
    """Each class or struct defined in the sources, as (file:class, class,
    base names, body code, body text), and the classes with an eval_gpu
    defined out of the class."""
    defs, outside = [], set()
    for f in _sources():
        text = f.read_text()
        code = _code_only(text)
        for m in _CLASS_HEAD.finditer(code):
            lo, hi = _block(code, m.end() - 1)
            key = f"{f.relative_to(_SRC.parent)}:{m[1]}"
            defs.append((key, m[1], _base_names(m[2]), code[lo:hi], text[lo:hi]))
        outside |= set(_EVAL_OUTSIDE.findall(code))
    return defs, outside


def _primitive_set(defs):
    """Classes that derive from Primitive or UnaryPrimitive, directly or
    through another class of src."""
    prims, grew = set(), True
    while grew:
        grew = False
        for _, cls, bases, _, _ in defs:
            if cls not in prims and any(
                b in _PRIMITIVE_BASES or b in prims for b in bases
            ):
                prims.add(cls)
                grew = True
    return prims


def _primitive_classes():
    """{file:class: names its name() can return} for each primitive in src/**."""
    defs, _ = _class_defs()
    prims = _primitive_set(defs)
    found = {}
    for key, cls, _, code, text in defs:
        if cls not in prims:
            continue
        body = re.search(r"\bname\s*\(\s*\)\s*const\b[^{;]*\{", code)
        names = set()
        if body:
            a, b = _block(code, body.start())
            names = set(re.findall(r'"([^"\\]*)"', text[a:b]))
        found[key] = names
    return found


def _direct_listed():
    s = (_SRC / "kquant_fused_graph.cpp").read_text()
    return set(re.findall(r'"(\w+)"', re.search(r"listed = \{(.*?)\};", s, re.S)[1]))


def test_every_primitive_is_listed_or_excluded_with_a_reason():
    classes = _primitive_classes()
    # 86 primitive classes when this guard was written. A class whose
    # name() returns no string literal would leave its names unchecked.
    assert len(classes) >= 86, sorted(classes)
    blind = sorted(c for c, n in classes.items() if not n)
    assert not blind, ("name() returns no string literal", blind)
    # Every class that declares eval_gpu is one the parse took for a
    # primitive, so a base list it cannot read fails here.
    defs, outside = _class_defs()
    prims = _primitive_set(defs)
    evals = {cls for _, cls, _, code, _ in defs if _EVAL_DECL.search(_own_level(code))}
    assert evals | outside <= prims, sorted((evals | outside) - prims)
    names = set().union(*classes.values())
    listed = _direct_listed() & names
    kq_listed = {n for n in _direct_listed() if n.startswith("KQ")}
    assert kq_listed <= names, kq_listed - names
    assert not listed & DIRECT_EXCLUDED.keys(), listed & DIRECT_EXCLUDED.keys()
    assert all(DIRECT_EXCLUDED.values())
    undecided = names - listed - DIRECT_EXCLUDED.keys()
    assert not undecided, ("neither listed nor in DIRECT_EXCLUDED", undecided)
    gone = DIRECT_EXCLUDED.keys() - names
    assert not gone, ("excluded but not a primitive", gone)


@pytest.mark.parametrize(
    "packed,n_queries,n_sel,use_sinks,n_win",
    [
        (False, 1, 512, True, 128),
        (True, 4, 512, True, 128),
        (False, 1, 0, False, 128),
        (False, 1, 64, False, 0),
    ],
)
def test_direct_replay_sdpa_sparse_decode(packed, n_queries, n_sel, use_sinks, n_win):
    if no_metal():
        pytest.skip("Metal required")
    B, H, L, D = 1, 64, n_queries, 512
    W, P, N = n_win, (640 if n_sel > 0 else 0), n_sel
    scale = D**-0.5

    def _inputs(seed):
        k0, k1, k2, k3 = mx.random.split(mx.random.key(seed), 4)
        q = (mx.random.normal((B, H, L, D), key=k0) * 0.1).astype(mx.bfloat16)
        win = (
            (mx.random.normal((B, 1, W, D), key=k1) * 0.1).astype(mx.bfloat16)
            if W > 0
            else mx.zeros((B, 1, 0, D), dtype=mx.bfloat16)
        )
        pool_f = (
            (mx.random.normal((B, P, D), key=k2) * 0.1).astype(mx.bfloat16)
            if P > 0
            else mx.zeros((B, 0, D), dtype=mx.bfloat16)
        )
        idx = (
            mx.random.randint(0, P, (B, L, N), key=k3).astype(mx.int32)
            if N > 0
            else mx.zeros((B, L, 0), dtype=mx.int32)
        )
        sinks = mx.zeros((H,), dtype=mx.bfloat16) if use_sinks else None
        if packed:
            pool_c, pool_s = kq.latent_fp4_pack(pool_f)
            return (
                [q, win, pool_c, pool_s, idx, sinks]
                if use_sinks
                else [q, win, pool_c, pool_s, idx]
            )
        return [q, win, pool_f, idx, sinks] if use_sinks else [q, win, pool_f, idx]

    def _run(ins):
        if packed:
            q, win, pool_c, pool_s, idx = ins[:5]
            sinks = ins[5] if use_sinks else None
            return [
                kq.sdpa_sparse_decode(
                    q, win, pool_c, idx, scale, sinks=sinks, pool_scales=pool_s
                )
            ]
        q, win, pool_f, idx = ins[:4]
        sinks = ins[4] if use_sinks else None
        return [kq.sdpa_sparse_decode(q, win, pool_f, idx, scale, sinks=sinks)]

    prev_ec = kq.env_cache(True)
    handle = None
    sid = None
    try:
        ins0 = _inputs(10)
        mx.eval(*ins0)
        handle = kq.fuse_graph(ins0, _run(ins0), direct=True, level=1, bound=True)
        sid = kq.bound_session()
        # First two calls learn and confirm the direct program.
        for seed in (11, 12):
            ins = _inputs(seed)
            mx.eval(*ins)
            out = kq.fused_call(handle, ins)[0]
            ref = _run(ins)[0]
            mx.eval(out, ref)
            assert _same(out, ref)
        assert kq.fused_direct_info(handle)["state"] == "replay"

        # Subsequent replays run via bound_call on fresh buffers and match bits.
        for seed in (13, 14):
            ins = _inputs(seed)
            mx.eval(*ins)
            res = kq.bound_call(sid, handle, ins)
            assert isinstance(res, list), f"bound_call refused: rc={res}"
            kq.bound_commit(sid)
            kq.bound_wait(sid)
            ref = _run(ins)[0]
            mx.eval(ref)
            assert _same(res[0], ref)
    finally:
        if sid is not None:
            kq.bound_session_close(sid)
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(prev_ec)


@metal
def test_direct_check_ignores_prior_encoder_barrier(monkeypatch):
    # First recording runs on a clean command buffer (pre-evaluated input).
    # Second recording runs immediately after an upstream op writing its input
    # in the same command buffer. Draining the prior encoder barrier before
    # installing the proxy keeps both recordings identical under the check lever.
    monkeypatch.setenv("KQ_FUSED_DIRECT_CHECK", "1")
    prev = kq.env_cache(True)
    handle = None
    try:
        c1, c2, m = "q4_k", "q8_0", 8
        handle, w1, w2 = _record(c1, c2, m, mx.bfloat16, direct=True)
        # Recording 1: clean encoder (x0 already evaluated).
        x0 = _x(m, mx.bfloat16, 101)
        mx.eval(x0)
        y0 = kq.fused_call(handle, [x0])[0]
        mx.eval(y0)
        assert kq.fused_direct_info(handle)["state"] == "recorded"

        # Recording 2: x1 is produced by an upstream GPU op in the same eval,
        # leaving ce.prev_outputs_ populated when direct_record starts.
        base = _x(m, mx.bfloat16, 102)
        mx.eval(base)
        x1 = base + mx.array(0.25, dtype=mx.bfloat16)
        y1 = kq.fused_call(handle, [x1])[0]
        mx.eval(y1)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert _same(y1, _layer(x1, w1, c1, w2, c2)[0])
    finally:
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(prev)


@metal
def test_direct_bound_sdpa_verify_qknr_and_add_rmsnorm():
    # KQuantQkNormRope (direct offsets + apply_rope=False), KQuantSDPAFAVerify
    # (q_chunks > 1, ends, window), KQuantAddRMSNorm and KQuantAddRMSNormNorm
    # all replay direct and through a bound session with changing GPU params.
    prev = kq.env_cache(True)
    handle = None
    sid = None
    try:
        B, L, Hq, Hk, D, cap, H = 1, 16, 32, 2, 128, 256, 256
        qw = mx.ones((D,), dtype=mx.bfloat16)
        kw = mx.ones((D,), dtype=mx.bfloat16)
        pw = mx.ones((H,), dtype=mx.bfloat16)
        nw = mx.ones((H,), dtype=mx.bfloat16)
        mx.eval(qw, kw, pw, nw)

        def _make_ins(step):
            key = mx.random.key(500 + step)
            h = mx.random.normal((B, L, H), dtype=mx.bfloat16, key=key)
            r = mx.random.normal(
                (B, L, H), dtype=mx.bfloat16, key=mx.random.key(600 + step)
            )
            q = mx.random.normal(
                (B, L, Hq * D), dtype=mx.bfloat16, key=mx.random.key(700 + step)
            )
            k = mx.random.normal(
                (B, L, Hk * D), dtype=mx.bfloat16, key=mx.random.key(800 + step)
            )
            v = mx.random.normal(
                (B, L, Hk * D), dtype=mx.bfloat16, key=mx.random.key(900 + step)
            )
            kb = mx.zeros((B, Hk, cap, D), dtype=mx.bfloat16)
            vb = mx.zeros((B, Hk, cap, D), dtype=mx.bfloat16)
            pos = 32 + step * L
            p = mx.array([pos], dtype=mx.int32)
            off = mx.array([pos], dtype=mx.int32)
            en = mx.array([pos + L], dtype=mx.int32)
            ins = [h, r, q, k, v, kb, vb, p, off, en]
            mx.eval(*ins)
            return ins

        def _run(ins):
            h, r, q, k, v, kb, vb, p, off, en = ins
            qq, kk = kq.qk_norm_rope(
                q.reshape(B, L, Hq, D),
                k.reshape(B, L, Hk, D),
                qw,
                kw,
                eps=1e-5,
                offsets=off,
                base=500000.0,
            )
            q_nope, _ = kq.qk_norm_rope(
                q.reshape(B, L, Hq, D),
                k.reshape(B, L, Hk, D),
                qw,
                kw,
                eps=1e-5,
                apply_rope=False,
            )
            vv = v.reshape(B, L, Hk, D).transpose(0, 2, 1, 3)
            kb2 = kq.kv_append(kb, kk, 0, params=p, offset_slot=0)
            vb2 = kq.kv_append(vb, vv, 0, params=p, offset_slot=0)
            ao = kq.sdpa_fa_verify(
                qq.reshape(B, 8, 64, D), kb2, vb2, D**-0.5, L, ends=en, window=128
            )
            ao = ao.reshape(B, Hq, L, D).transpose(0, 2, 1, 3).reshape(B, L, Hq * D)
            h2, x2 = kq.add_rmsnorm_norm(r, h, pw, nw, 1e-8, next_eps=1e-5)
            h3 = kq.add_rmsnorm(h2, x2, pw, 1e-5)
            return [h3, ao, q_nope]

        ins0 = _make_ins(0)
        outs0 = _run(ins0)
        handle = kq.fuse_graph(
            ins0,
            outs0,
            direct=True,
            bound=True,
            level=1,
            params=7,
            param_ranges=[(0, 0, cap - L)],
        )
        prims = set(kq.fused_info(handle)[0])
        for expected in (
            "KQuantQkNormRope",
            "KQuantSDPAFAVerify",
            "KQuantAddRMSNorm",
            "KQuantAddRMSNormNorm",
        ):
            assert expected in prims, prims
        for step in (1, 2, 3):
            ins = _make_ins(step)
            got = kq.fused_call(handle, ins)
            mx.eval(*got)
            ref = _run(_make_ins(step))
            mx.eval(*ref)
            for g, r in zip(got, ref, strict=True):
                assert _same(g, r)
        assert kq.fused_direct_info(handle)["state"] == "replay"

        sid = kq.bound_session()
        for step in (4, 5):
            ins = _make_ins(step)
            got = kq.bound_call(sid, handle, ins)
            assert isinstance(got, list), f"bound_call refused: rc={got}"
            kq.bound_commit(sid)
            kq.bound_wait(sid)
            ref = _run(_make_ins(step))
            mx.eval(*ref)
            for g, r in zip(got, ref, strict=True):
                assert _same(g, r)
    except RuntimeError as exc:
        if "pipeline limit" in str(exc):
            pytest.skip(str(exc))
        raise
    finally:
        if sid is not None:
            kq.bound_session_close(sid)
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(prev)

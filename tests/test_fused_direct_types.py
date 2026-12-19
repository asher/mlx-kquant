"""Direct replay of the listed primitive types, one type a case.

Each case records a small graph around one type on the direct list
(fuse_graph's direct_listed) with direct=True, runs it on fresh inputs, the
first call recording and the rest replaying, and compares every output bit
for bit with the plain graph on the same inputs. A second record of the
same key, learned on other inputs, must show the same Metal calls
(fused_direct_calls): a call list that moves with input values fails.
Inputs that vary per call are record inputs (activations, expert ids,
scores, slot tables, key ends); weights, stores and tables are held.
"""

from __future__ import annotations

import os
import time

import mlx.core as mx
import numpy as np
import pytest
from qmm_probe import no_metal

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(no_metal(), reason="direct replay is a Metal path")

NAX = not no_metal() and kq.nax_available()
nax_only = pytest.mark.skipif(not NAX, reason="NAX GPU route")

E, R = 12, 5
ABSENT = 0x80000000

_W = {}


@pytest.fixture
def lever_cache():
    was = kq.env_cache(True)
    yield
    kq.env_cache(was)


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


def _check(build, inputs_of, name, calls=4, **kw):
    """Record build(*inputs_of(0)), run it on inputs_of(1..calls) against
    the plain graph, then compare the call list with a second record of
    the same key learned on other inputs. Returns the first record's info."""
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True, **kw)
    try:
        names = kq.fused_info(handle)[0]
        assert name in names, names
        assert kq.fused_direct_info(handle)["state"] == "new"
        for seed in range(1, calls + 1):
            again = inputs_of(seed)
            got = kq.fused_call(handle, again)
            want = list(build(*again))
            for i, (a, b) in enumerate(zip(got, want, strict=True)):
                assert _same(a, b), (seed, i)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["replays"] == calls - 1
        assert info["dispatches"] >= 1
        first = kq.fused_direct_calls(handle)
    finally:
        kq.fuse_release(handle)
    ins = inputs_of(100)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True, **kw)
    try:
        for seed in (101, 102):
            again = inputs_of(seed)
            got = kq.fused_call(handle, again)
            for a, b in zip(got, build(*again), strict=True):
                assert _same(a, b), seed
        assert kq.fused_direct_info(handle)["state"] == "replay"
        second = kq.fused_direct_calls(handle)
    finally:
        kq.fuse_release(handle)
    assert any("groups" in c or "threads" in c for c in first)
    assert second == first
    return info


def _wire(shape, codec, seed):
    """Wire bytes of a normal weight of `shape` (lead dims, N, K)."""
    key = (shape, codec, seed)
    if key not in _W:
        rng = np.random.default_rng(seed)
        w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
        wq, _ = kq.quantize(w, codec)
        mx.eval(wq)
        _W[key] = wq
    return _W[key]


def _normal(rng, shape, dtype, scale=0.5):
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(
        dtype
    )


def _routes(rng, T):
    """[T, R] distinct expert ids a row; from 8 rows expert 2 takes every
    row and expert 9 three, so tiles of more than two rows form."""
    rows = []
    for t in range(T):
        fixed = ([2, 9] if t < 3 else [2]) if T >= 8 else []
        rest = [e for e in range(E) if e not in fixed]
        rows.append(fixed + [int(e) for e in rng.choice(rest, R - len(fixed), False)])
    return mx.array(np.array(rows, np.uint32))


def _evaled(ins):
    mx.eval(ins)
    return ins


# Expert stores: the router, the store GLU and the store down in one record.

STORE_K, STORE_N = 512, 256  # GLU K inputs to N outputs; the down N to K
STORE_IDS = np.array([1, 3, 4, 8, 9, 11], np.uint32)


def _slots(rng):
    """A slot table over the half store: each packed expert present or
    read in place, by a coin flip."""
    s = np.full((E,), ABSENT, np.uint32)
    for i, e in enumerate(STORE_IDS):
        if rng.random() < 0.7:
            s[e] = i
    return mx.array(s)


@pytest.mark.parametrize("slots_in", [False, True], ids=["held table", "table input"])
@pytest.mark.parametrize("T", [1, 3, 8, 16])
@pytest.mark.parametrize("codec", ["q5_0", "q4_k"])
def test_store_block(codec, T, slots_in, lever_cache):
    if not kq.moe_store_supported(codec, codec):
        pytest.skip(f"no store kernels for {codec} on this device")
    K, N = STORE_K, STORE_N
    gw, uw = _wire((E, N, K), codec, 1), _wire((E, N, K), codec, 2)
    sg, su = _wire((N, K), codec, 3), _wire((N, K), codec, 4)
    dw, sd = _wire((E, K, N), codec, 5), _wire((K, N), codec, 6)
    ids = mx.array(STORE_IDS)
    gp = kq.moe_store_pack(gw, codec, K, ids)
    up = kq.moe_store_pack(uw, codec, K, ids)
    dp = kq.moe_store_pack(dw, codec, N, ids)
    held = _slots(np.random.default_rng(7))
    mx.eval(gp, up, dp, held)

    def build(x, logits, *table):
        slots = table[0] if slots_in else held
        inds, sc = kq.moe_router_topk(logits, R)
        h = kq.moe_store_glu(x, gw, uw, sg, su, codec, inds, slots, gp, up)
        y = kq.moe_store_down(h, dw, sd, codec, inds, sc, slots, dp)
        return [y, h, inds, sc]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        x = _normal(rng, (T, K), mx.bfloat16)
        logits = mx.array(rng.standard_normal((T, E + 1)).astype(np.float32))
        return _evaled([x, logits] + ([_slots(rng)] if slots_in else []))

    ins = inputs_of(0)
    probe = kq.fuse_graph(ins, build(*ins))
    names = kq.fused_info(probe)[0]
    kq.fuse_release(probe)
    assert {"KQuantMoERouterTopK", "KQuantMoeStoreGLU"} <= set(names), names
    _check(build, inputs_of, "KQuantMoeStoreDown")


# Fused MoE gathers.

MIX_IN, MIX_OUT = 256, 512


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize("T", [1, 3, 6, 8, 16])
@pytest.mark.parametrize("codec", ["q4_k", "iq4_xs"])
def test_gather_qmv_mix(codec, T, dtype, lever_cache):
    w = _wire((E, MIX_OUT, MIX_IN), codec, 11)
    sw = _wire((MIX_OUT, MIX_IN), codec, 12)

    def build(x, inds, sc):
        return [kq.gather_qmv_mix_kq(x, w, sw, codec, inds, sc)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        x = _normal(rng, (T, R + 1, MIX_IN), dtype)
        sc = mx.array(rng.uniform(0.05, 0.3, size=(T, R + 1)).astype(np.float32))
        return _evaled([x, _routes(rng, T), sc])

    before = set(kq.kernel_keys())
    info = _check(build, inputs_of, "KQuantGatherQMVMixKQ")
    keys = kq.kernel_keys()
    if NAX and T >= 8 and kq.gpu_core_count() <= 40:
        # The tiled down: plan, tile and combine, with per-call temporaries.
        assert any("_gather_qmv_mix_tl_" in k for k in keys)
        assert info["dispatches"] >= 3
    elif NAX and T >= 5 and codec == "iq4_xs":
        assert any("_gather_qmv_mix_grp" in k for k in keys)
    else:
        # q4_k keeps its plain qf down where iq4_xs runs the grouped one.
        assert not [k for k in set(keys) - before if "_grp" in k]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize("T", [1, 3, 6, 8, 16])
@pytest.mark.parametrize("codec", ["q4_0", "q4_k", "iq4_xs"])
def test_gather_qmv_mix_ns(codec, T, dtype, lever_cache):
    w = _wire((E, MIX_OUT, MIX_IN), codec, 13)

    def build(x, inds, sc):
        return [kq.gather_qmv_mix_ns_kq(x, w, codec, inds, sc)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        x = _normal(rng, (T, R, MIX_IN), dtype)
        sc = mx.array(rng.uniform(0.05, 0.3, size=(T, R)).astype(np.float32))
        return _evaled([x, _routes(rng, T), sc])

    _check(build, inputs_of, "KQuantGatherQMVMixNSKQ")


@pytest.mark.parametrize(
    "act", [("silu", {}), ("situ", {"limit": 4.0, "alpha": 25.0})], ids=str
)
@pytest.mark.parametrize("T", [1, 3, 6, 16])
@pytest.mark.parametrize("codec", ["q4_0", "q4_k", "iq4_xs"])
def test_moe_glu_gather(codec, T, act, lever_cache):
    # iq4_xs runs the grouped qf GLU at 6 and 16 rows; the others keep
    # their plain qf GLU.
    K, N = 512, 256
    gw, uw = _wire((E, N, K), codec, 31), _wire((E, N, K), codec, 32)
    name, kw = act

    def build(x, inds):
        return [kq.moe_glu_gather_kq(x, gw, uw, codec, inds, act=name, **kw)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (T, K), mx.bfloat16), _routes(rng, T)])

    _check(build, inputs_of, "KQuantMoEGLUKQ")


@pytest.mark.parametrize(
    "act", [("silu", {}), ("swiglu_oai", {"limit": 7.0, "alpha": 1.702})], ids=str
)
@pytest.mark.parametrize("T", [1, 3, 6, 16])
@pytest.mark.parametrize("codec", ["q4_k", "iq4_xs"])
def test_moe_glu_gather_shexp(codec, T, act, lever_cache):
    K, N = 512, 256
    gw, uw = _wire((E, N, K), codec, 21), _wire((E, N, K), codec, 22)
    sg, su = _wire((N, K), codec, 23), _wire((N, K), codec, 24)
    name, kw = act

    def build(x, inds):
        return [
            kq.moe_glu_gather_shexp_kq(x, gw, uw, sg, su, codec, inds, act=name, **kw)
        ]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (T, K), mx.bfloat16), _routes(rng, T)])

    _check(build, inputs_of, "KQuantMoEGLUShexpKQ")


@pytest.mark.parametrize(
    "scoring,dtype",
    [("softmax", mx.float32), ("sigmoid", mx.bfloat16)],
    ids=["softmax", "sigmoid"],
)
@pytest.mark.parametrize("T", [1, 8])
def test_router_topk(T, scoring, dtype, lever_cache):
    n, k = 64, 8
    rng = np.random.default_rng(3)
    bias = mx.array((rng.standard_normal(n) * 0.1).astype(np.float32))
    mx.eval(bias)
    kw = {}
    if scoring == "sigmoid":
        kw = {"bias": bias, "scoring": "sigmoid", "scale": 2.5}

    def build(logits):
        return list(kq.moe_router_topk(logits, k, **kw))

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (T, n + 1), dtype, 1.0)])

    _check(build, inputs_of, "KQuantMoERouterTopK")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32], ids=str)
@pytest.mark.parametrize("T", [1, 8])
def test_router_matmul_topk(T, dtype, lever_cache):
    n, k, D = 64, 8, 512
    w = _normal(np.random.default_rng(5), (n + 1, D), mx.float32, 0.05)
    mx.eval(w)

    def build(x):
        return list(kq.moe_router_matmul_topk(x, w, k))

    def inputs_of(seed):
        return _evaled([_normal(np.random.default_rng(seed), (T, D), dtype)])

    _check(build, inputs_of, "KQuantMoERouterTopK")


# Gathered matmuls (KQuantGatherQMM), a case a route: the per-head q8_0
# projections of an absorbed MLA (the row kernel at 1 to 8 rows, a wider
# gather past them) and expert gathers on ids that vary per call (gather_qmv
# at 2 rows, the tiled gather_qmm at 32, the sorted-rhs kernel at one row
# over 64 sorted ids). The row and expert ids stay on the GPU.

HEADS, HEAD_K, HEAD_N = 8, 192, 64


@pytest.mark.parametrize("M", [1, 4, 8, 32])
def test_gather_qmm_per_head(M, lever_cache):
    w = _wire((HEADS, HEAD_N, HEAD_K), "q8_0", 21)
    heads = mx.arange(HEADS, dtype=mx.uint32)
    mx.eval(heads)

    def build(x):
        return [
            kq.gather_qmm(
                x,
                w,
                mx.zeros((1,), mx.uint8),
                "q8_0",
                lhs_indices=heads,
                rhs_indices=heads,
            )
        ]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (HEADS, M, HEAD_K), mx.bfloat16)])

    _check(build, inputs_of, "KQuantGatherQMM")


@pytest.mark.parametrize("M", [1, 4])
def test_gather_qmm_per_head_view(M, lever_cache):
    """The q_nope of an absorbed MLA query: a per-head view of the query,
    built in the record, whose x gather_qmm lays out through a
    KQuantMatrixDense node (read in place at one row, copied at four)."""
    w = _wire((HEADS, HEAD_N, HEAD_K), "q8_0", 21)
    heads = mx.arange(HEADS, dtype=mx.uint32)
    mx.eval(heads)

    def build(q):
        return [
            kq.gather_qmm(
                q[..., :HEAD_K],
                w,
                mx.zeros((1,), mx.uint8),
                "q8_0",
                lhs_indices=heads,
                rhs_indices=heads,
            )
        ]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (HEADS, M, HEAD_K + 64), mx.bfloat16)])

    _check(build, inputs_of, "KQuantMatrixDense")


@pytest.mark.parametrize(
    "M,B,sort",
    [(2, R, False), (32, R, False), (1, 64, True)],
    ids=["vector", "tiled", "sorted"],
)
def test_gather_qmm_experts(M, B, sort, lever_cache):
    w = _wire((E, 128, 256), "q4_k", 22)

    def build(x, ids):
        return [
            kq.gather_qmm(
                x,
                w,
                mx.zeros((1,), mx.uint8),
                "q4_k",
                rhs_indices=ids,
                sorted_indices=sort,
            )
        ]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        ids = rng.integers(0, E, size=B)
        ids = np.sort(ids) if sort else ids
        x = _normal(rng, (B, M, 256), mx.bfloat16)
        return _evaled([x, mx.array(ids.astype(np.uint32))])

    _check(build, inputs_of, "KQuantGatherQMM")


# Attention.


@pytest.mark.parametrize("ends", [False, True], ids=["full", "ends input"])
@pytest.mark.parametrize("kL", [512, 2048])
@pytest.mark.parametrize("qL", [1, 4])
def test_sdpa_decode_gqa(qL, kL, ends, lever_cache):
    Hq, Hkv, D = 8, 2, 128

    def build(q, k, v, *e):
        kw = {"ends": e[0]} if ends else {}
        return [kq.sdpa_decode_gqa(q, k, v, D**-0.5, **kw)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        ins = [
            _normal(rng, (1, Hq, qL, D), mx.bfloat16, 1.0),
            _normal(rng, (1, Hkv, kL, D), mx.bfloat16, 1.0),
            _normal(rng, (1, Hkv, kL, D), mx.bfloat16, 1.0),
        ]
        if ends:
            ins.append(mx.array([int(rng.integers(kL // 2, kL + 1))], mx.int32))
        return _evaled(ins)

    _check(build, inputs_of, "KQuantSDPAGQA")


@pytest.mark.parametrize("mask", [None, "causal"], ids=["no mask", "causal"])
@pytest.mark.parametrize("kL", [256, 1536])
@pytest.mark.parametrize("L", [1, 4, 16])
def test_scaled_dot_product_attention(L, kL, mask, lever_cache):
    Hq, Hkv, D = 8, 2, 128

    def build(q, k, v):
        return [mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled(
            [
                _normal(rng, (1, Hq, L, D), mx.bfloat16, 1.0),
                _normal(rng, (1, Hkv, kL, D), mx.bfloat16, 1.0),
                _normal(rng, (1, Hkv, kL, D), mx.bfloat16, 1.0),
            ]
        )

    _check(build, inputs_of, "ScaledDotProductAttention")


@pytest.mark.parametrize("prefix", [False, True], ids=["full rows", "causal prefix"])
@pytest.mark.parametrize("n", [1024, 2048])
@pytest.mark.parametrize("L", [1, 4])
def test_dsa_topk_indices(L, n, prefix, lever_cache):
    def build(scores):
        return [kq.dsa_topk_indices(scores, 512, True, prefix)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (1, 1, L, n), mx.bfloat16, 1.0)])

    _check(build, inputs_of, "KQDsaTopKIndices")


# Dense kernels.


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16], ids=str)
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_hc_lowrank_mix(rows, dtype, lever_cache):
    # float32 streams with q8_0 wire and a float32 inject take the folded
    # form where the epilogue runs its simdgroup kernel (NAX by default).
    D, LR, HC = 256, 64, 4
    rng = np.random.default_rng(41)
    gamma = mx.array((rng.standard_normal(HC * D) * 0.3 + 1.0).astype(np.float32))
    gamma = gamma.astype(mx.bfloat16)
    wd = _wire((LR, HC * D), "q8_0", 42)
    wu = _wire((HC * D, LR), "q8_0", 43)
    wi = mx.array((rng.standard_normal((HC, HC * D)) * 0.02).astype(np.float32))
    mx.eval(gamma, wi)

    def build(h):
        return list(kq.hc_lowrank_mix(h, gamma, wd, wi, wu, 1e-6))

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (rows, HC, D), dtype, 1.5)])

    _check(build, inputs_of, "KQuantHcLowrankMix")


@pytest.mark.parametrize("rows", [1, 4])
def test_hc_lowrank_mix_half_row(rows, lever_cache):
    # float32 streams with the mixed row written in the gamma dtype.
    D, LR, HC = 256, 64, 4
    rng = np.random.default_rng(45)
    gamma = mx.array((rng.standard_normal(HC * D) * 0.3 + 1.0).astype(np.float32))
    gamma = gamma.astype(mx.bfloat16)
    wd = _wire((LR, HC * D), "q8_0", 46)
    wu = _wire((HC * D, LR), "q8_0", 47)
    wi = mx.array((rng.standard_normal((HC, HC * D)) * 0.02).astype(np.float32))
    mx.eval(gamma, wi)

    def build(h):
        return list(
            kq.hc_lowrank_mix(h, gamma, wd, wi, wu, 1e-6, mixed_dtype=mx.bfloat16)
        )

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (rows, HC, D), mx.float32, 1.5)])

    _check(build, inputs_of, "KQuantHcLowrankMix")


@pytest.mark.parametrize(
    "xt,wt",
    [(mx.bfloat16, mx.bfloat16), (mx.float32, mx.bfloat16), (mx.float16, mx.float32)],
    ids=["bf16", "f32 x", "f32 w"],
)
@pytest.mark.parametrize("M", [1, 4, 16])
def test_skinny_matmul(M, xt, wt, lever_cache):
    K, N = 1024, 64
    w = _normal(np.random.default_rng(51), (N, K), wt)
    mx.eval(w)

    def build(x):
        return [kq.skinny_matmul(x, w)]

    def inputs_of(seed):
        return _evaled([_normal(np.random.default_rng(seed), (M, K), xt)])

    _check(build, inputs_of, "KQuantSkinnyMV")


@pytest.mark.parametrize("T", [1, 4, 8])
def test_moe_shexp_bf16_direct(T, lever_cache):
    K, N = 512, 256
    gw = _wire((E, N, K), "q8_0", 71)
    uw = _wire((E, N, K), "q8_0", 72)
    dw = _wire((E, K, N), "q8_0", 73)
    rng = np.random.default_rng(74)
    sg = _normal(rng, (N, K), mx.bfloat16, 0.1)
    su = _normal(rng, (N, K), mx.bfloat16, 0.1)
    sd = _normal(rng, (K, N), mx.bfloat16, 0.1)
    mx.eval(sg, su, sd)

    def build(x, idx, sc):
        h = kq.moe_glu_gather_shexp_kq(
            x, gw, uw, sg, su, "q8_0", idx, shexp_kquant_type="bf16"
        )
        y = kq.gather_qmv_mix_kq(h, dw, sd, "q8_0", idx, sc, shexp_kquant_type="bf16")
        return [h, y]

    def inputs_of(seed):
        r = np.random.default_rng(seed)
        x = _normal(r, (T, K), mx.bfloat16, 0.2)
        idx = mx.array(_routes(r, T), dtype=mx.uint32)
        sc = mx.array(r.uniform(0.1, 0.9, size=(T, R + 1)).astype(np.float32))
        return _evaled([x, idx, sc])

    _check(build, inputs_of, "KQuantMoEGLUShexpKQ")


@nax_only
@pytest.mark.parametrize("M", [2, 6, 16])
def test_quantized_matmul_multi(M, lever_cache):
    codec, K = "q4_k", 512
    ws = [_wire((n, K), codec, 60 + i) for i, n in enumerate((1024, 640, 48, 48))]

    def build(x):
        return kq.quantized_matmul_multi(x, ws, codec)

    def inputs_of(seed):
        return _evaled([_normal(np.random.default_rng(seed), (M, K), mx.bfloat16)])

    _check(build, inputs_of, "KQuantMatmulMulti")


# mlx types the direct list names that the other cases do not reach.

_AXPB = mx.fast.metal_kernel(
    name="kq_test_direct_axpb",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
        uint i = thread_position_in_grid.x;
        if (HALF == 0 || i % 2 == 0) {
            out[i] = a[i] * T(2) + b[i % NB];
        }
    """,
)


@pytest.mark.parametrize("init", [None, 0.25], ids=["no init", "init value"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16], ids=str)
def test_custom_kernel(dtype, init, lever_cache):
    # With an init value the kernel writes every other output; the rest
    # keep the value mlx fills before the dispatch.
    n, nb = 4096, 64

    def build(a, b):
        return _AXPB(
            inputs=[a, b],
            template=[("T", dtype), ("NB", nb), ("HALF", int(init is not None))],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[dtype],
            init_value=init,
        )

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (n,), dtype), _normal(rng, (nb,), dtype)])

    _check(build, inputs_of, "CustomKernel")


def test_stop_gradient(lever_cache):
    # A buffer share with no dispatch of its own, between two that have one.
    def build(x):
        return [mx.stop_gradient(x * 2.0) + 1.0]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (4, 256), mx.bfloat16)])

    _check(build, inputs_of, "StopGradient")


def test_less_equal(lever_cache):
    m, n, kL, L = 4, 512, 64, 5
    cols = mx.arange(kL, dtype=mx.int32)[None]
    mx.eval(cols)

    def build(x, t, pos):
        le = x <= t
        return [le.astype(x.dtype) * x + 1.0, le, cols <= pos]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        pos = rng.integers(0, kL, size=(L, 1)).astype(np.int32)
        return _evaled(
            [
                _normal(rng, (m, n), mx.bfloat16, 1.0),
                _normal(rng, (m, 1), mx.bfloat16, 0.5),
                mx.array(pos),
            ]
        )

    _check(build, inputs_of, "LessEqual")


@pytest.mark.parametrize("m", [1, 3, 8])
def test_gate_and_conv(m, lever_cache):
    # The PLE block of a verify: a signed square root gate, a sum over the
    # last axis and a dilated depthwise conv over a state window.
    k, groups = 512, 16
    w = _normal(np.random.default_rng(77), (groups, 3, 1), mx.float32)
    mx.eval(w)

    def build(x, y, state):
        g = (x.astype(mx.float32) * y.astype(mx.float32)).reshape(1, m, groups, -1)
        g = g.sum(axis=-1, keepdims=True) * 0.25
        g = mx.sign(g) * mx.sqrt(mx.maximum(mx.abs(g), 1e-6))
        gated = mx.sigmoid(g) * x.astype(mx.float32).reshape(1, m, groups, -1)
        win = mx.concatenate([state, gated.sum(axis=-1)], axis=1)
        conv = mx.conv1d(win, w, dilation=2, groups=groups)
        return [gated.reshape(m, k) + 1.0, conv, mx.contiguous(win[:, -4:])]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled(
            [
                _normal(rng, (m, k), mx.bfloat16),
                _normal(rng, (m, k), mx.bfloat16),
                _normal(rng, (1, 4, groups), mx.float32),
            ]
        )

    ins = inputs_of(0)
    probe = kq.fuse_graph(ins, build(*ins))
    names = set(kq.fused_info(probe)[0])
    kq.fuse_release(probe)
    assert {"Sum", "Sign", "Abs", "Maximum", "Sqrt"} <= names, names
    # Listed for a record a bound session replays alone: any other record
    # runs these primitives, as before sessions.
    plain = kq.fuse_graph(ins, build(*ins), direct=True)
    try:
        info = kq.fused_direct_info(plain)
        assert info["state"] == "refused", info
        assert {"Sum", "Sign", "Abs", "Maximum", "Sqrt", "Convolution"} <= set(
            info["primitives"]
        ), info
    finally:
        kq.fuse_release(plain)
    _check(build, inputs_of, "Convolution", bound=True)


def _row_keep_inputs(L, k):
    # Expert ids of an L-row verify and the drafts it keeps, a lazy scalar
    # that moves from round to round.
    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        inds = rng.integers(0, E, size=(1, L, k)).astype(np.uint32)
        return _evaled([mx.array(inds), mx.array(seed % L, dtype=mx.int32)])

    return inputs_of


@pytest.mark.parametrize("name", ["Arange", "Greater", "Select"])
def test_row_keep_absent_ids(name, lever_cache):
    # A cut verify's MoE: the rows past the keep name no expert.
    L, k = 5, 8

    def build(inds, keep):
        gone = (mx.arange(L) > keep)[:, None]
        return [mx.where(gone, mx.array(ABSENT, dtype=inds.dtype), inds)]

    _check(build, _row_keep_inputs(L, k), name)


@pytest.mark.parametrize("name", ["Minimum", "Gather"])
def test_row_keep_cut_rows(name, lever_cache):
    # A cut verify's MoE where the gathers take no absent ids: the rows
    # past the keep read the ids of the last kept row.
    L, k = 5, 8

    def build(inds, keep):
        src = mx.minimum(mx.arange(L, dtype=mx.int32), keep.astype(mx.int32))
        return [mx.take(inds, src, axis=-2)]

    _check(build, _row_keep_inputs(L, k), name)


# The q8_0 matmuls with an RMSNorm after them, at the shapes an absorbed
# MLA serves: the one-row pair (q_a and kv_a), the one-row single op and
# the four-row epilogue on q_a (N 1024, K 3072), each on its own kernel's
# arrival. Each call counts its threadgroups in a counter that
# its last threadgroup returns to zero, so a replay holds one counter and
# replays queued together, in a bound session or in one binding committed
# again must each find it at zero.

NORM_K = 3072
NORM_NO_SCALES = mx.zeros((1,), mx.uint8)


def _psos(fn):
    """The pipeline names one plain call of fn launches."""
    mx.eval(fn())
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    return [line[4:] for line in lines if line.startswith("pso ")]


# (case, rows): the pair kernel, the one-row single op's split-K kernel and
# the row-class kernel's epilogue.
NORM_CASES = [("pair", 1), ("single", 1), ("rows", 4)]


def _norm_case(case, M):
    wa = _wire((1024, NORM_K), "q8_0", 70)
    wb = _wire((576, NORM_K), "q8_0", 71)
    rng = np.random.default_rng(72)
    nw = mx.array(rng.uniform(0.5, 1.5, (1024,)).astype(np.float32))
    nw = nw.astype(mx.bfloat16)
    mx.eval(nw)
    if case == "pair":

        def build(x):
            return kq.quantized_matmul_rms_norm_pair(
                x, wa, NORM_NO_SCALES, "q8_0", nw, 1e-6, wb, NORM_NO_SCALES
            )

        def took(names):
            return any("qmv_splitk_norm_pair" in p for p in names)

        name = "KQuantQmvNormPair"
    else:

        def build(x):
            return [
                kq.quantized_matmul_rms_norm(x, wa, NORM_NO_SCALES, "q8_0", nw, 1e-6)
            ]

        if case == "single":

            def took(names):
                return (
                    len(names) == 1
                    and "qmv_splitk_norm_" in names[0]
                    and "pair" not in names[0]
                )

        else:

            def took(names):
                return len(names) == 1 and names[0].endswith("_rms")

        name = "KQuantQmvNorm"

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (M, NORM_K), mx.bfloat16)])

    return build, inputs_of, name, took


@pytest.mark.parametrize("case,M", NORM_CASES)
def test_quantized_matmul_rms_norm(case, M, lever_cache):
    if M > 1 and not NAX:
        pytest.skip("the row-class epilogue is a NAX GPU route")
    build, inputs_of, name, took = _norm_case(case, M)
    ins = inputs_of(0)
    names = _psos(lambda: build(*ins))
    assert took(names), names
    _check(build, inputs_of, name, calls=6)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    ses = kq.bound_session()
    try:
        _learn_norm(handle, inputs_of)
        # The counter binds as a counter of the pool, held for good.
        calls = kq.fused_direct_calls(handle)
        assert any(c.endswith(" counter") for c in calls), calls
        # Replays queued in one command buffer, and over two in flight.
        seeds = range(10, 16)
        got = [kq.fused_call(handle, inputs_of(s)) for s in seeds]
        mx.async_eval(got[:3])
        mx.eval(got)
        _same_as_plain(build, inputs_of, seeds, got)
        # Bound calls in one session, over two command buffers.
        seeds = range(20, 26)
        got = []
        for s in seeds:
            got.append(kq.bound_call(ses, handle, inputs_of(s)))
            if s == 22:
                assert kq.bound_commit(ses)
        assert all(isinstance(g, list) for g in got), got
        assert kq.bound_commit(ses)
        kq.bound_wait(ses)
        _same_as_plain(build, inputs_of, seeds, got)
    finally:
        kq.bound_session_close(ses)
        kq.fuse_release(handle)


def _learn_norm(handle, inputs_of):
    for seed in (1, 2):
        mx.eval(kq.fused_call(handle, inputs_of(seed)))
    assert kq.fused_direct_info(handle)["state"] == "replay"


def _same_as_plain(build, inputs_of, seeds, got):
    for s, outs in zip(seeds, got, strict=True):
        for a, b in zip(outs, build(*inputs_of(s)), strict=True):
            assert _same(a, b), s


@pytest.mark.parametrize("case,M", NORM_CASES)
def test_quantized_matmul_rms_norm_binds(case, M, lever_cache):
    # Two bindings of one record, each with its own counter, committed
    # again and again, one of them twice in a command buffer.
    if M > 1 and not NAX:
        pytest.skip("the row-class epilogue is a NAX GPU route")
    build, inputs_of, _, _ = _norm_case(case, M)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    binds = []
    try:
        _learn_norm(handle, inputs_of)
        seeds = (30, 31)
        xs = [inputs_of(s) for s in seeds]
        mx.synchronize()
        for x in xs:
            binds.append(kq.fused_bind(handle, x))
        for order in ([0, 1], [1, 0, 1], [0, 0, 1], [1]):
            mx.synchronize()
            assert kq.fused_commit_detached([binds[i][0] for i in order]) == [
                True
            ] * len(order)
            for (_, outs), x in zip(binds, xs, strict=True):
                for a, b in zip(outs, build(*x), strict=True):
                    assert _same(a, b), order
    finally:
        for b, _ in binds:
            kq.fused_unbind(b)
        kq.fuse_release(handle)


def _norm_then_matmul():
    """The one-row normed q8_0 matmul, then a q8_0 matmul of its output: a
    record with an arrival counter and a buffer between its kernels."""
    build_norm, inputs_of, _, _ = _norm_case("single", 1)
    wc = _wire((256, 1024), "q8_0", 73)

    def build(x):
        n = build_norm(x)[0]
        return [kq.quantized_matmul(n, wc, NORM_NO_SCALES, "q8_0", transpose=True)]

    return build, inputs_of


def _bound_run(ses, handle, x):
    out = kq.bound_call(ses, handle, x)
    assert isinstance(out, list), out
    assert kq.bound_commit(ses)
    kq.bound_wait(ses)
    return out


def test_a_refused_pool_buffer_leaves_the_pool_as_it_was(lever_cache):
    # mlx's malloc throws at its resource limit. A bound call whose pool
    # buffers cannot all be made keeps none of them, the counter made before
    # the refused buffer included, so a call after it, or a drop of the
    # record, leaves the pool as a clean run does. The refusal is the test
    # hook's.
    from mlx_kquant._ext import _direct_assign_fault

    build, inputs_of = _norm_then_matmul()
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    ses = kq.bound_session()
    clean = kq.bound_session()
    try:
        _learn_norm(handle, inputs_of)
        calls = kq.fused_direct_calls(handle)
        assert any(c.endswith(" counter") for c in calls), calls
        assert any(c.endswith(" between") for c in calls), calls
        # The counter is made first, then the buffer between the kernels.
        for refused in (1, 0):
            _direct_assign_fault(refused)
            try:
                with pytest.raises(RuntimeError, match="test fault"):
                    kq.bound_call(ses, handle, inputs_of(50))
            finally:
                _direct_assign_fault(-1)
            assert kq.bound_session_info(ses)["pool_bytes"] == 0, refused
        x = inputs_of(51)
        got = _bound_run(ses, handle, x)
        assert _same(got[0], build(*x)[0])
        _bound_run(clean, handle, inputs_of(52))
        held = kq.bound_session_info(clean)["pool_bytes"]
        assert held > 0
        assert kq.bound_session_info(ses)["pool_bytes"] == held
        kq.fuse_release(handle)
        handle = None
        end = time.monotonic() + 10
        while kq.bound_session_info(ses)["pool_bytes"] != 0 and time.monotonic() < end:
            time.sleep(0.005)
        assert kq.bound_session_info(ses)["pool_bytes"] == 0
    finally:
        kq.bound_session_close(ses)
        kq.bound_session_close(clean)
        if handle is not None:
            kq.fuse_release(handle)


def test_a_record_keeps_no_list_entry_for_closed_sessions(lever_cache):
    # A record called in one bound session after another, as a server that
    # opens a session per request, holds the pool of each session it was
    # assigned in until it goes. A pool gone since (a closed session) leaves
    # that list at the record's next assign in another pool.
    from mlx_kquant._ext import _direct_program_pools

    build, inputs_of, _, _ = _norm_case("single", 1)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    try:
        _learn_norm(handle, inputs_of)
        # The replay of the learning call is assigned in this thread's pool.
        assert _direct_program_pools(handle) == (1, 1)
        for i in range(6):
            ses = kq.bound_session()
            try:
                x = inputs_of(60 + i)
                got = _bound_run(ses, handle, x)
                assert _same(got[0], build(*x)[0])
            finally:
                kq.bound_session_close(ses)
            # The session's last completion handler drops its pool.
            end = time.monotonic() + 10
            while _direct_program_pools(handle)[1] > 1 and time.monotonic() < end:
                time.sleep(0.005)
            assert _direct_program_pools(handle)[1] == 1, i
        # This thread's pool, and the last session's until a next assign.
        assert _direct_program_pools(handle) == (2, 1)
    finally:
        kq.fuse_release(handle)


def test_a_failed_commit_refuses_its_bindings(lever_cache):
    # A buffer that fails may leave a held counter at a partial count, so
    # its bindings are refused until bound again. The failure is the test
    # hook's: the buffer ran, and is taken as failed once it completed.
    from mlx_kquant._ext import _binding_encode, _binding_fail

    build, inputs_of, _, _ = _norm_case("single", 1)
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    binds = []
    try:
        _learn_norm(handle, inputs_of)
        xs = [inputs_of(s) for s in (40, 41)]
        mx.synchronize()
        binds = [kq.fused_bind(handle, x) for x in xs]
        _binding_fail(binds[0][0], "test")
        with pytest.raises(RuntimeError, match="execution failed: test"):
            kq.fused_commit_detached([binds[0][0]])
        # Refused before anything is encoded: the other binding, not in the
        # failed buffer, is not marked.
        with pytest.raises(RuntimeError, match="bind again"):
            kq.fused_commit_detached([binds[1][0], binds[0][0]])
        with pytest.raises(RuntimeError, match="bind again"):
            kq.fused_commit_detached([binds[0][0]])
        # fused_encode itself, as a caller that owns its buffers calls it.
        with pytest.raises(RuntimeError, match=r"fused_encode\] .*bind again"):
            _binding_encode(binds[0][0])
        assert _binding_encode(binds[1][0]) is True
        assert kq.fused_commit_detached([binds[1][0]]) == [True]
        kq.fused_unbind(binds[0][0])
        binds[0] = kq.fused_bind(handle, xs[0])
        mx.synchronize()
        assert kq.fused_commit_detached([b for b, _ in binds]) == [True, True]
        for (_, outs), x in zip(binds, xs, strict=True):
            for a, b in zip(outs, build(*x), strict=True):
                assert _same(a, b)
    finally:
        for b, _ in binds:
            kq.fused_unbind(b)
        kq.fuse_release(handle)


def _pi8_weights(shape, seed, group_size=0):
    rng = np.random.default_rng(seed)
    w = mx.array(rng.integers(-127, 128, size=shape, dtype=np.int8))
    if group_size > 0:
        s_shape = (*shape[:-1], shape[-1] // group_size)
        s = mx.array(rng.uniform(0.01, 0.05, size=s_shape).astype(np.float16))
    else:
        s = mx.array(rng.uniform(0.01, 0.05, size=shape[:-1]).astype(np.float32))
    mx.eval(w, s)
    return w, s


@pytest.mark.parametrize(
    "M,group_size",
    [(1, 0), (4, 0), (4, 128), (16, 0), (32, 0), (64, 0), (64, 128)],
)
def test_planar_int8_matmul_direct(M, group_size, lever_cache):
    N, K = 256, 512
    w, s = _pi8_weights((N, K), 700 + M + group_size, group_size=group_size)
    # On non-NAX GPUs, mode="auto" lowers M > 4 through KQuantPlanarInt8Dequant;
    # gate NAX-only tiles (M=32 W8A16, M=64 W8A8) on NAX and exercise
    # KQuantPlanarInt8Matmul's qmv path at M=16 when NAX is disabled.
    use_nax = NAX and os.environ.get("KQ_DISABLE_NAX") != "1"
    if M > 16 and not use_nax:
        pytest.skip("NAX W8A16/W8A8 matmul routes require NAX")
    mode = "qmv" if (not use_nax and M > 4) else "auto"

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        x = mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x)
        return [x]

    _check(
        lambda x: (kq.planar_int8_matmul(x, w, s, mode=mode),),
        inputs_of,
        "KQuantPlanarInt8Matmul",
    )


@pytest.mark.parametrize(
    "T,shexp_mode,group_size",
    [
        (1, "none", 0),
        (4, "fused", 0),
        (4, "fused", 128),
        (16, "none", 0),
        (16, "fused", 0),
        (16, "pre", 0),
    ],
)
def test_planar_int8_moe_glu_and_mix_direct(T, shexp_mode, group_size, lever_cache):
    E_loc, N_int, K_hid, K_top = 8, 256, 1024, 4
    wg, sg = _pi8_weights((E_loc, N_int, K_hid), 710, group_size=group_size)
    wu, su = _pi8_weights((E_loc, N_int, K_hid), 711, group_size=group_size)
    wd, sd = _pi8_weights((E_loc, K_hid, N_int), 712, group_size=group_size)
    swg, ssg = _pi8_weights((N_int, K_hid), 713, group_size=group_size)
    swu, ssu = _pi8_weights((N_int, K_hid), 714, group_size=group_size)
    swd, ssd = _pi8_weights((K_hid, N_int), 715, group_size=group_size)
    sc_cols = K_top + (1 if shexp_mode == "fused" else 0)

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        x = mx.array(rng.standard_normal((T, K_hid)).astype(np.float32)).astype(
            mx.bfloat16
        )
        idx = mx.array(rng.integers(0, E_loc, size=(T, K_top), dtype=np.uint32))
        sc = mx.array(rng.uniform(0.1, 0.5, size=(T, sc_cols)).astype(np.float32))
        if shexp_mode == "pre":
            sh_pre = mx.array(
                rng.standard_normal((T, K_hid)).astype(np.float32)
            ).astype(mx.bfloat16)
            mx.eval(x, idx, sc, sh_pre)
            return [x, idx, sc, sh_pre]
        mx.eval(x, idx, sc)
        return [x, idx, sc]

    def build(*args):
        x, idx, sc = args[0], args[1], args[2]
        if shexp_mode == "fused":
            h = kq.planar_int8_moe_glu_gather(
                x,
                wg,
                sg,
                wu,
                su,
                idx,
                activation="silu",
                sw_gate=swg,
                ss_gate=ssg,
                sw_up=swu,
                ss_up=ssu,
            )
            y = kq.planar_int8_gather_qmv_mix(
                h, wd, sd, idx, sc, sw_down=swd, ss_down=ssd
            )
        elif shexp_mode == "pre":
            h = kq.planar_int8_moe_glu_gather(x, wg, sg, wu, su, idx, activation="silu")
            y = kq.planar_int8_gather_qmv_mix(h, wd, sd, idx, sc, shexp_pre=args[3])
        else:
            h = kq.planar_int8_moe_glu_gather(x, wg, sg, wu, su, idx, activation="silu")
            y = kq.planar_int8_gather_qmv_mix(h, wd, sd, idx, sc)
        return (h, y)

    _check(build, inputs_of, "KQuantPlanarInt8MoeGlu")
    ins = inputs_of(0)
    h_chk = kq.fuse_graph(ins, list(build(*ins)), direct=True)
    try:
        assert "KQuantPlanarInt8GatherMix" in kq.fused_info(h_chk)[0]
    finally:
        kq.fuse_release(h_chk)


def _check_inplace(build, inputs_of, name, calls=4, **kw):
    """Like _check, but passes fresh identical copies to fused_call and build
    so ops that mutate call inputs in place compare against unmutated inputs."""
    ins = inputs_of(0)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True, **kw)
    try:
        names = kq.fused_info(handle)[0]
        assert name in names, names
        assert kq.fused_direct_info(handle)["state"] == "new"
        for seed in range(1, calls + 1):
            a_in = inputs_of(seed)
            b_in = inputs_of(seed)
            got = kq.fused_call(handle, a_in)
            want = list(build(*b_in))
            for i, (a, b) in enumerate(zip(got, want, strict=True)):
                assert _same(a, b), (seed, i)
        info = kq.fused_direct_info(handle)
        assert info["state"] == "replay", info
        assert info["replays"] == calls - 1
        assert info["dispatches"] >= 1
        first = kq.fused_direct_calls(handle)
    finally:
        kq.fuse_release(handle)
    ins = inputs_of(100)
    handle = kq.fuse_graph(ins, list(build(*ins)), direct=True, **kw)
    try:
        for seed in (101, 102):
            a_in = inputs_of(seed)
            b_in = inputs_of(seed)
            got = kq.fused_call(handle, a_in)
            for a, b in zip(got, build(*b_in), strict=True):
                assert _same(a, b), seed
        assert kq.fused_direct_info(handle)["state"] == "replay"
        second = kq.fused_direct_calls(handle)
    finally:
        kq.fuse_release(handle)
    assert any("groups" in c or "threads" in c for c in first)
    assert second == first
    return info


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32], ids=str)
def test_slot_write_direct(dtype, lever_cache):
    cap, M, tail = 8, 3, (4, 32)

    def build(pool, x, slots):
        return [kq.slot_write(pool, x, slots)]

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        pool = _normal(rng, (cap, *tail), dtype)
        x = _normal(rng, (M, *tail), dtype)
        slots = mx.array(rng.choice(cap, size=M, replace=False).astype(np.int32))
        return _evaled([pool, x, slots])

    _check_inplace(build, inputs_of, "KQuantSlotWrite")


@pytest.mark.parametrize("ping_pong", [False, True], ids=["inplace", "pingpong"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_gdn_decode_slotted_direct(dtype, ping_pong, lever_cache):
    cap, B, Hk, Hv, Dk, Dv, K_size = 8, 3, 2, 4, 128, 128, 4
    conv_dim = 2 * Hk * Dk + Hv * Dv
    rng_w = np.random.default_rng(811)
    cw = _normal(rng_w, (K_size, conv_dim), mx.float32, 0.2)
    al = _normal(rng_w, (Hv,), mx.float32, 0.5)
    db = _normal(rng_w, (Hv,), mx.float32, 0.2)
    nw = mx.array((rng_w.standard_normal((Dv,)) * 0.2 + 1.0).astype(np.float32)).astype(
        dtype
    )
    dum = mx.zeros((1,), dtype=dtype)
    mx.eval(cw, al, db, nw, dum)

    def build(conv_in, conv_alt, qkv, a, b, st_in, z, slots, *rest):
        st_out_buf = rest[0] if ping_pong else None
        return list(
            kq.gdn_decode_slotted(
                conv_in,
                conv_alt,
                qkv,
                cw,
                a,
                b,
                al,
                db,
                st_in,
                z,
                nw,
                slots,
                dum,
                dum,
                Hk,
                Hv,
                Dk,
                Dv,
                K_size,
                8,
                16,
                state_out_buf=st_out_buf,
            )
        )

    def inputs_of(seed):
        rng = np.random.default_rng(seed)
        ins = [
            _normal(rng, (cap, K_size - 1, conv_dim), dtype),
            _normal(rng, (cap, K_size - 1, conv_dim), dtype),
            _normal(rng, (B, 1, conv_dim), dtype),
            _normal(rng, (B, 1, Hv), dtype),
            _normal(rng, (B, 1, Hv), dtype),
            _normal(rng, (cap, Hv, Dv, Dk), mx.float32, 0.1),
            _normal(rng, (B, 1, Hv, Dv), dtype),
            mx.array(rng.choice(cap, size=B, replace=False).astype(np.int32)),
        ]
        if ping_pong:
            ins.append(_normal(rng, (cap, Hv, Dv, Dk), mx.float32, 0.1))
        return _evaled(ins)

    _check_inplace(build, inputs_of, "KQuantGdnDecodeSlotted")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_hc_glue_ops_direct(dtype, lever_cache):
    """Direct replay of all seven hyper-connection glue primitives, including
    multi-replay arrival counter reset on the fused expand+collapse ops."""
    HC, MIX, D = 4, 24, 512
    rng_w = np.random.default_rng(901)
    fn = _normal(rng_w, (MIX, HC * D), mx.float32, 0.02)
    scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    base = _normal(rng_w, (MIX,), mx.float32, 0.1)
    w = mx.array((rng_w.standard_normal((D,)) * 0.1 + 1.0).astype(np.float32)).astype(
        dtype
    )
    mx.eval(fn, scale, base, w)

    def _hc_in(seed):
        rng = np.random.default_rng(seed)
        x_sub = _normal(rng, (1, 2, D), dtype, 0.1)
        resid = _normal(rng, (1, 2, HC, D), dtype, 0.1)
        pre_in = _normal(rng, (1, 2, HC), mx.float32, 0.2) + 0.5
        post = _normal(rng, (1, 2, HC), mx.float32, 0.2) + 0.5
        comb = _normal(rng, (1, 2, HC, HC), mx.float32, 0.1) + 0.25
        return _evaled([x_sub, resid, pre_in, post, comb])

    _check(
        lambda x_sub, resid, pre_in, post, comb: [
            kq.hc_expand(x_sub, resid, post, comb)
        ],
        _hc_in,
        "KQuantHcExpand",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(kq.hc_front_reduce(resid, fn)),
        _hc_in,
        "KQuantHcFrontReduce",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(
            kq.hc_front_expand_reduce(x_sub, resid, post, comb, fn)
        ),
        _hc_in,
        "KQuantHcFrontExpandReduce",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(
            kq.hc_sinkhorn_collapse(
                resid, *kq.hc_front_reduce(resid, fn), scale, base, w, 20, 1e-6, 1e-6
            )
        ),
        _hc_in,
        "KQuantHcSinkhornCollapse",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(
            kq.hc_sinkhorn_collapse_lag(
                resid,
                *kq.hc_front_reduce(resid, fn),
                scale,
                base,
                w,
                pre_in,
                20,
                1e-6,
                1e-6,
            )
        ),
        _hc_in,
        "KQuantHcSinkhornCollapseLag",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(
            kq.hc_front_expand_collapse(
                x_sub, resid, post, comb, fn, scale, base, w, 20, 1e-6, 1e-6
            )
        ),
        _hc_in,
        "KQuantHcFrontExpandCollapse",
    )
    _check(
        lambda x_sub, resid, pre_in, post, comb: list(
            kq.hc_front_expand_collapse_lag(
                x_sub, resid, post, comb, fn, scale, base, w, pre_in, 20, 1e-6, 1e-6
            )
        ),
        _hc_in,
        "KQuantHcFrontExpandCollapseLag",
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_dsa_qat_ops_direct(dtype, lever_cache):
    """Direct replay of KQDsaIndexerQat and KQDsaKvQat."""

    def idx_in(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (1, 4, 128), dtype, 0.5)])

    _check(lambda x: [kq.dsa_indexer_qat(x)], idx_in, "KQDsaIndexerQat")

    def kv_in(seed):
        rng = np.random.default_rng(seed)
        return _evaled([_normal(rng, (1, 4, 576), dtype, 0.5)])

    _check(lambda x: [kq.dsa_kv_qat(x, 64)], kv_in, "KQDsaKvQat")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_add_rmsnorm_direct(dtype, lever_cache):
    """Direct replay of KQuantAddRMSNorm and KQuantAddRMSNormNorm."""
    rng0 = np.random.default_rng(701)
    w1 = _normal(rng0, (256,), dtype, 1.0)
    w2 = _normal(rng0, (256,), dtype, 1.0)
    sc = mx.array([0.5], dtype=dtype)
    mx.eval(w1, w2, sc)

    def pair_in(seed):
        rng = np.random.default_rng(seed)
        return _evaled(
            [
                _normal(rng, (2, 4, 256), dtype, 0.5),
                _normal(rng, (2, 4, 256), dtype, 0.5),
            ]
        )

    _check(
        lambda a, b: [kq.add_rmsnorm(a, b, w1, 1e-6)],
        pair_in,
        "KQuantAddRMSNorm",
    )
    _check(
        lambda a, b: [kq.add_rmsnorm(a, b, w1, 1e-6, scale=sc)],
        pair_in,
        "KQuantAddRMSNorm",
    )
    _check(
        lambda a, b: list(kq.add_rmsnorm_norm(a, b, w1, w2, 1e-6, next_eps=1e-5)),
        pair_in,
        "KQuantAddRMSNormNorm",
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize(
    "mode", ["direct", "direct_f32_scalar_scaled", "nope", "table", "strided"]
)
def test_qk_norm_rope_direct(dtype, mode, lever_cache):
    """Direct replay of KQuantQkNormRope across direct, f32/scalar/scaled, NoPE,
    table, and strided paths."""
    B, L, Hq, Hk, D = 2, 4, 8, 2, 128
    rng0 = np.random.default_rng(702)
    w_dtype = mx.float32 if mode == "direct_f32_scalar_scaled" else dtype
    qw = _normal(rng0, (D,), w_dtype, 1.0)
    kw = _normal(rng0, (D,), w_dtype, 1.0)
    cos = _normal(rng0, (L, D // 2), mx.float32, 0.5)
    sin = _normal(rng0, (L, D // 2), mx.float32, 0.5)
    mx.eval(qw, kw, cos, sin)

    def make_in(seed):
        rng = np.random.default_rng(seed)
        if mode == "strided":
            qkv = _normal(rng, (B, L, Hq + Hk, D), dtype, 0.5)
            q, k = qkv[:, :, :Hq, :], qkv[:, :, Hq:, :]
        else:
            q = _normal(rng, (B, L, Hq, D), dtype, 0.5)
            k = _normal(rng, (B, L, Hk, D), dtype, 0.5)
        if mode == "direct_f32_scalar_scaled":
            off = mx.array([seed * 13 + 5], dtype=mx.int32)
        else:
            off = mx.array([seed * 7, seed * 11 + 3], dtype=mx.int32)
        return _evaled([q, k, off])

    def _fn(q, k, off):
        if mode == "nope":
            return list(kq.qk_norm_rope(q, k, qw, kw, eps=1e-5, apply_rope=False))
        if mode == "table":
            return list(kq.qk_norm_rope(q, k, qw, kw, cos, sin, eps=1e-5))
        scale = 0.5 if mode == "direct_f32_scalar_scaled" else 1.0
        return list(
            kq.qk_norm_rope(
                q, k, qw, kw, eps=1e-5, offsets=off, base=500000.0, scale=scale
            )
        )

    _check(_fn, make_in, "KQuantQkNormRope")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize("use_nax", [True, False], ids=["nax", "alu"])
def test_sdpa_fa_verify_direct(dtype, use_nax, lever_cache, monkeypatch):
    """Direct replay of KQuantSDPAFAVerify on both NAX and non-NAX paths."""
    if use_nax and not NAX:
        pytest.skip("NAX GPU route")
    monkeypatch.setenv("KQ_FA_VERIFY_NAX", "1" if use_nax else "0")
    kq.env_cache(True)
    B, Hkv, q_chunks, qL, n_rows, kL, D = 2, 2, 2, 4, 16, 128, 128
    scale = D**-0.5

    def make_in(seed):
        rng = np.random.default_rng(seed)
        q = _normal(rng, (B, Hkv * q_chunks, n_rows, D), dtype, 0.5)
        k = _normal(rng, (B, Hkv, kL, D), dtype, 0.5)
        v = _normal(rng, (B, Hkv, kL, D), dtype, 0.5)
        starts = mx.array([seed % 5, (seed * 3) % 7], dtype=mx.int32)
        ends = mx.array([kL - (seed % 4), kL - ((seed + 2) % 6)], dtype=mx.int32)
        return _evaled([q, k, v, starts, ends])

    _check(
        lambda q, k, v, st, en: [
            kq.sdpa_fa_verify(q, k, v, scale, qL, starts=st, ends=en, window=64)
        ],
        make_in,
        "KQuantSDPAFAVerify",
    )

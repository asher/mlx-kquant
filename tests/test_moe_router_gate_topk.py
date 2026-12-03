"""moe_router_gate_topk: the gate mat-vec and the router top-k of one row.

The one-dispatch form (KQ_ROUTER_FOLD on, the default) and the two-dispatch
form (KQ_ROUTER_FOLD=0, the logits kernel then moe_router_topk's kernel)
must give the same indices and score bits, and a trace of each arm shows
its kernels. The order and the scores are checked against a float64
reference; calls in one eval each get their own arrival counter; a direct
record refuses the op (its counter is a host-zeroed buffer).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from qmm_probe import force_cpu

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(force_cpu(), reason="Metal only op")


@pytest.fixture
def lever(monkeypatch):
    was = kq.env_cache(True)

    def set_fold(on):
        monkeypatch.setenv("KQ_ROUTER_FOLD", "1" if on else "0")
        kq.env_cache(True)

    yield set_fold
    monkeypatch.delenv("KQ_ROUTER_FOLD", raising=False)
    kq.env_cache(was)


def _inputs(e, k, dtype, seed):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal(k).astype(np.float32)).astype(dtype)
    gate = mx.array((rng.standard_normal((e, k)) / np.sqrt(k)).astype(np.float32))
    bias = mx.array((rng.standard_normal(e) * 0.05).astype(np.float32))
    pes = mx.array((rng.uniform(0.5, 1.5, e)).astype(np.float32))
    mx.eval(x, gate, bias, pes)
    return x, gate, bias, pes


def _traced(fn):
    mx.eval(fn())
    kq.encoder_trace_begin()
    out = fn()
    mx.async_eval(out)
    lines = kq.encoder_trace_end()
    mx.eval(out)
    return out, [ln for ln in lines if ln.startswith("pso")]


def _bits(a):
    return np.array(a).view(np.uint32)


CASES = [
    # E, K, top_k, scoring, norm, bias, pes
    (4, 256, 2, "softmax", True, False, False),
    (64, 512, 8, "softmax", False, False, True),
    (256, 3072, 8, "sigmoid", True, True, False),
    (512, 3072, 8, "sigmoid", True, True, False),
    (512, 2048, 16, "sqrtsoftplus", True, False, True),
    (1024, 768, 6, "sigmoid", False, True, True),
]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "f16"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"e{c[0]}k{c[1]}{c[3]}")
def test_fold_matches_split(case, dtype, lever):
    e, k, r, scoring, norm, has_bias, has_pes = case
    for seed in range(3):
        x, gate, bias, pes = _inputs(e, k, dtype, seed)
        kw = {"scoring": scoring, "scale": 2.5}
        if has_bias:
            kw["bias"] = bias
        if has_pes:
            kw["per_expert_scale"] = pes

        def fn(x=x, gate=gate, kw=kw):
            return list(kq.moe_router_gate_topk(x, gate, r, norm, **kw))

        lever(True)
        on, pso_on = _traced(fn)
        lever(False)
        off, pso_off = _traced(fn)
        assert any("router_gate_topk" in p for p in pso_on), pso_on
        assert not any("router_logits" in p for p in pso_on), pso_on
        assert any("router_logits" in p for p in pso_off), pso_off
        assert any("router_topk_float" in p for p in pso_off), pso_off
        assert not any("router_gate_topk" in p for p in pso_off), pso_off
        assert on[0].shape == (1, r) and on[1].shape == (1, r)
        assert on[0].dtype == mx.uint32 and on[1].dtype == mx.float32
        assert np.array_equal(np.array(on[0]), np.array(off[0])), (seed, "indices")
        assert np.array_equal(_bits(on[1]), _bits(off[1])), (seed, "scores")


@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
def test_order_and_scores_against_reference(scoring, lever):
    """Indices in score order and the scores, against float64 from the same
    bf16 row, with the logit gaps far above the float32 sum error."""
    e, k, r = 128, 1024, 8
    rng = np.random.default_rng(5)
    lever(True)
    for seed in range(4):
        x, gate, bias, _ = _inputs(e, k, mx.bfloat16, 10 + seed)
        # Spread the logits 0.02 apart on top of the random gate rows.
        xf = np.array(x.astype(mx.float32)).astype(np.float64)
        g = np.array(gate).astype(np.float64)
        want_lg = rng.permutation(e) * 0.02 - 1.0
        g += np.outer(want_lg - g @ xf, xf) / (xf @ xf)
        gate = mx.array(g.astype(np.float32))
        kw = {"scoring": scoring, "scale": 1.5}
        if scoring == "sigmoid":
            kw["bias"] = bias
        inds, sc = kq.moe_router_gate_topk(x, gate, r, True, **kw)
        lg = np.array(gate).astype(np.float64) @ xf
        if scoring == "sigmoid":
            p = 1.0 / (1.0 + np.exp(-lg))
            key = p + np.array(bias).astype(np.float64)
        else:
            p = np.exp(lg - lg.max())
            p /= p.sum()
            key = p
        want = np.argsort(-key, kind="stable")[:r]
        assert np.array(inds)[0].tolist() == want.tolist(), seed
        pk = p[want]
        ws = pk / pk.sum() * 1.5
        np.testing.assert_allclose(np.array(sc)[0], ws, rtol=2e-5, atol=1e-7)


def test_calls_in_one_eval(lever):
    """Many calls in one eval, each with its own counter: every result
    equals the same call evaluated alone."""
    e, k, r = 512, 3072, 8
    lever(True)
    ins = [_inputs(e, k, mx.bfloat16, 30 + i) for i in range(12)]
    alone = []
    for x, gate, bias, _ in ins:
        o = kq.moe_router_gate_topk(x, gate, r, True, bias=bias, scoring="sigmoid")
        mx.eval(o)
        alone.append(o)
    for _ in range(5):
        outs = [
            kq.moe_router_gate_topk(x, gate, r, True, bias=bias, scoring="sigmoid")
            for x, gate, bias, _ in ins
        ]
        mx.eval(outs)
        for a, b in zip(alone, outs, strict=True):
            assert np.array_equal(np.array(a[0]), np.array(b[0]))
            assert np.array_equal(_bits(a[1]), _bits(b[1]))


def test_direct_record_refuses(lever):
    e, k, r = 64, 256, 4
    lever(True)
    x, gate, bias, _ = _inputs(e, k, mx.bfloat16, 50)

    def build(x):
        out = kq.moe_router_gate_topk(x, gate, r, True, bias=bias, scoring="sigmoid")
        return list(out)

    handle = kq.fuse_graph([x], build(x), direct=True)
    try:
        for seed in (51, 52, 53):
            xs = _inputs(e, k, mx.bfloat16, seed)[0]
            got = kq.fused_call(handle, [xs])
            want = build(xs)
            assert np.array_equal(np.array(got[0]), np.array(want[0]))
            assert np.array_equal(_bits(got[1]), _bits(want[1]))
        info = kq.fused_direct_info(handle)
        assert info["state"] == "refused"
        assert "not on the direct list" in info["reason"]
        assert info["replays"] == 0
    finally:
        kq.fuse_release(handle)


def test_argument_checks():
    x, gate, bias, _ = _inputs(64, 256, mx.bfloat16, 60)
    bad = [
        (x.astype(mx.float32), gate, {}),
        (x, gate.astype(mx.float16), {}),
        (x[:128], gate, {}),
        (mx.zeros((200,), mx.bfloat16), mx.zeros((64, 200), mx.float32), {}),
        (x, gate[:62], {}),
        (x, gate, {"scoring": "relu"}),
        (x, gate, {"bias": bias[:10]}),
    ]
    for xa, g, kw in bad:
        with pytest.raises(ValueError):
            kq.moe_router_gate_topk(xa, g, 4, True, **kw)
    with pytest.raises(ValueError):
        kq.moe_router_gate_topk(x, gate, 17, True)

"""Shapes as function constants (kq_shape.h, KQ_SHAPE_FC).

The router top-k and the q8_0 expert gathers get their model shapes when
their pipeline is built: the key gains "_s" and the values, and the kernel
folds them into its loops. The output must be bit-identical to the kernel
that reads the shapes at dispatch (KQ_SHAPE_FC=0), for every shape, with
two shapes of one kernel alive in one process, and for the codecs whose
kernels read no shape constant but are fetched through the same call.
Under KQ_TUNE_LIVE=1 a flip of the lever switches the pipeline.
"""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="Metal pipelines; the CPU kernels take no function constants.",
)

_SNIPPET = r"""
import os
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

out_path, arms = sys.argv[1], sys.argv[2].split(",")
rng = np.random.default_rng(5)


def stack(codec, E, N, K):
    w = (rng.standard_normal((E * N, K)) * 0.05).astype(np.float32)
    q = kq.quantize(mx.array(w), codec)[0]
    return q.reshape(E, N, -1)


def act(shape, dtype):
    return mx.array((rng.standard_normal(shape) * 0.5).astype(np.float32)).astype(dtype)


cases = []
for E, R, norm in ((256, 8, True), (64, 4, False), (1024, 16, True)):
    for T in (1, 3):
        logits = act((T, E + 1), mx.float32)
        cases.append((f"router/{E}_{R}_{T}",
                      lambda a=logits, R=R, n=norm: kq.moe_router_topk(a, R, n)))
    x, w = act((2, 512), mx.bfloat16), act((E + 1, 512), mx.float32)
    cases.append((f"router_mm/{E}_{R}",
                  lambda x=x, w=w, R=R, n=norm: kq.moe_router_matmul_topk(x, w, R, n)))
for codec in ("q8_0", "q6_k", "q4_k"):
    for K, N in ((2048, 512), (1024, 256), (512, 2048)):
        E = 6
        gw, uw = stack(codec, E, N, K), stack(codec, E, N, K)
        for T, R in ((1, 8), (3, 4)):
            for dt in (mx.bfloat16, mx.float16):
                inds = mx.array(rng.integers(0, E, size=(T, R)).astype(np.uint32))
                x, h = act((T, K), dt), act((T, R, K), dt)
                tag = f"{codec}_{K}_{N}_{T}_{dt}"
                cases.append((f"glu/{tag}", lambda x=x, g=gw, u=uw, c=codec, i=inds:
                              kq.moe_glu_gather_kq(x, g, u, c, i)))
                cases.append((f"down/{tag}", lambda h=h, g=gw, c=codec, i=inds:
                              kq.gather_qmv_kq(h, g, c, i)))
mx.eval([a for _, f in cases for a in f.__defaults__ if isinstance(a, mx.array)])

outs = {}
for arm in arms:
    name, _, val = arm.partition("=")
    os.environ["KQ_SHAPE_FC"] = val
    before = len(kq.kernel_keys())
    for tag, f in cases:
        r = f()
        r = list(r) if isinstance(r, (tuple, list)) else [r]
        mx.eval(r)
        for j, a in enumerate(r):
            if a.dtype != mx.uint32:
                a = a.astype(mx.float32)
            outs[f"{name}/{tag}/{j}"] = np.array(a)
    sys.stderr.write(f"== {name}\n" + "\n".join(kq.kernel_keys()[before:]) + "\n")
np.savez(out_path, **outs)
"""


def _run(tmp_path, arms, env):
    f = tmp_path / "out.npz"
    base = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    r = subprocess.run(
        [sys.executable, "-c", _SNIPPET, str(f), ",".join(arms)],
        capture_output=True,
        text=True,
        env={**base, **env},
    )
    assert r.returncode == 0, f"exited {r.returncode}\n{r.stderr[-4000:]}"
    keys = dict(re.findall(r"^== (\w+)\n(.*?)(?=^== |\Z)", r.stderr, re.M | re.S))
    return np.load(f), {k: v.split() for k, v in keys.items()}


def _equal(out, a, b):
    tags = sorted(k[len(a) + 1 :] for k in out.files if k.startswith(a + "/"))
    assert tags and tags == sorted(
        k[len(b) + 1 :] for k in out.files if k.startswith(b + "/")
    )
    bad = [t for t in tags if not np.array_equal(out[f"{a}/{t}"], out[f"{b}/{t}"])]
    assert not bad, f"{a} and {b} differ: {bad[:8]}"
    for t in tags:
        v = out[f"{a}/{t}"]
        assert np.isfinite(v).all() and np.abs(v.astype(np.float64)).max() > 0, t


def test_shaped_pipelines_give_the_bits_of_the_dispatch_shapes(tmp_path):
    out, keys = _run(tmp_path, ["on=1", "off=0", "back=1"], {"KQ_TUNE_LIVE": "1"})
    _equal(out, "on", "off")
    _equal(out, "on", "back")
    on, off = keys["on"], keys["off"]
    # Each router shape and each (K, N) of the gathers is its own pipeline.
    for want in (
        "kq_moe_router_topk_float_s_256_8_1_1_0_0_0",
        "kq_moe_router_topk_float_s_64_4_0_1_0_0_0",
        "kq_moe_router_topk_float_s_1024_16_1_1_0_0_0",
    ):
        assert want in on, sorted(on)
    for K, N in ((2048, 512), (1024, 256), (512, 2048)):
        for op in ("moe_glu_gather", "gather_qmv"):
            got = [
                k
                for k in on
                if k.startswith("kq_q8_0") and op in k and k.endswith(f"_s_{K}_{N}")
            ]
            assert got, (op, K, N, sorted(on))
    # The plain q8_0 Ext GLU, which reads its shapes, takes the decode-ahead
    # step and the shapes in one pipeline.
    assert [
        k
        for k in on
        if "q8_0_ext_moe_glu_gather_silu" in k and "_dd_" not in k and "_st2_s_" in k
    ], sorted(on)
    # With the lever off no key carries shapes, and the off arm built the
    # plain pipelines of the same kernels; the flip back builds nothing.
    assert off and not [k for k in off if "_s_" in k], sorted(off)
    assert {k.split("_s_")[0] for k in on if "_s_" in k} <= set(off), sorted(off)
    assert keys["back"] == [], keys["back"]


def test_the_lever_is_read_once_without_tune_live(tmp_path):
    """Without KQ_TUNE_LIVE the lever is read at the first fetch: a later
    flip does not change the pipelines."""
    out, keys = _run(tmp_path, ["off=0", "on=1"], {})
    _equal(out, "off", "on")
    assert not [k for k in keys["off"] + keys["on"] if "_s_" in k]

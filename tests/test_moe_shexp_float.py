"""Half-float (bf16 and f16) shared experts in the fused MoE gathers.

Covers moe_glu_gather_shexp_kq and gather_qmv_mix_kq with shexp_kquant_type
set to "bf16" or "f16" over K-quant expert stacks: numeric parity across
codecs, activations, shared-slot counts (NS=1, 2), row widths (T=1..16),
dispatch forms (loop, sp, dd, grp, nx=8/16, sx_split=1/2, shexp_dense/tile
guarding), routed output scales on nvfp4, and host validation guards.
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="fused MoE gathers are Metal-only kernels; no CPU path.",
)

E, K, N, R = 8, 512, 256, 4


def _rel(got, ref):
    g = got.astype(mx.float32)
    r = ref.astype(mx.float32)
    return (mx.abs(g - r).max() / (mx.abs(r).max() + 1e-6)).item()


def _act_ref(g, u, act, limit=7.0, alpha=1.702):
    if act == "silu":
        return (g / (1.0 + mx.exp(-g))) * u
    if act == "gelu":
        c = (2.0 / np.pi) ** 0.5
        t = mx.tanh(c * (g + 0.044715 * g * g * g))
        return 0.5 * g * (1.0 + t) * u
    if act == "silu_limit":
        g = mx.minimum(g, limit)
        u = mx.clip(u, -limit, limit)
        return (g / (1.0 + mx.exp(-g))) * u
    if act == "swiglu_oai":
        g = mx.minimum(g, limit)
        u = mx.clip(u, -limit, limit)
        return (g / (1.0 + mx.exp(-alpha * g))) * (u + 1.0)
    raise ValueError(act)


def _quant_stack(rng, shape, codec):
    w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
    im = mx.ones((shape[-1],), dtype=mx.float32) if codec.startswith("iq") else None
    wq, sc = kq.quantize(w, codec, im)
    mx.eval(wq, sc)
    return wq, sc


def _ref_glu_and_mix(
    x, gw, uw, dw, sg, su, sd, codec, idx, sc, act="silu", limit=7.0, alpha=1.702
):
    T = x.shape[0]
    NS = sg.shape[0] // N
    with mx.stream(mx.cpu):
        z = mx.zeros((1,), dtype=mx.uint8)
        g_f = kq.dequantize(gw, z, codec, dtype=mx.float32)
        u_f = kq.dequantize(uw, z, codec, dtype=mx.float32)
        d_f = kq.dequantize(dw, z, codec, dtype=mx.float32)
        xf = x.astype(mx.float32)
        sgf = sg.astype(mx.float32)
        suf = su.astype(mx.float32)
        sdf = sd.astype(mx.float32)
        idx_np = np.array(idx)
        sc_np = np.array(sc)
        h_rows = []
        for t in range(T):
            slots = []
            for s in range(R):
                e = int(idx_np[t, s])
                g = xf[t] @ g_f[e].T
                u = xf[t] @ u_f[e].T
                slots.append(_act_ref(g, u, act, limit, alpha))
            for j in range(NS):
                g = xf[t] @ sgf[j * N : (j + 1) * N].T
                u = xf[t] @ suf[j * N : (j + 1) * N].T
                slots.append(_act_ref(g, u, act, limit, alpha))
            h_rows.append(mx.stack(slots, axis=0))
        h_ref = mx.stack(h_rows, axis=0)
        h_q = h_ref.astype(x.dtype).astype(mx.float32)
        y_rows = []
        for t in range(T):
            acc = mx.zeros((K,), dtype=mx.float32)
            for s in range(R):
                e = int(idx_np[t, s])
                acc = acc + float(sc_np[t, s]) * (h_q[t, s] @ d_f[e].T)
            for j in range(NS):
                w_sc = float(sc_np[t, R + j]) if sc.shape[1] == R + NS else 1.0
                acc = acc + w_sc * (h_q[t, R + j] @ sdf[:, j * N : (j + 1) * N].T)
            y_rows.append(acc)
        y_ref = mx.stack(y_rows, axis=0)
    mx.eval(h_ref, y_ref)
    return h_ref, y_ref


def test_combo_probes_cover_all_moe_codecs():
    codecs = [c for c in kq.codecs() if kq.codec_has_moe_glu(c)]
    assert len(codecs) >= 24
    for c in codecs:
        for st in ("bf16", "f16"):
            assert kq.shexp_glu_combo_has_kernel(c, st, st), (c, st)
            assert kq.shexp_mix_combo_has_kernel(c, st), (c, st)
        assert not kq.shexp_glu_combo_has_kernel(c, "bf16", "f16"), c
        assert not kq.shexp_glu_combo_has_kernel(c, "f16", "bf16"), c


@pytest.mark.parametrize("codec", ["q8_0", "q6_k", "q5_k", "q4_k", "iq4_nl", "iq2_s"])
@pytest.mark.parametrize("xdt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("st,sdt", [("bf16", mx.bfloat16), ("f16", mx.float16)])
@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
def test_shexp_float_parity(codec, xdt, st, sdt, T):
    rng = np.random.default_rng(101 + T)
    gw, _ = _quant_stack(rng, (E, N, K), codec)
    uw, _ = _quant_stack(rng, (E, N, K), codec)
    dw, _ = _quant_stack(rng, (E, K, N), codec)
    sg = mx.array((rng.standard_normal((N, K)) * 0.1).astype(np.float32)).astype(sdt)
    su = mx.array((rng.standard_normal((N, K)) * 0.1).astype(np.float32)).astype(sdt)
    sd = mx.array((rng.standard_normal((K, N)) * 0.1).astype(np.float32)).astype(sdt)
    x = mx.array((rng.standard_normal((T, K)) * 0.2).astype(np.float32)).astype(xdt)
    idx_np = np.array([rng.choice(E, R, replace=False) for _ in range(T)], np.uint32)
    idx_np[:, 0] = 2  # shared expert across rows exercises dedupe and grouped paths
    idx = mx.array(idx_np)
    sc = mx.array(rng.uniform(0.1, 0.9, size=(T, R + 1)).astype(np.float32))
    mx.eval(sg, su, sd, x, idx, sc)

    h = kq.moe_glu_gather_shexp_kq(x, gw, uw, sg, su, codec, idx, shexp_kquant_type=st)
    y = kq.gather_qmv_mix_kq(h, dw, sd, codec, idx, sc, shexp_kquant_type=st)
    y_imp = kq.gather_qmv_mix_kq(h, dw, sd, codec, idx, sc[:, :R], shexp_kquant_type=st)
    mx.eval(h, y, y_imp)

    h_ref, y_ref = _ref_glu_and_mix(x, gw, uw, dw, sg, su, sd, codec, idx, sc)
    _, y_imp_ref = _ref_glu_and_mix(x, gw, uw, dw, sg, su, sd, codec, idx, sc[:, :R])
    tol = 1.5e-2 if xdt == mx.bfloat16 else 4e-3
    assert _rel(h, h_ref) < tol, (codec, xdt, st, T)
    assert _rel(y, y_ref) < tol, (codec, xdt, st, T)
    assert _rel(y_imp, y_imp_ref) < tol, (codec, xdt, st, T)


@pytest.mark.parametrize("act", ["silu", "gelu", "silu_limit", "swiglu_oai"])
@pytest.mark.parametrize("ns", [1, 2])
def test_shexp_float_acts_and_multi_slot(act, ns):
    rng = np.random.default_rng(202 + ns)
    gw, _ = _quant_stack(rng, (E, N, K), "q8_0")
    uw, _ = _quant_stack(rng, (E, N, K), "q8_0")
    dw, _ = _quant_stack(rng, (E, K, N), "q8_0")
    sg = mx.array((rng.standard_normal((ns * N, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    su = mx.array((rng.standard_normal((ns * N, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    sd = mx.array((rng.standard_normal((K, ns * N)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    x = mx.array((rng.standard_normal((4, K)) * 0.2).astype(np.float32)).astype(
        mx.bfloat16
    )
    idx = mx.array(
        np.array([rng.choice(E, R, replace=False) for _ in range(4)], np.uint32)
    )
    sc = mx.array(rng.uniform(0.1, 0.9, size=(4, R + ns)).astype(np.float32))
    mx.eval(sg, su, sd, x, idx, sc)

    kw = {"act": act, "shexp_kquant_type": "bf16"}
    if act in ("silu_limit", "swiglu_oai"):
        kw["limit"] = 5.0
    if act == "swiglu_oai":
        kw["alpha"] = 1.5
    h = kq.moe_glu_gather_shexp_kq(x, gw, uw, sg, su, "q8_0", idx, **kw)
    y = kq.gather_qmv_mix_kq(h, dw, sd, "q8_0", idx, sc, shexp_kquant_type="bf16")
    mx.eval(h, y)
    h_ref, y_ref = _ref_glu_and_mix(
        x, gw, uw, dw, sg, su, sd, "q8_0", idx, sc, act=act, limit=5.0, alpha=1.5
    )
    assert _rel(h, h_ref) < 1.5e-2
    assert _rel(y, y_ref) < 1.5e-2


def test_shexp_float_over_nvfp4_with_routed_scales():
    """nvfp4 routed experts carry output scales while the bf16 shared expert
    carries none: exercises the KQ_MOE_OS=1 instantiation of KqF16xExt."""
    rng = np.random.default_rng(303)
    # nvfp4 block is 64 weights in 36 bytes (kq_moe_glu_kq_os.metal).
    row_bytes_k = (K // 64) * 36
    row_bytes_n = (N // 64) * 36
    gw = mx.array(rng.integers(0, 256, size=(E, N, row_bytes_k), dtype=np.uint8))
    uw = mx.array(rng.integers(0, 256, size=(E, N, row_bytes_k), dtype=np.uint8))
    dw = mx.array(rng.integers(0, 256, size=(E, K, row_bytes_n), dtype=np.uint8))
    # Clamp exponent bytes so dequant stays finite.
    gw = mx.bitwise_and(gw, mx.array(0x3F, dtype=mx.uint8))
    uw = mx.bitwise_and(uw, mx.array(0x3F, dtype=mx.uint8))
    dw = mx.bitwise_and(dw, mx.array(0x3F, dtype=mx.uint8))
    gs = mx.array(rng.uniform(0.5, 1.5, size=(E, 1)).astype(np.float32))
    us = mx.array(rng.uniform(0.5, 1.5, size=(E, 1)).astype(np.float32))
    ds = mx.array(rng.uniform(0.5, 1.5, size=(E, 1)).astype(np.float32))
    sg = mx.array((rng.standard_normal((N, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    su = mx.array((rng.standard_normal((N, K)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    sd = mx.array((rng.standard_normal((K, N)) * 0.1).astype(np.float32)).astype(
        mx.bfloat16
    )
    x = mx.array((rng.standard_normal((2, K)) * 0.2).astype(np.float32)).astype(
        mx.bfloat16
    )
    idx = mx.array([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=mx.uint32)
    sc = mx.array(rng.uniform(0.1, 0.9, size=(2, R + 1)).astype(np.float32))
    mx.eval(gw, uw, dw, gs, us, ds, sg, su, sd, x, idx, sc)

    h = kq.moe_glu_gather_shexp_kq(
        x,
        gw,
        uw,
        sg,
        su,
        "nvfp4",
        idx,
        shexp_kquant_type="bf16",
        gate_scale=gs,
        up_scale=us,
    )
    y = kq.gather_qmv_mix_kq(
        h, dw, sd, "nvfp4", idx, sc, shexp_kquant_type="bf16", out_scale=ds
    )
    mx.eval(h, y)
    assert mx.all(mx.isfinite(h)).item() and mx.all(mx.isfinite(y)).item()
    # Compare both routed and shared slots of h and y against a CPU reference.
    with mx.stream(mx.cpu):
        z = mx.zeros((1,), dtype=mx.uint8)
        g_f = kq.dequantize(gw, z, "nvfp4", dtype=mx.float32) * gs[:, :, None]
        u_f = kq.dequantize(uw, z, "nvfp4", dtype=mx.float32) * us[:, :, None]
        d_f = kq.dequantize(dw, z, "nvfp4", dtype=mx.float32) * ds[:, :, None]
        xf = x.astype(mx.float32)
        sgf, suf, sdf = (
            sg.astype(mx.float32),
            su.astype(mx.float32),
            sd.astype(mx.float32),
        )
        idx_np, sc_np = np.array(idx), np.array(sc)
        h_rows, y_rows = [], []
        for t in range(x.shape[0]):
            slots = []
            for s in range(R):
                e = int(idx_np[t, s])
                g = xf[t] @ g_f[e].T
                u = xf[t] @ u_f[e].T
                slots.append(_act_ref(g, u, "silu"))
            g = xf[t] @ sgf.T
            u = xf[t] @ suf.T
            slots.append(_act_ref(g, u, "silu"))
            ht = mx.stack(slots, axis=0)
            h_rows.append(ht)
            hq = ht.astype(x.dtype).astype(mx.float32)
            acc = mx.zeros((K,), dtype=mx.float32)
            for s in range(R):
                e = int(idx_np[t, s])
                acc = acc + float(sc_np[t, s]) * (hq[s] @ d_f[e].T)
            acc = acc + float(sc_np[t, R]) * (hq[R] @ sdf.T)
            y_rows.append(acc)
        h_ref = mx.stack(h_rows, axis=0)
        y_ref = mx.stack(y_rows, axis=0)
    mx.eval(h_ref, y_ref)
    assert _rel(h, h_ref) < 2.5e-2
    assert _rel(y, y_ref) < 2.5e-2


@pytest.mark.parametrize(
    "shexp_type,se_dtype", [("bf16", mx.bfloat16), ("f16", mx.float16)]
)
@pytest.mark.parametrize("T", [1, 4])
def test_q8_f16x_non_256_k_down_guard_and_parity(shexp_type, se_dtype, T):
    """K_down % 256 != 0 (e.g. 288) must decline q8_f16x_tuned and run the
    generic Ext path with accurate output; deleting the K % 256 == 0 guard
    fails this test."""
    rng = np.random.default_rng(707 + T)
    k_in, n_mid = 256, 288
    gw, _ = _quant_stack(rng, (E, n_mid, k_in), "q8_0")
    uw, _ = _quant_stack(rng, (E, n_mid, k_in), "q8_0")
    dw, _ = _quant_stack(rng, (E, k_in, n_mid), "q8_0")
    sg = mx.array((rng.standard_normal((n_mid, k_in)) * 0.1).astype(np.float32)).astype(
        se_dtype
    )
    su = mx.array((rng.standard_normal((n_mid, k_in)) * 0.1).astype(np.float32)).astype(
        se_dtype
    )
    sd = mx.array((rng.standard_normal((k_in, n_mid)) * 0.1).astype(np.float32)).astype(
        se_dtype
    )
    x = mx.array((rng.standard_normal((T, k_in)) * 0.2).astype(np.float32)).astype(
        se_dtype
    )
    idx = mx.array(rng.integers(0, E, size=(T, R)).astype(np.uint32))
    sc = mx.array(rng.uniform(0.1, 0.9, size=(T, R + 1)).astype(np.float32))
    mx.eval(sg, su, sd, x, idx, sc)

    h = kq.moe_glu_gather_shexp_kq(
        x, gw, uw, sg, su, "q8_0", idx, shexp_kquant_type=shexp_type
    )
    y = kq.gather_qmv_mix_kq(h, dw, sd, "q8_0", idx, sc, shexp_kquant_type=shexp_type)
    with mx.stream(mx.cpu):
        z = mx.zeros((1,), dtype=mx.uint8)
        g_f = kq.dequantize(gw, z, "q8_0", dtype=mx.float32)
        u_f = kq.dequantize(uw, z, "q8_0", dtype=mx.float32)
        d_f = kq.dequantize(dw, z, "q8_0", dtype=mx.float32)
        xf = x.astype(mx.float32)
        sgf, suf, sdf = (
            sg.astype(mx.float32),
            su.astype(mx.float32),
            sd.astype(mx.float32),
        )
        idx_np, sc_np = np.array(idx), np.array(sc)
        h_rows, y_rows = [], []
        for t in range(T):
            slots = []
            for s in range(R):
                e = int(idx_np[t, s])
                slots.append(_act_ref(xf[t] @ g_f[e].T, xf[t] @ u_f[e].T, "silu"))
            slots.append(_act_ref(xf[t] @ sgf.T, xf[t] @ suf.T, "silu"))
            ht = mx.stack(slots, axis=0)
            h_rows.append(ht)
            hq = ht.astype(x.dtype).astype(mx.float32)
            acc = mx.zeros((k_in,), dtype=mx.float32)
            for s in range(R):
                e = int(idx_np[t, s])
                acc = acc + float(sc_np[t, s]) * (hq[s] @ d_f[e].T)
            acc = acc + float(sc_np[t, R]) * (hq[R] @ sdf.T)
            y_rows.append(acc)
        h_ref = mx.stack(h_rows, axis=0)
        y_ref = mx.stack(y_rows, axis=0)
    mx.eval(h, y, h_ref, y_ref)
    assert _rel(h, h_ref) < 2e-2
    assert _rel(y, y_ref) < 2e-2


_CHILD = r"""
import mlx.core as mx
import numpy as np
import mlx_kquant as kq

E, K, N, R = 8, 512, 256, 4
rng = np.random.default_rng(404)
def q(shape):
    w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
    wq, sc = kq.quantize(w, "q8_0")
    wf = kq.dequantize(wq, sc, "q8_0", dtype=mx.float32)
    mx.eval(wq, wf)
    return wq, wf
def bf(shape, scale=0.1):
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(
        mx.bfloat16
    )
def rel(a, b):
    af = np.array(a.astype(mx.float32))
    bf_ = np.array(b.astype(mx.float32))
    return float(np.linalg.norm(af - bf_) / max(np.linalg.norm(bf_), 1e-6))

gw, gwf = q((E, N, K))
uw, uwf = q((E, N, K))
dw, dwf = q((E, K, N))
sg, su, sd = bf((N, K)), bf((N, K)), bf((K, N))
mx.eval(sg, su, sd)
sgf, suf, sdf = sg.astype(mx.float32), su.astype(mx.float32), sd.astype(mx.float32)
for T in (1, 4, 8):
    x = bf((T, K), 0.2)
    idx = mx.array(np.array([[2, 1, 3, 4]] * T, dtype=np.uint32))
    sc = mx.array(rng.uniform(0.1, 0.9, size=(T, R + 1)).astype(np.float32))
    mx.eval(x, idx, sc)
    h = kq.moe_glu_gather_shexp_kq(
        x, gw, uw, sg, su, "q8_0", idx, shexp_kquant_type="bf16"
    )
    y = kq.gather_qmv_mix_kq(h, dw, sd, "q8_0", idx, sc, shexp_kquant_type="bf16")
    xf = x.astype(mx.float32)
    h_rows = []
    y_rows = []
    for t in range(T):
        xt = xf[t]
        hr = []
        yr = mx.zeros((K,), dtype=mx.float32)
        for s in range(R):
            e = int(idx[t, s].item())
            g = gwf[e] @ xt
            u = uwf[e] @ xt
            act = (g / (1.0 + mx.exp(-g))) * u
            hr.append(act)
            yr = yr + sc[t, s] * (dwf[e] @ act)
        gs = sgf @ xt
        us = suf @ xt
        sh = (gs / (1.0 + mx.exp(-gs))) * us
        hr.append(sh)
        yr = yr + sc[t, R] * (sdf @ sh)
        h_rows.append(mx.stack(hr))
        y_rows.append(yr)
    h_ref = mx.stack(h_rows)
    y_ref = mx.stack(y_rows)
    mx.eval(h, y, h_ref, y_ref)
    assert mx.all(mx.isfinite(h)).item() and mx.all(mx.isfinite(y)).item()
    assert rel(h, h_ref) < 2e-2, (T, rel(h, h_ref))
    assert rel(y, y_ref) < 2e-2, (T, rel(y, y_ref))
print("CHILD_OK")
"""


@pytest.mark.parametrize(
    "env",
    [
        {"KQ_MOE_NX": "8"},
        {"KQ_MOE_NX": "16"},
        {"KQ_MOE_MIX_FORM": "loop"},
        {"KQ_MOE_MIX_FORM": "sp"},
        {"KQ_MOE_MIX_FORM": "dd"},
        {"KQ_MOE_SX_SPLIT": "1"},
        {"KQ_MOE_SX_SPLIT": "2"},
        {"KQ_GATHER_FINE": "0"},
        {"KQ_MOE_GROUP": "1", "KQ_MOE_GROUP_MIN_T": "2", "KQ_MOE_GROUP_MIX_M": "2,4"},
        {"KQ_MOE_SHEXP_DENSE": "1", "KQ_MOE_TILE": "1"},
    ],
)
def test_shexp_float_dispatch_forms(env):
    r = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=True,
    )
    assert "CHILD_OK" in r.stdout


def test_shexp_float_nx32_raises():
    """bf16/f16 shared-expert kernels stop at NX=16; forcing KQ_MOE_NX=32
    raises naming the setting and the kernel."""
    r = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        env={**os.environ, "KQ_MOE_NX": "32", "KQ_MOE_GROUP_MIX_M": "none"},
    )
    assert r.returncode != 0
    assert "KQ_MOE_NX=32" in r.stderr and "_sx_bf16_" in r.stderr


def test_shexp_float_host_guards():
    rng = np.random.default_rng(505)
    gw, _ = _quant_stack(rng, (E, N, K), "q8_0")
    uw, _ = _quant_stack(rng, (E, N, K), "q8_0")
    dw, _ = _quant_stack(rng, (E, K, N), "q8_0")
    sg = mx.zeros((N, K), dtype=mx.bfloat16)
    su = mx.zeros((N, K), dtype=mx.bfloat16)
    sd = mx.zeros((K, N), dtype=mx.bfloat16)
    x = mx.zeros((1, K), dtype=mx.bfloat16)
    h = mx.zeros((1, R + 1, N), dtype=mx.bfloat16)
    idx = mx.zeros((1, R), dtype=mx.uint32)
    sc = mx.ones((1, R + 1), dtype=mx.float32)
    mx.eval(sg, su, sd, x, h, idx, sc)

    # Zero K/N rejected cleanly without division by zero
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            mx.zeros((1, 0), dtype=mx.bfloat16),
            mx.zeros((E, N, 0), dtype=mx.uint8),
            mx.zeros((E, N, 0), dtype=mx.uint8),
            mx.zeros((N, 0), dtype=mx.bfloat16),
            mx.zeros((N, 0), dtype=mx.bfloat16),
            "q8_0",
            idx,
            shexp_kquant_type="bf16",
        )
    with pytest.raises(ValueError):
        kq.gather_qmv_mix_kq(
            mx.zeros((1, R + 1, 0), dtype=mx.bfloat16),
            mx.zeros((E, K, 0), dtype=mx.uint8),
            mx.zeros((K, 0), dtype=mx.bfloat16),
            "q8_0",
            idx,
            sc,
            shexp_kquant_type="bf16",
        )
    # Wrong dtype for "bf16" / "f16"
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            x, gw, uw, sg.astype(mx.float16), su, "q8_0", idx, shexp_kquant_type="bf16"
        )
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            x,
            gw,
            uw,
            sg.astype(mx.float32),
            su.astype(mx.float32),
            "q8_0",
            idx,
            shexp_kquant_type="bf16",
        )
    with pytest.raises(ValueError):
        kq.gather_qmv_mix_kq(
            h, dw, sd.astype(mx.float16), "q8_0", idx, sc, shexp_kquant_type="bf16"
        )
    # Mixed bf16/f16 gate and up rejected
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            x,
            gw,
            uw,
            sg,
            su.astype(mx.float16),
            "q8_0",
            idx,
            shexp_kquant_type="bf16",
            shexp_up_kquant_type="f16",
        )
    # Wrong shape
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            x,
            gw,
            uw,
            mx.zeros((N, K - 32), dtype=mx.bfloat16),
            su,
            "q8_0",
            idx,
            shexp_kquant_type="bf16",
        )
    with pytest.raises(ValueError):
        kq.gather_qmv_mix_kq(
            h,
            dw,
            mx.zeros((K, N - 32), dtype=mx.bfloat16),
            "q8_0",
            idx,
            sc,
            shexp_kquant_type="bf16",
        )
    # Non-contiguous weight: both evaluated (build-time) and lazy (eval-time)
    for eager in (True, False):
        sg_t = (mx.zeros((K, N), dtype=mx.bfloat16) + 0.0).T
        sd_t = (mx.zeros((N, K), dtype=mx.bfloat16) + 0.0).T
        if eager:
            mx.eval(sg_t, sd_t)
        with pytest.raises(ValueError):
            mx.eval(
                kq.moe_glu_gather_shexp_kq(
                    x, gw, uw, sg_t, su, "q8_0", idx, shexp_kquant_type="bf16"
                )
            )
        with pytest.raises(ValueError):
            mx.eval(
                kq.gather_qmv_mix_kq(
                    h, dw, sd_t, "q8_0", idx, sc, shexp_kquant_type="bf16"
                )
            )
    # Misaligned base offset (2 bytes off 8-byte alignment for ushort4 loads):
    # both lazy and evaluated views.
    for eager in (False, True):
        pad = mx.zeros((N * K + 1,), dtype=mx.bfloat16)
        pad_d = mx.zeros((K * N + 1,), dtype=mx.bfloat16)
        mx.eval(pad, pad_d)
        misaligned = pad[1:].reshape(N, K)
        misaligned_d = pad_d[1:].reshape(K, N)
        if eager:
            mx.eval(misaligned, misaligned_d)
        with pytest.raises(ValueError):
            mx.eval(
                kq.moe_glu_gather_shexp_kq(
                    x, gw, uw, misaligned, su, "q8_0", idx, shexp_kquant_type="bf16"
                )
            )
        with pytest.raises(ValueError):
            mx.eval(
                kq.gather_qmv_mix_kq(
                    h, dw, misaligned_d, "q8_0", idx, sc, shexp_kquant_type="bf16"
                )
            )
    # shexp output scales rejected for bf16/f16
    s1 = mx.ones((1,), dtype=mx.float32)
    with pytest.raises(ValueError):
        kq.moe_glu_gather_shexp_kq(
            x,
            gw,
            uw,
            sg,
            su,
            "q8_0",
            idx,
            shexp_kquant_type="bf16",
            shexp_gate_scale=s1,
            shexp_up_scale=s1,
        )
    with pytest.raises(ValueError):
        kq.gather_qmv_mix_kq(
            h, dw, sd, "q8_0", idx, sc, shexp_kquant_type="bf16", shexp_scale=s1
        )

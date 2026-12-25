#!/usr/bin/env python3
"""Fused MoE gather validation across the full codec matrix.

For every codec with fused MoE kernels, builds E expert stacks (K-quants from
tests/fixtures/<codec>_moe.npz, flat codecs synthesized via
gguf.quants.quantize, IQ codecs as structurally-valid random wire) and checks
each fused op against an independent f32 reference computed from
gguf.quants.dequantize:

    moe_glu_gather_kq        act(x @ G_e.T) * (x @ U_e.T)
    gather_qmv_kq            h_s @ D_e.T
    moe_glu_gather_shexp_kq  routed slots + shared-expert slot (last)
    gather_qmv_mix_kq        sum_s score_s * (h_s @ D_e.T)
    gather_qmv_mix_ns_kq     same, no shared expert (all S slots routed)
    moe_router_topk          f32 softmax + top-k + norm + shared-gate sigmoid
                             (+ shared_gate=False / per_expert_scale arms)

The q8_0 row also runs at K=352 (K % 256 != 0) to cover the generic-uniform
q8_0_ext dispatch stem (gemma-4-a4b down-proj geometry class).

The fp4 wire codecs (mxfp4/nvfp4) additionally run the biased swiglu_clamp
arms (gpt-oss expert shape); mxfp4 cross-checks them against the packed-layout
kernels on deinterleaved weights.

Mixed-codec shared experts (the UD-style upcast) are covered by pairing every
expert codec with a q8_0 shexp, plus the q8_0-experts/q6_k-shexp reverse.

The kernels are Metal-only (eval_cpu throws), so the module is skipped under
KQUANT_FORCE_CPU.

Usage: test_moe_glu.py [--codecs q4_k,q8_0,...]
"""

from __future__ import annotations

import argparse
import os
import sys

import mlx.core as mx
import numpy as np
import pytest
from kqref import GT, is_synth, mxfp4_deinterleave, quants, synth_wire

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="fused MoE gathers are Metal-only kernels; no CPU path.",
)

# codec -> (gguf type, weights_per_block, bytes_per_block, is_kquant)
CODECS = {
    "q4_0": (GT.Q4_0, 32, 18, False),
    "q4_1": (GT.Q4_1, 32, 20, False),
    "q5_0": (GT.Q5_0, 32, 22, False),
    "q5_1": (GT.Q5_1, 32, 24, False),
    "q8_0": (GT.Q8_0, 32, 34, False),
    "q2_k": (GT.Q2_K, 256, 84, True),
    "q3_k": (GT.Q3_K, 256, 110, True),
    "q4_k": (GT.Q4_K, 256, 144, True),
    "q5_k": (GT.Q5_K, 256, 176, True),
    "q6_k": (GT.Q6_K, 256, 210, True),
    "iq4_nl": (GT.IQ4_NL, 32, 18, False),
    "iq4_xs": (GT.IQ4_XS, 256, 136, False),
    "iq3_s": (GT.IQ3_S, 256, 110, False),
    "iq3_xxs": (GT.IQ3_XXS, 256, 98, False),
    "iq2_xxs": (GT.IQ2_XXS, 256, 66, False),
    "iq2_xs": (GT.IQ2_XS, 256, 74, False),
    "iq2_s": (GT.IQ2_S, 256, 82, False),
    "iq1_s": (GT.IQ1_S, 256, 50, False),
    "iq1_m": (GT.IQ1_M, 256, 56, False),
    "stq1_0": (GT.STQ1_0, 256, 42, False),
    "pq2_0": (GT.PQ2_0, 128, 34, False),
    "q2_0": (GT.Q2_0, 64, 18, False),
    "ptq1_0": (GT.PTQ1_0, 128, 28, False),
    "mxfp4": (GT.MXFP4, 32, 17, False),
    "nvfp4": (GT.NVFP4, 64, 36, False),
}

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
E, N, K = 4, 128, 512  # matches the committed *_moe.npz fixtures
T, R = 3, 2  # tokens, routed slots (S = R + 1 with the shared expert)
REL_BOUND = 2e-3  # dequant is bit-exact; residual is f32 reorder + f16 x


def _synth_wire(rng, codec, bpb, n_blocks):
    # Keep the scales small: random scale/grid bits already reach the codec's
    # max magnitude, and the GLU product act(g) * u must stay inside f16 range
    # (iq4_xs random wire hits |w| ~ 80 at d = 0.02).
    return synth_wire(
        rng, codec, bpb, n_blocks, d_range=(0.004, 0.01), nvfp4_scales=(0x08, 0x19)
    )


def _wire_and_ref(codec, seed=11, k=K):
    """Return (wire uint8[E, N, packed], ref float32[E, N, k]) or (None, None)
    when a K-quant fixture is missing. k only varies for synthesized codecs."""
    gtype, wpb, bpb, is_kq = CODECS[codec]
    if is_synth(codec):
        rng = np.random.default_rng(seed)
        wires = [
            _synth_wire(rng, codec, bpb, N * (k // wpb)).reshape(N, (k // wpb) * bpb)
            for _ in range(E)
        ]
        refs = [quants.dequantize(np.ascontiguousarray(w), gtype) for w in wires]
        return np.stack(wires, 0), np.stack(refs, 0).astype(np.float32)
    if is_kq:
        path = os.path.join(FIX, f"{codec}_moe.npz")
        if not os.path.exists(path):
            return None, None
        z = np.load(path)
        wire = z["wire"].astype(np.uint8)
        refs = [
            quants.dequantize(np.ascontiguousarray(wire[e]), gtype)
            for e in range(wire.shape[0])
        ]
        return wire, np.stack(refs, 0).astype(np.float32)
    rng = np.random.default_rng(seed)
    wires, refs = [], []
    for _ in range(E):
        we = rng.standard_normal((N, k)).astype(np.float32) * 0.1
        wq = quants.quantize(we, gtype).astype(np.uint8)
        wires.append(wq)
        refs.append(quants.dequantize(np.ascontiguousarray(wq), gtype))
    return np.stack(wires, 0), np.stack(refs, 0).astype(np.float32)


def _act_np(g, act):
    if act == "gelu":
        return 0.5 * g * (1.0 + np.tanh(0.7978845608028654 * (g + 0.044715 * g**3)))
    with np.errstate(over="ignore"):  # exp(-g) -> inf for very negative g is fine
        return g / (1.0 + np.exp(-g))


def _glu_np(g, u, act, limit=0.0, alpha=1.0):
    """GLU epilogue reference: act(g) * u. silu_limit = deepseek-v4
    LimitedSwiGLU (gate clamped from above only, up clamped both sides);
    swiglu_clamp = gpt-oss clamped SwiGLU (same clamps, sigmoid slope alpha
    and a (u + 1) linear term)."""
    if act == "swiglu_clamp":
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
        with np.errstate(over="ignore"):
            sig = 1.0 / (1.0 + np.exp(-alpha * g))
        return (g * sig) * (u + 1.0)
    if act == "silu_limit":
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
        act = "silu"
    return _act_np(g, act) * u


def _rel(got, ref):
    g = np.array(got.astype(mx.float32))
    return float(np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-6))


def _check_codec(
    codec, sx=None, act="silu", dtype=mx.float16, k=K, limit=0.0, x_scale=0.1
):
    """Run all five gather ops for one (expert codec, shexp codec) pair on
    activations of standard deviation x_scale. Returns list of (name, rel,
    ok)."""
    scodec = sx or codec
    wire, ref = _wire_and_ref(codec, k=k)
    if wire is None:
        return None
    if scodec == codec:
        swire, sref = wire, ref
    else:
        swire, sref = _wire_and_ref(scodec, seed=13, k=k)
        if swire is None:
            return None
    rng = np.random.default_rng(0)
    dw = mx.array(wire)  # full [E, N, packed] stack (gate / down / qmv)
    # shared-expert tensors: single-expert 2-D [N, packed] matrices
    sgw, suw, sdw = mx.array(swire[2]), mx.array(swire[3]), mx.array(swire[1])
    sg_ref, su_ref, sd_ref = sref[2], sref[3], sref[1]

    x_np = (rng.standard_normal((T, k)) * x_scale).astype(np.float16)
    x = mx.array(x_np).astype(dtype)
    xf = np.array(x.astype(mx.float32))  # exactly what the kernel reads
    inds_np = rng.integers(0, E, size=(T, R)).astype(np.uint32)
    inds = mx.array(inds_np)
    out = []

    # moe_glu_gather_kq: gate/up must be stacks -> reuse dw as both (gate) and
    # a second stack (up) built from the same wires reversed for asymmetry.
    up_stack_np = wire[::-1].copy()
    up_stack = mx.array(up_stack_np)
    up_ref = ref[::-1].copy()
    got = kq.moe_glu_gather_kq(x, dw, up_stack, codec, inds, act=act, limit=limit)
    mx.eval(got)
    r = np.stack(
        [
            np.stack(
                [
                    _glu_np(xf[t] @ ref[e].T, xf[t] @ up_ref[e].T, act, limit)
                    for e in inds_np[t]
                ],
                0,
            )
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got, r)
    out.append(("glu", rel, rel < REL_BOUND))

    # gather_qmv_kq
    h_np = (rng.standard_normal((T, R, k)) * x_scale).astype(np.float16)
    h = mx.array(h_np).astype(dtype)
    hf = np.array(h.astype(mx.float32))
    got = kq.gather_qmv_kq(h, dw, codec, inds)
    mx.eval(got)
    r = np.stack(
        [
            np.stack([hf[t, s] @ ref[inds_np[t, s]].T for s in range(R)], 0)
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got, r)
    out.append(("qmv", rel, rel < REL_BOUND))

    # moe_glu_gather_shexp_kq (shexp codec = scodec); silu_limit clamps the
    # shared slot too.
    got = kq.moe_glu_gather_shexp_kq(
        x,
        dw,
        up_stack,
        sgw,
        suw,
        codec,
        inds,
        act=act,
        shexp_kquant_type=("" if scodec == codec else scodec),
        limit=limit,
    )
    mx.eval(got)
    routed = np.stack(
        [
            np.stack(
                [
                    _glu_np(xf[t] @ ref[e].T, xf[t] @ up_ref[e].T, act, limit)
                    for e in inds_np[t]
                ],
                0,
            )
            for t in range(T)
        ],
        0,
    )
    shared = np.stack(
        [_glu_np(xf[t] @ sg_ref.T, xf[t] @ su_ref.T, act, limit) for t in range(T)],
        0,
    )
    r = np.concatenate([routed, shared[:, None, :]], axis=1)
    rel = _rel(got, r)
    out.append(("shexp", rel, rel < REL_BOUND))

    # gather_qmv_mix_kq (shexp codec = scodec)
    S = R + 1
    hs_np = (rng.standard_normal((T, S, k)) * x_scale).astype(np.float16)
    hs = mx.array(hs_np).astype(dtype)
    hsf = np.array(hs.astype(mx.float32))
    sc_np = rng.uniform(0.05, 0.9, size=(T, S)).astype(np.float32)
    sc = mx.array(sc_np)
    got = kq.gather_qmv_mix_kq(
        hs,
        dw,
        sdw,
        codec,
        inds,
        sc,
        shexp_kquant_type=("" if scodec == codec else scodec),
    )
    mx.eval(got)
    r = np.stack(
        [
            sum(sc_np[t, s] * (hsf[t, s] @ ref[inds_np[t, s]].T) for s in range(R))
            + sc_np[t, R] * (hsf[t, R] @ sd_ref.T)
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got, r)
    out.append(("mix", rel, rel < REL_BOUND))
    # [T, S - 1] scores: the shared slot rides at an implicit weight of 1,
    # bit-identical to passing the ones column explicitly
    sc1 = np.concatenate([sc_np[:, :R], np.ones((T, 1), np.float32)], 1)
    got_full = kq.gather_qmv_mix_kq(
        hs,
        dw,
        sdw,
        codec,
        inds,
        mx.array(sc1),
        shexp_kquant_type=("" if scodec == codec else scodec),
    )
    got_impl = kq.gather_qmv_mix_kq(
        hs,
        dw,
        sdw,
        codec,
        inds,
        mx.array(sc1[:, :R]),
        shexp_kquant_type=("" if scodec == codec else scodec),
    )
    mx.eval(got_full, got_impl)
    out.append(("mix_implicit", 0.0, mx.array_equal(got_full, got_impl).item()))

    # gather_qmv_mix_ns_kq: all S slots routed (gemma-style, no shared expert)
    inds_ns_np = rng.integers(0, E, size=(T, S)).astype(np.uint32)
    got = kq.gather_qmv_mix_ns_kq(hs, dw, codec, mx.array(inds_ns_np), sc)
    mx.eval(got)
    r = np.stack(
        [
            sum(sc_np[t, s] * (hsf[t, s] @ ref[inds_ns_np[t, s]].T) for s in range(S))
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got, r)
    out.append(("mix_ns", rel, rel < REL_BOUND))
    return out


def _check_bias(codec, dtype=mx.float16, limit=0.05, alpha=1.702):
    """Biased fused ops (gpt-oss swiglu_clamp shape): moe_glu_gather_kq with
    gate/up biases and gather_qmv_kq with bias vs the numpy reference. mxfp4
    additionally cross-checks both against the packed-layout kernels
    (moe_glu_gather / gather_qmv_bias) on deinterleaved weights. limit is
    small so the clamps engage at the test's ~0.1-scale activations."""
    wire, ref = _wire_and_ref(codec)
    rng = np.random.default_rng(7)
    gw = mx.array(wire)
    up_np = wire[::-1].copy()
    uw = mx.array(up_np)
    up_ref = ref[::-1].copy()
    gb_np = rng.uniform(-0.2, 0.2, (E, N)).astype(np.float32)
    ub_np = rng.uniform(-0.2, 0.2, (E, N)).astype(np.float32)
    db_np = rng.uniform(-0.2, 0.2, (E, N)).astype(np.float32)
    gb, ub, db = mx.array(gb_np), mx.array(ub_np), mx.array(db_np)

    x_np = (rng.standard_normal((T, K)) * 0.1).astype(np.float16)
    x = mx.array(x_np).astype(dtype)
    xf = np.array(x.astype(mx.float32))
    inds_np = rng.integers(0, E, size=(T, R)).astype(np.uint32)
    inds = mx.array(inds_np)
    out = []

    got_glu = kq.moe_glu_gather_kq(
        x,
        gw,
        uw,
        codec,
        inds,
        act="swiglu_clamp",
        limit=limit,
        gate_bias=gb,
        up_bias=ub,
        alpha=alpha,
    )
    mx.eval(got_glu)
    r = np.stack(
        [
            np.stack(
                [
                    _glu_np(
                        xf[t] @ ref[e].T + gb_np[e],
                        xf[t] @ up_ref[e].T + ub_np[e],
                        "swiglu_clamp",
                        limit,
                        alpha,
                    )
                    for e in inds_np[t]
                ],
                0,
            )
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got_glu, r)
    out.append(("glu", rel, rel < REL_BOUND))

    h_np = (rng.standard_normal((T, R, K)) * 0.1).astype(np.float16)
    h = mx.array(h_np).astype(dtype)
    hf = np.array(h.astype(mx.float32))
    got_qmv = kq.gather_qmv_kq(h, gw, codec, inds, bias=db)
    mx.eval(got_qmv)
    r = np.stack(
        [
            np.stack(
                [
                    hf[t, s] @ ref[inds_np[t, s]].T + db_np[inds_np[t, s]]
                    for s in range(R)
                ],
                0,
            )
            for t in range(T)
        ],
        0,
    )
    rel = _rel(got_qmv, r)
    out.append(("qmv", rel, rel < REL_BOUND))

    if codec == "mxfp4":
        pgw, pgs = mxfp4_deinterleave(wire)
        puw, pus = mxfp4_deinterleave(up_np)
        pg = kq.moe_glu_gather(
            x,
            mx.array(pgw),
            mx.array(pgs),
            gb,
            mx.array(puw),
            mx.array(pus),
            ub,
            inds,
            alpha,
            limit,
        )
        pd = kq.gather_qmv_bias(h, mx.array(pgw), mx.array(pgs), db, inds)
        mx.eval(pg, pd)
        rel = _rel(got_glu, np.array(pg.astype(mx.float32)))
        out.append(("xpk_glu", rel, rel < REL_BOUND))
        rel = _rel(got_qmv, np.array(pd.astype(mx.float32)))
        out.append(("xpk_qmv", rel, rel < REL_BOUND))

        sc_np = rng.uniform(0.05, 1.0, (T, R)).astype(np.float32)
        pm = kq.gather_qmv_mix_bias(
            h, mx.array(pgw), mx.array(pgs), db, inds, mx.array(sc_np)
        )
        mx.eval(pm)
        r = np.stack(
            [
                sum(
                    sc_np[t, s]
                    * (hf[t, s] @ ref[inds_np[t, s]].T + db_np[inds_np[t, s]])
                    for s in range(R)
                )
                for t in range(T)
            ],
            0,
        )
        rel = _rel(pm, r)
        out.append(("xpk_mix", rel, rel < REL_BOUND))
    return out


def _check_router():
    rng = np.random.default_rng(5)
    fails = []
    for e, r, norm in ((256, 8, True), (256, 8, False), (128, 4, True), (16, 2, True)):
        logits_np = rng.standard_normal((5, e + 1)).astype(np.float32)
        inds, sc = kq.moe_router_topk(mx.array(logits_np), r, norm)
        mx.eval(inds, sc)
        p = np.exp(logits_np[:, :e] - logits_np[:, :e].max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        top = np.argsort(-p, axis=-1, kind="stable")[:, :r]
        got_i = np.array(inds)
        for t in range(5):
            if set(got_i[t]) != set(top[t]):
                fails.append(f"E={e} R={r} t={t} indices")
                continue
            pk = p[t, got_i[t]]
            want = pk / (pk.sum() if norm else 1.0)
            if not np.allclose(np.array(sc)[t, :r], want, rtol=1e-5, atol=1e-6):
                fails.append(f"E={e} R={r} t={t} scores")
            sig = 1.0 / (1.0 + np.exp(-logits_np[t, e]))
            if abs(float(np.array(sc)[t, r]) - sig) > 1e-5:
                fails.append(f"E={e} R={r} t={t} shared gate")
    # shared_gate=False + per_expert_scale (gemma routing epilogue)
    for e, r in ((128, 8), (16, 4)):
        logits_np = rng.standard_normal((5, e)).astype(np.float32)
        pes_np = rng.uniform(0.5, 1.5, e).astype(np.float32)
        inds, sc = kq.moe_router_topk(
            mx.array(logits_np),
            r,
            True,
            shared_gate=False,
            per_expert_scale=mx.array(pes_np),
        )
        mx.eval(inds, sc)
        if sc.shape != (5, r):
            fails.append(f"E={e} R={r} no-shared scores shape {sc.shape}")
            continue
        p = np.exp(logits_np - logits_np.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        top = np.argsort(-p, axis=-1, kind="stable")[:, :r]
        got_i = np.array(inds)
        for t in range(5):
            if set(got_i[t]) != set(top[t]):
                fails.append(f"E={e} R={r} t={t} pes indices")
                continue
            pk = p[t, got_i[t]]
            want = pk / pk.sum() * pes_np[got_i[t]]
            if not np.allclose(np.array(sc)[t], want, rtol=1e-5, atol=1e-6):
                fails.append(f"E={e} R={r} t={t} pes scores")
    # sqrtsoftplus + selection bias + routed scale (deepseek-v4 routing)
    for e, r, spread in ((256, 6, 1.0), (256, 6, 30.0), (64, 4, 1.0)):
        logits_np = (rng.standard_normal((7, e)) * spread).astype(np.float32)
        # exact ties at the top-k boundary exercise the min-index tie-break
        logits_np[5, 10:20] = logits_np[5, 10]
        bias_np = rng.standard_normal(e).astype(np.float32)
        for dt in (mx.float32, mx.bfloat16):
            inds, sc = kq.moe_router_topk(
                mx.array(logits_np).astype(dt),
                r,
                True,
                shared_gate=False,
                bias=mx.array(bias_np),
                scoring="sqrtsoftplus",
                scale=1.5,
            )
            mx.eval(inds, sc)
            lf = np.array(mx.array(logits_np).astype(dt).astype(mx.float32))
            p = np.sqrt(np.logaddexp(lf, 0.0))
            top = np.argsort(-(p + bias_np), axis=-1, kind="stable")[:, :r]
            got_i = np.array(inds)
            for t in range(7):
                if set(got_i[t]) != set(top[t]):
                    # accept flips from fp32 softplus ulp noise at the
                    # boundary: biased scores must match within 3e-6
                    bk = np.sort((p + bias_np)[t, got_i[t]])
                    bw = np.sort((p + bias_np)[t, top[t]])
                    if not np.allclose(bk, bw, rtol=0, atol=3e-6):
                        fails.append(f"E={e} R={r} t={t} {dt} ssp indices")
                        continue
                pk = p[t, got_i[t]]
                want = pk / (pk.sum() + 1e-20) * 1.5
                if not np.allclose(np.array(sc)[t], want, rtol=1e-5, atol=1e-6):
                    fails.append(f"E={e} R={r} t={t} {dt} ssp scores")
        # all-negative logits: scores near 0, renorm guard must not blow up
        neg = mx.array((-np.abs(logits_np) - 50.0).astype(np.float32))
        inds, sc = kq.moe_router_topk(
            neg,
            r,
            True,
            shared_gate=False,
            bias=mx.array(bias_np),
            scoring="sqrtsoftplus",
            scale=1.5,
        )
        mx.eval(inds, sc)
        if not np.all(np.isfinite(np.array(sc))):
            fails.append(f"E={e} R={r} ssp negative-logits nonfinite scores")
    # sigmoid + selection bias + routed scale (deepseek-v3 / glm5 noaux-tc)
    for e, r, norm in ((288, 8, True), (256, 8, False), (64, 4, True)):
        logits_np = (rng.standard_normal((7, e)) * 3.0).astype(np.float32)
        logits_np[5, 10:20] = logits_np[5, 10]
        bias_np = rng.standard_normal(e).astype(np.float32)
        for dt in (mx.float32, mx.bfloat16):
            inds, sc = kq.moe_router_topk(
                mx.array(logits_np).astype(dt),
                r,
                norm,
                shared_gate=False,
                bias=mx.array(bias_np),
                scoring="sigmoid",
                scale=2.5,
            )
            mx.eval(inds, sc)
            lf = np.array(mx.array(logits_np).astype(dt).astype(mx.float32))
            p = 1.0 / (1.0 + np.exp(-lf))
            top = np.argsort(-(p + bias_np), axis=-1, kind="stable")[:, :r]
            got_i = np.array(inds)
            for t in range(7):
                if set(got_i[t]) != set(top[t]):
                    bk = np.sort((p + bias_np)[t, got_i[t]])
                    bw = np.sort((p + bias_np)[t, top[t]])
                    if not np.allclose(bk, bw, rtol=0, atol=3e-6):
                        fails.append(f"E={e} R={r} t={t} {dt} sigmoid indices")
                        continue
                pk = p[t, got_i[t]]
                want = pk / (pk.sum() + 1e-20) * 2.5 if norm else pk * 2.5
                if not np.allclose(np.array(sc)[t], want, rtol=1e-5, atol=1e-6):
                    fails.append(f"E={e} R={r} t={t} {dt} sigmoid scores")
        neg = mx.array((-np.abs(logits_np) - 50.0).astype(np.float32))
        inds, sc = kq.moe_router_topk(
            neg,
            r,
            norm,
            shared_gate=False,
            bias=mx.array(bias_np),
            scoring="sigmoid",
            scale=2.5,
        )
        mx.eval(inds, sc)
        if not np.all(np.isfinite(np.array(sc))):
            fails.append(f"E={e} R={r} sigmoid negative-logits nonfinite scores")
    # NaN rows: indices stay in range and distinct, finite rows are unaffected.
    for scoring, norm in (
        ("softmax", True),
        ("sqrtsoftplus", True),
        ("sigmoid", False),
    ):
        e, r = 64, 6
        logits_np = rng.standard_normal((4, e)).astype(np.float32)
        logits_np[1] = np.nan
        logits_np[2, : e - r + 1] = np.nan
        logits_np[3, 5] = np.inf
        inds, sc = kq.moe_router_topk(
            mx.array(logits_np), r, norm, shared_gate=False, scoring=scoring
        )
        mx.eval(inds, sc)
        got_i = np.array(inds)
        if got_i.max() >= e:
            fails.append(f"{scoring} NaN rows: index {got_i.max()} out of range")
            continue
        for t in range(4):
            if len(set(got_i[t])) != r:
                fails.append(f"{scoring} NaN rows t={t} duplicate indices {got_i[t]}")
        if set(got_i[1]) != set(range(r)):
            fails.append(f"{scoring} all-NaN row picked {got_i[1]}")
        finite = np.arange(e - r + 1, e)
        if not set(finite) <= set(got_i[2]):
            fails.append(
                f"{scoring} partial-NaN row dropped a finite expert: {got_i[2]}"
            )
        x0 = logits_np[0]
        if scoring == "softmax":
            p0 = np.exp(x0 - x0.max())
        elif scoring == "sigmoid":
            p0 = 1.0 / (1.0 + np.exp(-x0))
        else:
            p0 = np.sqrt(np.log1p(np.exp(x0)))
        top = np.argsort(-p0, kind="stable")[:r]
        if set(got_i[0]) != set(top):
            fails.append(f"{scoring} finite row beside NaN rows picked {got_i[0]}")
    return fails


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", default="")
    args = ap.parse_args(argv)
    allow = {c.strip() for c in args.codecs.split(",") if c.strip()}

    print(f"=== test_moe_glu  E={E} N={N} K={K} T={T} R={R} ===")
    print(
        f"  {'codec':<10} {'shexp':<8} {'act':<5} {'glu':>10} {'qmv':>10} "
        f"{'shexp':>10} {'mix':>10} {'mix_ns':>10} {'verdict':>8}"
    )
    fails, missing = 0, []

    def run(codec, sx=None, act="silu", dtype=mx.float16, k=K, limit=0.0):
        nonlocal fails
        res = _check_codec(codec, sx=sx, act=act, dtype=dtype, k=k, limit=limit)
        if res is None:
            missing.append(codec if sx is None else f"{codec}+{sx}")
            fails += 1
            print(f"  {codec:<10} {'MISSING fixture - run gen_fixtures.py':>50}")
            return
        bad = not all(ok for _n, _r, ok in res)
        fails += bad
        cells = " ".join(f"{r:>10.3e}" for _n, r, _ok in res)
        label = codec if k == K else f"{codec}/{k}"
        print(
            f"  {label:<10} {(sx or '-'):<8} {act:<5} {cells} "
            f"{'FAIL' if bad else 'ok':>8}"
        )

    for codec in CODECS:
        if allow and codec not in allow:
            continue
        run(codec)  # uniform, silu, f16
        if codec != "q8_0":
            run(codec, sx="q8_0")  # UD-style upcast shexp
    # q5_k upcast shexp (UD builds: iq2_xs/iq3_xxs experts, q5_k shexp)
    if not allow or "iq2_xs" in allow:
        run("iq2_xs", sx="q5_k")
        run("iq2_xs", sx="q5_k", dtype=mx.bfloat16)
    if not allow or "iq3_xxs" in allow:
        run("iq3_xxs", sx="q5_k")
    if not allow or "q6_k" in allow:
        run("q6_k", sx="q5_k")
    if not allow or "q8_0" in allow:
        run("q8_0", sx="q6_k")  # reverse mixed combo
        run("q8_0", k=352)  # K % 256 != 0 -> q8_0_ext generic-uniform stem
    if not allow or "q4_k" in allow:
        run("q4_k", act="gelu")  # gelu epilogue (gemma GeGLU)
        run("q4_k", dtype=mx.bfloat16)  # bf16 activations
    # silu_limit epilogue (deepseek-v4 LimitedSwiGLU). limit=0.05 so the
    # clamps actually engage at the test's ~0.1-scale activations. iq2_xxs +
    # q2_k are V4's expert codecs (generic Ext kernels); q6_k/q8_0 cover the
    # tuned kernels.
    if not allow or "iq2_xxs" in allow:
        run("iq2_xxs", act="silu_limit", limit=0.05)
        run("iq2_xxs", act="silu_limit", dtype=mx.bfloat16, limit=0.05)
    if not allow or "q2_k" in allow:
        run("q2_k", act="silu_limit", limit=0.05)
    # V4-Flash mixed-codec blocks: q8_0 shared expert over the low-bit stacks
    if not allow or "iq2_xxs" in allow:
        run("iq2_xxs", sx="q8_0", act="silu_limit", limit=0.05)
    if not allow or "q2_k" in allow:
        run("q2_k", sx="q8_0", act="silu_limit", dtype=mx.bfloat16, limit=0.05)
    if not allow or "q6_k" in allow:
        run("q6_k", act="silu_limit", limit=0.05)
    if not allow or "q8_0" in allow:
        run("q8_0", act="silu_limit", limit=0.05)

    # swiglu_clamp + biases (gpt-oss shape; fp4 wire codecs only). mxfp4 rows
    # include the packed-kernel cross-check columns.
    def run_bias(codec, dtype=mx.float16):
        nonlocal fails
        res = _check_bias(codec, dtype=dtype)
        bad = not all(ok for _n, _r, ok in res)
        fails += bad
        cells = " ".join(f"{n}={r:.3e}" for n, r, _ok in res)
        dt = "bf16" if dtype == mx.bfloat16 else "f16"
        print(
            f"  {codec:<10} {'bias':<8} clamp/{dt:<4} {cells} "
            f"{'FAIL' if bad else 'ok':>8}"
        )

    for codec in ("mxfp4", "nvfp4"):
        if allow and codec not in allow:
            continue
        run_bias(codec)
        run_bias(codec, dtype=mx.bfloat16)

    router_fails = _check_router()
    for f in router_fails:
        print(f"  router FAIL: {f}")
    fails += len(router_fails)
    print("  router ok" if not router_fails else "")

    if missing:
        print(f"\nMISSING fixtures (FAIL): {', '.join(missing)}")
    print(f"{'FAILURES: ' + str(fails) if fails else 'ALL OK'}")
    return 1 if fails else 0


def test_silu_limit_requires_positive_limit():
    """act='silu_limit' with limit<=0 must be rejected host-side (a zero
    limit would silently zero every expert row)."""
    x = mx.zeros((2, 256), dtype=mx.float16)
    inds = mx.zeros((2, 2), dtype=mx.uint32)
    w = mx.zeros((4, 8, 16), dtype=mx.uint8)
    with pytest.raises(ValueError, match="limit"):
        kq.moe_glu_gather_kq(x, w, w, "q8_0", inds, act="silu_limit")
    with pytest.raises(ValueError, match="limit"):
        kq.moe_glu_gather_shexp_kq(x, w, w, w[0], w[0], "q8_0", inds, act="silu_limit")


def test_swiglu_clamp_validation():
    """Host-side contract for the biased arms: swiglu_clamp needs both
    biases + limit + alpha; biases need swiglu_clamp; biased kernels are
    instantiated for the fp4 codecs only."""
    x = mx.zeros((2, 512), dtype=mx.float16)
    inds = mx.zeros((2, 2), dtype=mx.uint32)
    w = mx.zeros((4, 8, 512 // 32 * 17), dtype=mx.uint8)  # mxfp4 geometry
    b = mx.zeros((4, 8), dtype=mx.float32)
    with pytest.raises(ValueError, match="swiglu_clamp"):
        kq.moe_glu_gather_kq(
            x, w, w, "mxfp4", inds, act="swiglu_clamp", limit=7.0, alpha=1.702
        )
    with pytest.raises(ValueError, match="swiglu_clamp"):
        kq.moe_glu_gather_kq(x, w, w, "mxfp4", inds, act="silu", gate_bias=b, up_bias=b)
    wq8 = mx.zeros((4, 8, 512 // 32 * 34), dtype=mx.uint8)
    with pytest.raises(ValueError, match="mxfp4/nvfp4"):
        kq.moe_glu_gather_kq(
            x,
            wq8,
            wq8,
            "q8_0",
            inds,
            act="swiglu_clamp",
            limit=7.0,
            gate_bias=b,
            up_bias=b,
            alpha=1.702,
        )
    h = mx.zeros((2, 2, 512), dtype=mx.float16)
    with pytest.raises(ValueError, match="mxfp4/nvfp4"):
        kq.gather_qmv_kq(h, wq8, "q8_0", inds, bias=b)


def _nan_rows(got):
    return np.isnan(np.array(got.astype(mx.float32)))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["f16", "bf16"])
def test_limited_glu_passes_a_nan(dtype):
    """The limited activations clamp the gate from above and the up value
    on both sides. A NaN gate or up value gives NaN, as mx.minimum and
    mx.clip give, and never the value of a bound. A NaN in x reaches both
    values, and a NaN block scale in the up weight or a NaN up bias reaches
    the up value alone."""
    rng = np.random.default_rng(3)
    inds_np = np.array([[0, 1], [2, 3], [1, 0]], dtype=np.uint32)
    inds = mx.array(inds_np)
    x_np = (rng.standard_normal((T, K)) * 0.1).astype(np.float16)
    x = mx.array(x_np).astype(dtype)
    x_bad_np = x_np.copy()
    x_bad_np[1, 7] = np.nan
    x_bad = mx.array(x_bad_np).astype(dtype)
    row = 5

    def expect_up(e):
        # NaN where a slot routes to expert e, at output row `row`.
        want = np.zeros((T, R, N), dtype=bool)
        want[:, :, row] = inds_np == e
        return want

    # silu_limit on q8_0 wire: block 0 of up row [2, row] gets a NaN scale.
    wire, _ = _wire_and_ref("q8_0")
    up_np = wire[::-1].copy()
    up_bad = up_np.copy()
    up_bad[2, row, 0:2] = np.frombuffer(np.float16(np.nan).tobytes(), np.uint8)
    gw, uw, uwb = mx.array(wire), mx.array(up_np), mx.array(up_bad)
    for shexp in (False, True):

        def call(xx, up, shexp=shexp):
            if shexp:
                return kq.moe_glu_gather_shexp_kq(
                    xx, gw, up, gw[0], uw[0], "q8_0", inds, act="silu_limit", limit=0.05
                )[:, :R]
            return kq.moe_glu_gather_kq(
                xx, gw, up, "q8_0", inds, act="silu_limit", limit=0.05
            )

        clean = call(x, uw)
        got_x = call(x_bad, uw)
        got_w = call(x, uwb)
        mx.eval(clean, got_x, got_w)
        assert not _nan_rows(clean).any()
        nx, nw = _nan_rows(got_x), _nan_rows(got_w)
        assert nx[1].all() and not nx[[0, 2]].any(), shexp
        assert (nw == expect_up(2)).all(), shexp
        keep = mx.array(~expect_up(2))
        assert mx.array_equal(mx.where(keep, got_w, 0), mx.where(keep, clean, 0)).item()

    # swiglu_clamp with biases on mxfp4 wire, and the packed mxfp4 kernel.
    wire, _ = _wire_and_ref("mxfp4")
    up_np = wire[::-1].copy()
    gw, uw = mx.array(wire), mx.array(up_np)
    gb_np = rng.uniform(-0.2, 0.2, (E, N)).astype(np.float32)
    ub_np = rng.uniform(-0.2, 0.2, (E, N)).astype(np.float32)
    bad_np = ub_np.copy()
    bad_np[1, row] = np.nan
    gb, ub, ub_bad = mx.array(gb_np), mx.array(ub_np), mx.array(bad_np)
    pgw, pgs = (mx.array(a) for a in mxfp4_deinterleave(wire))
    puw, pus = (mx.array(a) for a in mxfp4_deinterleave(up_np))
    calls = {
        "wire": lambda xx, b: kq.moe_glu_gather_kq(
            xx,
            gw,
            uw,
            "mxfp4",
            inds,
            act="swiglu_clamp",
            limit=0.05,
            gate_bias=gb,
            up_bias=b,
            alpha=1.702,
        ),
        "packed": lambda xx, b: kq.moe_glu_gather(
            xx, pgw, pgs, gb, puw, pus, b, inds, 1.702, 0.05
        ),
    }
    for name, call in calls.items():
        clean = call(x, ub)
        got_x = call(x_bad, ub)
        got_b = call(x, ub_bad)
        mx.eval(clean, got_x, got_b)
        assert not _nan_rows(clean).any(), name
        nx, nb = _nan_rows(got_x), _nan_rows(got_b)
        assert nx[1].all() and not nx[[0, 2]].any(), name
        assert (nb == expect_up(1)).all(), name


@pytest.mark.parametrize("scoring", ["softmax", "sqrtsoftplus", "sigmoid"])
@pytest.mark.parametrize("e", [16, 64, 250, 512, 1000, 1024])
def test_router_topk_exact_order(scoring, e):
    """Slot r holds the r-th best expert: by score, the lower expert first
    on a tie, then the entries that are not candidates (NaN, -inf score) by
    expert. Logits sit 0.01 apart so the scoring keeps their order."""
    rng = np.random.default_rng(e)
    rows = []
    for _ in range(3):
        rows.append(rng.permutation(e).astype(np.float32) * 0.01 - 0.005 * e)
    tie = rows[0].copy()
    tie[rng.permutation(e)[: e // 2]] = tie.max()  # ties across threads
    rows.append(tie)
    rows.append(np.full(e, 0.25, np.float32))  # one value: 0, 1, 2, ...
    part = rows[1].copy()
    part[rng.permutation(e)[: e - 3]] = np.nan  # 3 candidates left
    rows.append(part)
    rows.append(np.full(e, np.nan, np.float32))
    lg = np.stack(rows)
    for dt in (mx.float32, mx.bfloat16):
        seen = np.array(mx.array(lg).astype(dt).astype(mx.float32))
        for r in (1, 2, 6, 10, 16):
            inds, _ = kq.moe_router_topk(
                mx.array(lg).astype(dt), r, True, shared_gate=False, scoring=scoring
            )
            got = np.array(inds)
            for t, row in enumerate(seen):
                ok = ~np.isnan(row)
                idx = np.arange(e)
                want = np.concatenate(
                    [idx[ok][np.lexsort((idx[ok], -row[ok]))], idx[~ok]]
                )[:r]
                assert got[t].tolist() == want.tolist(), (dt, r, t)


def test_router_topk_minus_inf_bias_ranks_last():
    """A -inf selection bias takes an expert out of the candidates; it is
    emitted only after every candidate, lowest expert first."""
    e, r = 64, 6
    lg = (np.arange(e, dtype=np.float32) * 0.01)[None]
    bias = np.zeros(e, np.float32)
    bias[: e - 4] = -np.inf
    inds, _ = kq.moe_router_topk(
        mx.array(lg), r, True, shared_gate=False, bias=mx.array(bias), scoring="sigmoid"
    )
    assert np.array(inds)[0].tolist() == [63, 62, 61, 60, 0, 1]


def _router_rows(e, rng, plus_inf):
    """Rows that stress the bound a row lists its top R under: the top in
    one simdgroup, ties above and across the bound, a tie block over many
    words of the bits at the bound, a rising row, one value, NaN and inf,
    and rows whose first list is long.
    Logits that differ sit 8 / e apart in [-4, 7], where the scoring keeps
    their order."""
    idx = np.arange(e)
    perm = rng.permutation(e).astype(np.float32) * (8.0 / e) - 4.0
    rows = [perm]
    top = perm.copy()
    top[(idx % 256) < 32] += 3.0  # the whole list in one simdgroup
    rows.append(top)
    rows.append(np.round(perm * 4) / 4)  # ties above the bound
    block = np.full(e, -2.0, np.float32)
    block[rng.permutation(e)[: e // 2]] = 0.5  # straddles slot R
    block[rng.permutation(e)[:3]] = [3.0, 2.0, 1.0]
    rows.append(block)
    rows.append(idx.astype(np.float32) * (8.0 / e) - 4.0)
    rows.append(np.full(e, 0.25, np.float32))
    part = perm.copy()
    part[rng.permutation(e)[: e - 7]] = np.nan
    rows.append(part)
    inf = perm.copy()
    if plus_inf:
        inf[rng.permutation(e)[:3]] = np.inf
    inf[rng.permutation(e)[:3]] = -np.inf
    rows.append(inf)
    # Experts far under the rest in one simdgroup's block, then with ties
    # above the bound, then at every 8th expert: long lists bounded again.
    dead = perm.copy()
    dead[(idx % 256) < 32] -= 30.0
    rows.append(dead)
    rows.append(np.round(dead * 2) / 2)
    stride = perm.copy()
    stride[idx % 8 == 0] -= 30.0
    rows.append(stride)
    return np.stack(rows).astype(np.float32)


@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
@pytest.mark.parametrize("e", [40, 100, 225, 250, 288, 512, 1000])
def test_router_topk_bound_order(scoring, e):
    """Exact order and the score in each slot on the bound's hard rows, at
    every row count to 8 and at 33, E not a multiple of the threadgroup,
    with and without a selection bias that takes experts out."""
    rng = np.random.default_rng(e + 7)
    kinds = _router_rows(e, rng, scoring == "sigmoid")
    bias = np.zeros(e, np.float32)
    bias[rng.permutation(e)[:5]] = -np.inf
    for T in (1, 2, 3, 4, 5, 6, 7, 8, 33):
        lg = kinds[(rng.permutation(T) + T) % len(kinds)]
        with np.errstate(all="ignore"):
            if scoring == "sigmoid":
                p = 1.0 / (1.0 + np.exp(-lg.astype(np.float64)))
            else:
                p = np.exp(lg - np.nanmax(lg, -1, keepdims=True))
        for b in (None, bias):
            kw = {} if b is None else {"bias": mx.array(b)}
            # A -inf logit scores 0, a candidate under every finite logit; a
            # NaN logit or a -inf bias is not a candidate.
            key = np.where(lg == -np.inf, -1e30, lg) + (0 if b is None else b)
            idx = np.arange(e)
            for r in (3, 5, 8, 10, 16):
                inds, sc = kq.moe_router_topk(
                    mx.array(lg), r, True, shared_gate=False, scoring=scoring, **kw
                )
                got, got_sc = np.array(inds), np.array(sc)
                for t in range(T):
                    ok = ~np.isnan(key[t]) & (key[t] != -np.inf)
                    c = idx[ok]
                    order = c[np.lexsort((c, -key[t][ok]))]
                    want = np.concatenate([order, idx[~ok]])[:r]
                    assert got[t].tolist() == want.tolist(), (T, r, t, b is None)
                    pk = p[t, want]
                    if np.isfinite(pk).all():
                        ws = pk / (pk.sum() + (1e-20 if scoring == "sigmoid" else 0))
                        np.testing.assert_allclose(got_sc[t], ws, rtol=2e-5, atol=1e-7)


_LOWBIT_SHEXP = ("iq4_xs", "iq3_s", "q6_k")


@pytest.mark.parametrize("codec", ["iq2_s", "iq2_xxs", "iq1_m"])
@pytest.mark.parametrize("sg", _LOWBIT_SHEXP)
@pytest.mark.parametrize("su", _LOWBIT_SHEXP)
def test_shexp_gate_and_up_in_two_codecs(codec, sg, su, monkeypatch):
    """moe_glu_gather_shexp_kq with the shared expert's gate and up tensors
    each in its own codec, against the f32 reference. The shared expert
    stays in the fused kernels (test_moe_shexp_dense covers the dense
    route)."""
    monkeypatch.setenv("KQ_MOE_SHEXP_DENSE", "0")
    assert kq.shexp_glu_combo_has_kernel(codec, sg, su)
    wire, ref = _wire_and_ref(codec)
    gwire, gref = _wire_and_ref(sg, seed=13)
    uwire, uref = _wire_and_ref(su, seed=17)
    if wire is None or gwire is None or uwire is None:
        pytest.skip("K-quant fixture missing")
    up_ref = ref[::-1].copy()
    dw, up_stack = mx.array(wire), mx.array(wire[::-1].copy())
    rng = np.random.default_rng(3)
    for dtype in (mx.float16, mx.bfloat16):
        for t, r in ((1, 2), (4, 3), (3, 10)):
            x = mx.array((rng.standard_normal((t, K)) * 0.1).astype(np.float16))
            x = x.astype(dtype)
            xf = np.array(x.astype(mx.float32))
            inds_np = rng.integers(0, E, size=(t, r)).astype(np.uint32)
            got = kq.moe_glu_gather_shexp_kq(
                x,
                dw,
                up_stack,
                mx.array(gwire[2]),
                mx.array(uwire[3]),
                codec,
                mx.array(inds_np),
                shexp_kquant_type=sg,
                shexp_up_kquant_type=su,
            )
            want = np.stack(
                [
                    np.stack(
                        [
                            _glu_np(xf[i] @ ref[e].T, xf[i] @ up_ref[e].T, "silu")
                            for e in inds_np[i]
                        ]
                        + [_glu_np(xf[i] @ gref[2].T, xf[i] @ uref[3].T, "silu")],
                        0,
                    )
                    for i in range(t)
                ],
                0,
            )
            assert got.shape == (t, r + 1, N)
            # round the reference as the kernel output is rounded: bf16
            # keeps 8 significant bits, which alone is near REL_BOUND
            want = np.array(mx.array(want).astype(dtype).astype(mx.float32))
            assert _rel(got, want) < REL_BOUND, (dtype, t, r)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_shexp_two_codecs_takes_x_views(dtype):
    """The split-codec shared expert reads a strided and a transposed x as
    it reads the same values in a dense array."""
    codec, sg, su = "iq2_s", "iq4_xs", "iq3_s"
    wire, _ = _wire_and_ref(codec)
    gwire, _ = _wire_and_ref(sg, seed=13)
    uwire, _ = _wire_and_ref(su, seed=17)
    if wire is None or gwire is None or uwire is None:
        pytest.skip("K-quant fixture missing")
    dw, up_stack = mx.array(wire), mx.array(wire[::-1].copy())
    rng = np.random.default_rng(5)
    t, r = 4, 3
    wide = mx.array((rng.standard_normal((t, 2 * K)) * 0.1).astype(np.float16))
    wide = wide.astype(dtype)
    inds = mx.array(rng.integers(0, E, size=(t, r)).astype(np.uint32))
    dense = mx.contiguous(wide[:, ::2])
    turned = mx.contiguous(dense.T)
    mx.eval(wide, dense, turned)

    def run(x):
        y = kq.moe_glu_gather_shexp_kq(
            x,
            dw,
            up_stack,
            mx.array(gwire[2]),
            mx.array(uwire[3]),
            codec,
            inds,
            shexp_kquant_type=sg,
            shexp_up_kquant_type=su,
        )
        mx.eval(y)
        return y

    want = run(dense)
    assert float(mx.abs(want.astype(mx.float32)).max()) > 0
    assert mx.array_equal(run(wide[:, ::2]), want).item()
    assert mx.array_equal(run(turned.T), want).item()


def test_shexp_split_codec_rejects_what_has_no_kernel():
    x = mx.zeros((1, K), dtype=mx.float16)
    inds = mx.zeros((1, 2), dtype=mx.uint32)
    wire, _ = _wire_and_ref("iq2_s")
    gwire, _ = _wire_and_ref("iq4_xs", seed=13)
    uwire, _ = _wire_and_ref("iq3_s", seed=17)
    w, sg, su = mx.array(wire), mx.array(gwire[0]), mx.array(uwire[0])
    assert not kq.shexp_glu_combo_has_kernel("q4_k", "iq4_xs", "iq3_s")
    assert not kq.shexp_glu_combo_has_kernel("iq2_s", "iq4_xs", "iq4_nl")
    with pytest.raises(ValueError, match="no fused kernel"):
        kq.moe_glu_gather_shexp_kq(
            x,
            w,
            w,
            sg,
            su,
            "iq2_s",
            inds,
            act="gelu",
            shexp_kquant_type="iq4_xs",
            shexp_up_kquant_type="iq3_s",
        )
    assert not kq.shexp_mix_combo_has_kernel("q2_0", "iq4_xs")
    h = mx.zeros((1, 3, K), dtype=mx.float16)
    dwire, _ = _wire_and_ref("q2_0")
    with pytest.raises(ValueError, match="no fused kernel"):
        kq.gather_qmv_mix_kq(
            h,
            mx.array(dwire),
            sg,
            "q2_0",
            inds,
            mx.ones((1, 3)),
            shexp_kquant_type="iq4_xs",
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("t,r", [(1, 2), (4, 3), (3, 10)])
def test_mix_q2_0_experts_with_iq4_nl_shared_expert(dtype, t, r, monkeypatch):
    """gather_qmv_mix_kq for q2_0 expert stacks with an iq4_nl shared
    expert in the fused kernels, against the f32 reference."""
    monkeypatch.setenv("KQ_MOE_SHEXP_DENSE", "0")
    assert kq.shexp_mix_combo_has_kernel("q2_0", "iq4_nl")
    wire, ref = _wire_and_ref("q2_0")
    swire, sref = _wire_and_ref("iq4_nl", seed=13)
    rng = np.random.default_rng(t * 31 + r)
    s = r + 1
    hs = mx.array((rng.standard_normal((t, s, K)) * 0.1).astype(np.float16))
    hs = hs.astype(dtype)
    hsf = np.array(hs.astype(mx.float32))
    sc_np = rng.uniform(0.05, 0.9, size=(t, s)).astype(np.float32)
    inds_np = rng.integers(0, E, size=(t, r)).astype(np.uint32)
    got = kq.gather_qmv_mix_kq(
        hs,
        mx.array(wire),
        mx.array(swire[1]),
        "q2_0",
        mx.array(inds_np),
        mx.array(sc_np),
        shexp_kquant_type="iq4_nl",
    )
    want = np.stack(
        [
            sum(sc_np[i, j] * (hsf[i, j] @ ref[inds_np[i, j]].T) for j in range(r))
            + sc_np[i, r] * (hsf[i, r] @ sref[1].T)
            for i in range(t)
        ],
        0,
    )
    want = np.array(mx.array(want).astype(dtype).astype(mx.float32))
    assert _rel(got, want) < REL_BOUND


def _lane_sums_np(x, w):
    """Reference float32 lane reduction order matching kq_moe_router_lane_*."""
    xa = np.asarray(x.astype(mx.float32), dtype=np.float32)
    wa = np.asarray(w.astype(mx.float32), dtype=np.float32)
    T, K = xa.shape
    N = wa.shape[0]
    lanes = np.zeros((T, N, 32), dtype=np.float32)
    for i in range(K // 128):
        for tn in range(4):
            c = np.arange(32) * 4 + i * 128 + tn
            lanes += xa[:, None, c] * wa[None, :, c]
    for sn in (16, 8, 4, 2, 1):
        lanes[:, :, : 32 - sn] += lanes[:, :, sn:].copy()
    return lanes[:, :, 0]


@pytest.mark.parametrize("x_dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("w_dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shared_gate", [True, False])
def test_router_matmul_topk_half_weight_lane(x_dt, w_dt, shared_gate):
    """Half-float weights take the single-dispatch lane kernel at T=1 and
    lane logits + top-k at T=2..32 with identical per-row bits matching the
    stated float32 lane reduction order."""
    rng = np.random.default_rng(101 + int(shared_gate))
    E, R, K = 128, 8, 512
    N = E + (1 if shared_gate else 0)
    w = mx.array((rng.standard_normal((N, K)) * 0.05).astype(np.float32)).astype(w_dt)
    pes = (
        mx.array(rng.uniform(0.5, 1.5, size=(E,)).astype(np.float32))
        if not shared_gate
        else None
    )
    x_all = mx.array((rng.standard_normal((32, K)) * 0.5).astype(np.float32)).astype(
        x_dt
    )
    mx.eval(w, x_all)
    if pes is not None:
        mx.eval(pes)

    # T=1 single-dispatch vs numpy lane reduction + moe_router_topk
    lg_ref = mx.array(_lane_sums_np(x_all, w))
    for T in (1, 2, 7, 16, 32):
        inds, sc = kq.moe_router_matmul_topk(
            x_all[:T],
            w,
            R,
            True,
            shared_gate=shared_gate,
            per_expert_scale=pes,
        )
        ri, rs = kq.moe_router_topk(
            lg_ref[:T],
            R,
            True,
            shared_gate=shared_gate,
            per_expert_scale=pes,
        )
        mx.eval(inds, sc, ri, rs)
        assert mx.array_equal(inds, ri).item(), (x_dt, w_dt, shared_gate, T)
        if mx.default_device().type == mx.DeviceType.gpu:
            assert mx.array_equal(sc, rs).item(), (x_dt, w_dt, shared_gate, T)
        else:
            np.testing.assert_allclose(np.array(sc), np.array(rs), rtol=1e-4, atol=1e-5)

    # Row-by-row T=1 matches batched T=32 bit-for-bit on GPU.
    if mx.default_device().type == mx.DeviceType.gpu:
        i32, s32 = kq.moe_router_matmul_topk(
            x_all, w, R, True, shared_gate=shared_gate, per_expert_scale=pes
        )
        mx.eval(i32, s32)
        for m in (0, 5, 15, 31):
            i1, s1 = kq.moe_router_matmul_topk(
                x_all[m : m + 1],
                w,
                R,
                True,
                shared_gate=shared_gate,
                per_expert_scale=pes,
            )
            mx.eval(i1, s1)
            assert mx.array_equal(i1[0], i32[m]).item()
            assert mx.array_equal(s1[0], s32[m]).item()


def test_router_matmul_topk_half_weight_guards_and_views():
    """Host guards (K%128!=0, f32 x, strided views, T=0/33) behave cleanly."""
    rng = np.random.default_rng(202)
    E, R = 64, 4
    # K not a multiple of 128 falls back to f32 matmul path.
    K_odd = 192
    x_odd = mx.array((rng.standard_normal((2, K_odd)) * 0.5).astype(np.float32)).astype(
        mx.bfloat16
    )
    w_odd = mx.array(
        (rng.standard_normal((E + 1, K_odd)) * 0.05).astype(np.float32)
    ).astype(mx.bfloat16)
    inds, sc = kq.moe_router_matmul_topk(x_odd, w_odd, R, True)
    ri, rs = kq.moe_router_matmul_topk(x_odd, w_odd.astype(mx.float32), R, True)
    mx.eval(inds, sc, ri, rs)
    assert mx.array_equal(inds, ri).item()
    np.testing.assert_allclose(np.array(sc), np.array(rs), rtol=1e-5, atol=1e-6)

    # f32 x with half-float weight falls back cleanly.
    K = 256
    xf = mx.array((rng.standard_normal((1, K)) * 0.5).astype(np.float32))
    wh = mx.array((rng.standard_normal((E + 1, K)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    inds, sc = kq.moe_router_matmul_topk(xf, wh, R, True)
    ri, rs = kq.moe_router_matmul_topk(xf, wh.astype(mx.float32), R, True)
    mx.eval(inds, sc, ri, rs)
    assert mx.array_equal(inds, ri).item()
    np.testing.assert_allclose(np.array(sc), np.array(rs), rtol=1e-5, atol=1e-6)

    # Strided non-contiguous x and w views match contiguous inputs bit-for-bit.
    wide_x = mx.array(
        (rng.standard_normal((1, 2 * K)) * 0.5).astype(np.float32)
    ).astype(mx.bfloat16)
    wide_w = mx.array(
        (rng.standard_normal((E + 1, 2 * K)) * 0.05).astype(np.float32)
    ).astype(mx.bfloat16)
    xv, wv = wide_x[:, ::2], wide_w[:, ::2]
    xc, wc = mx.contiguous(xv), mx.contiguous(wv)
    mx.eval(wide_x, wide_w, xc, wc)
    i_v, s_v = kq.moe_router_matmul_topk(xv, wv, R, True)
    i_c, s_c = kq.moe_router_matmul_topk(xc, wc, R, True)
    mx.eval(i_v, s_v, i_c, s_c)
    assert mx.array_equal(i_v, i_c).item()
    assert mx.array_equal(s_v, s_c).item()

    # T=0 and T=33 are rejected on half-weight lane; T=17 is rejected on
    # non-lane paths (float32 weight, float32 x, or K%128!=0).
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(mx.zeros((0, K), dtype=mx.bfloat16), wh, R, True)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(mx.zeros((33, K), dtype=mx.bfloat16), wh, R, True)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(
            mx.zeros((17, K), dtype=mx.bfloat16), wh.astype(mx.float32), R, True
        )
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(mx.zeros((17, K), dtype=mx.float32), wh, R, True)
    with pytest.raises(ValueError):
        kq.moe_router_matmul_topk(
            mx.zeros((17, K_odd), dtype=mx.bfloat16), w_odd, R, True
        )

    # Shapeless mx.compile supports 17..32 rows on half-float lane weights.
    compiled = mx.compile(
        lambda a: kq.moe_router_matmul_topk(a, wh, R, True), shapeless=True
    )
    for t_c in (1, 17, 24, 32):
        xc_t = mx.array(
            (rng.standard_normal((t_c, K)) * 0.5).astype(np.float32)
        ).astype(mx.bfloat16)
        ci, cs = compiled(xc_t)
        ei, es = kq.moe_router_matmul_topk(xc_t, wh, R, True)
        mx.eval(ci, cs, ei, es)
        assert mx.array_equal(ci, ei).item()
        assert mx.array_equal(cs, es).item()


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="direct graph replay requires Metal",
)
def test_router_matmul_topk_half_weight_direct_replay_cache_zero():
    """Repeated direct-replay calls under cache_limit=0 reset the arrival
    counter cleanly and keep bit-exact outputs across distinct inputs."""
    rng = np.random.default_rng(303)
    E, R, K = 256, 8, 2048
    w = mx.array((rng.standard_normal((E + 1, K)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    xs = [
        mx.array((rng.standard_normal((1, K)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        for _ in range(10)
    ]
    mx.eval(w, *xs)
    x0 = xs[0]
    i0, s0 = kq.moe_router_matmul_topk(x0, w, R, True)
    handle = kq.fuse_graph([x0], [i0, s0], direct=True)
    old_limit = mx.set_cache_limit(0)
    try:
        for a in xs:
            gi, gs = kq.fused_call(handle, [a])
            ri, rs = kq.moe_router_matmul_topk(a, w, R, True)
            mx.eval(gi, gs, ri, rs)
            assert mx.array_equal(gi, ri).item()
            assert mx.array_equal(gs, rs).item()
    finally:
        mx.set_cache_limit(old_limit)
        kq.fuse_release(handle)


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="concurrent GPU streams require Metal",
)
def test_router_matmul_topk_half_weight_concurrent_streams():
    """Eight half-weight T=1 calls in flight across two GPU streams each get
    their own counter and match eager single-stream outputs bit-for-bit."""
    rng = np.random.default_rng(404)
    E, R, K = 256, 8, 2048
    s2 = mx.new_thread_local_stream(mx.gpu)
    pairs = []
    for _ in range(8):
        x = mx.array((rng.standard_normal((1, K)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        w = mx.array(
            (rng.standard_normal((E + 1, K)) * 0.05).astype(np.float32)
        ).astype(mx.bfloat16)
        pairs.append((x, w))
    mx.eval(*[a for p in pairs for a in p])
    outs = []
    for i, (x, w) in enumerate(pairs):
        with mx.stream(s2 if i % 2 else mx.default_stream(mx.gpu)):
            outs.append(kq.moe_router_matmul_topk(x, w, R, True))
    mx.eval(outs)
    for (x, w), (gi, gs) in zip(pairs, outs, strict=True):
        ri, rs = kq.moe_router_matmul_topk(x, w, R, True)
        mx.eval(ri, rs)
        assert mx.array_equal(gi, ri).item()
        assert mx.array_equal(gs, rs).item()


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="bound_call replay and fault recovery require Metal",
)
def test_router_matmul_topk_half_weight_bound_replay_and_fault_recovery():
    """Half-weight T=1 lane router replays bit-exact under bound_call across
    multiple inputs, refuses further calls after a simulated command-buffer
    fault, and recovers cleanly with a fresh bound_session."""
    from mlx_kquant._ext import _bound_fail

    rng = np.random.default_rng(505)
    E, R, K = 256, 8, 2048
    w = mx.array((rng.standard_normal((E + 1, K)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    xs = [
        mx.array((rng.standard_normal((1, K)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        for _ in range(8)
    ]
    mx.eval(w, *xs)
    kq.env_cache(True)
    handle = None
    ses = kq.bound_session()
    try:
        i0, s0 = kq.moe_router_matmul_topk(xs[0], w, R, True)
        handle = kq.fuse_graph([xs[0]], [i0, s0], direct=True, bound=True)
        # Warm once through fused_call so the direct program learns and enters replay.
        warm = kq.fused_call(handle, [xs[0]])
        mx.eval(*warm)
        assert kq.fused_direct_info(handle).get("state") == "replay"

        for a in xs[:6]:
            gi, gs = kq.bound_call(ses, handle, [a])
            assert kq.bound_commit(ses)
            kq.bound_wait(ses)
            ri, rs = kq.moe_router_matmul_topk(a, w, R, True)
            mx.eval(gi, gs, ri, rs)
            assert mx.array_equal(gi, ri).item()
            assert mx.array_equal(gs, rs).item()

        # Simulate a GPU command-buffer fault on the session.
        kq.bound_call(ses, handle, [xs[6]])
        _bound_fail(ses, "simulated router fault")
        assert kq.bound_commit(ses)
        with pytest.raises(RuntimeError, match="simulated router fault"):
            kq.bound_wait(ses)
        with pytest.raises(RuntimeError, match="simulated router fault"):
            kq.bound_call(ses, handle, [xs[7]])

        # A fresh session recovers cleanly with zeroed arrival counter.
        ses2 = kq.bound_session()
        try:
            for a in xs[6:]:
                gi, gs = kq.bound_call(ses2, handle, [a])
                assert kq.bound_commit(ses2)
                kq.bound_wait(ses2)
                ri, rs = kq.moe_router_matmul_topk(a, w, R, True)
                mx.eval(gi, gs, ri, rs)
                assert mx.array_equal(gi, ri).item()
                assert mx.array_equal(gs, rs).item()
        finally:
            kq.bound_session_close(ses2)
    finally:
        kq.bound_session_close(ses)
        if handle is not None:
            kq.fuse_release(handle)
        kq.env_cache(False)


def test_moe_glu():
    """pytest entry: runs the full codec-matrix sweep."""
    assert main([]) == 0


if __name__ == "__main__":
    sys.exit(main())

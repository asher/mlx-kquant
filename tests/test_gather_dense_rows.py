"""Batched row-class NAX gather_qmm (kq_rows_batch, function constant 47).

Covers M in 2..16 across multiple codecs (verify_nax and _gen forms),
partial N tiles, contiguous/broadcast/strided index layouts, sliced and
misaligned weight strides, float32/mxfp4-fp16/small-K-q8_0/M=1/transpose=False
declines, nvfp4 output scale fallback, and KQ_GATHER_DENSE_ROWS=0.
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq


def _make_weights(codec: str, e: int, n: int, k: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    kw = {"imatrix": mx.ones((k,), dtype=mx.float32)} if codec.startswith("iq") else {}
    ws = []
    for _ in range(e):
        wf = (rng.standard_normal((n, k)) * 0.1).astype(np.float32)
        wq, _ = kq.quantize(mx.array(wf), codec, **kw)
        ws.append(wq)
    w = mx.stack(ws)
    mx.eval(w)
    return w


def _dequant_ref(x, w, codec, lhs, rhs):
    sc = mx.zeros((1,), dtype=mx.uint8)
    wf = mx.stack([kq.dequantize(w[e], sc, codec) for e in range(w.shape[0])])
    lhs_b, rhs_b = mx.broadcast_arrays(lhs, rhs)
    lf = np.array(lhs_b).ravel().tolist()
    rf = np.array(rhs_b).ravel().tolist()
    xr = x.reshape(-1, x.shape[-2], x.shape[-1]).astype(mx.float32)
    with mx.stream(mx.cpu):
        outs = [xr[i] @ wf[j].astype(mx.float32).T for i, j in zip(lf, rf, strict=True)]
    return mx.stack(outs).reshape(*lhs_b.shape, x.shape[-2], w.shape[-2])


def _rel_err(got, ref) -> float:
    mx.eval(got, ref)
    diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    denom = float(mx.abs(ref.astype(mx.float32)).max().item()) + 1e-6
    return diff / denom


@pytest.mark.parametrize("codec", ["q8_0", "q6_k", "q4_k", "q2_k", "iq4_xs", "q5_0"])
@pytest.mark.parametrize("M", [2, 5, 8, 9, 16, 17])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gather_dense_rows_codecs_and_widths(codec, M, dtype):
    B, N, K = 8, 128, 512
    w = _make_weights(codec, B, N, K, seed=11 + M)
    mx.random.seed(13 + M)
    x = (mx.random.normal((1, B, M, K)) * 0.5).astype(dtype)
    idx = mx.arange(B, dtype=mx.uint32).reshape(1, B)
    sc = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(x, idx)

    got = kq.gather_qmm(x, w, sc, codec, lhs_indices=idx, rhs_indices=idx)
    ref = _dequant_ref(x, w, codec, idx, idx)
    assert got.dtype == dtype
    tol = 2e-2 if (dtype == mx.bfloat16 or mx.default_device() == mx.cpu) else 5e-3
    assert _rel_err(got, ref) < tol


@pytest.mark.parametrize("N", [1, 37])
def test_gather_dense_rows_partial_n_tiles(N):
    B, M, K = 4, 5, 512
    w = _make_weights("q6_k", B, N, K, seed=21 + N)
    mx.random.seed(23 + N)
    x = (mx.random.normal((1, B, M, K)) * 0.5).astype(mx.bfloat16)
    idx = mx.arange(B, dtype=mx.uint32).reshape(1, B)
    sc = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(x, idx)
    got = kq.gather_qmm(x, w, sc, "q6_k", lhs_indices=idx, rhs_indices=idx)
    ref = _dequant_ref(x, w, "q6_k", idx, idx)
    assert _rel_err(got, ref) < 2e-2


def test_gather_dense_rows_guards_and_layouts(monkeypatch):
    sc = mx.zeros((1,), dtype=mx.uint8)
    K, N, M = 512, 96, 5
    w = _make_weights("q6_k", 6, N, K, seed=31)
    mx.random.seed(33)
    tol = 2e-2

    # 1. Broadcast lhs (shared x) and permuted rhs with repeats.
    x_shared = (mx.random.normal((1, 1, M, K)) * 0.5).astype(mx.bfloat16)
    rhs_perm = mx.array([[4, 1, 4, 0, 5, 2]], dtype=mx.uint32)
    got = kq.gather_qmm(x_shared, w, sc, "q6_k", rhs_indices=rhs_perm)
    monkeypatch.setenv("KQ_GATHER_DENSE_ROWS", "0")
    base = kq.gather_qmm(x_shared, w, sc, "q6_k", rhs_indices=rhs_perm)
    monkeypatch.delenv("KQ_GATHER_DENSE_ROWS")
    assert _rel_err(got, base) < tol

    # 2. Non-collapsible 2D broadcast indices ([2, 1] x [1, 3]) decline cleanly.
    x2 = (mx.random.normal((2, 1, M, K)) * 0.5).astype(mx.bfloat16)
    lhs_2d = mx.array([[0], [1]], dtype=mx.uint32)
    rhs_2d = mx.array([[2, 0, 4]], dtype=mx.uint32)
    got_2d = kq.gather_qmm(x2, w, sc, "q6_k", lhs_indices=lhs_2d, rhs_indices=rhs_2d)
    ref_2d = _dequant_ref(x2, w, "q6_k", lhs_2d, rhs_2d)
    assert _rel_err(got_2d, ref_2d) < tol

    # 3. Sliced non-contiguous weight view (gate slice of fused gate_up).
    w_pair = _make_weights("q4_k", 8, 2 * N, K, seed=41).reshape(8, 2, N, -1)
    w_gate = w_pair[:, 0]
    x4 = (mx.random.normal((1, 4, M, K)) * 0.5).astype(mx.bfloat16)
    idx4 = mx.array([[0, 1, 2, 3]], dtype=mx.uint32)
    rhs4 = mx.array([[7, 2, 5, 1]], dtype=mx.uint32)
    got_s = kq.gather_qmm(x4, w_gate, sc, "q4_k", lhs_indices=idx4, rhs_indices=rhs4)
    ref_s = _dequant_ref(x4, mx.contiguous(w_gate), "q4_k", idx4, rhs4)
    assert _rel_err(got_s, ref_s) < tol

    # 4. Non-row-contiguous last-two axes of x (strided rows) decline cleanly.
    idx_u = mx.arange(4, dtype=mx.uint32)
    x_strided_row = (mx.random.normal((4, M, K + 64)) * 0.5).astype(mx.bfloat16)[
        ..., :K
    ]
    got_sr = kq.gather_qmm(
        x_strided_row, w[:4], sc, "q6_k", lhs_indices=idx_u, rhs_indices=idx_u
    )
    ref_sr = _dequant_ref(mx.contiguous(x_strided_row), w[:4], "q6_k", idx_u, idx_u)
    assert _rel_err(got_sr, ref_sr) < tol

    # 5. Misaligned w_bstride: q8_0+2B passes kquant_gather base_align=2 without
    # copying and hits gather_rows_nax_impl's w_align=3 guard; q4_k+8B and q5_0+1B
    # hit base_align copy fallback.
    for codec, pad_bytes in (("q8_0", 2), ("q4_k", 8), ("q5_0", 1)):
        k_use = 1024 if codec == "q8_0" else K
        wb = _make_weights(codec, 4, N, k_use, seed=47 + pad_bytes)
        rb = int(wb.shape[-1])
        flat_n = N * rb
        buf = mx.zeros((4, flat_n + pad_bytes), dtype=mx.uint8)
        buf[:, :flat_n] = wb.reshape(4, flat_n)
        mx.eval(buf)
        w_mis = mx.as_strided(
            buf, shape=(4, N, rb), strides=(flat_n + pad_bytes, rb, 1)
        )
        xm = (mx.random.normal((4, M, k_use)) * 0.5).astype(mx.bfloat16)
        got_m = kq.gather_qmm(
            xm, w_mis, sc, codec, lhs_indices=idx_u, rhs_indices=idx_u
        )
        ref_m = _dequant_ref(xm, wb, codec, idx_u, idx_u)
        assert _rel_err(got_m, ref_m) < tol

    # 6. Multi-axis non-contiguous w and x, plus negative batch strides decline.
    w_2x2 = _make_weights("q6_k", 6, N, K, seed=53).reshape(2, 3, N, -1)[:, :2]
    x_2x2 = (mx.random.normal((1, 4, M, K)) * 0.5).astype(mx.bfloat16)
    got_mw = kq.gather_qmm(x_2x2, w_2x2, sc, "q6_k", lhs_indices=idx4, rhs_indices=idx4)
    ref_mw = _dequant_ref(
        x_2x2, mx.contiguous(w_2x2).reshape(4, N, -1), "q6_k", idx4, idx4
    )
    assert _rel_err(got_mw, ref_mw) < tol

    x_ma = (mx.random.normal((2, 3, M, K)) * 0.5).astype(mx.bfloat16)[:, :2]
    got_mx = kq.gather_qmm(x_ma, w[:4], sc, "q6_k", lhs_indices=idx4, rhs_indices=idx4)
    ref_mx = _dequant_ref(
        mx.contiguous(x_ma).reshape(4, M, K), w[:4], "q6_k", idx4, idx4
    )
    assert _rel_err(got_mx, ref_mx) < tol

    w_rev = w[:4][::-1]
    x_rev = (mx.random.normal((4, M, K)) * 0.5).astype(mx.bfloat16)[::-1]
    got_rev = kq.gather_qmm(
        x_rev, w_rev, sc, "q6_k", lhs_indices=idx_u, rhs_indices=idx_u
    )
    ref_rev = _dequant_ref(
        mx.contiguous(x_rev), mx.contiguous(w_rev), "q6_k", idx_u, idx_u
    )
    assert _rel_err(got_rev, ref_rev) < tol

    # 7. M=1, float32 x, mxfp4+float16, small-K q8_0, and transpose=False declines.
    x_m1 = (mx.random.normal((4, 1, K)) * 0.5).astype(mx.bfloat16)
    assert (
        _rel_err(
            kq.gather_qmm(
                x_m1, w[:4], sc, "q6_k", lhs_indices=idx_u, rhs_indices=idx_u
            ),
            _dequant_ref(x_m1, w[:4], "q6_k", idx_u, idx_u),
        )
        < tol
    )
    x_f32 = (mx.random.normal((4, M, K)) * 0.5).astype(mx.float32)
    assert _rel_err(
        kq.gather_qmm(x_f32, w[:4], sc, "q6_k", lhs_indices=idx_u, rhs_indices=idx_u),
        _dequant_ref(x_f32, w[:4], "q6_k", idx_u, idx_u),
    ) < (2e-2 if mx.default_device() == mx.cpu else 5e-3)
    from kqref import synth_wire

    rng_mx = np.random.default_rng(59)
    w_mxfp4 = mx.array(
        synth_wire(rng_mx, "mxfp4", 17, 4 * N * (K // 32)).reshape(4, N, (K // 32) * 17)
    )
    x_f16 = (mx.random.normal((4, M, K)) * 0.5).astype(mx.float16)
    assert (
        _rel_err(
            kq.gather_qmm(
                x_f16, w_mxfp4, sc, "mxfp4", lhs_indices=idx_u, rhs_indices=idx_u
            ),
            _dequant_ref(x_f16, w_mxfp4, "mxfp4", idx_u, idx_u),
        )
        < tol
    )
    w_q8_small = _make_weights("q8_0", 4, N, 128, seed=61)
    x_small = (mx.random.normal((4, M, 128)) * 0.5).astype(mx.bfloat16)
    assert (
        _rel_err(
            kq.gather_qmm(
                x_small, w_q8_small, sc, "q8_0", lhs_indices=idx_u, rhs_indices=idx_u
            ),
            _dequant_ref(x_small, w_q8_small, "q8_0", idx_u, idx_u),
        )
        < tol
    )
    # transpose=False: w is [E, K, N_packed] -> x @ W without transpose.
    w_nt = _make_weights("q8_0", 4, 128, 128, seed=67)
    x_nt = (mx.random.normal((4, M, 128)) * 0.5).astype(mx.bfloat16)
    got_nt = kq.gather_qmm(
        x_nt, w_nt, sc, "q8_0", lhs_indices=idx_u, rhs_indices=idx_u, transpose=False
    )
    wf_nt = mx.stack([kq.dequantize(w_nt[e], sc, "q8_0") for e in range(4)])
    with mx.stream(mx.cpu):
        ref_nt = mx.stack(
            [x_nt[i].astype(mx.float32) @ wf_nt[i].astype(mx.float32) for i in range(4)]
        )
    assert _rel_err(got_nt, ref_nt) < tol

    # 8. nvfp4 output_scale fallback.
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY

    bpb, wpb = CODEC_GEOMETRY["nvfp4"][2:]
    rng = np.random.default_rng(71)
    w_nv = mx.array(
        synth_wire(rng, "nvfp4", bpb, 4 * N * (K // wpb)).reshape(
            4, N, (K // wpb) * bpb
        )
    )
    gs_nv = mx.array(rng.uniform(0.5, 1.5, size=(4, 1)).astype(np.float32))
    x_nv = (mx.random.normal((4, M, K)) * 0.5).astype(mx.bfloat16)
    got_nv = kq.gather_qmm(
        x_nv,
        w_nv,
        sc,
        "nvfp4",
        lhs_indices=idx_u,
        rhs_indices=idx_u,
        out_scale=gs_nv,
    )
    wf_nv = mx.stack([kq.dequantize(w_nv[e], sc, "nvfp4") * gs_nv[e] for e in range(4)])
    with mx.stream(mx.cpu):
        ref_nv = mx.stack(
            [
                x_nv[i].astype(mx.float32) @ wf_nv[i].astype(mx.float32).T
                for i in range(4)
            ]
        )
    assert _rel_err(got_nv, ref_nv) < tol


def test_gather_dense_rows_dispatches_batched_kernel():
    if os.environ.get("KQUANT_FORCE_CPU") or not kq.nax_available():
        pytest.skip("NAX GPU dispatch check")
    code = (
        "import mlx.core as mx, mlx_kquant as kq\n"
        "w = mx.stack([\n"
        "    kq.quantize(mx.random.normal((128, 512)) * 0.1, 'q6_k')[0]\n"
        "    for _ in range(8)\n"
        "])\n"
        "x = mx.random.normal((1, 8, 5, 512)).astype(mx.bfloat16)\n"
        "idx = mx.arange(8, dtype=mx.uint32).reshape(1, 8)\n"
        "mx.eval(w, x, idx)\n"
        "sc = mx.zeros((1,), dtype=mx.uint8)\n"
        "y = kq.gather_qmm(x, w, sc, 'q6_k', lhs_indices=idx, rhs_indices=idx)\n"
        "mx.eval(y)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env["KQ_QMM_LOG"] = "1"
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    assert "_rows_bfloat16_t_" in r.stderr and "_bat" in r.stderr, r.stderr

    for env_key, env_val in (("KQ_GATHER_SPLITK", "1"), ("KQ_GATHER_ROWS", "0")):
        env_off = dict(env)
        env_off[env_key] = env_val
        r_off = subprocess.run(
            [sys.executable, "-c", code],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_off.returncode == 0, r_off.stderr[-4000:]
        assert "_bat" not in r_off.stderr, (env_key, r_off.stderr)


@pytest.mark.parametrize("codec", ["q8_0", "q6_k", "q4_k", "iq2_xxs"])
@pytest.mark.parametrize("B,L", [(2, 1), (4, 1), (8, 1), (3, 2), (2, 0)])
def test_multilinear_batch_fold_matches_per_batch(codec, B, L):
    from mlx_kquant.nn import KQuantMultiLinear

    nh, in_d, out_d = 4, 256, 128
    ml = KQuantMultiLinear(in_d, out_d, nh, codec)
    ml.weight = _make_weights(codec, nh, out_d, in_d, seed=83)
    mx.eval(ml.weight)

    mx.random.seed(91 + B * 7 + L)
    x = (mx.random.normal((B, nh, L, in_d)) * 0.4).astype(mx.bfloat16)
    mx.eval(x)
    got = ml(x, transpose=True)
    mx.eval(got)
    assert got.shape == (B, nh, L, out_d)
    if L > 0:
        ref = mx.concatenate(
            [ml(x[b : b + 1], transpose=True) for b in range(B)], axis=0
        )
        mx.eval(ref)
        assert _rel_err(got, ref) < 3e-2

    # Hx == 1 with transpose=False (head-shared activation broadcast across heads).
    if codec == "q8_0" and L > 0:
        ml_nt = KQuantMultiLinear(out_d, in_d, nh, codec)
        ml_nt.weight = _make_weights(codec, nh, in_d, out_d, seed=97)
        x1 = (mx.random.normal((B, 1, L, in_d)) * 0.4).astype(mx.bfloat16)
        mx.eval(ml_nt.weight, x1)
        got_nt = ml_nt(x1, transpose=False)
        ref_nt = mx.concatenate(
            [ml_nt(x1[b : b + 1], transpose=False) for b in range(B)], axis=0
        )
        mx.eval(got_nt, ref_nt)
        assert got_nt.shape == (B, nh, L, out_d)
        assert _rel_err(got_nt, ref_nt) < 3e-2
        with pytest.raises(ValueError, match="3D input"):
            ml.call_folded(x)


def test_dense_rows_multi_auto_starved_gate():
    """Auto dense_rows_multi fuses equal-nsg weights only when each underfills
    the GPU (tgs < cores), declines when filled or unequal-nsg, respects
    KQ_DENSE_ROWS_MULTI=0/1 overrides, and holds bit-exact outputs."""
    if os.environ.get("KQUANT_FORCE_CPU") or not kq.nax_available():
        pytest.skip("NAX GPU dispatch check")
    code = (
        "import os, sys, numpy as np, mlx.core as mx, mlx_kquant as kq\n"
        "mx.random.seed(5)\n"
        "K, M = 2048, 5\n"
        "x = (mx.random.normal((1, M, K)) * 0.5).astype(mx.bfloat16)\n"
        "def mk(c, n):\n"
        "    w, _ = kq.quantize(mx.random.normal((n, K)) * 0.1, c)\n"
        "    return w\n"
        "w_s1, w_s2 = mk('q8_0', 512), mk('q8_0', 512)\n"
        "w_f1, w_f2 = mk('q8_0', 2048), mk('q8_0', 2048)\n"
        "w_u1, w_u2 = mk('q8_0', 256), mk('q8_0', 1280)\n"
        "w_q6_1, w_q6_2 = mk('q6_k', 512), mk('q6_k', 512)\n"
        "mx.eval(x, w_s1, w_s2, w_f1, w_f2, w_u1, w_u2, w_q6_1, w_q6_2)\n"
        "def run(tag, ws, c, mode=None):\n"
        "    if mode is None: os.environ.pop('KQ_DENSE_ROWS_MULTI', None)\n"
        "    else: os.environ['KQ_DENSE_ROWS_MULTI'] = mode\n"
        "    sys.stderr.write(f'TAG:{tag}\\n'); sys.stderr.flush()\n"
        "    outs = kq.quantized_matmul_multi(x, ws, c)\n"
        "    mx.eval(*outs); mx.synchronize()\n"
        "    return [np.array(o.astype(mx.float32)) for o in outs]\n"
        "s_auto = run('starved_auto', [w_s1, w_s2], 'q8_0', None)\n"
        "s_off  = run('starved_off',  [w_s1, w_s2], 'q8_0', '0')\n"
        "for a, b in zip(s_auto, s_off): np.testing.assert_array_equal(a, b)\n"
        "q6_auto = run('starved_q6', [w_q6_1, w_q6_2], 'q6_k', None)\n"
        "q6_off  = run('starved_q6_off', [w_q6_1, w_q6_2], 'q6_k', '0')\n"
        "for a, b in zip(q6_auto, q6_off): np.testing.assert_array_equal(a, b)\n"
        "run('filled_auto',  [w_f1, w_f2], 'q8_0', None)\n"
        "run('filled_on',    [w_f1, w_f2], 'q8_0', '1')\n"
        "run('unequal_auto', [w_u1, w_u2], 'q8_0', None)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env["KQ_TUNE_LIVE"] = "1"
    env["KQ_QMM_LOG"] = "1"
    env["KQ_GPU_CORES"] = "50"
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    sections: dict[str, list[str]] = {}
    cur = None
    for line in r.stderr.splitlines():
        if line.startswith("TAG:"):
            cur = line[4:]
            sections[cur] = []
        elif cur is not None and "[kq qmm]" in line:
            sections[cur].append(line)
    # Starved equal-nsg (16 TGs < 50 cores) auto-fuses into 1 _multi2 dispatch.
    assert (
        len(sections["starved_auto"]) == 1 and "_multi2" in sections["starved_auto"][0]
    ), sections
    assert (
        len(sections["starved_q6"]) == 1 and "_multi2" in sections["starved_q6"][0]
    ), sections
    # Explicit =0 forces 2 separate dispatches.
    assert (
        len(sections["starved_off"]) == 2
        and "_multi2" not in sections["starved_off"][0]
    ), sections
    # Filled (64 TGs >= 50 cores) declines auto-fuse, but explicit =1 forces it.
    assert (
        len(sections["filled_auto"]) == 2
        and "_multi2" not in sections["filled_auto"][0]
    ), sections
    assert len(sections["filled_on"]) == 1 and "_multi2" in sections["filled_on"][0], (
        sections
    )
    # Unequal nsg (256 -> nsg 16 vs 1280 -> nsg 8, both < 50 cores) declines auto-fuse.
    assert (
        len(sections["unequal_auto"]) == 2
        and "_multi2" not in sections["unequal_auto"][0]
    ), sections


def test_gather_dense_rows_misaligned_w_bstride_declines():
    """q8_0 with 2-byte-padded w_bstride passes kquant_gather's 2B base_align
    without copying and must be declined by gather_rows_nax_impl's 4B w_align
    guard (no _bat dispatch), while aligned q8_0 dispatches _bat."""
    if (
        os.environ.get("KQUANT_FORCE_CPU")
        or not mx.metal.is_available()
        or not kq.nax_available()
    ):
        pytest.skip("NAX Metal GPU required")
    code = (
        "import sys, mlx.core as mx, mlx_kquant as kq\n"
        "mx.random.seed(9)\n"
        "N, K, M = 64, 1024, 4\n"
        "ws = [\n"
        "    kq.quantize(mx.random.normal((N, K)) * 0.1, 'q8_0')[0]\n"
        "    for _ in range(4)\n"
        "]\n"
        "wb = mx.stack(ws); rb = int(wb.shape[-1]); flat = N * rb\n"
        "buf = mx.zeros((4, flat + 2), dtype=mx.uint8)\n"
        "buf[:, :flat] = wb.reshape(4, flat)\n"
        "w_mis = mx.as_strided(buf, shape=(4, N, rb), strides=(flat + 2, rb, 1))\n"
        "x = (mx.random.normal((4, M, K)) * 0.5).astype(mx.bfloat16)\n"
        "sc = mx.zeros((1,), dtype=mx.uint8)\n"
        "idx = mx.arange(4, dtype=mx.uint32)\n"
        "mx.eval(wb, buf, x, sc, idx)\n"
        "sys.stderr.write('TAG:aligned\\n'); sys.stderr.flush()\n"
        "mx.eval(kq.gather_qmm(x, wb, sc, 'q8_0', lhs_indices=idx, rhs_indices=idx))\n"
        "mx.synchronize()\n"
        "sys.stderr.write('TAG:misaligned\\n'); sys.stderr.flush()\n"
        "y = kq.gather_qmm(x, w_mis, sc, 'q8_0', lhs_indices=idx, rhs_indices=idx)\n"
        "mx.eval(y)\n"
        "mx.synchronize()\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env["KQ_QMM_LOG"] = "1"
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    sections: dict[str, list[str]] = {}
    cur = None
    for line in r.stderr.splitlines():
        if line.startswith("TAG:"):
            cur = line[4:]
            sections[cur] = []
        elif cur is not None and "[kq qmm]" in line:
            sections[cur].append(line)
    assert any("_bat" in ln for ln in sections["aligned"]), sections
    assert not any("_bat" in ln for ln in sections["misaligned"]), sections

"""gdn_chunk and gdn_chunk_gates: chunked GDN (scalar per-head gated delta
rule) prefill against the token-sequential recurrence in fp32.

The Metal path needs tensor-op (NAX) hardware; under KQUANT_FORCE_CPU=1 the
op runs its CPU recurrence, which the same tests cover.
"""

import os

import mlx.core as mx
import pytest

import mlx_kquant as kq

FORCE_CPU = bool(os.environ.get("KQUANT_FORCE_CPU"))

requires_nax_or_cpu = pytest.mark.skipif(
    not FORCE_CPU and mx.metal.is_available() and not kq.nax_available(),
    reason="gdn_chunk's Metal kernel requires tensor-op (NAX) hardware.",
)

D = 128

REL_BOUND = {mx.bfloat16: 2e-2, mx.float16: 1e-2, mx.float32: 1e-4}


def _rel(a, b):
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    return float(mx.linalg.norm(af - bf) / (mx.linalg.norm(bf) + 1e-9))


def _ref(q, k, v, log_g, beta, state, tiled=True):
    """Sequential fp32 recurrence."""
    B, T, Hk, _ = k.shape
    Hv = v.shape[2]
    S = state.astype(mx.float32)
    g = mx.exp(log_g.astype(mx.float32))
    beta_f = beta.astype(mx.float32)
    outs = []
    if tiled:
        rep = Hv // Hk
        qt_all = mx.tile(q, (1, 1, rep, 1)).astype(mx.float32)
        kt_all = mx.tile(k, (1, 1, rep, 1)).astype(mx.float32)
    else:
        rep = Hv // Hk
        qt_all = mx.repeat(q, rep, axis=2).astype(mx.float32)
        kt_all = mx.repeat(k, rep, axis=2).astype(mx.float32)
    vt_all = v.astype(mx.float32)
    for t in range(T):
        qt = qt_all[:, t]
        kt = kt_all[:, t]
        vt = vt_all[:, t]
        S = S * g[:, t][:, :, None, None]
        kv = (S * kt[..., None, :]).sum(axis=-1)
        delta = (vt - kv) * beta_f[:, t][..., None]
        S = S + kt[..., None, :] * delta[..., None]
        outs.append((S * qt[..., None, :]).sum(axis=-1))
    return mx.stack(outs, axis=1), S


def _make(B, T, Hk, Hv, dtype, seed):
    key = mx.random.key(seed)
    k0, k1, k2, k3, k4, k5 = mx.random.split(key, 6)
    scale = D**-0.5
    q = (mx.random.normal((B, T, Hk, D), key=k0) * scale).astype(dtype)
    k = mx.random.normal((B, T, Hk, D), key=k1)
    k = (k / mx.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)).astype(dtype)
    v = mx.random.normal((B, T, Hv, D), key=k2).astype(dtype)
    log_g = -2.0 * mx.sigmoid(mx.random.normal((B, T, Hv), key=k3))
    beta = mx.sigmoid(mx.random.normal((B, T, Hv), key=k4))
    state = mx.random.normal((B, Hv, D, D), key=k5) * 0.1
    mx.eval(q, k, v, log_g, beta, state)
    return q, k, v, log_g, beta, state


@requires_nax_or_cpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 2),
        (1, 7, 2, 4),
        (1, 31, 1, 2),
        (1, 32, 2, 4),
        (1, 33, 2, 4),
        (2, 64, 2, 4),
        (1, 129, 2, 4),
    ],
)
def test_gdn_chunk_matches_recurrence(shape, tiled, dtype):
    B, T, Hk, Hv = shape
    q, k, v, log_g, beta, state = _make(B, T, Hk, Hv, dtype, seed=T * 7 + Hv)
    y, s_out = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=tiled)
    y_ref, s_ref = _ref(q, k, v, log_g, beta, state, tiled=tiled)
    mx.eval(y, s_out, y_ref, s_ref)
    assert y.shape == (B, T, Hv, D) and y.dtype == dtype
    assert s_out.shape == (B, Hv, D, D) and s_out.dtype == mx.float32
    assert _rel(y, y_ref) < REL_BOUND[dtype], f"{shape} y rel {_rel(y, y_ref):.3e}"
    assert _rel(s_out, s_ref) < REL_BOUND[dtype], (
        f"{shape} state rel {_rel(s_out, s_ref):.3e}"
    )


@requires_nax_or_cpu
def test_gdn_chunk_zero_state_long():
    B, T, Hk, Hv = 1, 256 if not FORCE_CPU else 64, 2, 4
    q, k, v, log_g, beta, _ = _make(B, T, Hk, Hv, mx.bfloat16, seed=19)
    state = mx.zeros((B, Hv, D, D), dtype=mx.float32)
    y, s_out = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True)
    y_ref, s_ref = _ref(q, k, v, log_g, beta, state, tiled=True)
    mx.eval(y, s_out, y_ref, s_ref)
    assert _rel(y, y_ref) < REL_BOUND[mx.bfloat16]
    assert _rel(s_out, s_ref) < REL_BOUND[mx.bfloat16]


@requires_nax_or_cpu
def test_gdn_chunk_chunking_is_transparent():
    q, k, v, log_g, beta, state = _make(1, 96, 2, 4, mx.bfloat16, seed=23)
    y_all, s_all = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True)
    ys = []
    s = state
    for c in range(3):
        sl = slice(32 * c, 32 * (c + 1))
        y_c, s = kq.gdn_chunk(
            q[:, sl], k[:, sl], v[:, sl], log_g[:, sl], beta[:, sl], s, tiled=True
        )
        ys.append(y_c)
    y_split = mx.concatenate(ys, axis=1)
    mx.eval(y_all, s_all, y_split, s)
    assert _rel(y_split, y_all) < 1e-5
    assert _rel(s, s_all) < 1e-5


@requires_nax_or_cpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize("T", [1, 31, 32, 64, 70])
def test_gdn_chunk_gates_matches_log_g_and_recurrence(dtype, tiled, T):
    B, Hk, Hv = 1, 2, 4
    q, k, v, _, _, state = _make(B, T, Hk, Hv, dtype, seed=T + 41)
    key = mx.random.key(T + 99)
    k0, k1, k2 = mx.random.split(key, 3)
    ba = (mx.random.normal((B, T, 2 * Hv), key=k0) * 1.5).astype(dtype)
    a_log = mx.random.normal((Hv,), key=k1) * 0.5 - 1.0
    dt_bias = mx.random.normal((Hv,), key=k2) * 0.5
    b_raw = ba[..., :Hv]
    a_raw = ba[..., Hv:]
    log_g = -mx.exp(a_log.astype(mx.float32)) * mx.logaddexp(
        a_raw.astype(mx.float32) + dt_bias.astype(mx.float32), 0.0
    )
    beta = mx.sigmoid(b_raw.astype(mx.float32)).astype(dtype).astype(mx.float32)
    mx.eval(ba, a_log, dt_bias, log_g, beta)

    y_g, s_g = kq.gdn_chunk_gates(q, k, v, ba, a_log, dt_bias, state, tiled=tiled)
    y_l, s_l = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=tiled)
    y_ref, s_ref = _ref(q, k, v, log_g, beta, state, tiled=tiled)
    mx.eval(y_g, s_g, y_l, s_l, y_ref, s_ref)

    assert y_g.shape == (B, T, Hv, D) and y_g.dtype == dtype
    assert s_g.shape == (B, Hv, D, D) and s_g.dtype == mx.float32
    assert _rel(y_g, y_l) < 2e-3
    assert _rel(s_g, s_l) < 2e-3
    assert _rel(y_g, y_ref) < REL_BOUND[dtype]
    assert _rel(s_g, s_ref) < REL_BOUND[dtype]


@requires_nax_or_cpu
def test_gdn_chunk_strided_and_sliced_views():
    """Fast-path alignment and contiguity guard: strided and offset slices."""
    B, T, Hk, Hv = 2, 40, 2, 4
    q_big, k_big, v_big, lg_big, b_big, s_big = _make(
        B + 1, T * 2 + 2, Hk, Hv, mx.bfloat16, seed=77
    )
    q_s = q_big[1:, 1 : 2 * T + 1 : 2]
    k_s = k_big[1:, 1 : 2 * T + 1 : 2]
    v_s = v_big[1:, 1 : 2 * T + 1 : 2]
    lg_s = lg_big[1:, 1 : 2 * T + 1 : 2]
    b_s = b_big[1:, 1 : 2 * T + 1 : 2]
    s_s = s_big[1:]
    mx.eval(q_s, k_s, v_s, lg_s, b_s, s_s)

    y_s, so_s = kq.gdn_chunk(q_s, k_s, v_s, lg_s, b_s, s_s, tiled=True)
    y_c, so_c = kq.gdn_chunk(
        mx.contiguous(q_s),
        mx.contiguous(k_s),
        mx.contiguous(v_s),
        mx.contiguous(lg_s),
        mx.contiguous(b_s),
        mx.contiguous(s_s),
        tiled=True,
    )
    mx.eval(y_s, so_s, y_c, so_c)
    assert _rel(y_s, y_c) == 0.0
    assert _rel(so_s, so_c) == 0.0


@requires_nax_or_cpu
def test_gdn_chunk_repeated_no_cache_race():
    """Repeated eager and compiled calls with cache limit 0 verify no encoder
    temporary race and cover primitive equivalence."""
    q, k, v, log_g, beta, state = _make(1, 64, 2, 4, mx.bfloat16, seed=88)
    y0, s0 = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True)
    mx.eval(y0, s0)
    compiled = mx.compile(
        lambda a, b, c, d, e, f: kq.gdn_chunk(a, b, c, d, e, f, tiled=True)
    )
    prev = mx.set_cache_limit(0)
    try:
        for _ in range(4):
            y1, s1 = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True)
            yc, sc = compiled(q, k, v, log_g, beta, state)
            mx.eval(y1, s1, yc, sc)
            assert mx.array_equal(y0, y1).item()
            assert mx.array_equal(s0, s1).item()
            assert mx.array_equal(y0, yc).item()
            assert mx.array_equal(s0, sc).item()
    finally:
        mx.set_cache_limit(prev)


def test_gdn_chunk_cpu_float32():
    """The CPU recurrence accepts float32 inputs directly."""
    q, k, v, log_g, beta, state = _make(1, 35, 2, 4, mx.float32, seed=91)
    y, s_out = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True, stream=mx.cpu)
    y_ref, s_ref = _ref(q, k, v, log_g, beta, state, tiled=True)
    mx.eval(y, s_out, y_ref, s_ref)
    assert y.dtype == mx.float32
    assert _rel(y, y_ref) < REL_BOUND[mx.float32]
    assert _rel(s_out, s_ref) < REL_BOUND[mx.float32]


def test_gdn_chunk_validation_guards():
    q, k, v, log_g, beta, state = _make(1, 32, 2, 4, mx.bfloat16, seed=3)
    ba = mx.zeros((1, 32, 8), dtype=mx.bfloat16)
    a_log = mx.zeros((4,), dtype=mx.float32)
    dt_bias = mx.zeros((4,), dtype=mx.float32)

    with pytest.raises(ValueError, match="4-D"):
        kq.gdn_chunk(q[0], k, v, log_g, beta, state)
    with pytest.raises(ValueError, match="head_dim 128"):
        kq.gdn_chunk(
            mx.zeros((1, 32, 2, 64), dtype=mx.bfloat16),
            mx.zeros((1, 32, 2, 64), dtype=mx.bfloat16),
            mx.zeros((1, 32, 4, 64), dtype=mx.bfloat16),
            log_g,
            beta,
            mx.zeros((1, 4, 64, 64), dtype=mx.float32),
        )
    with pytest.raises(ValueError, match="share one shape"):
        kq.gdn_chunk(q, k[:, :16], v, log_g, beta, state)
    with pytest.raises(ValueError, match="multiple of Hk"):
        kq.gdn_chunk(
            q,
            k,
            mx.zeros((1, 32, 3, D), dtype=mx.bfloat16),
            mx.zeros((1, 32, 3), dtype=mx.float32),
            mx.zeros((1, 32, 3), dtype=mx.float32),
            mx.zeros((1, 3, D, D), dtype=mx.float32),
        )
    with pytest.raises(ValueError, match="state must be"):
        kq.gdn_chunk(q, k, v, log_g, beta, mx.zeros((1, 2, D, D), dtype=mx.float32))
    with pytest.raises(ValueError, match="share a dtype"):
        kq.gdn_chunk(q, k.astype(mx.float16), v, log_g, beta, state)
    with pytest.raises(ValueError, match="B and T must be positive"):
        kq.gdn_chunk(
            mx.zeros((0, 32, 2, D), dtype=mx.bfloat16),
            mx.zeros((0, 32, 2, D), dtype=mx.bfloat16),
            mx.zeros((0, 32, 4, D), dtype=mx.bfloat16),
            mx.zeros((0, 32, 4), dtype=mx.float32),
            mx.zeros((0, 32, 4), dtype=mx.float32),
            mx.zeros((0, 4, D, D), dtype=mx.float32),
        )
    with pytest.raises(ValueError, match="B and T must be positive"):
        kq.gdn_chunk(
            mx.zeros((1, 0, 2, D), dtype=mx.bfloat16),
            mx.zeros((1, 0, 2, D), dtype=mx.bfloat16),
            mx.zeros((1, 0, 4, D), dtype=mx.bfloat16),
            mx.zeros((1, 0, 4), dtype=mx.float32),
            mx.zeros((1, 0, 4), dtype=mx.float32),
            state,
        )
    with pytest.raises(ValueError, match="ba must be"):
        kq.gdn_chunk_gates(
            q, k, v, mx.zeros((1, 32, 4), dtype=mx.bfloat16), a_log, dt_bias, state
        )
    with pytest.raises(ValueError, match="ba must share"):
        kq.gdn_chunk_gates(q, k, v, ba.astype(mx.float16), a_log, dt_bias, state)
    with pytest.raises(ValueError, match="a_log must be"):
        kq.gdn_chunk_gates(
            q, k, v, ba, mx.zeros((2,), dtype=mx.float32), dt_bias, state
        )
    with pytest.raises(ValueError, match="dt_bias must be"):
        kq.gdn_chunk_gates(q, k, v, ba, a_log, mx.zeros((2,), dtype=mx.float32), state)
    with pytest.raises(ValueError, match="both be provided"):
        kq.gdn_chunk_gates(q, k, v, ba, a_log, dt_bias, state, z=v)
    with pytest.raises(ValueError, match="match v"):
        kq.gdn_chunk_gates(
            q,
            k,
            v,
            ba,
            a_log,
            dt_bias,
            state,
            z=v[:, :16],
            norm_weight=mx.ones((D,), dtype=mx.bfloat16),
        )
    with pytest.raises(ValueError, match="norm_weight"):
        kq.gdn_chunk_gates(
            q,
            k,
            v,
            ba,
            a_log,
            dt_bias,
            state,
            z=v,
            norm_weight=mx.ones((64,), dtype=mx.bfloat16),
        )


@requires_nax_or_cpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dk_sg", [1, 2, 4])
def test_gdn_chunk_gates_fused_output_gate_parity(dtype, dk_sg, monkeypatch):
    """Stage-3 fused rms_norm(y, wt) * sigmoid(z) matches unfused output +
    rms_norm * sigmoid across all Stage-2 Dk-split modes (and CPU)."""
    monkeypatch.setenv("KQ_GDN_STATE_DK_SG", str(dk_sg))
    B, T, Hk, Hv = 1, 97, 2, 4
    q, k, v, _, _, state = _make(B, T, Hk, Hv, dtype, seed=41 + dk_sg)
    key = mx.random.key(77 + dk_sg)
    k0, k1, k2, k3, k4 = mx.random.split(key, 5)
    ba = mx.random.normal((B, T, 2 * Hv), key=k0).astype(dtype)
    a_log = mx.random.normal((Hv,), key=k1) * 0.5
    dt_bias = mx.random.normal((Hv,), key=k2) * 0.2
    z = mx.random.normal((B, T, Hv, D), key=k3).astype(dtype)
    wt = (mx.random.normal((D,), key=k4) * 0.5 + 1.0).astype(dtype)
    eps = 1e-6
    mx.eval(ba, a_log, dt_bias, z, wt)

    y_raw, s_raw = kq.gdn_chunk_gates(q, k, v, ba, a_log, dt_bias, state, tiled=True)
    y_fused, s_fused = kq.gdn_chunk_gates(
        q,
        k,
        v,
        ba,
        a_log,
        dt_bias,
        state,
        tiled=True,
        z=z,
        norm_weight=wt,
        norm_eps=eps,
    )
    yf = y_raw.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(yf * yf, axis=-1, keepdims=True) + eps)
    y_ref = (wt * (yf * inv).astype(dtype)) * mx.sigmoid(z)
    mx.eval(y_fused, s_fused, y_ref, s_raw)
    assert _rel(y_fused, y_ref) < REL_BOUND[dtype]
    assert _rel(s_fused, s_raw) < 1e-5


@requires_nax_or_cpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dk_sg", [1, 2, 4])
def test_gdn_chunk_fused_output_gate_parity(dtype, dk_sg, monkeypatch):
    """Non-gated gdn_chunk path also supports Stage-3 fused rms_norm * sigmoid(z)."""
    monkeypatch.setenv("KQ_GDN_STATE_DK_SG", str(dk_sg))
    B, T, Hk, Hv = 1, 71, 2, 4
    q, k, v, log_g, beta, state = _make(B, T, Hk, Hv, dtype, seed=141 + dk_sg)
    k0, k1 = mx.random.split(mx.random.key(177 + dk_sg), 2)
    z = mx.random.normal((B, T, Hv, D), key=k0).astype(dtype)
    wt = (mx.random.normal((D,), key=k1) * 0.5 + 1.0).astype(dtype)
    eps = 1e-6
    mx.eval(z, wt)

    y_raw, s_raw = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=True)
    y_fused, s_fused = kq.gdn_chunk(
        q,
        k,
        v,
        log_g,
        beta,
        state,
        tiled=True,
        z=z,
        norm_weight=wt,
        norm_eps=eps,
    )
    yf = y_raw.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(yf * yf, axis=-1, keepdims=True) + eps)
    y_ref = (wt * (yf * inv).astype(dtype)) * mx.sigmoid(z)
    mx.eval(y_fused, s_fused, y_ref, s_raw)
    assert _rel(y_fused, y_ref) < REL_BOUND[dtype]
    assert _rel(s_fused, s_raw) < 1e-5


@requires_nax_or_cpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize("dk_sg", [2, 4])
@pytest.mark.parametrize("T", [1, 31, 32, 33, 129, 260])
def test_gdn_chunk_state_dk_matches_recurrence(T, dk_sg, tiled, dtype, monkeypatch):
    """Dk-split Stage-2 (2 and 4 simdgroups/TG) matches the fp32 recurrence
    across partial and multi-chunk sequences."""
    if FORCE_CPU and T > 129:
        pytest.skip("skip long CPU recurrence")
    monkeypatch.setenv("KQ_GDN_STATE_DK_SG", str(dk_sg))
    B, Hk, Hv = 1, 2, 4
    q, k, v, log_g, beta, state = _make(B, T, Hk, Hv, dtype, seed=300 + T + dk_sg)
    y, s_out = kq.gdn_chunk(q, k, v, log_g, beta, state, tiled=tiled)
    y_ref, s_ref = _ref(q, k, v, log_g, beta, state, tiled=tiled)
    mx.eval(y, s_out, y_ref, s_ref)
    assert _rel(y, y_ref) < REL_BOUND[dtype], f"T={T} y rel {_rel(y, y_ref):.3e}"
    assert _rel(s_out, s_ref) < REL_BOUND[dtype], (
        f"T={T} s rel {_rel(s_out, s_ref):.3e}"
    )

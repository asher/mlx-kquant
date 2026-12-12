"""Tests for slot_write, gdn_decode_slotted and bound_call_chain."""

import os

import mlx.core as mx
import pytest

import mlx_kquant as kq

FORCE_CPU = bool(os.environ.get("KQUANT_FORCE_CPU"))


def _rel(a, b):
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    return float(mx.linalg.norm(af - bf) / (mx.linalg.norm(bf) + 1e-9))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.int64, mx.uint8])
@pytest.mark.parametrize("shape_tail", [(3, 64), (5,), (2, 7)])
def test_slot_write_parity_and_inplace(dtype, shape_tail):
    cap, M = 8, 3
    if dtype in (mx.float32, mx.bfloat16):
        pool = mx.random.normal((cap, *shape_tail), key=mx.random.key(1)).astype(dtype)
        x = mx.random.normal((M, *shape_tail), key=mx.random.key(2)).astype(dtype)
    else:
        pool = mx.arange(cap * int(mx.prod(mx.array(shape_tail))), dtype=dtype).reshape(
            cap, *shape_tail
        )
        x = (
            mx.arange(M * int(mx.prod(mx.array(shape_tail))), dtype=dtype).reshape(
                M, *shape_tail
            )
            + 17
        )
    slots = mx.array([5, 1, 7], dtype=mx.int32)
    mx.eval(pool, x, slots)
    orig = mx.array(pool.tolist(), dtype=dtype)
    mx.eval(orig)
    bid_before = kq.buffer_id(pool)

    out = kq.slot_write(pool, x, slots)
    mx.eval(out)

    assert kq.buffer_id(out) == bid_before
    # Check written slots match x and untouched slots match orig.
    for m, s in enumerate([5, 1, 7]):
        assert mx.array_equal(out[s], x[m]).item()
    for s in [0, 2, 3, 4, 6]:
        assert mx.array_equal(out[s], orig[s]).item()


def test_slot_write_non_contiguous_guards():
    cap = 6
    pool_full = mx.zeros((cap, 4, 16), dtype=mx.float32)
    pool_strided = pool_full[:, ::2, :]  # non-contiguous buf -> must copy safely
    x_full = mx.arange(4 * 4 * 16, dtype=mx.float32).reshape(4, 4, 16)
    x_strided = x_full[::2, ::2, :]  # [2, 2, 16], non-contiguous
    slots_strided = mx.array([4, 0, 1, 9], dtype=mx.int32)[::2]  # [4, 1]
    mx.eval(pool_strided, x_strided, slots_strided)

    out = kq.slot_write(pool_strided, x_strided, slots_strided)
    mx.eval(out)
    assert mx.array_equal(out[4], x_strided[0]).item()
    assert mx.array_equal(out[1], x_strided[1]).item()
    assert float(mx.abs(out[0]).max().item()) == 0.0

    # Non-contiguous 8-byte dtype (int64) must work on both GPU and CPU,
    # both evaluated and lazy (unscheduled views report row_contiguous=True).
    pool_i64 = mx.zeros((cap, 6), dtype=mx.int64)[:, ::2]
    x_i64 = mx.arange(4 * 6, dtype=mx.int64).reshape(4, 6)[::2, ::2] + 100
    mx.eval(pool_i64, x_i64)
    out_i64 = kq.slot_write(pool_i64, x_i64, slots_strided)
    mx.eval(out_i64)
    assert mx.array_equal(out_i64[4], x_i64[0]).item()
    assert mx.array_equal(out_i64[1], x_i64[1]).item()
    assert int(out_i64[0, 0].item()) == 0

    pool_i64_lazy = mx.zeros((cap, 6), dtype=mx.int64)[:, ::2]
    x_i64_lazy = mx.arange(4 * 6, dtype=mx.int64).reshape(4, 6)[::2, ::2] + 200
    out_i64_lazy = kq.slot_write(pool_i64_lazy, x_i64_lazy, slots_strided)
    mx.eval(out_i64_lazy, x_i64_lazy)
    assert mx.array_equal(out_i64_lazy[4], x_i64_lazy[0]).item()
    assert mx.array_equal(out_i64_lazy[1], x_i64_lazy[1]).item()
    assert int(out_i64_lazy[0, 0].item()) == 0

    # Misaligned row-contiguous buf (offset % 16 != 0) skips uint4 path safely.
    flat = mx.zeros((cap * 8 + 1,), dtype=mx.float32)
    mis_pool = flat[1:].reshape(cap, 8)
    x_mis = mx.arange(16, dtype=mx.float32).reshape(2, 8) + 3.0
    mx.eval(flat, x_mis)
    out_mis = kq.slot_write(mis_pool, x_mis, mx.array([3, 5], dtype=mx.int32))
    mx.eval(out_mis)
    assert mx.array_equal(out_mis[3], x_mis[0]).item()
    assert mx.array_equal(out_mis[5], x_mis[1]).item()

    # Empty pool (cap == 0) with M > 0 returns empty pool safely.
    empty_pool = mx.zeros((0, 8), dtype=mx.float32)
    mx.eval(empty_pool)
    out_empty = kq.slot_write(
        empty_pool, mx.ones((2, 8), dtype=mx.float32), mx.array([0, 1], dtype=mx.int32)
    )
    mx.eval(out_empty)
    assert out_empty.shape == (0, 8)

    # Self-aliasing (x shares buf's buffer): swap rows 0 and 1 without hazard.
    alias_pool = mx.arange(4 * 8, dtype=mx.float32).reshape(4, 8)
    mx.eval(alias_pool)
    row0_orig = mx.array(alias_pool[0].tolist(), dtype=mx.float32)
    row1_orig = mx.array(alias_pool[1].tolist(), dtype=mx.float32)
    mx.eval(row0_orig, row1_orig)
    out_alias = kq.slot_write(
        alias_pool, alias_pool[:2], mx.array([1, 0], dtype=mx.int32)
    )
    mx.eval(out_alias)
    assert mx.array_equal(out_alias[1], row0_orig).item()
    assert mx.array_equal(out_alias[0], row1_orig).item()

    # Self-aliasing int64 slice with non-zero offset exercises the 1-D byte copy path.
    alias_i64 = mx.arange(4 * 4, dtype=mx.int64).reshape(4, 4)
    mx.eval(alias_i64)
    r1_orig = mx.array(alias_i64[1].tolist(), dtype=mx.int64)
    r2_orig = mx.array(alias_i64[2].tolist(), dtype=mx.int64)
    mx.eval(r1_orig, r2_orig)
    out_i64_a = kq.slot_write(
        alias_i64, alias_i64[1:3], mx.array([2, 1], dtype=mx.int32)
    )
    mx.eval(out_i64_a)
    assert mx.array_equal(out_i64_a[2], r1_orig).item()
    assert mx.array_equal(out_i64_a[1], r2_orig).item()


def test_slot_write_validation():
    pool = mx.zeros((4, 8), dtype=mx.float32)
    x = mx.ones((2, 8), dtype=mx.float32)
    slots = mx.array([0, 2], dtype=mx.int32)
    with pytest.raises(ValueError, match="same rank"):
        kq.slot_write(pool, mx.ones((2, 8, 1), dtype=mx.float32), slots)
    with pytest.raises(ValueError, match="dtype"):
        kq.slot_write(pool, x.astype(mx.bfloat16), slots)
    with pytest.raises(ValueError, match="axis"):
        kq.slot_write(pool, mx.ones((2, 4), dtype=mx.float32), slots)
    with pytest.raises(ValueError, match="slots"):
        kq.slot_write(pool, x, mx.array([0], dtype=mx.int32))
    with pytest.raises(ValueError, match="slots"):
        kq.slot_write(pool, x, mx.array([0, 1], dtype=mx.int64))


def _gdn_decode_ref(
    conv_in,
    qkv,
    conv_w,
    a,
    b,
    a_log,
    dt_bias,
    state_pool,
    z,
    norm_w,
    slots,
    Hk,
    Hv,
    Dk,
    Dv,
    K_size,
    tiled,
    gate_sigmoid,
    qkvz_packed,
    norm_eps=1e-6,
):
    B = qkv.shape[0]
    key_dim = Hk * Dk
    value_dim = Hv * Dv
    conv_dim = 2 * key_dim + value_dim
    slots_l = slots.tolist()
    cs_sel = mx.stack([conv_in[s] for s in slots_l], axis=0)
    qkv_only = qkv[..., :conv_dim] if qkvz_packed else qkv
    z_use = qkv[..., conv_dim:].reshape(B, 1, Hv, Dv) if qkvz_packed else z
    ci = mx.concatenate([cs_sel, qkv_only], axis=1)  # [B, K, conv_dim]
    conv_next = ci[:, 1:, :]
    conv_val = (ci.astype(mx.float32) * conv_w[None, :, :]).sum(axis=1)
    conv_val = conv_val.astype(qkv.dtype).astype(mx.float32)
    conv_silu = conv_val * mx.sigmoid(conv_val)

    q = conv_silu[:, :key_dim].reshape(B, Hk, Dk)
    k = conv_silu[:, key_dim : 2 * key_dim].reshape(B, Hk, Dk)
    v = conv_silu[:, 2 * key_dim :].reshape(B, Hv, Dv)
    inv_sc = Dk**-0.5
    q = (inv_sc**2) * q * mx.rsqrt(mx.mean(q * q, axis=-1, keepdims=True) + 1e-6)
    k = inv_sc * k * mx.rsqrt(mx.mean(k * k, axis=-1, keepdims=True) + 1e-6)
    rep = Hv // Hk
    if tiled:
        q = mx.tile(q, (1, rep, 1))
        k = mx.tile(k, (1, rep, 1))
    else:
        q = mx.repeat(q, rep, axis=1)
        k = mx.repeat(k, rep, axis=1)

    ab = a.reshape(B, Hv).astype(mx.float32) + dt_bias[None, :]
    sp = mx.where(ab > 20.0, ab, mx.log1p(mx.exp(ab)))
    g = mx.exp(-mx.exp(a_log[None, :]) * sp)
    beta = mx.sigmoid(b.reshape(B, Hv).astype(mx.float32))

    st_sel = mx.stack([state_pool[s] for s in slots_l], axis=0).astype(mx.float32)
    st_new = st_sel * g[:, :, None, None]
    kv_mem = (st_new * k[:, :, None, :]).sum(axis=-1)
    delta = (v - kv_mem) * beta[:, :, None]
    st_new = st_new + k[:, :, None, :] * delta[:, :, :, None]
    o = (st_new * q[:, :, None, :]).sum(axis=-1)
    rms = mx.rsqrt(mx.mean(o * o, axis=-1, keepdims=True) + norm_eps)
    xn = o * rms * norm_w.astype(mx.float32)[None, None, :]
    zf = z_use.reshape(B, Hv, Dv).astype(mx.float32)
    gate = mx.sigmoid(zf) if gate_sigmoid else zf * mx.sigmoid(zf)
    y = (gate * xn).reshape(B, 1, Hv, Dv).astype(qkv.dtype)
    return y, st_new.astype(state_pool.dtype), conv_next


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize("gate_sigmoid", [True, False])
@pytest.mark.parametrize("qkvz_packed", [False, True])
@pytest.mark.parametrize("ba_fold", [0, 1, 2])
def test_gdn_decode_slotted_parity(dtype, tiled, gate_sigmoid, qkvz_packed, ba_fold):
    cap, B, Hk, Hv, Dk, Dv, K_size, XK = 8, 3, 2, 4, 128, 128, 4, 256
    conv_dim = 2 * Hk * Dk + Hv * Dv
    key = mx.random.key(100 + ba_fold * 7 + int(tiled) * 3 + int(gate_sigmoid))
    ks = mx.random.split(key, 12)
    conv_in = mx.random.normal((cap, K_size - 1, conv_dim), key=ks[0]).astype(dtype)
    conv_alt = mx.zeros_like(conv_in)
    qkv_w = conv_dim + (Hv * Dv if qkvz_packed else 0)
    qkv = mx.random.normal((B, 1, qkv_w), key=ks[1]).astype(dtype)
    conv_w = mx.random.normal((K_size, conv_dim), key=ks[2]).astype(mx.float32) * 0.2
    a_log = mx.random.normal((Hv,), key=ks[3]).astype(mx.float32) * 0.5
    dt_bias = mx.random.normal((Hv,), key=ks[4]).astype(mx.float32) * 0.2
    state_pool = (mx.random.normal((cap, Hv, Dv, Dk), key=ks[5]) * 0.1).astype(
        mx.float32
    )
    z = mx.random.normal((B, 1, Hv, Dv), key=ks[6]).astype(dtype)
    norm_w = (mx.random.normal((Dv,), key=ks[7]) * 0.3 + 1.0).astype(dtype)
    slots = mx.array([6, 1, 4], dtype=mx.int32)
    dummy = mx.zeros((1,), dtype=dtype)

    if ba_fold == 0:
        b = mx.random.normal((B, 1, Hv), key=ks[8]).astype(dtype)
        a = mx.random.normal((B, 1, Hv), key=ks[9]).astype(dtype)
        ba_in, x_in = dummy, dummy
    elif ba_fold == 1:
        ba_in = (mx.random.normal((2 * Hv, XK), key=ks[8]) * 0.1).astype(dtype)
        x_in = mx.random.normal((B, 1, XK), key=ks[9]).astype(dtype)
        ba_ref = (x_in @ ba_in.T).astype(dtype)
        b, a = ba_ref[..., :Hv], ba_ref[..., Hv:]
    else:
        ba_f = (mx.random.normal((2 * Hv, XK), key=ks[8]) * 0.1).astype(mx.float32)
        ba_in, ba_scales = kq.quantize(ba_f, "q8_0")
        x_in = mx.random.normal((B, 1, XK), key=ks[9]).astype(dtype)
        ba_dq = kq.dequantize(ba_in, ba_scales, "q8_0", dtype=mx.float32)
        ba_ref = (x_in.astype(mx.float32) @ ba_dq.T).astype(dtype)
        b, a = ba_ref[..., :Hv], ba_ref[..., Hv:]

    mx.eval(
        conv_in,
        conv_alt,
        qkv,
        conv_w,
        a,
        b,
        a_log,
        dt_bias,
        state_pool,
        z,
        norm_w,
        slots,
        ba_in,
        x_in,
    )
    state_copy = mx.array(state_pool.tolist(), dtype=mx.float32)
    mx.eval(state_copy)

    y_ref, st_ref, co_ref = _gdn_decode_ref(
        conv_in,
        qkv,
        conv_w,
        a,
        b,
        a_log,
        dt_bias,
        state_copy,
        z,
        norm_w,
        slots,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        tiled,
        gate_sigmoid,
        qkvz_packed,
    )

    st_bid = kq.buffer_id(state_pool)
    co_bid = kq.buffer_id(conv_alt)
    y, st_out, co_out = kq.gdn_decode_slotted(
        conv_in,
        conv_alt,
        qkv,
        conv_w,
        dummy if ba_fold > 0 else a,
        dummy if ba_fold > 0 else b,
        a_log,
        dt_bias,
        state_pool,
        dummy if qkvz_packed else z,
        norm_w,
        slots,
        ba_in,
        x_in,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
        tiled=tiled,
        gate_sigmoid=gate_sigmoid,
        qkvz_packed=qkvz_packed,
        ba_fold=ba_fold,
    )
    mx.eval(y, st_out, co_out, y_ref, st_ref, co_ref)

    assert kq.buffer_id(st_out) == st_bid
    assert kq.buffer_id(co_out) == co_bid
    bound = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert _rel(y, y_ref) < bound
    for m, s in enumerate([6, 1, 4]):
        assert _rel(st_out[s], st_ref[m]) < 1e-3
        assert mx.array_equal(co_out[s], co_ref[m]).item()
    # Inactive slots in state_pool remain untouched.
    for s in [0, 2, 3, 5, 7]:
        assert mx.array_equal(st_out[s], state_copy[s]).item()


@pytest.mark.skipif(
    FORCE_CPU or not mx.metal.is_available(),
    reason="bound_call_chain direct replay requires Metal GPU.",
)
def test_bound_call_chain_and_slotted_direct_replay():
    # Verify bound_call_chain executes multiple chained direct tapes in one call
    # and matches eager execution bit-for-bit.
    x0 = mx.random.normal((2, 16), key=mx.random.key(11)).astype(mx.float32)
    w1 = mx.random.normal((16, 16), key=mx.random.key(12)).astype(mx.float32)
    w2 = mx.random.normal((16, 16), key=mx.random.key(13)).astype(mx.float32)
    bias = mx.random.normal((2, 16), key=mx.random.key(14)).astype(mx.float32)
    mx.eval(x0, w1, w2, bias)

    def make_tape(w):
        xin = mx.zeros_like(x0)
        bin_ = mx.zeros_like(bias)
        y = (xin @ w) + bin_
        aux = y * 0.5
        return kq.fuse_graph([xin, bin_], [y, aux], direct=True, bound=True)

    h1 = make_tape(w1)
    h2 = make_tape(w2)
    prev_ec = kq.env_cache(True)
    try:
        # Warm 2 direct-learning evals per handle.
        for _ in range(3):
            y1, a1 = kq.fused_call(h1, [x0, bias])
            y2, a2 = kq.fused_call(h2, [y1, bias])
            mx.eval(y2, a1, a2)
        mx.synchronize()

        sid = kq.bound_session()
        try:
            done, rc, carry, extras = kq.bound_call_chain(
                sid,
                [h1, h2],
                [x0],
                [[bias], [bias]],
                [1, 1],
                [False, True],
            )
            kq.bound_commit(sid)
            kq.bound_wait(sid)
            assert done == 2 and rc == 0
            assert len(carry) == 1 and len(extras) == 2
            assert kq.bound_session_info(sid)["in_flight"] == 0
            ref1 = (x0 @ w1) + bias
            ref2 = (ref1 @ w2) + bias
            mx.eval(ref1, ref2)
            assert _rel(carry[0], ref2) < 1e-6
            assert _rel(extras[0][0], ref1 * 0.5) < 1e-6
            assert _rel(extras[1][0], ref2 * 0.5) < 1e-6

            # Pre-validation of out_carry_counts rejects before encoding/committing.
            info_before = kq.bound_session_info(sid)
            for bad_counts in ([-1, 1], [3, 1]):
                with pytest.raises(ValueError, match="out_carry_count"):
                    kq.bound_call_chain(
                        sid, [h1, h2], [x0], [[bias], [bias]], bad_counts, [True, True]
                    )
            info_after = kq.bound_session_info(sid)
            assert info_after["calls"] == info_before["calls"]
            assert info_after["commits"] == info_before["commits"]

            # Lazy input refusal stops cleanly at step 0 with rc == 3.
            lazy_x = x0 + 1.0
            done2, rc2, carry2, extras2 = kq.bound_call_chain(
                sid, [h1, h2], [lazy_x], [[bias], [bias]], [1, 1], [False, False]
            )
            assert done2 == 0 and rc2 == 3 and len(extras2) == 0

            # Mid-chain lazy refusal with commit_before=[False, True] commits step 0.
            lazy_b = bias + 0.0
            done_mid, rc_mid, carry_mid, _ = kq.bound_call_chain(
                sid, [h1, h2], [x0], [[bias], [lazy_b]], [1, 1], [False, True]
            )
            assert done_mid == 1 and rc_mid == 3
            assert kq.bound_session_info(sid)["open_calls"] == 0
            kq.bound_wait(sid)
            assert _rel(carry_mid[0], ref1) < 1e-6

            # Direct replay of slot_write and ping-pong gdn_decode_slotted in a chain.
            cap, B, Hk, Hv, Dk, Dv, K_size = 4, 2, 2, 4, 128, 128, 4
            conv_dim = 2 * Hk * Dk + Hv * Dv
            c_in = mx.random.normal(
                (cap, K_size - 1, conv_dim), key=mx.random.key(61)
            ).astype(mx.bfloat16)
            c_alt = mx.zeros_like(c_in)
            s_in = (
                mx.random.normal((cap, Hv, Dv, Dk), key=mx.random.key(62)) * 0.1
            ).astype(mx.float32)
            s_alt = mx.zeros_like(s_in)
            qkv = mx.random.normal((B, 1, conv_dim), key=mx.random.key(63)).astype(
                mx.bfloat16
            )
            cw = mx.random.normal((K_size, conv_dim), key=mx.random.key(64)).astype(
                mx.float32
            )
            a_v = mx.random.normal((B, 1, Hv), key=mx.random.key(65)).astype(
                mx.bfloat16
            )
            b_v = mx.random.normal((B, 1, Hv), key=mx.random.key(66)).astype(
                mx.bfloat16
            )
            al = mx.random.normal((Hv,), key=mx.random.key(67)).astype(mx.float32) * 0.5
            db = mx.random.normal((Hv,), key=mx.random.key(68)).astype(mx.float32) * 0.2
            zv = mx.random.normal((B, 1, Hv, Dv), key=mx.random.key(69)).astype(
                mx.bfloat16
            )
            nw = (mx.random.normal((Dv,), key=mx.random.key(70)) * 0.2 + 1.0).astype(
                mx.bfloat16
            )
            sl = mx.array([2, 0], dtype=mx.int32)
            aux_pool = mx.zeros((cap, 16), dtype=mx.bfloat16)
            aux_x = mx.random.normal((B, 16), key=mx.random.key(71)).astype(mx.bfloat16)
            dum = mx.zeros((1,), dtype=mx.bfloat16)
            mx.eval(
                c_in,
                c_alt,
                s_in,
                s_alt,
                qkv,
                cw,
                a_v,
                b_v,
                al,
                db,
                zv,
                nw,
                sl,
                aux_pool,
                aux_x,
                dum,
            )

            def rec_slotted():
                ci_p = mx.zeros_like(c_in)
                ca_p = mx.zeros_like(c_alt)
                si_p = mx.zeros_like(s_in)
                sa_p = mx.zeros_like(s_alt)
                qp = mx.zeros_like(qkv)
                ap = mx.zeros_like(a_v)
                bp = mx.zeros_like(b_v)
                zp = mx.zeros_like(zv)
                slp = mx.zeros_like(sl)
                pool_p = mx.zeros_like(aux_pool)
                xp = mx.zeros_like(aux_x)
                y_o, st_o, co_o = kq.gdn_decode_slotted(
                    ci_p,
                    ca_p,
                    qp,
                    cw,
                    ap,
                    bp,
                    al,
                    db,
                    si_p,
                    zp,
                    nw,
                    slp,
                    dum,
                    dum,
                    Hk,
                    Hv,
                    Dk,
                    Dv,
                    K_size,
                    8,
                    16,
                    state_out_buf=sa_p,
                )
                ap_o = kq.slot_write(pool_p, xp, slp)
                return kq.fuse_graph(
                    [qp, ci_p, ca_p, si_p, sa_p, ap, bp, zp, slp, pool_p, xp],
                    [qp, y_o, st_o, co_o, ap_o],
                    direct=True,
                    bound=True,
                )

            hs = rec_slotted()
            try:
                for _ in range(3):
                    # Learn on throwaway copies so c_in/s_in stay untouched.
                    outs_w = kq.fused_call(
                        hs,
                        [
                            qkv,
                            mx.array(c_in),
                            mx.zeros_like(c_alt),
                            mx.array(s_in),
                            mx.zeros_like(s_alt),
                            a_v,
                            b_v,
                            zv,
                            sl,
                            mx.zeros_like(aux_pool),
                            aux_x,
                        ],
                    )
                    mx.eval(outs_w)
                mx.synchronize()
                assert kq.fused_direct_info(hs)["state"] == "replay"

                # Two chained ping-pong steps: step 0 writes alt, step 1 writes in.
                c0_b, c1_b = mx.array(c_in), mx.array(c_alt)
                s0_b, s1_b = mx.array(s_in), mx.array(s_alt)
                p_b = mx.array(aux_pool)
                c0_e, c1_e = mx.array(c_in), mx.array(c_alt)
                s0_e, s1_e = mx.array(s_in), mx.array(s_alt)
                p_e = mx.array(aux_pool)
                mx.eval(c0_b, c1_b, s0_b, s1_b, p_b, c0_e, c1_e, s0_e, s1_e, p_e)

                done_s, rc_s, _, ext_s = kq.bound_call_chain(
                    sid,
                    [hs, hs],
                    [qkv],
                    [
                        [c0_b, c1_b, s0_b, s1_b, a_v, b_v, zv, sl, p_b, aux_x],
                        [c1_b, c0_b, s1_b, s0_b, a_v, b_v, zv, sl, p_b, aux_x],
                    ],
                    [1, 1],
                    [False, False],
                )
                kq.bound_commit(sid)
                kq.bound_wait(sid)
                assert done_s == 2 and rc_s == 0

                ye0, se0, ce0 = kq.gdn_decode_slotted(
                    c0_e,
                    c1_e,
                    qkv,
                    cw,
                    a_v,
                    b_v,
                    al,
                    db,
                    s0_e,
                    zv,
                    nw,
                    sl,
                    dum,
                    dum,
                    Hk,
                    Hv,
                    Dk,
                    Dv,
                    K_size,
                    8,
                    16,
                    state_out_buf=s1_e,
                )
                pe0 = kq.slot_write(p_e, aux_x, sl)
                ye1, se1, ce1 = kq.gdn_decode_slotted(
                    ce0,
                    c0_e,
                    qkv,
                    cw,
                    a_v,
                    b_v,
                    al,
                    db,
                    se0,
                    zv,
                    nw,
                    sl,
                    dum,
                    dum,
                    Hk,
                    Hv,
                    Dk,
                    Dv,
                    K_size,
                    8,
                    16,
                    state_out_buf=s0_e,
                )
                pe1 = kq.slot_write(pe0, aux_x, sl)
                mx.eval(ye0, se0, ce0, pe0, ye1, se1, ce1, pe1)

                assert mx.array_equal(ext_s[0][0], ye0).item()
                assert mx.array_equal(ext_s[1][0], ye1).item()
                assert mx.array_equal(ext_s[1][1], se1).item()
                assert mx.array_equal(ext_s[1][2], ce1).item()
                assert mx.array_equal(ext_s[1][3], pe1).item()
            finally:
                kq.fuse_release(hs)

            # Empty bound_commit non-blockingly reaps a completed failed buffer.
            kq._ext._bound_fail(sid, "synthetic poll failure", True)
            done3, rc3, carry3, _ = kq.bound_call_chain(
                sid, [h1], [x0], [[bias]], [1], [False]
            )
            assert done3 == 1 and rc3 == 0
            assert kq.bound_commit(sid) is True
            # Dependent MLX eval waits on the bound fence without calling bound_wait.
            dep = carry3[0] + 0.0
            mx.eval(dep)
            mx.synchronize()
            with pytest.raises(RuntimeError, match="synthetic poll failure"):
                kq.bound_commit(sid)
            # Empty chain on a failed session still raises RuntimeError.
            with pytest.raises(RuntimeError, match="synthetic poll failure"):
                kq.bound_call_chain(sid, [], [x0], [], [], [])
        finally:
            kq.bound_session_close(sid)
    finally:
        kq.env_cache(prev_ec)
        kq.fuse_release(h1)
        kq.fuse_release(h2)


def test_gdn_decode_slotted_host_guards():
    # Exercises non-contiguous state_pool, aliased conv_out == conv_in, and
    # out-of-range slot guards on both GPU and CPU paths.
    cap, B, Hk, Hv, Dk, Dv, K_size = 4, 2, 2, 4, 64, 64, 4
    conv_dim = 2 * Hk * Dk + Hv * Dv
    conv_in = mx.random.normal(
        (cap, K_size - 1, conv_dim), key=mx.random.key(31)
    ).astype(mx.bfloat16)
    qkv = mx.random.normal((B, 1, conv_dim), key=mx.random.key(32)).astype(mx.bfloat16)
    cw = mx.random.normal((K_size, conv_dim), key=mx.random.key(33)).astype(mx.float32)
    a = mx.random.normal((B, 1, Hv), key=mx.random.key(34)).astype(mx.bfloat16)
    b = mx.random.normal((B, 1, Hv), key=mx.random.key(35)).astype(mx.bfloat16)
    a_log = mx.random.normal((Hv,), key=mx.random.key(36)).astype(mx.float32)
    dt_bias = mx.random.normal((Hv,), key=mx.random.key(37)).astype(mx.float32)
    # Non-contiguous state_pool (strided slice from doubled buffer).
    st_big = mx.random.normal((cap * 2, Hv, Dv, Dk), key=mx.random.key(38)).astype(
        mx.float32
    )
    st_nc = st_big[::2]
    z = mx.random.normal((B, 1, Hv, Dv), key=mx.random.key(39)).astype(mx.bfloat16)
    nw = mx.ones((Dv,), dtype=mx.bfloat16)
    slots = mx.array([2, 0], dtype=mx.int32)
    dummy = mx.zeros((1, 1, 8), dtype=mx.bfloat16)
    mx.eval(conv_in, qkv, cw, a, b, a_log, dt_bias, st_big, z, nw, slots, dummy)

    # Aliased conv_out == conv_in + non-contiguous state_pool fall back safely.
    y1, st1, co1 = kq.gdn_decode_slotted(
        conv_in,
        conv_in,
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        st_nc,
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
    )
    y2, st2, co2 = kq.gdn_decode_slotted(
        conv_in,
        mx.zeros_like(conv_in),
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        mx.contiguous(st_nc),
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
    )
    mx.eval(y1, st1, co1, y2, st2, co2)
    assert mx.array_equal(y1, y2).item()
    assert mx.array_equal(st1, st2).item()
    for s in [2, 0]:
        assert mx.array_equal(co1[s], co2[s]).item()

    # Out-of-range slot index (-1, cap) zeroes y and leaves pool untouched.
    st_copy = mx.array(st2)
    mx.eval(st_copy)
    y3, st3, _ = kq.gdn_decode_slotted(
        conv_in,
        mx.zeros_like(conv_in),
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        st_copy,
        z,
        nw,
        mx.array([-1, cap], dtype=mx.int32),
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
    )
    mx.eval(y3, st3)
    assert mx.all(y3 == 0).item()
    assert mx.array_equal(st3, st2).item()

    # Ping-pong state_out_buf: writes active slots into distinct buffer without
    # mutating state_pool, and falls back safely on non-contiguous inputs.
    st_in = mx.contiguous(st_nc)
    st_in_snap = mx.array(st_in.tolist(), dtype=mx.float32)
    st_alt = mx.full(st_in.shape, -3.5, dtype=mx.float32)
    st_alt_big = mx.full((cap * 2, Hv, Dv, Dk), -3.5, dtype=mx.float32)
    st_alt_nc = st_alt_big[::2]
    mx.eval(st_in, st_in_snap, st_alt, st_alt_big)
    alt_bid = kq.buffer_id(st_alt)
    y_pp, st_pp, co_pp = kq.gdn_decode_slotted(
        conv_in,
        mx.zeros_like(conv_in),
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        st_in,
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
        state_out_buf=st_alt,
    )
    y_nc_pp, st_nc_pp, _ = kq.gdn_decode_slotted(
        conv_in,
        mx.zeros_like(conv_in),
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        st_nc,
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
        state_out_buf=st_alt_nc,
    )
    mx.eval(y_pp, st_pp, co_pp, y_nc_pp, st_nc_pp)
    assert kq.buffer_id(st_pp) == alt_bid
    assert mx.array_equal(y_pp, y2).item()
    assert mx.array_equal(y_nc_pp, y2).item()
    assert mx.array_equal(st_in, st_in_snap).item()
    for s in [2, 0]:
        assert mx.array_equal(st_pp[s], st2[s]).item()
        assert mx.array_equal(st_nc_pp[s], st2[s]).item()
    for s in [1, 3]:
        assert mx.array_equal(
            st_pp[s], mx.full(st_pp[s].shape, -3.5, dtype=mx.float32)
        ).item()
        assert mx.array_equal(
            st_nc_pp[s], mx.full(st_nc_pp[s].shape, -3.5, dtype=mx.float32)
        ).item()

    # Shape / dtype mismatch on state_out_buf raises ValueError.
    with pytest.raises(ValueError, match="state_out_buf"):
        kq.gdn_decode_slotted(
            conv_in,
            mx.zeros_like(conv_in),
            qkv,
            cw,
            a,
            b,
            a_log,
            dt_bias,
            st_in,
            z,
            nw,
            slots,
            dummy,
            dummy,
            Hk,
            Hv,
            Dk,
            Dv,
            K_size,
            8,
            16,
            state_out_buf=mx.zeros((cap + 1, Hv, Dv, Dk), dtype=mx.float32),
        )
    with pytest.raises(ValueError, match="state_out_buf"):
        kq.gdn_decode_slotted(
            conv_in,
            mx.zeros_like(conv_in),
            qkv,
            cw,
            a,
            b,
            a_log,
            dt_bias,
            st_in,
            z,
            nw,
            slots,
            dummy,
            dummy,
            Hk,
            Hv,
            Dk,
            Dv,
            K_size,
            8,
            16,
            state_out_buf=mx.zeros(st_in.shape, dtype=mx.bfloat16),
        )

    # Shared-slab disjoint ping-pong (slab[0] -> slab[1], cslab[0] -> cslab[1]):
    # zero-copy write into slab[1] without overwriting slab[0].
    slab = mx.stack([st_in, mx.full(st_in.shape, -3.5, dtype=mx.float32)], axis=0)
    cslab = mx.stack([conv_in, mx.zeros_like(conv_in)], axis=0)
    mx.eval(slab, cslab)
    s0_snap = mx.array(slab[0].tolist(), dtype=mx.float32)
    c0_snap = mx.array(cslab[0].tolist(), dtype=mx.bfloat16)
    mx.eval(s0_snap, c0_snap)
    y_sl, st_sl, co_sl = kq.gdn_decode_slotted(
        cslab[0],
        cslab[1],
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        slab[0],
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
        state_out_buf=slab[1],
    )
    mx.eval(y_sl, st_sl, co_sl)
    assert mx.array_equal(y_sl, y2).item()
    assert mx.array_equal(slab[0], s0_snap).item()
    assert mx.array_equal(cslab[0], c0_snap).item()
    for s in [2, 0]:
        assert mx.array_equal(st_sl[s], st2[s]).item()
        assert mx.array_equal(co_sl[s], co2[s]).item()
    for s in [1, 3]:
        assert mx.array_equal(
            st_sl[s], mx.full(st_sl[s].shape, -3.5, dtype=mx.float32)
        ).item()

    # Partially overlapping state slices (slab_ov[:cap] vs [2:cap+2]) fall back.
    slab_ov = mx.concatenate(
        [st_in, mx.full((2, Hv, Dv, Dk), -2.0, dtype=mx.float32)], axis=0
    )
    mx.eval(slab_ov)
    ov_snap = mx.array(slab_ov[:cap].tolist(), dtype=mx.float32)
    mx.eval(ov_snap)
    y_ov, st_ov, _ = kq.gdn_decode_slotted(
        conv_in,
        mx.zeros_like(conv_in),
        qkv,
        cw,
        a,
        b,
        a_log,
        dt_bias,
        slab_ov[:cap],
        z,
        nw,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk,
        Dv,
        K_size,
        8,
        16,
        state_out_buf=slab_ov[2 : cap + 2],
    )
    mx.eval(y_ov, st_ov)
    assert mx.array_equal(y_ov, y2).item()
    assert mx.array_equal(slab_ov[:cap], ov_snap).item()
    for s in [2, 0]:
        assert mx.array_equal(st_ov[s], st2[s]).item()

    # Unaligned offset % 16 != 0 on float32 state_pool and state_out_buf at Dk=128.
    Dk128, Dv128 = 128, 128
    cd128 = 2 * Hk * Dk128 + Hv * Dv128
    ci128 = mx.random.normal((cap, K_size - 1, cd128), key=mx.random.key(41)).astype(
        mx.bfloat16
    )
    qkv128 = mx.random.normal((B, 1, cd128), key=mx.random.key(42)).astype(mx.bfloat16)
    cw128 = mx.random.normal((K_size, cd128), key=mx.random.key(43)).astype(mx.float32)
    z128 = mx.random.normal((B, 1, Hv, Dv128), key=mx.random.key(44)).astype(
        mx.bfloat16
    )
    nw128 = mx.ones((Dv128,), dtype=mx.bfloat16)
    flat_s = mx.random.normal(
        (1 + cap * Hv * Dv128 * Dk128,), key=mx.random.key(45)
    ).astype(mx.float32)
    flat_so = mx.zeros((1 + cap * Hv * Dv128 * Dk128,), dtype=mx.float32)
    st_mis = flat_s[1:].reshape(cap, Hv, Dv128, Dk128)
    so_mis = flat_so[1:].reshape(cap, Hv, Dv128, Dk128)
    mx.eval(ci128, qkv128, cw128, z128, nw128, flat_s, flat_so)
    y_m, st_m, _ = kq.gdn_decode_slotted(
        ci128,
        mx.zeros_like(ci128),
        qkv128,
        cw128,
        a,
        b,
        a_log,
        dt_bias,
        st_mis,
        z128,
        nw128,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk128,
        Dv128,
        K_size,
        8,
        16,
        state_out_buf=so_mis,
    )
    y_al, st_al, _ = kq.gdn_decode_slotted(
        ci128,
        mx.zeros_like(ci128),
        qkv128,
        cw128,
        a,
        b,
        a_log,
        dt_bias,
        mx.contiguous(st_mis),
        z128,
        nw128,
        slots,
        dummy,
        dummy,
        Hk,
        Hv,
        Dk128,
        Dv128,
        K_size,
        8,
        16,
        state_out_buf=mx.zeros((cap, Hv, Dv128, Dk128), dtype=mx.float32),
    )
    mx.eval(y_m, st_m, y_al, st_al)
    assert mx.array_equal(y_m, y_al).item()
    assert mx.array_equal(st_m, st_al).item()

    # Strided ba_in with ba_fold=2 on both default device and CPU stream.
    XK = 128
    ba_f = (mx.random.normal((4 * Hv, XK), key=mx.random.key(51)) * 0.1).astype(
        mx.float32
    )
    ba_q, _ = kq.quantize(ba_f, "q8_0")
    ba_strided = ba_q[::2]
    x_in = mx.random.normal((B, 1, XK), key=mx.random.key(52)).astype(mx.bfloat16)
    empty_ph = mx.array([], dtype=mx.bfloat16)
    mx.eval(ba_q, x_in, empty_ph)
    for strm in (mx.default_device(), mx.cpu):
        ys, _, _ = kq.gdn_decode_slotted(
            conv_in,
            mx.zeros_like(conv_in),
            qkv,
            cw,
            empty_ph,
            empty_ph,
            a_log,
            dt_bias,
            mx.array(st_in),
            z,
            nw,
            slots,
            ba_strided,
            x_in,
            Hk,
            Hv,
            Dk,
            Dv,
            K_size,
            8,
            16,
            ba_fold=2,
            stream=strm,
        )
        yc, _, _ = kq.gdn_decode_slotted(
            conv_in,
            mx.zeros_like(conv_in),
            qkv,
            cw,
            empty_ph,
            empty_ph,
            a_log,
            dt_bias,
            mx.array(st_in),
            z,
            nw,
            slots,
            mx.contiguous(ba_strided),
            x_in,
            Hk,
            Hv,
            Dk,
            Dv,
            K_size,
            8,
            16,
            ba_fold=2,
            stream=strm,
        )
        mx.eval(ys, yc)
        assert mx.array_equal(ys, yc).item()


def test_gdn_decode_slotted_validation():
    cap, B, Hk, Hv, Dk, Dv, K_size, XK = 4, 2, 2, 4, 64, 64, 4, 128
    conv_dim = 2 * Hk * Dk + Hv * Dv
    conv_in = mx.zeros((cap, K_size - 1, conv_dim), dtype=mx.bfloat16)
    conv_alt = mx.zeros_like(conv_in)
    qkv = mx.zeros((B, 1, conv_dim), dtype=mx.bfloat16)
    cw = mx.zeros((K_size, conv_dim), dtype=mx.float32)
    a = mx.zeros((B, 1, Hv), dtype=mx.bfloat16)
    b = mx.zeros((B, 1, Hv), dtype=mx.bfloat16)
    al = mx.zeros((Hv,), dtype=mx.float32)
    db = mx.zeros((Hv,), dtype=mx.float32)
    st = mx.zeros((cap, Hv, Dv, Dk), dtype=mx.float32)
    z = mx.zeros((B, 1, Hv, Dv), dtype=mx.bfloat16)
    nw = mx.ones((Dv,), dtype=mx.bfloat16)
    slots = mx.array([0, 1], dtype=mx.int32)
    dum = mx.zeros((1,), dtype=mx.bfloat16)

    def call(**ov):
        kw = dict(
            conv_in=conv_in,
            conv_out_buf=conv_alt,
            qkv=qkv,
            conv_weight=cw,
            a=a,
            b=b,
            a_log=al,
            dt_bias=db,
            state_pool=st,
            z=z,
            norm_weight=nw,
            slots=slots,
            ba_in=dum,
            x_in=dum,
            Hk=Hk,
            Hv=Hv,
            Dk=Dk,
            Dv=Dv,
            K_size=K_size,
            sg=8,
            ng=16,
            ba_fold=0,
            qkvz_packed=False,
        )
        kw.update(ov)
        return kq.gdn_decode_slotted(
            kw["conv_in"],
            kw["conv_out_buf"],
            kw["qkv"],
            kw["conv_weight"],
            kw["a"],
            kw["b"],
            kw["a_log"],
            kw["dt_bias"],
            kw["state_pool"],
            kw["z"],
            kw["norm_weight"],
            kw["slots"],
            kw["ba_in"],
            kw["x_in"],
            kw["Hk"],
            kw["Hv"],
            kw["Dk"],
            kw["Dv"],
            kw["K_size"],
            kw["sg"],
            kw["ng"],
            ba_fold=kw["ba_fold"],
            qkvz_packed=kw["qkvz_packed"],
        )

    with pytest.raises(ValueError):
        call(qkv=mx.array(0.0, dtype=mx.bfloat16))  # 0-D qkv
    with pytest.raises(ValueError):
        call(state_pool=mx.array(0.0, dtype=mx.float32))  # 0-D state_pool
    with pytest.raises(ValueError):
        call(
            qkv=mx.zeros((0, 1, conv_dim), dtype=mx.bfloat16),
            slots=mx.zeros((0,), dtype=mx.int32),
        )
    with pytest.raises(ValueError):
        call(
            conv_in=mx.zeros((0, K_size - 1, conv_dim), dtype=mx.bfloat16),
            conv_out_buf=mx.zeros((0, K_size - 1, conv_dim), dtype=mx.bfloat16),
            state_pool=mx.zeros((0, Hv, Dv, Dk), dtype=mx.float32),
        )
    with pytest.raises(ValueError):
        call(sg=64)  # sg > 32
    with pytest.raises(ValueError):
        call(z=mx.zeros((B, 1, Hv, Dv), dtype=mx.float32))  # bad z dtype
    with pytest.raises(ValueError):
        call(z=mx.zeros((B, 1, Hv, Dv - 1), dtype=mx.bfloat16))  # bad z size
    with pytest.raises(ValueError):
        call(conv_weight=mx.zeros((K_size, conv_dim - 1), dtype=mx.float32))
    with pytest.raises(ValueError):
        call(a_log=mx.zeros((Hv - 1,), dtype=mx.float32))
    with pytest.raises(ValueError):
        call(dt_bias=mx.zeros((Hv - 1,), dtype=mx.float32))
    with pytest.raises(ValueError):
        call(norm_weight=mx.ones((Dv - 1,), dtype=mx.bfloat16))
    with pytest.raises(ValueError):
        call(a=mx.zeros((B, 1, Hv - 1), dtype=mx.bfloat16))
    with pytest.raises(ValueError):
        call(b=mx.zeros((B, 1, Hv - 1), dtype=mx.bfloat16))
    with pytest.raises(ValueError):
        call(ba_fold=1, x_in=mx.array(0.0, dtype=mx.bfloat16))  # 0-D x_in
    with pytest.raises(ValueError):
        call(
            ba_fold=1,
            x_in=mx.zeros((B, 1, XK), dtype=mx.bfloat16),
            ba_in=mx.zeros((2 * Hv, XK - 1), dtype=mx.bfloat16),
        )
    with pytest.raises(ValueError):
        call(
            ba_fold=2,
            x_in=mx.zeros((B, 1, XK), dtype=mx.bfloat16),
            ba_in=mx.zeros((2 * Hv, (XK // 32) * 34 - 1), dtype=mx.uint8),
        )

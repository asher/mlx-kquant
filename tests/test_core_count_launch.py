"""Launch shapes by GPU core count (kq_fill_scaled in src/kquant_internal.h).

The decode and verify launches that size a grid to fill the GPU were tuned
on a 40-core GPU. On a GPU with more cores their fill targets follow the
core count; at 40 cores or fewer they keep the tuned values. Each case
here runs one op under KQ_GPU_CORES at 40, 20, 10 and 80 and checks the
kq kernels it launches, with their grids and threadgroups, against pins:
the shapes of the build before the core-count rules at 40, 20 and 10, and
the shapes of the 80-core rules at 80. Unset or 0, the probed count
decides, so on a GPU of a pinned count above 40 the pins of that count
hold. A count the probe cannot read (0, in a virtual machine) keeps the
tuned values, as 40 or fewer does.

The ops pinned here read the core count, NAX and the M5 generation and no
other property of the GPU, so the pins hold on any M5 NAX GPU. The
sdpa_fa_verify and sdpa_fa_indexed cases also read the architecture class
and run on the s, c and d classes only.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not kq.nax_available(),
    reason="NAX GPU launch shapes",
)

SETTINGS = ("40", "20", "10", "80")
Z1 = mx.zeros((1,), dtype=mx.uint8)


def _wire(codec, *dims, seed=0):
    *lead, k = dims
    _, _, bpb, wpb = CODEC_GEOMETRY[codec]
    r = np.random.default_rng(seed)
    return mx.array(r.integers(0, 256, size=(*lead, (k // wpb) * bpb), dtype=np.uint8))


def _act(*shape, dtype=mx.bfloat16, seed=1):
    return (mx.random.normal(shape, key=mx.random.key(seed)) * 0.1).astype(dtype)


def _ids(t, s=8, e=64, seed=2):
    r = np.random.default_rng(seed)
    rows = [r.choice(e, s, replace=False) for _ in range(t)]
    return mx.array(np.stack(rows).astype(np.uint32))


def _sparse(L, total, W):
    r = np.random.default_rng(3)
    pool = _act(1, 4096 + L, 576)
    win = pool[:, -max(W, 1) :][:, None]
    idx = mx.array(np.sort(r.choice(4096, (1, L, total)), axis=-1).astype(np.int32))
    wm = mx.zeros((L, 1), dtype=mx.bool_) if W == 0 else None
    sinks = mx.zeros((64,), dtype=mx.float32)
    q = _act(1, 64, L, 576)
    return lambda: kq.sdpa_sparse_decode(
        q, win, pool, idx, 0.06, sinks=sinks, win_mask=wm, score_tail=64
    )


def _sparse_window(L, H=64, n=None, idt=mx.int32):
    # A window layer's step: H heads over an n row window (511 + L, the
    # window at 512), no picks (one listed slot of -1).
    n = n or 511 + L
    win = _act(1, 1, n, 576)
    pool = win[:, 0, :1]
    idx = mx.full((1, L, 1), -1 if idt == mx.int32 else 0xFFFFFFFF, dtype=idt)
    q_pos = np.arange(L)[:, None] + n - L
    k_pos = np.arange(n)[None, :]
    wm = mx.array((k_pos <= q_pos) & (k_pos > q_pos - 512)) if L > 1 else None
    sinks = mx.zeros((H,), dtype=mx.float32)
    q = _act(1, H, L, 576)
    return lambda: kq.sdpa_sparse_decode(
        q, win, pool, idx, 0.06, sinks=sinks, win_mask=wm, score_tail=64
    )


def _score(H, L, d, wf):
    keys = _act(1, d + L, 128)
    w = _act(1, L, H, dtype=mx.float32 if wf else mx.bfloat16)
    q = _act(1, H, L, 128)
    return lambda: kq.dsa_indexer_score_decode(q, keys, w, d, 1)


def _topk(L, d):
    s = _act(1, 1, L, d)
    return lambda: kq.dsa_topk_indices(s, 2048, True)


def _glu(codec, t):
    gw = _wire(codec, 64, 2048, 6144, seed=4)
    uw = _wire(codec, 64, 2048, 6144, seed=5)
    x = _act(t, 6144)
    i = _ids(t)
    return lambda: kq.moe_glu_gather_kq(x, gw, uw, codec, i, act="silu")


def _glu_n(codec, t, n, e, k=6144):
    gw = _wire(codec, e, n, k, seed=4)
    uw = _wire(codec, e, n, k, seed=5)
    x = _act(t, k)
    i = _ids(t, e=e)
    return lambda: kq.moe_glu_gather_kq(x, gw, uw, codec, i, act="silu")


def _sglu(codec, t, sup=None):
    """A GLU gather with a q6_k shared expert; with sup, its up in sup (the
    sx2 kernels)."""
    gw = _wire(codec, 64, 2048, 6144, seed=4)
    uw = _wire(codec, 64, 2048, 6144, seed=5)
    sg = _wire("q6_k", 2048, 6144, seed=12)
    su = _wire(sup or "q6_k", 2048, 6144, seed=13)
    x = _act(t, 6144)
    i = _ids(t)
    kw = {"shexp_kquant_type": "q6_k"}
    if sup:
        kw["shexp_up_kquant_type"] = sup
    return lambda: kq.moe_glu_gather_shexp_kq(
        x, gw, uw, sg, su, codec, i, act="silu", **kw
    )


def _sglu_n(codec, t, n, e, k=6144):
    """A GLU gather of E experts of width n with a q6_k shared expert."""
    gw = _wire(codec, e, n, k, seed=4)
    uw = _wire(codec, e, n, k, seed=5)
    sg = _wire("q6_k", n, k, seed=12)
    su = _wire("q6_k", n, k, seed=13)
    x = _act(t, k)
    i = _ids(t, e=e)
    return lambda: kq.moe_glu_gather_shexp_kq(
        x, gw, uw, sg, su, codec, i, act="silu", shexp_kquant_type="q6_k"
    )


def _down(codec, t, n=6144, k=2048):
    w = _wire(codec, 64, n, k, seed=6)
    x = _act(t, 8, k)
    i = _ids(t)
    sc = mx.full((t, 8), 0.125, dtype=mx.float32)
    return lambda: kq.gather_qmv_mix_ns_kq(x, w, codec, i, sc)


def _per_head(codec, heads, n, k, m=1):
    w = _wire(codec, heads, n, k, seed=7)
    x = _act(1, heads, m, k)
    r = mx.arange(heads, dtype=mx.uint32).reshape(1, heads)
    return lambda: kq.gather_qmm(x, w, Z1, codec, lhs_indices=r, rhs_indices=r)


def _gqa(D, kv, h, kL):
    k, v = _act(1, kv, kL, D, seed=8), _act(1, kv, kL, D, seed=9)
    q = _act(1, h, 1, D)
    return lambda: kq.sdpa_decode_gqa(q, k, v, D**-0.5)


def _fav(D, kv, g, ql, kL):
    k, v = _act(1, kv, kL, D, seed=8), _act(1, kv, kL, D, seed=9)
    q = _act(1, kv, g * ql, D)
    return lambda: kq.sdpa_fa_verify(q, k, v, D**-0.5, ql)


def _faidx(Q):
    r = np.random.default_rng(10)
    kv = _act(1, 1, 8192, 512)
    rows = [np.sort(r.choice(8192, 2051, replace=False)) for _ in range(Q)]
    idx = mx.array(np.stack(rows).astype(np.int32))
    q = _act(1, 64, Q, 512)
    return lambda: kq.sdpa_fa_indexed(q, kv, idx, 0.0417)


def _qmm(codec, m, n, k, dtype=mx.bfloat16):
    w = _wire(codec, n, k, seed=11)
    x = _act(m, k, dtype=dtype)
    return lambda: kq.quantized_matmul(x, w, Z1, codec)


# name: (builder, whether the route reads the architecture class)
OPS = {
    **{
        f"sparse_l{L}_n{total}_w{W}": (
            lambda L=L, t=total, W=W: _sparse(L, t, W),
            False,
        )
        for L in (1, 2, 4, 8)
        for total, W in ((2048, 0), (512, 128))
    },
    **{
        f"sparse_window_l{L}": (lambda L=L: _sparse_window(L), False) for L in (1, 2, 3)
    },
    "sparse_window_l2_h48": (lambda: _sparse_window(2, H=48), False),
    "sparse_window_l2_n1025": (lambda: _sparse_window(2, n=1025), False),
    "sparse_window_l2_u32": (lambda: _sparse_window(2, idt=mx.uint32), False),
    "score_h32_l1_p16384": (lambda: _score(32, 1, 16384, True), False),
    "score_h32_l4_p65536": (lambda: _score(32, 4, 65536, True), False),
    "score_h64_l1_p2048": (lambda: _score(64, 1, 2048, False), False),
    "topk_l4_k32768": (lambda: _topk(4, 32768), False),
    "topk_l8_k65536": (lambda: _topk(8, 65536), False),
    "topk_l16_k16384": (lambda: _topk(16, 16384), False),
    "glu_iq2_xxs_t4": (lambda: _glu("iq2_xxs", 4), False),
    "glu_iq2_xxs_t6": (lambda: _glu("iq2_xxs", 6), False),
    "glu_iq2_xxs_t8": (lambda: _glu("iq2_xxs", 8), False),
    "glu_iq2_xxs_n4096_t8": (lambda: _glu_n("iq2_xxs", 8, 4096, 16), False),
    # 8 lanes at 2 tokens past 40 cores as well: the 40-core fill target
    # (8192 threadgroups of 8 rows, which this grid reaches).
    "glu_iq2_xxs_n4096_t2": (lambda: _glu_n("iq2_xxs", 2, 4096, 16), False),
    "glu_iq1_m_n4096_t2": (lambda: _glu_n("iq1_m", 2, 4096, 16), False),
    "sglu_iq2_xxs_q6_k_t8": (lambda: _sglu("iq2_xxs", 8), False),
    # With a shared expert the 2-token gather keeps the pick past 40 cores.
    "sglu_iq2_xxs_q6_k_n4096_t2": (lambda: _sglu_n("iq2_xxs", 2, 4096, 16), False),
    "sglu_iq2_xxs_sx2_q6_k_iq4_xs_t8": (lambda: _sglu("iq2_xxs", 8, "iq4_xs"), False),
    # The iq3_xxs down at 2 rows takes the slot-parallel kernel at K 2048 to
    # 5120 at every core count, where the 16-lane dedupe form ran before.
    "down_iq3_xxs_t2": (lambda: _down("iq3_xxs", 2), False),
    "down_iq3_xxs_t3": (lambda: _down("iq3_xxs", 3), False),
    "down_iq3_xxs_t4": (lambda: _down("iq3_xxs", 4), False),
    # Just past the slot-parallel range: K 5632 keeps the pick.
    "down_iq3_xxs_n6144_k5632_t2": (lambda: _down("iq3_xxs", 2, 6144, 5632), False),
    "down_q4_k_t2": (lambda: _down("q4_k", 2), False),
    # K-lanes past 40 cores: 32 on the q6_k and q5_k GLU and the q6_k down at
    # 1 row and 32 on the q5_k dedupe GLU at 2 rows; at every count 8 on the
    # q6_k and iq2_xxs dedupe GLU at 2 and 3 rows on K 2048.
    "glu_q6_k_t1": (lambda: _glu("q6_k", 1), False),
    # The q8_0 GLU at 1 row keeps the pick at every count.
    "glu_q8_0_t1": (lambda: _glu("q8_0", 1), False),
    "glu_q5_k_t1": (lambda: _glu("q5_k", 1), False),
    "glu_q5_k_t2": (lambda: _glu("q5_k", 2), False),
    # q5_k at 1 row takes 32 from N 1536 only; N 1024 keeps the pick.
    "glu_q5_k_n1024_k2048_t1": (lambda: _glu_n("q5_k", 1, 1024, 64, 2048), False),
    "glu_q5_k_n1536_k2048_t1": (lambda: _glu_n("q5_k", 1, 1536, 64, 2048), False),
    # q5_k at 2 rows takes 32 where K is a multiple of 512; K 2816 keeps it.
    "glu_q5_k_n1024_k2816_t2": (lambda: _glu_n("q5_k", 2, 1024, 64, 2816), False),
    "glu_q6_k_n768_k2048_t2": (lambda: _glu_n("q6_k", 2, 768, 128, 2048), False),
    # The top of the every-count range: q6_k to K 4096, iq1_m to K 2560.
    "glu_q6_k_n768_k4096_t3": (lambda: _glu_n("q6_k", 3, 768, 128, 4096), False),
    "glu_iq1_m_n768_k2560_t2": (lambda: _glu_n("iq1_m", 2, 768, 128, 2560), False),
    # Just past the every-count range: q6_k at K 4608, iq2_xxs and iq1_m at
    # K 3072 keep the pick.
    "glu_q6_k_n768_k4608_t2": (lambda: _glu_n("q6_k", 2, 768, 128, 4608), False),
    "glu_iq2_xxs_n768_k3072_t2": (
        lambda: _glu_n("iq2_xxs", 2, 768, 128, 3072),
        False,
    ),
    "glu_iq1_m_n768_k3072_t2": (lambda: _glu_n("iq1_m", 2, 768, 128, 3072), False),
    "glu_iq2_xxs_n768_k2048_t2": (
        lambda: _glu_n("iq2_xxs", 2, 768, 128, 2048),
        False,
    ),
    "glu_iq2_xxs_n768_k2048_t3": (
        lambda: _glu_n("iq2_xxs", 3, 768, 128, 2048),
        False,
    ),
    "down_q6_k_t1": (lambda: _down("q6_k", 1), False),
    "per_head_q8_0_h16_n1024_k4096": (lambda: _per_head("q8_0", 16, 1024, 4096), False),
    "per_head_q8_0_h8_n4096_k2048": (lambda: _per_head("q8_0", 8, 4096, 2048), False),
    "per_head_q8_0_h64_n512_k192_m4": (
        lambda: _per_head("q8_0", 64, 512, 192, 4),
        False,
    ),
    "gqa128_kv8_h32_k2048": (lambda: _gqa(128, 8, 32, 2048), False),
    "gqa128_kv8_h32_k32768": (lambda: _gqa(128, 8, 32, 32768), False),
    "gqa128_kv2_h16_k32768": (lambda: _gqa(128, 2, 16, 32768), False),
    "gqa512_kv4_h32_k2048": (lambda: _gqa(512, 4, 32, 2048), False),
    "gqa512_kv4_h32_k32768": (lambda: _gqa(512, 4, 32, 32768), False),
    "fav128_kv8_g4_q4_k32768": (lambda: _fav(128, 8, 4, 4, 32768), True),
    "fav256_kv2_g8_q8_k32768": (lambda: _fav(256, 2, 8, 8, 32768), True),
    "fav512_kv2_g8_q4_k32768": (lambda: _fav(512, 2, 8, 4, 32768), True),
    "faidx_q4": (lambda: _faidx(4), True),
    "faidx_q8": (lambda: _faidx(8), True),
    "qmv_nvfp4_n2560_k4096": (lambda: _qmm("nvfp4", 1, 2560, 4096), False),
    "qmv_q5_k_n17408_k5120": (lambda: _qmm("q5_k", 1, 17408, 5120), False),
    "rows_q5_k_m2_n16384_k6144": (lambda: _qmm("q5_k", 2, 16384, 6144), False),
    "rows_q5_k_m4_n6144_k16384": (lambda: _qmm("q5_k", 4, 6144, 16384), False),
    "rows_q8_0_m2_n12288_k6144": (lambda: _qmm("q8_0", 2, 12288, 6144), False),
    "rows_q5_k_m8_n5120_k17408": (lambda: _qmm("q5_k", 8, 5120, 17408), False),
    "rows_q8_0_m4_n576_k6144": (lambda: _qmm("q8_0", 4, 576, 6144), False),
    "rows_q8_0_m4_n3072_k16384": (lambda: _qmm("q8_0", 4, 3072, 16384), False),
    # 32 threadgroups of 32 rows keep one K share at every core count.
    "rows_q6_k_m4_n1024_k8192": (lambda: _qmm("q6_k", 4, 1024, 8192), False),
    "rows_q8_0_m8_n576_k6144": (lambda: _qmm("q8_0", 8, 576, 6144), False),
    # Past 40 cores q8_0 at N 576 keeps the row kernel at 6 rows, and N 896
    # takes the split-K rows kernel at 4 rows.
    "rows_q8_0_m6_n576_k2048": (lambda: _qmm("q8_0", 6, 576, 2048), False),
    "rows_q8_0_m4_n896_k2048": (lambda: _qmm("q8_0", 4, 896, 2048), False),
    # Under 32 units: 24 units over 512 threadgroups take 4 past 40 cores,
    # and the split-K rows kernel at 2 rows from K 3072.
    "rows_q8_0_m2_n16384_k3072": (lambda: _qmm("q8_0", 2, 16384, 3072), False),
    "rows_q8_0_m4_n16384_k3072": (lambda: _qmm("q8_0", 4, 16384, 3072), False),
    # The 80-core pick table (kq_rows_picks_80). 24 units of q8_0 take 4 at
    # 416 to 496 threadgroups, at 12 rows as at 4, and keep the rule's 3 at
    # 400 and 504, as odd units do (15 of q4_k at 448). 18 units of q4_k
    # take 2 at 432, 30 of q3_k take 4 at 416, 10 of q4_k 4 (not a divisor)
    # at 256 and the rule's 5 at 336, 48 of q6_k 8 at 400 and the rule's 4
    # at 480, and 36 of q6_k keep the rule's 4 at 416. A pick of 2 on units
    # of 256 weights under 768 keeps 2 (20 units at 640).
    "rows_q8_0_m4_n12800_k3072": (lambda: _qmm("q8_0", 4, 12800, 3072), False),
    "rows_q8_0_m4_n13312_k3072": (lambda: _qmm("q8_0", 4, 13312, 3072), False),
    "rows_q8_0_m4_n14336_k3072": (lambda: _qmm("q8_0", 4, 14336, 3072), False),
    "rows_q8_0_m4_n15872_k3072": (lambda: _qmm("q8_0", 4, 15872, 3072), False),
    "rows_q8_0_m4_n16128_k3072": (lambda: _qmm("q8_0", 4, 16128, 3072), False),
    "rows_q8_0_m12_n13312_k3072": (lambda: _qmm("q8_0", 12, 13312, 3072), False),
    # The table holds for its timed form alone: q8_0 at K 576 takes the
    # _gen1 kernel (18 units of 32) and float16 x the same kernel at another
    # x type, and both keep the rule's 3 at 80 cores, where the timed form
    # takes 2 and 4 on those unit and threadgroup counts.
    "rows_q8_0_m4_n14336_k576": (lambda: _qmm("q8_0", 4, 14336, 576), False),
    "rows_q8_0_m4_n14336_k3072_f16": (
        lambda: _qmm("q8_0", 4, 14336, 3072, dtype=mx.float16),
        False,
    ),
    "rows_q4_k_m4_n13824_k4608": (lambda: _qmm("q4_k", 4, 13824, 4608), False),
    "rows_q4_k_m4_n14336_k3840": (lambda: _qmm("q4_k", 4, 14336, 3840), False),
    "rows_q3_k_m4_n13312_k3840": (lambda: _qmm("q3_k", 4, 13312, 3840), False),
    "rows_q4_k_m4_n8192_k2560": (lambda: _qmm("q4_k", 4, 8192, 2560), False),
    "rows_q4_k_m4_n10752_k2560": (lambda: _qmm("q4_k", 4, 10752, 2560), False),
    "rows_q6_k_m4_n12800_k6144": (lambda: _qmm("q6_k", 4, 12800, 6144), False),
    "rows_q6_k_m4_n15360_k6144": (lambda: _qmm("q6_k", 4, 15360, 6144), False),
    "rows_q6_k_m4_n13312_k4608": (lambda: _qmm("q6_k", 4, 13312, 4608), False),
    "rows_q4_k_m4_n20480_k5120": (lambda: _qmm("q4_k", 4, 20480, 5120), False),
    # 12 units over 192 threadgroups keep the rule's 6 at every count.
    "rows_q8_0_m4_n6144_k1536": (lambda: _qmm("q8_0", 4, 6144, 1536), False),
    # Under 32 units 4 from 256 threadgroups. 12 units at 256 take it, as
    # they did before the bound (the boundary pin); 16 units at 176 and 192
    # keep the rule's pick and 20 units at 512 keep its 2, where 4 was taken
    # before.
    "rows_q8_0_m4_n8192_k1536": (lambda: _qmm("q8_0", 4, 8192, 1536), False),
    "rows_q8_0_m4_n5632_k2048": (lambda: _qmm("q8_0", 4, 5632, 2048), False),
    "rows_q8_0_m4_n6144_k2048": (lambda: _qmm("q8_0", 4, 6144, 2048), False),
    "rows_iq4_nl_m4_n16384_k5120": (
        lambda: _qmm("iq4_nl", 4, 16384, 5120),
        False,
    ),
    # 20 units of 128 weights at 544 threadgroups take 4 past 40 cores.
    "rows_q3_k_m4_n17408_k2560": (lambda: _qmm("q3_k", 4, 17408, 2560), False),
    # K split bounds past 40 cores (80 here): 47 threadgroups keep one
    # share; q4_k splits at 80, and at 96 from 64 units, not at 32; q8_0
    # splits to 64 and from 88 to 96, not at 65, 80 or 87; q5_k not at 96;
    # q4_0 from 64, not at 48; iq4_nl from 80, not at 64; q3_k not at all.
    "rows_q4_k_m4_n1504_k8192": (lambda: _qmm("q4_k", 4, 1504, 8192), False),
    "rows_q8_0_m4_n2048_k8192": (lambda: _qmm("q8_0", 4, 2048, 8192), False),
    "rows_q8_0_m4_n2080_k8192": (lambda: _qmm("q8_0", 4, 2080, 8192), False),
    "rows_q8_0_m4_n2784_k8192": (lambda: _qmm("q8_0", 4, 2784, 8192), False),
    "rows_q8_0_m4_n2816_k8192": (lambda: _qmm("q8_0", 4, 2816, 8192), False),
    "rows_q5_k_m4_n3072_k8192": (lambda: _qmm("q5_k", 4, 3072, 8192), False),
    "rows_q4_0_m4_n1536_k8192": (lambda: _qmm("q4_0", 4, 1536, 8192), False),
    "rows_q4_0_m4_n2048_k8192": (lambda: _qmm("q4_0", 4, 2048, 8192), False),
    "rows_iq4_nl_m4_n2048_k8192": (lambda: _qmm("iq4_nl", 4, 2048, 8192), False),
    "rows_q3_k_m4_n2048_k8192": (lambda: _qmm("q3_k", 4, 2048, 8192), False),
    "rows_q4_k_m4_n2560_k8192": (lambda: _qmm("q4_k", 4, 2560, 8192), False),
    "rows_q8_0_m4_n2560_k8192": (lambda: _qmm("q8_0", 4, 2560, 8192), False),
    "rows_q8_0_m4_n2560_k12800": (lambda: _qmm("q8_0", 4, 2560, 12800), False),
    "rows_q4_k_m4_n3072_k8192": (lambda: _qmm("q4_k", 4, 3072, 8192), False),
    "rows_q8_0_m4_n3072_k8192": (lambda: _qmm("q8_0", 4, 3072, 8192), False),
    "rows_q8_0_m4_n3584_k8192": (lambda: _qmm("q8_0", 4, 3584, 8192), False),
    # iq4_nl at 96 threadgroups splits at 32 units.
    "rows_iq4_nl_m4_n3072_k8192": (lambda: _qmm("iq4_nl", 4, 3072, 8192), False),
    # Starved grids on every GPU: 11 units at 66 threadgroups take 6 (two
    # steps), 22 units at 256 take 8 (three).
    "rows_q4_k_m4_n2112_k2816": (lambda: _qmm("q4_k", 4, 2112, 2816), False),
    "rows_q8_0_m4_n8192_k2816": (lambda: _qmm("q8_0", 4, 8192, 2816), False),
    # Just past the starved range at each end: 33 threadgroups take it, 257
    # keep the pick.
    "rows_q4_k_m4_n1056_k2816": (lambda: _qmm("q4_k", 4, 1056, 2816), False),
    "rows_q4_k_m4_n8224_k2816": (lambda: _qmm("q4_k", 4, 8224, 2816), False),
    # 9 units take 5 to 232 threadgroups: 233 and 256 keep 3.
    "rows_q4_0_m4_n7424_k2304": (lambda: _qmm("q4_0", 4, 7424, 2304), False),
    "rows_q4_0_m4_n7456_k2304": (lambda: _qmm("q4_0", 4, 7456, 2304), False),
    "rows_q4_k_m4_n8192_k2304": (lambda: _qmm("q4_k", 4, 8192, 2304), False),
    # Under 32 units a pick of 2 at 576 threadgroups keeps 2.
    "rows_q4_k_m4_n18432_k5120": (lambda: _qmm("q4_k", 4, 18432, 5120), False),
}


def launches(fn):
    """The kq kernels one call of fn launches, as [name, grid] pairs."""
    mx.eval(fn())
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    out, pso = [], None
    for line in lines:
        if line.startswith("pso "):
            pso = line[4:]
        elif line.startswith(("groups", "threads")) and pso and pso.startswith("kq"):
            out.append([pso, line])
    return out


def shapes_by_setting(name, settings, monkeypatch):
    fn = OPS[name][0]()
    got = {}
    # The pinned 4-row downs are the slot-parallel forms, not the grouped
    # down 4 rows take by default.
    monkeypatch.setenv("KQ_MOE_GROUP_MIX_M", "none")
    for setting in settings:
        if setting == "unset":
            monkeypatch.delenv("KQ_GPU_CORES", raising=False)
        else:
            monkeypatch.setenv("KQ_GPU_CORES", setting)
        got[setting] = launches(fn)
    return got


def _arch_ok(name):
    return not OPS[name][1] or mx.device_info()["architecture"][-1] in "scd"


# Kernels and grids per op and KQ_GPU_CORES setting; a setting left out
# launches what 40 does.
PINS = {
    "down_iq3_xxs_n6144_k5632_t2": {
        "40": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_dd_nx16_bfloat16_t",
                "groups 1536x1x1 by 32x2x1",
            ]
        ]
    },
    "down_iq3_xxs_t2": {
        "40": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_sp_bfloat16_t_st2",
                "groups 768x1x2 by 32x16x1",
            ]
        ],
    },
    "down_iq3_xxs_t3": {
        "40": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_dd_nx16_bfloat16_t",
                "groups 1536x1x2 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_sp_bfloat16_t_st2",
                "groups 768x1x3 by 32x16x1",
            ]
        ],
    },
    "down_iq3_xxs_t4": {
        "40": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_dd_nx16_bfloat16_t",
                "groups 1536x1x2 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq3_xxs_gather_qmv_mix_ns_sp_bfloat16_t_st2",
                "groups 768x1x4 by 32x16x1",
            ]
        ],
    },
    "down_q4_k_t2": {
        "40": [
            ["kq_q4_k_qf_gather_qmv_mix_ns_bfloat16_t", "groups 1536x1x2 by 32x2x1"]
        ],
        "80": [
            ["kq_q4_k_qf_gather_qmv_mix_ns_sp_bfloat16_t", "groups 1536x1x2 by 32x16x1"]
        ],
    },
    "down_q6_k_t1": {
        "40": [
            [
                "kq_q6_k_gather_qmv_mix_ns_sp_bfloat16_t_st2",
                "groups 768x1x1 by 32x16x1",
            ]
        ],
        "80": [
            [
                "kq_q6_k_gather_qmv_mix_ns_nx32_bfloat16_t_st2",
                "groups 3072x1x1 by 32x2x1",
            ]
        ],
    },
    "faidx_q4": {
        "40": [
            ["kq_sdpa_fa_indexed_nax_2pass_1_bfloat16_t_s8", "groups 2x4x8 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s8_k0", "groups 64x1x4 by 32x1x1"],
        ],
        "80": [
            [
                "kq_sdpa_fa_indexed_nax_2pass_1_bfloat16_t_s16",
                "groups 2x4x16 by 32x8x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s16_k0", "groups 64x1x4 by 32x1x1"],
        ],
    },
    "faidx_q8": {
        "40": [
            ["kq_sdpa_fa_indexed_nax_2pass_1_bfloat16_t_s4", "groups 2x8x4 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s4_k0", "groups 64x1x8 by 32x1x1"],
        ],
        "80": [
            ["kq_sdpa_fa_indexed_nax_2pass_1_bfloat16_t_s8", "groups 2x8x8 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s8_k0", "groups 64x1x8 by 32x1x1"],
        ],
    },
    "fav128_kv8_g4_q4_k32768": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s8",
                "groups 8x1x8 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s8_k0", "groups 8x1x16 by 32x1x1"],
        ],
        "80": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s16",
                "groups 8x1x16 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s16_k0", "groups 8x1x16 by 32x1x1"],
        ],
    },
    "fav256_kv2_g8_q8_k32768": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_256_wm4_wn2_s32",
                "groups 2x1x32 by 32x8x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_256_s32_k0", "groups 2x1x64 by 32x1x1"],
        ],
        "80": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_256_wm4_wn2_s64",
                "groups 2x1x64 by 32x8x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_256_s64_k0", "groups 2x1x64 by 32x1x1"],
        ],
    },
    "fav512_kv2_g8_q4_k32768": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_bfloat16_t_512_bq32_s64",
                "groups 2x1x64 by 32x8x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s64_k0", "groups 2x1x32 by 32x1x1"],
        ]
    },
    "glu_iq1_m_n768_k3072_t2": {
        "40": [
            [
                "kq_iq1_m_moe_glu_gather_dd_silu_nx16_bfloat16_t_s_3072_768",
                "groups 192x8x2 by 32x2x1",
            ]
        ]
    },
    "glu_iq2_xxs_n768_k3072_t2": {
        "40": [
            [
                "kq_iq2_xxs_moe_glu_gather_dd_silu_nx16_bfloat16_t_s_3072_768",
                "groups 192x8x2 by 32x2x1",
            ]
        ]
    },
    "glu_q5_k_n1024_k2048_t1": {
        "40": [
            [
                "kq_q5_k_moe_glu_gather_silu_nx16_bfloat16_t_s_2048_1024",
                "groups 256x8x1 by 32x2x1",
            ]
        ]
    },
    "glu_q5_k_n1024_k2816_t2": {
        "40": [
            [
                "kq_q5_k_moe_glu_gather_dd_silu_nx16_bfloat16_t_s_2816_1024",
                "groups 256x8x2 by 32x2x1",
            ]
        ]
    },
    "glu_q5_k_n1536_k2048_t1": {
        "40": [
            [
                "kq_q5_k_moe_glu_gather_silu_nx16_bfloat16_t_s_2048_1536",
                "groups 384x8x1 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_q5_k_moe_glu_gather_silu_nx32_bfloat16_t_s_2048_1536",
                "groups 768x8x1 by 32x2x1",
            ]
        ],
    },
    "glu_q6_k_n768_k4608_t2": {
        "40": [
            [
                "kq_q6_k_ext_moe_glu_gather_dd_silu_nx16_bfloat16_t_s_4608_768",
                "groups 192x8x2 by 32x2x1",
            ]
        ]
    },
    "glu_q6_k_t1": {
        "40": [
            [
                "kq_q6_k_ext_moe_glu_gather_silu_nx16_bfloat16_t_s_6144_2048",
                "groups 512x8x1 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_q6_k_ext_moe_glu_gather_silu_nx32_bfloat16_t_s_6144_2048",
                "groups 1024x8x1 by 32x2x1",
            ]
        ],
    },
    "glu_q6_k_n768_k2048_t2": {
        "40": [
            [
                "kq_q6_k_ext_moe_glu_gather_dd_silu_bfloat16_t_s_2048_768",
                "groups 96x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_q6_k_n768_k4096_t3": {
        "40": [
            [
                "kq_q6_k_ext_moe_glu_gather_dd_silu_bfloat16_t_s_4096_768",
                "groups 96x8x3 by 32x2x1",
            ]
        ],
    },
    "glu_iq1_m_n768_k2560_t2": {
        "40": [
            [
                "kq_iq1_m_moe_glu_gather_dd_silu_bfloat16_t_s_2560_768",
                "groups 96x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_q8_0_t1": {
        "40": [
            [
                "kq_q8_0_ext_moe_glu_gather_silu_nx16_bfloat16_t_st2_s_6144_2048",
                "groups 512x8x1 by 32x2x1",
            ]
        ],
    },
    "glu_q5_k_t1": {
        "40": [
            [
                "kq_q5_k_moe_glu_gather_silu_nx16_bfloat16_t_s_6144_2048",
                "groups 512x8x1 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_q5_k_moe_glu_gather_silu_nx32_bfloat16_t_s_6144_2048",
                "groups 1024x8x1 by 32x2x1",
            ]
        ],
    },
    "glu_q5_k_t2": {
        "40": [
            [
                "kq_q5_k_moe_glu_gather_dd_silu_nx16_bfloat16_t_s_6144_2048",
                "groups 512x8x2 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_q5_k_moe_glu_gather_dd_silu_nx32_bfloat16_t_s_6144_2048",
                "groups 1024x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_n768_k2048_t2": {
        "40": [
            [
                "kq_iq2_xxs_moe_glu_gather_dd_silu_bfloat16_t_s_2048_768",
                "groups 96x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_n768_k2048_t3": {
        "40": [
            [
                "kq_iq2_xxs_moe_glu_gather_dd_silu_bfloat16_t_s_2048_768",
                "groups 96x8x3 by 32x2x1",
            ]
        ],
    },
    "glu_iq1_m_n4096_t2": {
        "40": [
            [
                "kq_iq1_m_moe_glu_gather_dd_silu_bfloat16_t_s_6144_4096",
                "groups 512x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_n4096_t2": {
        "40": [
            [
                "kq_iq2_xxs_moe_glu_gather_dd_silu_bfloat16_t_s_6144_4096",
                "groups 512x8x2 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_t4": {
        "40": [
            [
                "kq_iq2_xxs_moe_glu_gather_dd_silu_bfloat16_t_s_6144_2048",
                "groups 256x8x4 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_t8": {
        "40": [
            [
                "kq_iq2_xxs_sx_iq2_xxs_moe_glu_gather_shexp_grp_silu_bfloat16_t",
                "groups 256x8x8 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq2_xxs_sx_iq2_xxs_moe_glu_gather_shexp_grp_silu_nx16_bfloat16_t",
                "groups 512x8x8 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_n4096_t8": {
        "40": [
            [
                "kq_iq2_xxs_sx_iq2_xxs_moe_glu_gather_shexp_grp_silu_bfloat16_t",
                "groups 512x8x8 by 32x2x1",
            ]
        ],
    },
    "rows_iq4_nl_m4_n2048_k8192": {
        "40": [
            ["kquant_iq4_nl_rows_bfloat16_t_x16_r8_nsg8", "groups 64x1x1 by 256x1x1"]
        ]
    },
    "rows_iq4_nl_m4_n3072_k8192": {
        "40": [
            ["kquant_iq4_nl_rows_bfloat16_t_x16_r8_nsg8", "groups 96x1x1 by 256x1x1"]
        ],
        "80": [
            [
                "kquant_iq4_nl_rows_bfloat16_t_x16_r8_nsg8_ks2",
                "groups 96x2x1 by 256x1x1",
            ],
            ["kquant_qmm_splitk_accum_bfloat16_t_pf32", "threads 12288x1x1 by 256x1x1"],
        ],
    },
    "rows_q3_k_m4_n13312_k3840": {
        "40": [["kquant_q3_k_rows_bfloat16_t_x16_r8_nsg3", "groups 416x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q3_k_rows_bfloat16_t_x16_r8_nsg4", "groups 416x1x1 by 128x1x1"]
        ],
    },
    "rows_q3_k_m4_n17408_k2560": {
        "40": [["kquant_q3_k_rows_bfloat16_t_x16_r8_nsg2", "groups 544x1x1 by 64x1x1"]],
        "80": [
            ["kquant_q3_k_rows_bfloat16_t_x16_r8_nsg4", "groups 544x1x1 by 128x1x1"]
        ],
    },
    "rows_q3_k_m4_n2048_k8192": {
        "40": [["kquant_q3_k_rows_bfloat16_t_x16_r8_nsg8", "groups 64x1x1 by 256x1x1"]]
    },
    "rows_q4_0_m4_n1536_k8192": {
        "40": [
            ["kquant_q4_0_sb_rows_bfloat16_t_x16_r8_nsg8", "groups 48x1x1 by 256x1x1"]
        ]
    },
    "rows_q4_0_m4_n2048_k8192": {
        "40": [
            ["kquant_q4_0_sb_rows_bfloat16_t_x16_r8_nsg8", "groups 64x1x1 by 256x1x1"]
        ],
        "80": [
            [
                "kquant_q4_0_sb_rows_bfloat16_t_x16_r8_nsg8_ks2",
                "groups 64x2x1 by 256x1x1",
            ],
            ["kquant_qmm_splitk_accum_bfloat16_t_pf32", "threads 8192x1x1 by 256x1x1"],
        ],
    },
    "rows_q4_0_m4_n7424_k2304": {
        "40": [
            ["kquant_q4_0_sb_rows_bfloat16_t_x16_r8_nsg5", "groups 232x1x1 by 160x1x1"]
        ]
    },
    "rows_q4_0_m4_n7456_k2304": {
        "40": [
            ["kquant_q4_0_sb_rows_bfloat16_t_x16_r8_nsg3", "groups 233x1x1 by 96x1x1"]
        ]
    },
    "rows_q4_k_m4_n1056_k2816": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg6", "groups 33x1x1 by 192x1x1"]]
    },
    "rows_q4_k_m4_n13824_k4608": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg3", "groups 432x1x1 by 96x1x1"]],
        "80": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg2", "groups 432x1x1 by 64x1x1"]],
    },
    "rows_q4_k_m4_n14336_k3840": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg3", "groups 448x1x1 by 96x1x1"]]
    },
    "rows_q4_k_m4_n10752_k2560": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg5", "groups 336x1x1 by 160x1x1"]]
    },
    "rows_q4_k_m4_n1504_k8192": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg8", "groups 47x1x1 by 256x1x1"]]
    },
    "rows_q4_k_m4_n20480_k5120": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg2", "groups 640x1x1 by 64x1x1"]]
    },
    "rows_q4_k_m4_n8192_k2560": {
        "40": [
            ["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg5", "groups 256x1x1 by 160x1x1"]
        ],
        "80": [
            ["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg4", "groups 256x1x1 by 128x1x1"]
        ],
    },
    "rows_q4_k_m4_n8192_k2304": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg3", "groups 256x1x1 by 96x1x1"]]
    },
    "rows_q4_k_m4_n8224_k2816": {
        "40": [["kquant_q4_k_rows_bfloat16_t_x16_r8_nsg1", "groups 257x1x1 by 32x1x1"]]
    },
    "rows_q5_k_m4_n3072_k8192": {
        "40": [["kquant_q5_k_rows_bfloat16_t_x16_r8_nsg8", "groups 96x1x1 by 256x1x1"]]
    },
    "rows_q8_0_m4_n12800_k3072": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3", "groups 400x1x1 by 96x1x1"]]
    },
    "rows_q8_0_m4_n13312_k3072": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3", "groups 416x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4", "groups 416x1x1 by 128x1x1"]
        ],
    },
    "rows_q8_0_m4_n14336_k3072": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3", "groups 448x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4", "groups 448x1x1 by 128x1x1"]
        ],
    },
    "rows_q8_0_m4_n15872_k3072": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3", "groups 496x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4", "groups 496x1x1 by 128x1x1"]
        ],
    },
    "rows_q8_0_m12_n13312_k3072": {
        "40": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r16_nsg3", "groups 416x1x1 by 96x1x1"]
        ],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r16_nsg4", "groups 416x1x1 by 128x1x1"]
        ],
    },
    "rows_q8_0_m4_n14336_k576": {
        "40": [
            ["kquant_q8_0_gen1_rows_bfloat16_t_x16_r8_nsg3", "groups 448x1x1 by 96x1x1"]
        ]
    },
    "rows_q8_0_m4_n14336_k3072_f16": {
        "40": [["kquant_q8_0_rows_float16_t_x16_r8_nsg3", "groups 448x1x1 by 96x1x1"]]
    },
    "rows_q8_0_m4_n16128_k3072": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3", "groups 504x1x1 by 96x1x1"]]
    },
    "rows_q8_0_m4_n2048_k8192": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8", "groups 64x1x1 by 256x1x1"]],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8_ks2", "groups 64x2x1 by 256x1x1"],
            ["kquant_qmm_splitk_accum_bfloat16_t_pf32", "threads 8192x1x1 by 256x1x1"],
        ],
    },
    "rows_q8_0_m4_n2080_k8192": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8", "groups 65x1x1 by 256x1x1"]]
    },
    "rows_q8_0_m4_n2560_k12800": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8", "groups 80x1x1 by 256x1x1"]]
    },
    "rows_q8_0_m4_n2784_k8192": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8", "groups 87x1x1 by 256x1x1"]]
    },
    "rows_q8_0_m4_n2816_k8192": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8", "groups 88x1x1 by 256x1x1"]],
        "80": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4_ks2", "groups 88x2x1 by 128x1x1"],
            ["kquant_qmm_splitk_accum_bfloat16_t_pf32", "threads 11264x1x1 by 256x1x1"],
        ],
    },
    "rows_q8_0_m4_n896_k2048": {
        "40": [
            ["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg16", "groups 28x1x1 by 512x1x1"]
        ],
        "80": [
            [
                "kquant_q8_0_qmv_splitk_rows_bfloat16_t_gs_32_b_8_batch_0",
                "groups 1x448x1 by 32x8x1",
            ]
        ],
    },
    "rows_q8_0_m6_n576_k2048": {
        "40": [["kquant_q8_0_rows_bfloat16_t_x16_r8_nsg16", "groups 18x1x1 by 512x1x1"]]
    },
    "sglu_iq2_xxs_q6_k_n4096_t2": {
        "40": [
            [
                "kq_iq2_xxs_sx_q6_k_moe_glu_gather_shexp_dd_silu_bfloat16_t",
                "groups 512x9x2 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq2_xxs_sx_q6_k_moe_glu_gather_shexp_dd_silu_nx16_bfloat16_t",
                "groups 1024x9x2 by 32x2x1",
            ]
        ],
    },
    "sglu_iq2_xxs_q6_k_t8": {
        "40": [
            [
                "kq_iq2_xxs_sx_q6_k_moe_glu_gather_shexp_grp_silu_bfloat16_t",
                "groups 256x9x8 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kquant_q6_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 64x1x1 by 256x1x1",
            ],
            [
                "kquant_q6_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 64x1x1 by 256x1x1",
            ],
            [
                "kq_iq2_xxs_sx_q6_k_moe_glu_gather_shexp_grp_silu_nx16_bfloat16_t_os32",
                "groups 512x9x8 by 32x2x1",
            ],
            [
                "kq_moe_shexp_glu_pre_silu_bfloat16_t",
                "threads 2048x1x8 by 256x1x1",
            ],
        ],
    },
    "sglu_iq2_xxs_sx2_q6_k_iq4_xs_t8": {
        "40": [
            [
                "kq_iq2_xxs_sx2_q6_k_iq4_xs_moe_glu_gather_shexp_grp_silu_bfloat16_t",
                "groups 256x9x8 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq2_xxs_sx2_q6_k_iq4_xs_moe_glu_gather_shexp_grp_silu_nx16_bfloat16_t",
                "groups 512x9x8 by 32x2x1",
            ]
        ],
    },
    "glu_iq2_xxs_t6": {
        "40": [
            [
                "kq_iq2_xxs_sx_iq2_xxs_moe_glu_gather_shexp_grp_silu_bfloat16_t",
                "groups 256x8x6 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kq_iq2_xxs_sx_iq2_xxs_moe_glu_gather_shexp_grp_silu_nx16_bfloat16_t",
                "groups 512x8x6 by 32x2x1",
            ]
        ],
    },
    "gqa128_kv2_h16_k32768": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s32_st0",
                "groups 2x1x32 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s32_k0", "groups 16x1x1 by 32x1x1"],
        ],
        "80": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s64_st0",
                "groups 2x1x64 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s64_k0", "groups 16x1x1 by 32x1x1"],
        ],
    },
    "gqa128_kv8_h32_k2048": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s32_st0",
                "groups 8x1x32 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s32_k0", "groups 32x1x1 by 32x1x1"],
        ],
        "80": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s16_st0",
                "groups 8x1x16 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s16_k0", "groups 32x1x1 by 32x1x1"],
        ],
    },
    "gqa128_kv8_h32_k32768": {
        "40": [
            [
                "kq_sdpa_fa_verify_2pass_1_nax_bfloat16_t_128_wm1_wn2_s16_st0",
                "groups 8x1x16 by 32x2x1",
            ],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_128_s16_k0", "groups 32x1x1 by 32x1x1"],
        ]
    },
    "gqa512_kv4_h32_k2048": {
        "40": [
            ["kq_sdpa_gqa_nax_2pass_1_bfloat16_t_s8_st0", "groups 4x1x8 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s8_k0", "groups 32x1x1 by 32x1x1"],
        ]
    },
    "gqa512_kv4_h32_k32768": {
        "40": [
            ["kq_sdpa_gqa_nax_2pass_1_bfloat16_t_s8_st0", "groups 4x1x8 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s8_k0", "groups 32x1x1 by 32x1x1"],
        ],
        "80": [
            ["kq_sdpa_gqa_nax_2pass_1_bfloat16_t_s16_st0", "groups 4x1x16 by 32x8x1"],
            ["kq_sdpa_gqa_2pass_2_bfloat16_t_512_s16_k0", "groups 32x1x1 by 32x1x1"],
        ],
    },
    "per_head_q8_0_h16_n1024_k4096": {
        "40": [
            [
                "kquant_q8_0_gather_qmv_fast_bfloat16_t_gs_32_b_8",
                "groups 1x128x16 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kquant_q8_0_gather_qmv_splitk_bfloat16_t_gs_32_b_8",
                "groups 1x512x16 by 32x8x1",
            ]
        ],
    },
    "per_head_q8_0_h8_n4096_k2048": {
        "40": [
            [
                "kquant_q8_0_gather_qmv_fast_bfloat16_t_gs_32_b_8",
                "groups 1x512x8 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kquant_q8_0_gather_qmv_splitk_bfloat16_t_gs_32_b_8",
                "groups 1x2048x8 by 32x8x1",
            ]
        ],
    },
    "per_head_q8_0_h64_n512_k192_m4": {
        "40": [
            [
                "kquant_q8_0_gather_qmv_rows_bfloat16_t_gs_32_b_8",
                "groups 1x8x64 by 32x2x1",
            ],
        ],
    },
    "qmv_nvfp4_n2560_k4096": {
        "10": [
            [
                "kquant_nvfp4_qmv_fast_fine_bfloat16_t_gs_64_b_4_batch_0",
                "groups 1x1280x1 by 32x2x1",
            ]
        ],
        "20": [
            [
                "kquant_nvfp4_qmv_fast_fine_bfloat16_t_gs_64_b_4_batch_0",
                "groups 1x1280x1 by 32x2x1",
            ]
        ],
        "40": [
            [
                "kquant_nvfp4_qmv_fast_bfloat16_t_gs_64_b_4_batch_0",
                "groups 1x320x1 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kquant_nvfp4_qmv_fast_fine_bfloat16_t_gs_64_b_4_batch_0",
                "groups 1x1280x1 by 32x2x1",
            ]
        ],
    },
    "qmv_q5_k_n17408_k5120": {
        "40": [
            [
                "kquant_q5_k_qmv_fast_bfloat16_t_gs_256_b_5_batch_0",
                "groups 1x4352x1 by 32x2x1",
            ]
        ],
        "80": [
            [
                "kquant_q5_k_qmv_fast_fine_bfloat16_t_gs_256_b_5_batch_0",
                "groups 1x8704x1 by 32x2x1",
            ]
        ],
    },
    "rows_q5_k_m2_n16384_k6144": {
        "40": [
            [
                "kquant_q5_k_rows_bfloat16_t_x16_r8_nsg3",
                "groups 512x1x1 by 96x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q5_k_rows_bfloat16_t_x16_r8_nsg4",
                "groups 512x1x1 by 128x1x1",
            ],
        ],
    },
    "rows_q5_k_m4_n6144_k16384": {
        "40": [
            [
                "kquant_q5_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 192x1x1 by 256x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q5_k_rows_bfloat16_t_x16_r8_nsg4",
                "groups 192x1x1 by 128x1x1",
            ],
        ],
    },
    "rows_q5_k_m8_n5120_k17408": {
        "40": [
            [
                "kquant_q5_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 160x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q8_0_m2_n12288_k6144": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3",
                "groups 384x1x1 by 96x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_qmv_splitk_rows_bfloat16_t_gs_32_b_8_batch_0",
                "groups 1x6144x1 by 32x8x1",
            ],
        ],
    },
    "rows_q8_0_m4_n576_k6144": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg24",
                "groups 18x1x1 by 768x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_qmv_splitk_rows_bfloat16_t_gs_32_b_8_batch_0",
                "groups 1x288x1 by 32x8x1",
            ],
        ],
    },
    "rows_q8_0_m4_n3072_k16384": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 96x1x1 by 256x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4_ks2",
                "groups 96x2x1 by 128x1x1",
            ],
            [
                "kquant_qmm_splitk_accum_bfloat16_t_pf32",
                "threads 12288x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q6_k_m4_n12800_k6144": {
        "40": [["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg3", "groups 400x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg8", "groups 400x1x1 by 256x1x1"]
        ],
    },
    "rows_q6_k_m4_n13312_k4608": {
        "40": [["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg3", "groups 416x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg4", "groups 416x1x1 by 128x1x1"]
        ],
    },
    "rows_q6_k_m4_n15360_k6144": {
        "40": [["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg3", "groups 480x1x1 by 96x1x1"]],
        "80": [
            ["kquant_q6_k_rows_bfloat16_t_x16_r8_nsg4", "groups 480x1x1 by 128x1x1"]
        ],
    },
    "rows_q6_k_m4_n1024_k8192": {
        "40": [
            [
                "kquant_q6_k_rows_bfloat16_t_x16_r8_nsg32",
                "groups 32x1x1 by 1024x1x1",
            ],
        ],
    },
    "rows_q8_0_m8_n576_k6144": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg24",
                "groups 18x1x1 by 768x1x1",
            ],
        ],
    },
    "rows_q8_0_m2_n16384_k3072": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3",
                "groups 512x1x1 by 96x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_qmv_splitk_rows_bfloat16_t_gs_32_b_8_batch_0",
                "groups 1x8192x1 by 32x8x1",
            ],
        ],
    },
    "rows_q8_0_m4_n16384_k3072": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg3",
                "groups 512x1x1 by 96x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4",
                "groups 512x1x1 by 128x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n6144_k1536": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg6",
                "groups 192x1x1 by 192x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n8192_k1536": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg6",
                "groups 256x1x1 by 192x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4",
                "groups 256x1x1 by 128x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n5632_k2048": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 176x1x1 by 256x1x1",
            ]
        ],
    },
    "rows_q8_0_m4_n6144_k2048": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 192x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_iq4_nl_m4_n16384_k5120": {
        "40": [
            [
                "kquant_iq4_nl_rows_bfloat16_t_x16_r8_nsg2",
                "groups 512x1x1 by 64x1x1",
            ],
        ],
    },
    "rows_q4_k_m4_n2560_k8192": {
        "40": [
            [
                "kquant_q4_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 80x1x1 by 256x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q4_k_rows_bfloat16_t_x16_r8_nsg8_ks2",
                "groups 80x2x1 by 256x1x1",
            ],
            [
                "kquant_qmm_splitk_accum_bfloat16_t_pf32",
                "threads 10240x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q4_k_m4_n3072_k8192": {
        "40": [
            [
                "kquant_q4_k_rows_bfloat16_t_x16_r8_nsg8",
                "groups 96x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n3072_k8192": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 96x1x1 by 256x1x1",
            ],
        ],
        "80": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg4_ks2",
                "groups 96x2x1 by 128x1x1",
            ],
            [
                "kquant_qmm_splitk_accum_bfloat16_t_pf32",
                "threads 12288x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n2560_k8192": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 80x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n3584_k8192": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 112x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q4_k_m4_n2112_k2816": {
        "40": [
            [
                "kquant_q4_k_rows_bfloat16_t_x16_r8_nsg6",
                "groups 66x1x1 by 192x1x1",
            ],
        ],
    },
    "rows_q8_0_m4_n8192_k2816": {
        "40": [
            [
                "kquant_q8_0_rows_bfloat16_t_x16_r8_nsg8",
                "groups 256x1x1 by 256x1x1",
            ],
        ],
    },
    "rows_q4_k_m4_n18432_k5120": {
        "40": [
            [
                "kquant_q4_k_rows_bfloat16_t_x16_r8_nsg2",
                "groups 576x1x1 by 64x1x1",
            ],
        ],
    },
    "score_h32_l1_p16384": {
        "40": [
            [
                "kq_dsa_indexer_score_decode_h32_wf_bfloat16_t_ql1",
                "groups 129x1x1 by 32x8x1",
            ]
        ],
        "80": [
            [
                "kq_dsa_indexer_score_decode_h32_wf_bfloat16_t_ql1",
                "groups 257x1x1 by 32x8x1",
            ]
        ],
    },
    "score_h32_l4_p65536": {
        "40": [
            [
                "kq_dsa_indexer_score_decode_h32_wf_bfloat16_t_ql4",
                "groups 342x1x1 by 32x8x1",
            ]
        ],
        "80": [
            [
                "kq_dsa_indexer_score_decode_h32_wf_bfloat16_t_ql4",
                "groups 513x1x1 by 32x8x1",
            ]
        ],
    },
    "score_h64_l1_p2048": {
        "40": [
            ["kq_dsa_indexer_score_decode_bfloat16_t_ql1", "groups 17x1x1 by 32x8x1"]
        ],
        "80": [
            ["kq_dsa_indexer_score_decode_bfloat16_t_ql1", "groups 33x1x1 by 32x8x1"]
        ],
    },
    "sparse_l1_n2048_w0": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 17x2x1 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x1x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 26x2x1 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x1x1 by 128x1x1"],
        ],
    },
    "sparse_l1_n512_w128": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 14x2x1 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x1x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 20x2x1 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x1x1 by 128x1x1"],
        ],
    },
    "sparse_l2_n2048_w0": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 9x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 26x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
    },
    "sparse_l2_n512_w128": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 8x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 20x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
    },
    "sparse_l4_n2048_w0": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 5x2x4 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x4x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 15x2x4 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x4x1 by 128x1x1"],
        ],
    },
    "sparse_l4_n512_w128": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 4x2x4 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x4x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 14x2x4 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x4x1 by 128x1x1"],
        ],
    },
    "sparse_window_l1": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 17x2x1 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x1x1 by 128x1x1"],
        ],
    },
    # At 2 queries 80 cores keep the tuned 8 splits (9 whole-tile splits);
    # test_window_pair_fires_at_80_cores_only holds the other counts.
    "sparse_window_l2": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 9x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
    },
    # The timed shape alone: 48 heads and a 1025-row window keep the 80-core
    # aim at 2 queries.
    "sparse_window_l2_h48": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 9x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 48x2x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 17x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 48x2x1 by 128x1x1"],
        ],
    },
    "sparse_window_l2_n1025": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 9x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 22x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
    },
    "sparse_window_l2_u32": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_u32_t64", "groups 9x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_u32_t64", "groups 17x2x2 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x2x1 by 128x1x1"],
        ],
    },
    "sparse_window_l3": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 6x2x3 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x3x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 17x2x3 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x3x1 by 128x1x1"],
        ],
    },
    "sparse_l8_n2048_w0": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 3x2x8 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x8x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 8x2x8 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x8x1 by 128x1x1"],
        ],
    },
    "sparse_l8_n512_w128": {
        "40": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 2x2x8 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x8x1 by 128x1x1"],
        ],
        "80": [
            ["kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64", "groups 8x2x8 by 32x8x1"],
            ["kq_sdpa_sparse_decode_merge_bfloat16_t_d576", "groups 64x8x1 by 128x1x1"],
        ],
    },
    "topk_l16_k16384": {
        "40": [
            ["kq_dsa_topk_hist_hi_bfloat16_t_c4_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_hist_lo_bfloat16_t_c4_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_emit_bfloat16_t_c4_t512", "groups 64x1x1 by 512x1x1"],
        ],
        "80": [
            ["kq_dsa_topk_hist_hi_bfloat16_t_c8_t512", "groups 128x1x1 by 512x1x1"],
            ["kq_dsa_topk_hist_lo_bfloat16_t_c8_t512", "groups 128x1x1 by 512x1x1"],
            ["kq_dsa_topk_emit_bfloat16_t_c8_t512", "groups 128x1x1 by 512x1x1"],
        ],
    },
    "topk_l4_k32768": {
        "40": [
            ["kq_dsa_topk_hist_hi_bfloat16_t_c16_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_hist_lo_bfloat16_t_c16_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_emit_bfloat16_t_c16_t512", "groups 64x1x1 by 512x1x1"],
        ]
    },
    "topk_l8_k65536": {
        "40": [
            ["kq_dsa_topk_hist_hi_bfloat16_t_c8_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_hist_lo_bfloat16_t_c8_t512", "groups 64x1x1 by 512x1x1"],
            ["kq_dsa_topk_emit_bfloat16_t_c8_t512", "groups 64x1x1 by 512x1x1"],
        ],
        "80": [
            ["kq_dsa_topk_hist_hi_bfloat16_t_c16_t512", "groups 128x1x1 by 512x1x1"],
            ["kq_dsa_topk_hist_lo_bfloat16_t_c16_t512", "groups 128x1x1 by 512x1x1"],
            ["kq_dsa_topk_emit_bfloat16_t_c16_t512", "groups 128x1x1 by 512x1x1"],
        ],
    },
}


def _pin(name, setting):
    return PINS[name].get(setting, PINS[name]["40"])


@pytest.mark.parametrize("name", sorted(OPS))
def test_launch_shapes_by_core_count(name, monkeypatch):
    if not _arch_ok(name):
        pytest.skip("reads the architecture class")
    got = shapes_by_setting(name, SETTINGS, monkeypatch)
    for setting in SETTINGS:
        assert got[setting] == _pin(name, setting), (name, setting)


# The 80-core pick table fires at 80 cores alone: at 64, 79, 81 and 96
# cores its cells keep the rule's pick (nsg by op).
OFF80 = {
    "rows_q3_k_m4_n13312_k3840": 3,
    "rows_q4_k_m4_n8192_k2560": 5,
    "rows_q6_k_m4_n12800_k6144": 4,
    "rows_q8_0_m12_n13312_k3072": 3,
    "rows_q8_0_m4_n13312_k3072": 3,
    "rows_q8_0_m4_n14336_k3072": 3,
    "rows_q8_0_m4_n15872_k3072": 3,
}


@pytest.mark.parametrize("name", sorted(OFF80))
def test_rows_picks_fire_at_80_cores_only(name, monkeypatch):
    off = ("64", "79", "81", "96")
    got = shapes_by_setting(name, off, monkeypatch)
    for setting in off:
        assert len(got[setting]) == 1, (name, setting, got[setting])
        kname = got[setting][0][0]
        assert kname.endswith(f"_nsg{OFF80[name]}"), (name, setting, kname)


def test_window_pair_fires_at_80_cores_only(monkeypatch):
    # Past the tuned count, every count but 80 aims the window call at 2
    # queries at 1.6 threadgroups a core, as before: 17 splits.
    off = ("64", "79", "81", "96")
    got = shapes_by_setting("sparse_window_l2", off, monkeypatch)
    for setting in off:
        assert got[setting][0] == [
            "kq_sdpa_sparse_decode_nax_bfloat16_t_i32_t64",
            "groups 17x2x2 by 32x8x1",
        ], (setting, got[setting])


@pytest.mark.parametrize("name", sorted(OPS))
def test_unset_and_zero_read_the_probe(name, monkeypatch):
    monkeypatch.delenv("KQ_GPU_CORES", raising=False)
    probed = str(kq.gpu_core_count())
    if probed not in SETTINGS or int(probed) <= 40:
        pytest.skip(f"no pins of a {probed}-core GPU past the tuned count")
    if not _arch_ok(name):
        pytest.skip("reads the architecture class")
    got = shapes_by_setting(name, ("unset", "0"), monkeypatch)
    assert got["unset"] == _pin(name, probed)
    assert got["0"] == _pin(name, probed)

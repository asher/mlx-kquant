"""Grouped fused-MoE gathers (KQ_MOE_GROUP) at the verify widths.

The grouped kernels read each routed expert once for up to eight rows that
route to it and dot its weights with four of them a pass. By default, on GPUs
with the tensor-op units, the GLU and the score-mixed down run grouped from 5
rows, up to 16 rows, the down at 4 rows too, except on the qf codecs that keep
their plain kernels; KQ_MOE_GROUP=1 turns them on on any GPU, the grouped arm
here.
KQ_MOE_GROUP_MIN_T and KQ_MOE_GROUP_MIX_MIN_T move the two floors,
KQ_MOE_GROUP_MIX_M names the down's rows under its floor, and
KQ_MOE_GROUP=0 keeps the per-row, pair and qf kernels, the base arm here.
Every arm but those of the default-form test runs with KQ_MOE_TILE=0: from
8 rows the tiled down (test_moe_tile.py) takes the score-mixed calls ahead
of the grouped one.
Each arm runs in a subprocess so the levers are read from the first
dispatch.

Every codec of the fused gathers runs both arms with each shared-expert
codec it pairs with, with no shared expert, with a split shared expert and
with a shared expert several slots wide, in float16 and bfloat16. A codec
on the qf kernels keeps its bits under grouping. The others match within
one output step. With absent=True the score-mixed down stays grouped where
the plain call's is, and the kept rows keep the bits of the call without
marks.

Of the qf codecs iq4_xs, iq4_nl, and mxfp4 on large shapes (N * K >= 8M) take
the grouped qf loops by default. The others keep their plain qf kernels, which
are faster, and run the grouped qf loops here under KQ_MOE_GROUP_QF=1.
"""

import json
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
NAX = (
    not os.environ.get("KQUANT_FORCE_CPU")
    and mx.metal.is_available()
    and kq.nax_available()
)

HERE = os.path.dirname(os.path.abspath(__file__))
# Every expert codec of the fused gathers (kq_moe_glu_kq.metal and its
# output-scale build).
CODECS = (
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "q8_0",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "iq4_nl",
    "iq4_xs",
    "iq3_s",
    "iq3_xxs",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq1_s",
    "iq1_m",
    "stq1_0",
    "pq2_0",
    "q2_0",
    "ptq1_0",
    "mxfp4",
    "nvfp4",
)
# The codecs the qf kernels serve at these shapes.
QF = (
    "q2_k",
    "q3_k",
    "q4_k",
    "iq4_xs",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "iq4_nl",
    "q2_0",
    "mxfp4",
    "nvfp4",
)
# The qf codecs on the grouped qf loops by default (kq_qf_grp).
QF_GRP = ("iq4_xs", "iq4_nl")
UPCASTS = ("q5_k", "q6_k", "q8_0")
TYPES = {"float16": "float16_t", "bfloat16": "bfloat16_t"}
# One output step at the largest value.
STEP = {"float16": 2e-3, "bfloat16": 2.0**-7}

_SNIPPET = r"""
import json
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import mlx.core as mx
import mlx_kquant as kq
from kqref import is_synth, synth_wire
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

codec, cases, out_path = sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(31)
E, N, K, R = 12, 256, 512, 5

def wire(lead, n, k, c):
    bpb, wpb = CODEC_GEOMETRY[c][2:]
    if is_synth(c) or c == "mxfp4":
        blocks = int(np.prod(lead, dtype=np.int64)) * n * (k // wpb)
        w = synth_wire(rng, c, bpb, blocks, d_range=(0.004, 0.01),
                       nvfp4_scales=(0x08, 0x19))
        return mx.array(w.reshape(*lead, n, (k // wpb) * bpb))
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq

gw, uw, dw = wire((E,), N, K, codec), wire((E,), N, K, codec), wire((E,), K, N, codec)
shared = [
    (c, wire((), c["k"] * N, K, c["sg"]), wire((), c["k"] * N, K, c["su"]),
     wire((), K, c["k"] * N, c["sd"]))
    for c in cases
]
res = {}
for T, picks in ((8, "topk"), (13, "few")):
    if picks == "topk":
        # a router's picks: distinct within a row, some shared between rows
        # and some routed by one row only
        inds = np.stack([rng.permutation(E)[:R] for _ in range(T)])
    else:
        # three experts for every pair: an expert repeats within a row and
        # its pairs fill more than one group
        inds = rng.integers(0, 3, size=(T, R))
    inds = mx.array(inds.astype(np.uint32))
    for dname in ("float16", "bfloat16"):
        dt = getattr(mx, dname)
        def act(shape):
            a = (rng.standard_normal(shape) * 0.02).astype(np.float32)
            return mx.array(a).astype(dt)
        x, h = act((T, K)), act((T, R, N))
        sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R)).astype(np.float32))
        tag = f"{T}/{dname}"
        res[f"{tag}/glu"] = kq.moe_glu_gather_kq(x, gw, uw, codec, inds, act="silu")
        res[f"{tag}/mix_ns"] = kq.gather_qmv_mix_ns_kq(h, dw, codec, inds, sc)
        for i, (c, sgw, suw, sdw) in enumerate(shared):
            k = c["k"]
            hs = act((T, R + k, N))
            scs = mx.array(
                rng.uniform(0.05, 0.9, size=(T, R + k)).astype(np.float32))
            res[f"{tag}/shexp{i}"] = kq.moe_glu_gather_shexp_kq(
                x, gw, uw, sgw, suw, codec, inds, act="silu",
                shexp_kquant_type=c["sg"], shexp_up_kquant_type=c["su"])
            res[f"{tag}/mix{i}"] = kq.gather_qmv_mix_kq(
                hs, dw, sdw, codec, inds, scs, shexp_kquant_type=c["sd"])
            res[f"{tag}/unit{i}"] = kq.gather_qmv_mix_kq(
                hs, dw, sdw, codec, inds, scs[:, :R], shexp_kquant_type=c["sd"])
mx.eval(res)
np.savez(out_path, **{k: np.array(v.astype(mx.float32)) for k, v in res.items()})
"""


def _one(s):
    return {"sg": s, "su": s, "sd": s, "k": 1}


def _run(codec, cases, arm, tmp_path, env):
    out = tmp_path / f"grp{arm}.npz"
    r = subprocess.run(
        [sys.executable, "-c", _SNIPPET, HERE, codec, json.dumps(cases), str(out)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "KQ_MOE_GROUP": arm,
            "KQ_MOE_TILE": "0",
            "KQ_MOE_NX_LOG": "1",
            **env,
        },
    )
    assert r.returncode == 0, (
        f"{codec} KQ_MOE_GROUP={arm} exited {r.returncode}\n"
        f"--- child stdout ---\n{r.stdout}\n--- child stderr ---\n{r.stderr}"
    )
    names = {ln.split()[1] for ln in r.stderr.splitlines() if ln[:9] == "[kq_moe] "}
    return np.load(out), names


def _both(codec, cases, tmp_path, env, exact):
    """Both arms of one codec. exact says the grouped kernels keep the bits
    of the base arm."""
    ref, ref_names = _run(codec, cases, "0", tmp_path, env)
    got, names = _run(codec, cases, "1", tmp_path, env)
    assert not [n for n in ref_names if "_grp" in n], sorted(ref_names)
    for key in ref.files:
        a, b = ref[key], got[key]
        assert np.isfinite(b).all() and np.abs(a).max() > 0, (codec, key)
        if exact:
            assert np.array_equal(a, b), (codec, key, np.abs(a - b).max())
        else:
            rel = np.abs(a - b).max() / np.abs(a).max()
            assert rel <= STEP[key.split("/")[1]], (codec, key, rel)
    return names


def _qf_env(codec):
    """The lever that puts a qf codec on the grouped qf loops, for the
    codecs that keep their plain qf kernels by default."""
    return {"KQ_MOE_GROUP_QF": "1"} if codec in QF and codec not in QF_GRP else {}


def _stem(codec, sx):
    if codec in QF:
        return f"kq_{codec}_qf_sx_{sx}"
    if sx == codec and codec in ("q6_k", "q8_0"):
        return f"kq_{codec}_ext_sx_{codec}_ext"
    return f"kq_{codec}_sx_{sx}"


@pytest.mark.parametrize("codec", CODECS)
def test_group_every_codec(codec, tmp_path):
    """Each expert codec at 8 and 13 rows, with picks that share some experts
    and not others: both GLUs, both score-mixed downs with and without a
    score for the shared slot, and each shared codec the codec pairs with.
    The dispatch log names the grouped kernel of each. A qf codec whose
    default is its plain kernels runs the grouped qf loops by the lever."""
    shared = list(dict.fromkeys((codec, *UPCASTS)))
    names = _both(
        codec,
        [_one(s) for s in shared],
        tmp_path,
        {"KQ_MOE_SHEXP_DENSE": "0", **_qf_env(codec)},
        codec in QF,
    )
    sum_stem = "kq_moe_mix_grp_sum_os_" if codec == "nvfp4" else "kq_moe_mix_grp_sum_"
    for t in TYPES.values():
        for sx in shared:
            stem = _stem(codec, sx)
            for want in (
                f"{stem}_moe_glu_gather_shexp_grp_silu",
                f"{stem}_gather_qmv_mix_grp",
            ):
                hit = [n for n in names if n.startswith(want) and n.endswith(t)]
                assert hit, (want, t, sorted(names))
        assert sum_stem + t in names, sorted(names)
    mine = {n for n in names if n.startswith(f"kq_{codec}_")}
    assert all("_grp" in n for n in mine), sorted(mine)


@pytest.mark.parametrize(
    "codec,sg,su,sd",
    [
        ("iq2_s", "iq4_xs", "q6_k", "q8_0"),
        ("iq2_s", "iq4_xs", "iq4_xs", "iq2_s"),
        ("iq2_xxs", "iq3_s", "iq4_xs", "q6_k"),
        ("iq1_m", "q6_k", "iq3_s", "q5_k"),
    ],
)
@pytest.mark.parametrize("k", [1, 2])
def test_group_split_shared(codec, sg, su, sd, k, tmp_path):
    """A shared expert whose gate and up each have their own codec, one and
    two slots wide."""
    names = _both(
        codec,
        [{"sg": sg, "su": su, "sd": sd, "k": k}],
        tmp_path,
        {"KQ_MOE_SHEXP_DENSE": "0"},
        False,
    )
    want = f"kq_{codec}_sx2_{sg}_{su}_moe_glu_gather_shexp_grp_silu"
    assert [n for n in names if n.startswith(want)], (want, sorted(names))
    want = f"kq_{codec}_sx_{sd}_gather_qmv_mix_grp"
    assert [n for n in names if n.startswith(want)], (want, sorted(names))


@pytest.mark.parametrize(
    "codec,sx,sd,k",
    [
        ("q4_1", "q4_1", "q4_1", 2),
        ("q4_1", "q4_1", "q4_1", 4),
        ("q4_1", "q6_k", "q6_k", 2),
        ("q4_k", "q4_k", "q6_k", 2),
        ("q6_k", "q6_k", "q6_k", 2),
        ("q8_0", "q8_0", "q8_0", 2),
        ("iq2_xs", "q6_k", "q6_k", 2),
        ("q2_0", "q2_0", "iq4_nl", 1),
        ("q2_0", "q2_0", "iq4_nl", 2),
        ("nvfp4", "q8_0", "q8_0", 2),
    ],
)
@pytest.mark.parametrize("dense", ["0", "4"])
def test_group_shared_slots(codec, sx, sd, k, dense, tmp_path):
    """A shared expert k routed experts wide, and the q2_0 stack with an
    iq4_nl shared down, with the shared expert in the kernels and on the
    dense route. The qf codecs here run the grouped qf GLU by the lever."""
    names = _both(
        codec,
        [{"sg": sx, "su": sx, "sd": sd, "k": k}],
        tmp_path,
        {"KQ_MOE_SHEXP_DENSE": dense, **_qf_env(codec)},
        False,
    )
    for want in ("_moe_glu_gather_shexp_grp_silu", "_gather_qmv_mix_grp"):
        hit = [n for n in names if n.startswith(f"kq_{codec}_") and want in n]
        assert hit, (want, sorted(names))
    assert any("shexp_glu_pre" in n for n in names) == (dense == "4"), sorted(names)


_ACT_SNIPPET = r"""
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

codec, scodec, T, out_path, act = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
act_kw = {"silu_limit": {"limit": 0.1}, "swiglu_oai": {"limit": 0.1, "alpha": 1.702},
          "situ": {"limit": 0.2, "alpha": 0.05}}
rng = np.random.default_rng(31)
E, N, K, S = 16, 256, 512, 6
def wire(e, n, k, c):
    w = mx.array((rng.standard_normal((e, n, k)) * 0.1).astype(np.float32))
    im = mx.ones((k,), dtype=mx.float32) if c.startswith("iq") else None
    wq, _ = kq.quantize(w, c, im)
    mx.eval(wq)
    return wq
gw, uw = wire(E, N, K, codec), wire(E, N, K, codec)
dw = wire(E, K, N, codec)
sgw, suw = wire(1, N, K, scodec)[0], wire(1, N, K, scodec)[0]
sdw = wire(1, K, N, scodec)[0]
inds = np.stack([rng.permutation(E)[:S] for _ in range(T)])
inds = mx.array(inds.astype(np.uint32))
x = mx.array((rng.standard_normal((T, K)) * 0.05).astype(np.float16))
hs = mx.array((rng.standard_normal((T, S + 1, N)) * 0.05).astype(np.float16))
scs = mx.array(rng.uniform(0.05, 0.9, size=(T, S + 1)).astype(np.float32))
outs = {
    "mix": kq.gather_qmv_mix_kq(
        hs, dw, sdw, codec, inds, scs, shexp_kquant_type=scodec),
    "glu_ns": kq.moe_glu_gather_kq(
        x, gw, uw, codec, inds, act=act, **act_kw.get(act, {})),
}
if act != "situ":  # the shared-expert GLU has no situ
    outs["glu"] = kq.moe_glu_gather_shexp_kq(
        x, gw, uw, sgw, suw, codec, inds, act=act, shexp_kquant_type=scodec,
        **act_kw.get(act, {}))
mx.eval(*outs.values())
np.savez(out_path, **{k: np.array(v.astype(mx.float32)) for k, v in outs.items()})
"""


def _arm(codec, scodec, T, arm, tmp_path, env=None, act="silu"):
    """One arm in a subprocess; arm None leaves KQ_MOE_GROUP unset."""
    out = tmp_path / f"act{arm}.npz"
    cenv = {**os.environ, "KQ_MOE_TILE": "0", "KQ_MOE_NX_LOG": "1", **(env or {})}
    cenv.pop("KQ_MOE_GROUP", None)
    if arm is not None:
        cenv["KQ_MOE_GROUP"] = arm
    r = subprocess.run(
        [sys.executable, "-c", _ACT_SNIPPET, codec, scodec, str(T), str(out), act],
        capture_output=True,
        text=True,
        env=cenv,
    )
    assert r.returncode == 0, (
        f"{codec}/{scodec} T={T} KQ_MOE_GROUP={arm} exited {r.returncode}\n"
        f"--- child stdout ---\n{r.stdout}\n--- child stderr ---\n{r.stderr}"
    )
    return np.load(out), r.stderr


@pytest.mark.parametrize("codec,scodec", [("iq3_xxs", "q6_k"), ("q5_0", "q8_0")])
@pytest.mark.parametrize("act", ["gelu", "silu_limit", "swiglu_oai", "situ"])
def test_group_acts_match_per_row(codec, scodec, act, tmp_path):
    """The grouped GLUs apply each activation as the per-row kernels do, on
    the Ext loops and on the qf loops (q5_0 by KQ_MOE_GROUP_QF=1), with
    swiglu_oai's and situ's alpha bound."""
    ref, _ = _arm(codec, scodec, 8, "0", tmp_path, act=act)
    got, log = _arm(codec, scodec, 8, "1", tmp_path, _qf_env(codec), act=act)
    for key in ref.files:
        rel = np.abs(got[key] - ref[key]).max() / np.abs(ref[key]).max()
        assert rel < 2e-3, (act, key, rel)
    want = "grp_gelu" if act == "gelu" else "grp_silu"
    assert f"_moe_glu_gather_shexp_{want}_" in log, log


@pytest.mark.parametrize("T", [2, 3, 4, 5, 16])
def test_group_low_floor(T, tmp_path):
    """With both floors at 2 rows the grouped kernels serve every width from
    2 to 16 rows."""
    env = {"KQ_MOE_GROUP_MIN_T": "2", "KQ_MOE_GROUP_MIX_MIN_T": "2"}
    for codec, scodec in (("iq3_xxs", "q6_k"), ("iq4_xs", "q6_k")):
        ref, _ = _arm(codec, scodec, T, "0", tmp_path)
        got, log = _arm(codec, scodec, T, "1", tmp_path, env)
        for key in ref.files:
            rel = np.abs(got[key] - ref[key]).max() / np.abs(ref[key]).max()
            assert rel < 2e-3, (codec, key, rel)
        assert "_moe_glu_gather_shexp_grp_silu" in log, log
        assert "_gather_qmv_mix_grp" in log, log


@pytest.mark.parametrize(
    "T,glu,mix,dense",
    [
        (1, False, False, False),
        (2, False, False, False),
        (3, False, False, False),
        (4, False, True, True),
        (5, True, True, True),
        (8, True, True, False),
        (16, True, True, False),
        (17, False, False, True),
    ],
)
@pytest.mark.parametrize("arm", ["1", None])
def test_group_default_floors(T, glu, mix, dense, arm, tmp_path):
    """At the default floors both gathers run grouped from 5 to 16 rows, and
    the score-mixed down at 4 rows too (KQ_MOE_GROUP_MIX_M). On GPUs of 40
    cores or fewer the grouped kernels take the shared expert themselves from
    7 rows, while on GPUs with more than 40 cores the fused kernels keep it
    below 7 rows and the dense route runs from 7 rows. With KQ_MOE_GROUP unset
    the grouped path runs on GPUs with the tensor-op units; other GPUs keep
    the pair kernels and the dense route from 4 rows."""
    _, log = _arm("iq3_xxs", "q6_k", T, arm, tmp_path)
    if arm is None and not NAX:
        glu, mix, dense = False, False, T >= 4
    if kq.gpu_core_count() > 40:
        dense = T >= 7
    assert ("_moe_glu_gather_shexp_grp_" in log) == glu, log
    assert ("_gather_qmv_mix_grp" in log) == mix, log
    assert ("kq_moe_shexp_glu_pre" in log) == dense, log


@pytest.mark.parametrize(
    "rows,T,mix",
    [("2", 2, True), ("2", 4, False), ("none", 4, False), ("3,4", 3, True)],
)
def test_group_mix_rows_lever(rows, T, mix, tmp_path):
    """KQ_MOE_GROUP_MIX_M names the row counts under the down's floor that
    take the grouped score-mixed down in place of the default 4; the GLU
    keeps its own floor."""
    _, log = _arm("iq3_xxs", "q6_k", T, "1", tmp_path, {"KQ_MOE_GROUP_MIX_M": rows})
    assert ("_gather_qmv_mix_grp" in log) == mix, log
    assert "_moe_glu_gather_shexp_grp_" not in log, log


@pytest.mark.parametrize("codec,scodec", [("iq3_xxs", "q6_k"), ("q5_0", "q8_0")])
@pytest.mark.parametrize("T", [5, 13])
def test_group_mix_tiles_keep_bits(codec, scodec, T, tmp_path):
    """The output tiles a grouped score-mixed down threadgroup takes
    (KQ_MOE_GROUP_MIX_NT) leave the bits as they are, on the Ext loops and
    on the qf loops (q5_0 by KQ_MOE_GROUP_QF=1), with a last threadgroup
    short of tiles."""
    outs = []
    for nt in ("1", "3", "8"):
        env = {"KQ_MOE_GROUP_MIX_NT": nt, **_qf_env(codec)}
        got, log = _arm(codec, scodec, T, "1", tmp_path, env)
        assert "_gather_qmv_mix_grp" in log, log
        outs.append(got["mix"])
    for o in outs[1:]:
        assert np.array_equal(outs[0], o)


_FOUR_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import mlx.core as mx
import mlx_kquant as kq
from kqref import is_synth, synth_wire
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

out_path = sys.argv[2]
rng = np.random.default_rng(41)
E, N, K, R, T = 12, 256, 512, 5, 4

def wire(lead, n, k, c):
    bpb, wpb = CODEC_GEOMETRY[c][2:]
    if is_synth(c):
        blocks = int(np.prod(lead, dtype=np.int64)) * n * (k // wpb)
        w = synth_wire(rng, c, bpb, blocks, d_range=(0.004, 0.01),
                       nvfp4_scales=(0x08, 0x19))
        return mx.array(w.reshape(*lead, n, (k // wpb) * bpb))
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq

def scale(shape):
    return mx.array(rng.uniform(0.5, 2.0, shape).astype(np.float32))

inds = np.stack([rng.permutation(E)[:R] for _ in range(T)])
inds = mx.array(inds.astype(np.uint32))
res, res_ns = {}, {}
for codec, shared, scaled in CASES:
    dw = wire((E,), K, N, codec)
    sdws = {st: wire((), K, N, st) for st in shared}
    kw = {"out_scale": scale((E, K))} if scaled else {}
    for dname in ("float16", "bfloat16"):
        dt = getattr(mx, dname)
        h = (rng.standard_normal((T, R + 1, N)) * 0.02).astype(np.float32)
        h = mx.array(h).astype(dt)
        sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R + 1)).astype(np.float32))
        tag = f"{codec}/{dname}"
        res_ns[f"{tag}/mix_ns"] = kq.gather_qmv_mix_ns_kq(
            h[:, :R], dw, codec, inds, sc[:, :R], **kw)
        for st, sdw in sdws.items():
            skw = dict(kw)
            if scaled and st == "nvfp4":
                skw["shexp_scale"] = scale((1,))
            res[f"{tag}/mix_{st}"] = kq.gather_qmv_mix_kq(
                h, dw, sdw, codec, inds, sc, shexp_kquant_type=st, **skw)
# The ns down shares its kernel with the mix whose shared codec is the
# expert codec, and the log names a kernel once: the ns ops run first.
mx.eval(res_ns)
print("[four] ns done", file=sys.stderr, flush=True)
mx.eval(res)
res.update(res_ns)
np.savez(out_path, **{k: np.array(v.astype(mx.float32)) for k, v in res.items()})
"""
# (expert codec, shared-expert codecs of its mix, output scales): a qf
# codec kept on its plain kernels, a qf codec on the grouped qf loops, the
# output-scale codec with a scale on the experts and on its nvfp4 shared
# expert, and an Ext codec with an upcast shared expert.
FOUR_CASES = [
    ("q4_k", ("q4_k", "q6_k"), False),
    ("iq4_xs", ("iq4_xs", "q6_k"), False),
    ("nvfp4", ("nvfp4", "q8_0"), True),
    ("iq3_xxs", ("q6_k",), False),
]


def _four(tmp_path, env):
    out = tmp_path / f"four{len(env)}.npz"
    code = _FOUR_SNIPPET.replace("CASES", repr(FOUR_CASES))
    cenv = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    r = subprocess.run(
        [sys.executable, "-c", code, HERE, str(out)],
        capture_output=True,
        text=True,
        env={**cenv, "KQ_MOE_NX_LOG": "1", **env},
    )
    assert r.returncode == 0, r.stderr[-4000:]
    lines = r.stderr.splitlines()
    assert "[four] ns done" in lines, r.stderr[-4000:]
    cut = lines.index("[four] ns done")
    names = {ln.split()[1] for ln in lines if ln[:9] == "[kq_moe] "}
    ns_names = {ln.split()[1] for ln in lines[:cut] if ln[:9] == "[kq_moe] "}
    return np.load(out), names, ns_names


@pytest.mark.skipif(not NAX, reason="the 4-row grouped down is a NAX GPU default")
@pytest.mark.parametrize("qf_grp", [False, True], ids=["default", "group_qf"])
def test_group_mix_four_rows_default_keeps_the_route_bits(qf_grp, tmp_path):
    """The default 4-row grouped score-mixed down against the route 4 rows
    took before it (KQ_MOE_GROUP_MIX_M=none), with no shared expert and
    with each shared codec: a codec on the qf kernels keeps its bits, an
    output-scale codec with scales on the experts and the shared expert
    too, and an Ext codec matches within one output step. q4_k and nvfp4
    keep their plain qf downs at 4 rows by default and take the grouped qf
    down under KQ_MOE_GROUP_QF=1 (group_qf)."""
    lever = {}
    if qf_grp:
        for codec, _, _ in FOUR_CASES:
            lever.update(_qf_env(codec))
    got, names, ns_names = _four(tmp_path, lever)
    ref, ref_names, _ = _four(tmp_path, {**lever, "KQ_MOE_GROUP_MIX_M": "none"})
    assert not [n for n in ref_names if "_gather_qmv_mix_grp" in n], ref_names
    for codec, shared, _ in FOUR_CASES:
        grouped = qf_grp or codec not in QF or codec in QF_GRP
        own = [n for n in names if n.startswith(f"kq_{codec}_")]
        if not grouped:
            assert not [n for n in own if "_gather_qmv_mix_grp" in n], sorted(own)
            assert [n for n in own if "_qf_gather_qmv_mix_ns_" in n], sorted(own)
            continue
        want = f"{_stem(codec, codec)}_gather_qmv_mix_grp"
        assert [n for n in ns_names if n.startswith(want)], (want, sorted(ns_names))
        for sx in shared:
            want = f"{_stem(codec, sx)}_gather_qmv_mix_grp"
            assert [n for n in names if n.startswith(want)], (want, sorted(names))
    for key in ref.files:
        a, b = ref[key], got[key]
        codec, dname = key.split("/")[:2]
        assert np.isfinite(b).all() and np.abs(a).max() > 0, key
        if codec in QF:
            assert np.array_equal(a, b), (key, np.abs(a - b).max())
        else:
            rel = np.abs(a - b).max() / np.abs(a).max()
            assert rel <= STEP[dname], (key, rel)


_ABSENT_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import mlx.core as mx
import mlx_kquant as kq
from kqref import GT, is_synth, quants, synth_wire
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

codec, out_path = sys.argv[2], sys.argv[3]
E, R, D, F = (int(v) for v in sys.argv[4:8])
ABSENT = 0x80000000
rng = np.random.default_rng(47)

def wire(lead, n, k):
    bpb, wpb = CODEC_GEOMETRY[codec][2:]
    if is_synth(codec):
        blocks = int(np.prod(lead, dtype=np.int64)) * n * (k // wpb)
        w = synth_wire(rng, codec, bpb, blocks, d_range=(0.004, 0.01),
                       nvfp4_scales=(0x08, 0x19))
        return mx.array(w.reshape(*lead, n, (k // wpb) * bpb))
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, codec)
    mx.eval(wq)
    return wq

def dense(wq):
    a = np.array(wq)
    return np.stack([quants.dequantize(np.ascontiguousarray(a[e]), GT.Q8_0)
                     for e in range(a.shape[0])]).astype(np.float32)

def scale(shape):
    return mx.array(rng.uniform(0.5, 2.0, shape).astype(np.float32))

gw, uw, dw = wire((E,), F, D), wire((E,), F, D), wire((E,), D, F)
gkw, mkw = {}, {}
if codec == "nvfp4":
    gkw = dict(gate_scale=scale((E, F)), up_scale=scale((E, F)))
    mkw = dict(out_scale=scale((E, D)))
ref_w = (dense(gw), dense(uw), dense(dw)) if codec == "q8_0" else None
cases, res = [], {}
for T in (4, 2, 3, 5, 8, 16):
    inds = np.stack([rng.permutation(E)[:R] for _ in range(T)]).astype(np.uint32)
    for dname in ("float16", "bfloat16"):
        dt = getattr(mx, dname)
        x = mx.array((rng.standard_normal((T, D)) * 0.5).astype(np.float32))
        h = mx.array((rng.standard_normal((T, R, F)) * 0.05).astype(np.float32))
        x, h = x.astype(dt), h.astype(dt)
        sc = rng.uniform(0.05, 0.9, (T, R)).astype(np.float32)
        for keep in sorted({0, T // 2, T - 1}):
            # The rows past keep name no expert, and one pair of row 0.
            gone = np.zeros((T, R), bool)
            gone[keep + 1:] = True
            gone[0, R - 1] = True
            tag = f"{T}/{dname}/{keep}"
            res[f"{tag}/gone"] = mx.array(gone)
            cases.append((T, tag, x, h, inds, sc, gone))
            if ref_w is None:
                continue
            g, u, d = ref_w
            xf, hf = np.array(x.astype(mx.float32)), np.array(h.astype(mx.float32))
            glu = np.zeros((T, R, F), np.float32)
            y = np.zeros((T, D), np.float32)
            for t in range(T):
                for s in range(R):
                    if gone[t, s]:
                        continue
                    e = inds[t, s]
                    a = xf[t] @ g[e].T
                    glu[t, s] = a / (1.0 + np.exp(-a)) * (xf[t] @ u[e].T)
                    y[t] += sc[t, s] * (hf[t, s] @ d[e].T)
            res[f"{tag}/glu/dense"] = mx.array(glu)
            res[f"{tag}/mix/dense"] = mx.array(y)

# The kernel log names a kernel once, at its first dispatch: the marked
# calls run first, 4 rows ahead of the others, each count closed by a line.
last = None
for T, tag, x, h, inds, sc, gone in cases:
    if last is not None and T != last:
        print(f"[absent] cut {last}", file=sys.stderr, flush=True)
    last = T
    cut = mx.array(np.where(gone, np.uint32(ABSENT), inds))
    res[f"{tag}/glu/cut"] = kq.moe_glu_gather_kq(
        x, gw, uw, codec, cut, act="silu", absent=True, **gkw)
    res[f"{tag}/mix/cut"] = kq.gather_qmv_mix_ns_kq(
        h, dw, codec, cut, mx.array(sc), absent=True, **mkw)
    mx.eval(res[f"{tag}/glu/cut"], res[f"{tag}/mix/cut"])
print(f"[absent] cut {last}", file=sys.stderr, flush=True)
for T, tag, x, h, inds, sc, gone in cases:
    res[f"{tag}/glu/ref"] = kq.moe_glu_gather_kq(
        x, gw, uw, codec, mx.array(inds), act="silu", **gkw)
    res[f"{tag}/mix/ref"] = kq.gather_qmv_mix_ns_kq(
        h, dw, codec, mx.array(inds), mx.array(np.where(gone, 0, sc)), **mkw)
mx.eval(res)
np.savez(out_path, **{k: np.array(v.astype(mx.float32)) for k, v in res.items()})
"""
# (name, E, R, D, F): Inkling-2-Mini's experts (model width 2304, expert
# width 1152, top 8) on 16 experts, and the gmlx tiny Inkling-2 test model.
ABSENT_SHAPES = {"inkling2-mini": (16, 8, 2304, 1152), "tiny": (8, 2, 64, 32)}
ABSENT_REL = {"float16": 2e-3, "bfloat16": 3e-3}


@pytest.mark.parametrize("arm", ["1", None])
@pytest.mark.parametrize(
    "codec,shape,qf_grp",
    [
        ("q8_0", "inkling2-mini", False),
        ("q8_0", "tiny", False),
        ("pq2_0", "inkling2-mini", False),
        ("ptq1_0", "inkling2-mini", False),
        ("q4_0", "tiny", False),
        ("q4_0", "tiny", True),
        ("nvfp4", "inkling2-mini", False),
        ("nvfp4", "inkling2-mini", True),
    ],
)
def test_group_absent_rows_keep_the_route_bits(codec, shape, qf_grp, arm, tmp_path):
    """absent=True on the score-mixed down takes the route of the call
    without the marks: a marked pair adds nothing and the kept rows keep
    their bits at 2 to 16 rows, the 4-row grouped down (an Inkling-2 verify
    block) included. q4_0 and nvfp4 keep their plain qf downs by default
    and take the grouped qf down under KQ_MOE_GROUP_QF=1 (qf_grp). The GLU
    skips its grouped form, so its pairs keep their bits to 4 rows. Generic
    q8_0 is also checked against the f32 dense product, nvfp4 runs with
    output scales. KQ_MOE_TILE=0: the marked call skips the tiled down."""
    out = tmp_path / "absent.npz"
    cenv = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env = {**cenv, "KQ_MOE_TILE": "0", "KQ_MOE_NX_LOG": "1"}
    if qf_grp:
        env.update(_qf_env(codec))
    if arm is not None:
        env["KQ_MOE_GROUP"] = arm
    dims = [str(v) for v in ABSENT_SHAPES[shape]]
    r = subprocess.run(
        [sys.executable, "-c", _ABSENT_SNIPPET, HERE, codec, str(out), *dims],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    lines = r.stderr.splitlines()
    assert "[absent] cut 4" in lines, r.stderr[-4000:]
    four = {
        ln.split()[1]
        for ln in lines[: lines.index("[absent] cut 4")]
        if ln[:9] == "[kq_moe] "
    }
    res = np.load(out)
    bad = []
    for key in res.files:
        if not key.endswith("/gone"):
            continue
        tag = key[: -len("/gone")]
        T, dname, keep = tag.split("/")
        T, keep = int(T), int(keep)
        gone = res[key].astype(bool)
        live = np.arange(T) <= keep
        g, w = res[f"{tag}/glu/cut"], res[f"{tag}/glu/ref"]
        if g[gone].any() or (T <= 4 and not np.array_equal(g[~gone], w[~gone])):
            bad.append((tag, "glu", int((g[~gone] != w[~gone]).sum())))
        y, v = res[f"{tag}/mix/cut"], res[f"{tag}/mix/ref"]
        if y[~live].any() or not np.array_equal(y[live], v[live]):
            bad.append((tag, "mix", int((y[live] != v[live]).sum())))
        if f"{tag}/glu/dense" in res.files:
            for op, got in (("glu", g[~gone]), ("mix", y[live])):
                ref = res[f"{tag}/{op}/dense"][~gone if op == "glu" else live]
                rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-6)
                if not rel < ABSENT_REL[dname]:
                    bad.append((tag, f"{op} dense", float(rel)))
    assert not bad, bad
    grouped = (arm == "1" or (arm is None and NAX)) and (
        qf_grp or codec not in QF or codec in QF_GRP
    )
    assert bool([n for n in four if "_gather_qmv_mix_grp" in n]) == grouped, four


_QF_SNIPPET = r"""
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

codec, scodec, T, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(37)
E, N, K, R = 16, 256, 512, 8
def wire(lead, n, k, c):
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.1).astype(np.float32))
    im = mx.ones((k,), dtype=mx.float32) if c.startswith("iq") else None
    wq, _ = kq.quantize(w, c, im)
    mx.eval(wq)
    return wq
gw, uw, dw = wire((E,), N, K, codec), wire((E,), N, K, codec), wire((E,), K, N, codec)
sgw, suw = wire((), N, K, scodec), wire((), N, K, scodec)
# a router's picks: distinct within a row, shared between rows
inds = np.stack([rng.permutation(E)[:R] for _ in range(T)])
inds = mx.array(inds.astype(np.uint32))
x = mx.array((rng.standard_normal((T, K)) * 0.05).astype(np.float16))
h = mx.array((rng.standard_normal((T, R, N)) * 0.05).astype(np.float16))
sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R)).astype(np.float32))

def ops(a, b):
    return {
        "glu": kq.moe_glu_gather_kq(x[a:b], gw, uw, codec, inds[a:b], act="silu"),
        "shexp": kq.moe_glu_gather_shexp_kq(
            x[a:b], gw, uw, sgw, suw, codec, inds[a:b], act="silu",
            shexp_kquant_type=scodec),
        "mix_ns": kq.gather_qmv_mix_ns_kq(h[a:b], dw, codec, inds[a:b], sc[a:b]),
    }

wide = ops(0, T)
mx.eval(wide)
rows = [ops(t, t + 1) for t in range(T)]
mx.eval(rows)
res = dict(wide)
for k in wide:
    res[k + "/rows"] = mx.concatenate([r[k] for r in rows])
np.savez(out_path, **{k: np.array(v.astype(mx.float32)) for k, v in res.items()})
"""
_QF_R = 8  # routed slots of _QF_SNIPPET


def _qf_arm(codec, T, arm, tmp_path, env=None):
    """One call of T rows beside the same rows one at a time, with the tiled
    down at its default; arm None leaves KQ_MOE_GROUP unset. Returns the
    outputs and the kernel names."""
    out = tmp_path / "qf.npz"
    cenv = {**os.environ, "KQ_MOE_NX_LOG": "1", **(env or {})}
    cenv.pop("KQ_MOE_GROUP", None)
    if arm is not None:
        cenv["KQ_MOE_GROUP"] = arm
    r = subprocess.run(
        [sys.executable, "-c", _QF_SNIPPET, codec, "q6_k", str(T), str(out)],
        capture_output=True,
        text=True,
        env=cenv,
    )
    assert r.returncode == 0, (
        f"{codec} T={T} KQ_MOE_GROUP={arm} exited {r.returncode}\n"
        f"--- child stdout ---\n{r.stdout}\n--- child stderr ---\n{r.stderr}"
    )
    names = {ln.split()[1] for ln in r.stderr.splitlines() if ln[:9] == "[kq_moe] "}
    return np.load(out), names


def _close(got, key):
    a, b = got[key + "/rows"], got[key]
    return np.abs(a - b).max() <= STEP["float16"] * np.abs(a).max()


@pytest.mark.parametrize("T,arm", [(5, "1"), (8, "1"), (16, "1"), (8, None)])
@pytest.mark.parametrize("codec", ["q4_k", "iq4_xs"])
def test_group_qf_default_form(codec, T, arm, tmp_path):
    """The default form of a qf codec at 5, 8 and 16 rows, each row beside
    the one-row call. q4_k keeps its plain qf GLUs, and iq4_xs runs the
    grouped qf GLUs. On GPUs of 40 cores or fewer q4_k takes the dense shared
    expert route at every width and iq4_xs stands it down from 7 rows; on GPUs
    with more than 40 cores both stay fused below 7 rows and take the dense
    route from 7 rows. Both keep the bits of the one-row calls in the routed
    slots. On GPUs of 40 cores or fewer with the tensor-op units the down is
    tiled from 8 rows, where a row's bits depend on the width; elsewhere it
    keeps the form and the bits of the GLU."""
    got, names = _qf_arm(codec, T, arm, tmp_path)
    grp = codec in QF_GRP and (arm == "1" or NAX)
    t = "float16_t"
    for want in (
        f"kq_{codec}_qf_sx_{codec}_moe_glu_gather_shexp_grp_silu_{t}",
        f"kq_{codec}_qf_sx_q6_k_moe_glu_gather_shexp_grp_silu_{t}",
    ):
        assert (want in names) == grp, (want, sorted(names))
    if not grp:
        assert not [n for n in names if "_grp" in n], sorted(names)
        assert f"kq_{codec}_qf_moe_glu_gather_silu_{t}" in names, sorted(names)
    dense = any("kq_moe_shexp_glu_pre" in n for n in names)
    want_dense = T >= 7 if kq.gpu_core_count() > 40 else (not grp or T < 7)
    assert dense == want_dense, sorted(names)
    for key in ("glu", "shexp", "mix_ns"):
        assert np.isfinite(got[key]).all() and np.abs(got[key]).max() > 0, key
    assert np.array_equal(got["glu"], got["glu/rows"])
    routed = np.s_[:, :_QF_R]
    assert np.array_equal(got["shexp"][routed], got["shexp/rows"][routed])
    tiled = NAX and T >= 8 and kq.gpu_core_count() <= 40
    assert any("_gather_qmv_mix_tl_" in n for n in names) == tiled, sorted(names)
    if tiled:
        assert _close(got, "mix_ns")
    else:
        mix = f"kq_{codec}_qf_sx_{codec}_gather_qmv_mix_grp_{t}"
        assert (mix in names) == grp, sorted(names)
        assert np.array_equal(got["mix_ns"], got["mix_ns/rows"])


_WIDE_SNIPPET = r"""
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

T, NS = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(41)
E, N, K, R = 12, 256, 512, 5
def wire(lead, n, k, c):
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq
dw, sdw = wire((E,), K, N, "q4_k"), wire((), K, NS * N, "q6_k")
inds = np.stack([rng.permutation(E)[:R] for _ in range(T)])
h = mx.array((rng.standard_normal((T, R + NS, N)) * 0.02).astype(np.float16))
sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R)).astype(np.float32))
mx.eval(kq.gather_qmv_mix_kq(
    h, dw, sdw, "q4_k", mx.array(inds.astype(np.uint32)), sc,
    shexp_kquant_type="q6_k"))
print("\n".join(kq.kernel_keys()))
"""


@pytest.mark.parametrize(
    "T,ns,levers,grouped,routed",
    [
        (6, 2, {}, True, True),
        (7, 2, {}, True, False),
        (7, 2, {"KQ_MOE_GROUP_MIX_MIN_T": "8"}, False, True),
        (7, 1, {}, False, True),
        (7, 1, {"KQ_MOE_GROUP_QF": "0"}, True, False),
    ],
)
def test_group_shared_down_route(T, ns, levers, grouped, routed, tmp_path):
    """The dense route of a q4_k down's shared expert follows the down's own
    kernel: it stands down from 7 rows where the down runs grouped, and
    stays beside a plain down. A shared expert two slots wide has no qf
    kernel, so that down runs the grouped Ext kernel at the default levers.
    A down that is handed the route's product has a key ending in "_os32"."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env.update(KQ_GPU_CORES="40", KQ_MOE_GROUP="1", KQ_MOE_TILE="0", **levers)
    r = subprocess.run(
        [sys.executable, "-c", _WIDE_SNIPPET, str(T), str(ns)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    down = [k for k in r.stdout.split() if "_gather_qmv_mix_" in k]
    assert len(down) == 1, down
    assert ("_gather_qmv_mix_grp_" in down[0]) == grouped, down
    assert down[0].endswith("_os32") == routed, down


@pytest.mark.parametrize("lever", ["1", "0"])
def test_group_qf_lever(lever, tmp_path):
    """KQ_MOE_GROUP_QF=1 puts q4_k on the grouped qf GLUs, with the bits of
    the one-row calls, and 0 on the grouped Ext GLUs, within one output
    step of them."""
    got, names = _qf_arm("q4_k", 8, "1", tmp_path, {"KQ_MOE_GROUP_QF": lever})
    grp = {n for n in names if "_moe_glu_gather_shexp_grp_silu" in n}
    stem = "kq_q4_k_qf_sx_" if lever == "1" else "kq_q4_k_sx_"
    for sx in ("q4_k", "q6_k"):
        want = f"{stem}{sx}_moe_glu_gather_shexp_grp_silu"
        assert [n for n in grp if n.startswith(want)], (want, sorted(names))
    assert all(n.startswith(stem) for n in grp), sorted(grp)
    if lever == "1":
        assert np.array_equal(got["glu"], got["glu/rows"])
    else:
        assert _close(got, "glu")


_WIDE_SHEXP_SNIPPET = r"""
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

codec, scodec, T, K, N = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
)
rng = np.random.default_rng(53)
E, R = 12, 4

def wire(shape, c):
    if c == "bf16":
        return mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32)).astype(
            mx.bfloat16
        )
    w = mx.array((rng.standard_normal(shape) * 0.1).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq

gw, uw = wire((E, N, K), codec), wire((E, N, K), codec)
dw = wire((E, K, N), codec)
sgw, suw = wire((N, K), scodec), wire((N, K), scodec)
sdw = wire((K, N), scodec)
x = mx.array((rng.standard_normal((T, K)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
h = mx.array((rng.standard_normal((T, R + 1, N)) * 0.1).astype(np.float32)).astype(
    mx.bfloat16
)
inds = mx.array(np.stack([rng.permutation(E)[:R] for _ in range(T)]).astype(np.uint32))
sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R + 1)).astype(np.float32))
g = kq.moe_glu_gather_shexp_kq(
    x, gw, uw, sgw, suw, codec, inds, act="silu", shexp_kquant_type=scodec
)
m = kq.gather_qmv_mix_kq(h, dw, sdw, codec, inds, sc, shexp_kquant_type=scodec)
mx.eval(g, m)
assert mx.all(mx.isfinite(g)).item() and mx.all(mx.isfinite(m)).item()
print("\n".join(kq.kernel_keys()))
"""


@pytest.mark.parametrize(
    "cores,codec,scodec,T,K,N,want_glu,want_mix,extra",
    [
        ("80", "q8_0", "q8_0", 6, 512, 256, False, False, {}),
        ("80", "q8_0", "q8_0", 7, 512, 256, True, True, {}),
        ("80", "q8_0", "q8_0", 16, 512, 256, True, True, {}),
        ("80", "q8_0", "q8_0", 5, 512, 256, True, True, {"KQ_MOE_SHEXP_DENSE": "4"}),
        ("80", "q8_0", "q8_0", 8, 512, 256, False, False, {"KQ_MOE_SHEXP_DENSE": "0"}),
        ("80", "q8_0", "bf16", 8, 512, 256, False, False, {}),
        ("80", "q5_k", "q8_0", 7, 512, 512, True, False, {}),
        ("80", "q5_k", "q8_0", 7, 512, 768, True, True, {}),
        ("80", "q5_k", "q8_0", 7, 512, 512, True, True, {"KQ_MOE_QF_HALF": "0"}),
        ("80", "q5_k", "q8_0", 8, 512, 512, True, True, {}),
        ("40", "q8_0", "q8_0", 6, 512, 256, True, True, {}),
        ("40", "q8_0", "q8_0", 8, 512, 256, False, False, {"KQ_MOE_TILE": "0"}),
    ],
)
def test_wide_gpu_shexp_dense_route(
    cores, codec, scodec, T, K, N, want_glu, want_mix, extra
):
    """On >40-core GPUs quantized shared experts take the dense matmul route
    from 7 rows (8 rows for q5_k K<=512 down), while bf16 shared experts stay
    fused and <=40-core GPUs keep their prior routing."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env.update(KQ_GPU_CORES=cores, KQ_MOE_GROUP="1", **extra)
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            _WIDE_SHEXP_SNIPPET,
            codec,
            scodec,
            str(T),
            str(K),
            str(N),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    keys = r.stdout.split()
    glu_pre = any("kq_moe_shexp_glu_pre" in k for k in keys)
    down = [k for k in keys if "_gather_qmv_mix_" in k]
    assert len(down) == 1, keys
    assert glu_pre == want_glu, keys
    assert down[0].endswith("_os32") == want_mix, keys


_LARGE_MOE_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import mlx.core as mx
import mlx_kquant as kq
from kqref import synth_wire
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

codec, scodec, T, K, N = (
    sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)
rng = np.random.default_rng(59)
E, R = 2, 2

def wire(lead, n, k, c):
    bpb, wpb = CODEC_GEOMETRY[c][2:]
    blocks = int(np.prod(lead, dtype=np.int64)) * n * (k // wpb)
    w = synth_wire(rng, c, bpb, blocks, d_range=(0.004, 0.01))
    return mx.array(w.reshape(*lead, n, (k // wpb) * bpb))

gw, uw = wire((E,), N, K, codec), wire((E,), N, K, codec)
dw = wire((E,), K, N, codec)
sgw, suw = wire((), N, K, scodec), wire((), N, K, scodec)
sdw = wire((), K, N, scodec)
x = mx.array((rng.standard_normal((T, K)) * 0.1).astype(np.float32)).astype(
    mx.bfloat16
)
h = mx.array((rng.standard_normal((T, R + 1, N)) * 0.1).astype(np.float32)).astype(
    mx.bfloat16
)
inds = mx.array(np.tile(np.arange(R, dtype=np.uint32), (T, 1)))
sc = mx.array(rng.uniform(0.05, 0.9, size=(T, R + 1)).astype(np.float32))
g = kq.moe_glu_gather_shexp_kq(
    x, gw, uw, sgw, suw, codec, inds, act="silu", shexp_kquant_type=scodec
)
m = kq.gather_qmv_mix_kq(h, dw, sdw, codec, inds, sc, shexp_kquant_type=scodec)
mx.eval(g, m)
assert mx.all(mx.isfinite(g)).item() and mx.all(mx.isfinite(m)).item()
print("\n".join(kq.kernel_keys()))
"""


@pytest.mark.parametrize(
    "codec,scodec,T,K,N,want_dense,want_glu_grp,want_mix_grp",
    [
        ("mxfp4", "q8_0", 6, 4096, 2048, True, True, True),
        ("mxfp4", "q8_0", 4, 4096, 2048, False, False, True),
        ("mxfp4", "q8_0", 6, 512, 256, False, False, False),
        ("iq2_xxs", "q8_0", 5, 4096, 2048, True, True, True),
        ("iq2_xxs", "q8_0", 4, 4096, 2048, False, False, True),
    ],
)
def test_large_moe_shexp_dense_and_mxfp4_group(
    codec, scodec, T, K, N, want_dense, want_glu_grp, want_mix_grp
):
    """On large MoE shapes (N * K >= 8M) on >40-core GPUs, quantized shared
    experts take the dense route from 5 rows and mxfp4 takes its grouped qf
    kernels; smaller shapes keep the 7-row floor and plain mxfp4 qf."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env.update(KQ_GPU_CORES="80", KQ_MOE_GROUP="1")
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            _LARGE_MOE_SNIPPET,
            HERE,
            codec,
            scodec,
            str(T),
            str(K),
            str(N),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    keys = r.stdout.split()
    glu_pre = any("kq_moe_shexp_glu_pre" in k for k in keys)
    glu = [k for k in keys if "_moe_glu_gather_shexp_" in k]
    down = [k for k in keys if "_gather_qmv_mix_" in k]
    assert len(glu) == 1 and len(down) == 1, keys
    assert glu_pre == want_dense, keys
    assert down[0].endswith("_os32") == want_dense, keys
    assert ("_grp_" in glu[0]) == want_glu_grp, keys
    assert ("_grp_" in down[0]) == want_mix_grp, keys

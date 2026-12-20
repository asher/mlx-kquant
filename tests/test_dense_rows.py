"""Dense row-class kernel (kq_dense_rows.h): quantized_matmul at 2 to 16 rows.

On a NAX GPU, transposed quantized_matmul calls from the codec's entry (ENTRY
below, or KQ_DENSE_ROWS_MIN_M on every codec) to 16 rows run one kernel that
decodes each weight once and applies it to every row. Every codec
quantized_matmul serves has a kernel, in the kq_verify_nax.h decode form where
the codec has one and fits the weight, and in the mat-vec chunk decode form
otherwise (KQ_DENSE_ROWS_FORM pins one form).

Checked here: the kernel each call dispatches, each codec on both forms
and both activation types against a float64 reference from kq.dequantize
weights, and a row's bits across every split of 16 rows (an M-row call
equals the same rows inside any other call of the kernel), on the default
entry and with KQ_DENSE_ROWS_MIN_M at 2 and 1. The output scale, the LoRA
epilogue and quantized_matmul_multi ride the same kernel, the last in one
dispatch under KQ_DENSE_ROWS_MULTI=1.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest
from kqref import is_synth, synth_wire
from qmm_probe import run_probe

import mlx_kquant as kq
from mlx_kquant.codec_geometry import CODEC_GEOMETRY, DECODE_ONLY_CODECS

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not kq.nax_available(),
    reason="NAX GPU route",
)

CODECS = [c for c in kq.codecs() if kq.codec_has_matmul(c)]
DTYPES = [mx.bfloat16, mx.float16]
R1 = {mx.bfloat16: 6e-3, mx.float16: 1e-3}
# Codecs with a kq_verify_nax.h decode form, and the K step it needs.
NAX_FORM = {
    "pq2_0": 128,
    "q2_0": 128,
    "nvfp4": 128,
    "q4_0": 64,
    "q4_1": 64,
    "q8_0": 128,
    "q4_k": 256,
    "q5_k": 256,
    "q6_k": 256,
    "q3_k": 256,
    "q2_k": 256,
    "iq4_xs": 256,
    "iq4_nl": 256,
}
N = 200
# The rows each codec's entry takes by default: from the first value in the
# class of 2 to 8 rows and from the second in the class of 9 to 16, 0 for
# none (kq_dense_rows_entry in src/kquant_matmul.cpp).
ENTRY = {
    "q8_0": (2, 9),
    "q5_k": (2, 9),
    "q3_k": (2, 9),
    "iq4_xs": (2, 9),
    "iq4_nl": (2, 9),
    "q6_k": (3, 9),
    "q4_k": (3, 9),
    "q2_k": (3, 9),
    "q4_0": (3, 9),
    "q4_1": (3, 9),
    "q2_0": (3, 9),
    "nvfp4": (3, 9),
    "iq1_s": (3, 9),
    "q5_0": (4, 9),
    "q5_1": (4, 9),
    "iq1_m": (4, 9),
    "iq2_xxs": (5, 9),
    "iq2_s": (6, 9),
    "iq3_s": (8, 9),
    "pq2_0": (3, 0),
    "iq3_xxs": (0, 12),
}


def served(codec, m):
    lo, hi = ENTRY.get(codec, (0, 0))
    first = lo if m <= 8 else hi
    return 2 <= m <= 16 and first > 0 and m >= first


LEVERS = (
    "KQ_DENSE_ROWS",
    "KQ_DENSE_ROWS_MIN_M",
    "KQ_DENSE_ROWS_FORM",
    "KQ_DENSE_ROWS_MULTI",
    "KQ_DENSE_ROWS_NSG",
    "KQ_DENSE_ROWS_SPLIT",
    "KQ_VERIFY_NAX_NVFP4_SB",
)


# The forms a test runs: (KQ_DENSE_ROWS_FORM, K). 512 takes the decode form
# where the codec has one; the chunk form takes units of 128 weights or more
# at 512 and, on blocks under 128 weights, one block at 320.
FORMS = {"nax": ("1", 512), "chunk": ("2", 512), "chunk1": ("2", 320)}


_W = {}


def _weight(codec, n, k):
    key = (codec, n, k)
    if key not in _W:
        _, _, bpb, wpb = CODEC_GEOMETRY[codec]
        if is_synth(codec) or codec in DECODE_ONLY_CODECS:
            rng = np.random.default_rng(n * 131 + k)
            wire = synth_wire(rng, codec, bpb, n * (k // wpb))
            w = mx.array(wire.reshape(n, (k // wpb) * bpb))
        else:
            wf = mx.random.normal((n, k), key=mx.random.key(n * 7 + k)) * 0.1
            w, _ = kq.quantize(wf, codec)
        mx.eval(w)
        wd = np.array(
            kq.dequantize(w, mx.zeros((1,), mx.uint8), codec, dtype=mx.float32)
        )
        _W[key] = (w, wd.astype(np.float64))
    return _W[key]


def _mm(x, w, codec, **kw):
    return kq.quantized_matmul(
        x, w, mx.zeros((1,), mx.uint8), codec, transpose=True, **kw
    )


@pytest.fixture
def levers(monkeypatch):
    for k in LEVERS:
        monkeypatch.delenv(k, raising=False)
    # Past 40 cores the q8_0 split-K kernel over rows takes some of the
    # shapes here (test_q8_0_splitk_rows.py); these tests check the row
    # kernel.
    monkeypatch.setenv("KQ_QMV_SPLITK_ROWS", "0")

    def set_(**kv):
        for k, v in kv.items():
            monkeypatch.setenv(k, str(v))

    return set_


def test_rows_dispatch():
    """The kernel of each width: the row kernel on the rows the codec's
    entry takes and under KQ_DENSE_ROWS_MIN_M, the routes before it on the
    other rows, under KQ_DENSE_ROWS=0 and under a lever that forces one."""
    clear = {
        "KQ_DENSE_ROWS": None,
        "KQ_DENSE_ROWS_MIN_M": None,
        "KQ_VERIFY_NAX": None,
        "KQ_NAX_QMV": None,
        "KQ_QMM_SPLITK_NAX": None,
    }
    calls, want = [], []

    def add(codec, m, rows, **env):
        calls.append(
            {"codec": codec, "n": N, "shape": [m, 512], "env": {**clear, **env}}
        )
        want.append((codec, m, rows))

    for codec in CODECS:
        for m in (1, 2, 3, 4, 5, 6, 8, 9, 12, 16):
            add(codec, m, served(codec, m))
        add(codec, 8, False, KQ_DENSE_ROWS="0")
        add(codec, 2, True, KQ_DENSE_ROWS_MIN_M="2")
        add(codec, 1, True, KQ_DENSE_ROWS_MIN_M="1")
        add(codec, 16, True, KQ_DENSE_ROWS_MIN_M="2")
    # A lever that forces another route at the call's M takes precedence.
    add("q6_k", 8, False, KQ_VERIFY_NAX="2")
    add("q6_k", 8, False, KQ_NAX_QMV="8")
    add("q6_k", 8, False, KQ_QMM_SPLITK_NAX="1")
    res = run_probe(calls, env={"KQ_QMM_LOG": "1"}, check=False)
    for r, (codec, m, rows) in zip(res, want, strict=True):
        names = [name for name, _ in r["kernels"]]
        assert r["error"] is None, (codec, m, r["error"])
        assert any("_rows_" in n for n in names) == rows, (codec, m, names)
        if rows:
            gen = f"kquant_{codec}_gen_rows_" in names[0]
            assert gen == (codec not in NAX_FORM), (codec, names)
            assert len(names) == 1, (codec, m, names)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "f16"])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("codec", CODECS)
def test_rows_reference_and_splits(codec, form, dtype, levers):
    """Against the float64 reference at 16 rows, and every row's bits
    across the splits of 16 rows from one row up (KQ_DENSE_ROWS_MIN_M=1)."""
    if form == "nax" and codec not in NAX_FORM:
        pytest.skip("no kq_verify_nax.h decode form")
    if codec == "mxfp4" and dtype == mx.float16:
        pytest.skip("mxfp4 weights are held in x's type: bfloat16 x only")
    if form == "chunk1" and CODEC_GEOMETRY[codec][3] >= 128:
        pytest.skip("units of one block are the 128-weight form")
    form, k = FORMS[form]
    w, wd = _weight(codec, N, k)
    x = mx.random.normal((16, k), key=mx.random.key(5)).astype(dtype)
    levers(KQ_DENSE_ROWS_MIN_M=1, KQ_DENSE_ROWS_FORM=form)
    full = _mm(x, w, codec)
    mx.eval(full)
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T
    got = np.array(full.astype(mx.float32)).astype(np.float64)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < R1[dtype], (codec, form, rel)
    for m in range(1, 16):
        for lo in sorted({0, 16 - m}):
            part = _mm(x[lo : lo + m], w, codec)
            assert mx.array_equal(part, full[lo : lo + m]).item(), (codec, form, m, lo)


@pytest.mark.parametrize("entry", [None, 2])
@pytest.mark.parametrize("codec", ["q6_k", "q8_0", "q4_k", "iq4_xs", "q5_0", "iq2_xxs"])
def test_rows_splits_from_entry(codec, entry, levers):
    """From the entry (the codec's default, then KQ_DENSE_ROWS_MIN_M=2) to
    16 rows, a row gives the same bits whatever rows ran with it."""
    if entry is not None:
        levers(KQ_DENSE_ROWS_MIN_M=entry)
    assert ENTRY[codec][1] == 9
    first = entry or ENTRY[codec][0]
    w, _ = _weight(codec, N, 512)
    x = mx.random.normal((16, 512), key=mx.random.key(9)).astype(mx.bfloat16)
    full = _mm(x, w, codec)
    for m in range(first, 16):
        for lo in range(0, 16 - m + 1, 3):
            part = _mm(x[lo : lo + m], w, codec)
            assert mx.array_equal(part, full[lo : lo + m]).item(), (codec, m, lo)


@pytest.mark.parametrize("form", ["1", "2"])
def test_rows_out_scale(form, levers):
    """nvfp4's output scale, per column, on both forms."""
    levers(KQ_DENSE_ROWS_FORM=form)
    k = 512
    w, wd = _weight("nvfp4", N, k)
    s = mx.random.uniform(0.5, 2.0, (N,), key=mx.random.key(3)).astype(mx.float32)
    x = mx.random.normal((8, k), key=mx.random.key(4)).astype(mx.bfloat16)
    y = _mm(x, w, "nvfp4", out_scale=s)
    ref = (np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T) * np.array(s)
    got = np.array(y.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < R1[mx.bfloat16]


@pytest.mark.parametrize("codec", ["q6_k", "q8_0", "iq3_xxs"])
def test_rows_lora(codec, levers):
    """The LoRA epilogue adds rows * (x @ A) @ B to the row kernel's output."""
    levers(KQ_DENSE_ROWS_MIN_M=2)
    k, r = 512, 8
    w, _ = _weight(codec, N, k)
    x = mx.random.normal((8, k), key=mx.random.key(6)).astype(mx.bfloat16)
    a = (mx.random.normal((k, r), key=mx.random.key(7)) * 0.05).astype(mx.bfloat16)
    b = (mx.random.normal((r, N), key=mx.random.key(8)) * 0.05).astype(mx.bfloat16)
    rows = mx.ones((8,), mx.float32)
    base = _mm(x, w, codec)
    y = _mm(x, w, codec, lora_a=a, lora_b=b, lora_rows=rows)
    want = base.astype(mx.float32) + (x @ a).astype(mx.float32) @ b.astype(mx.float32)
    err = mx.abs(y.astype(mx.float32) - want).max().item()
    assert err < 0.05 * mx.abs(want).max().item(), (codec, err)


@pytest.mark.parametrize("codec", ["q6_k", "q8_0", "q4_k", "q5_0", "iq3_xxs"])
@pytest.mark.parametrize("m", [3, 6, 16])
def test_rows_multi(codec, m, levers):
    """quantized_matmul_multi on weights the row kernel serves gives each
    output the bits of quantized_matmul on its weight: two to four weights
    in one dispatch and more in groups of four under KQ_DENSE_ROWS_MULTI=1,
    one dispatch a weight by default. The widths give the weights of a
    dispatch different simdgroup counts."""
    levers(KQ_DENSE_ROWS_MIN_M=2)
    k = 512
    ws = [_weight(codec, n, k)[0] for n in (48, 160, 1000, 200, 33, 2048)]
    x = mx.random.normal((m, k), key=mx.random.key(10)).astype(mx.bfloat16)
    single = [_mm(x, w, codec) for w in ws]
    mx.eval(single)
    for count in (2, 3, 4, 6):
        for multi in ("1", "0"):
            levers(KQ_DENSE_ROWS_MULTI=multi)
            ys = kq.quantized_matmul_multi(x, ws[:count], codec)
            for y, want in zip(ys, single, strict=False):
                assert mx.array_equal(y, want).item(), (codec, m, count, multi)


def test_rows_multi_dispatch():
    """The dispatches of a multi call under KQ_DENSE_ROWS_MULTI=1: one for up
    to four weights the row kernel serves, and one a weight with it at 0."""
    off = {"KQ_DENSE_ROWS_MULTI": "1"}
    calls = [
        {"codec": "q6_k", "n": 48, "shape": [6, 512], "multi": [160, 1000], "env": off},
        {"codec": "q5_0", "n": 48, "shape": [16, 512], "multi": [160], "env": off},
        {
            "codec": "q6_k",
            "n": 48,
            "shape": [6, 512],
            "multi": [160, 1000],
            "env": {"KQ_DENSE_ROWS_MULTI": "0"},
        },
    ]
    env = {"KQ_QMM_LOG": "1", "KQ_DENSE_ROWS_MIN_M": "2"}
    res = run_probe(calls, env=env, check=False)
    for r, (count, one) in zip(res, [(3, True), (2, True), (3, False)], strict=True):
        names = [name for name, _ in r["kernels"]]
        assert r["error"] is None, r["error"]
        assert all("_rows_" in n for n in names), names
        if one:
            assert len(names) == 1 and f"_multi{count}" in names[0], names
        else:
            assert len(names) == count and "_multi" not in "".join(names), names


@pytest.mark.parametrize("codec", ["q6_k", "q8_0"])
def test_rows_multi_ksplit(codec, levers, monkeypatch):
    """Past 40 cores q6_k and q8_0 split K from K 8192 (kq_rows_split): N
    1536, 2048 and 3072 here at 80 cores (48, 64 and 96 threadgroups).
    quantized_matmul_multi under KQ_DENSE_ROWS_MULTI=1 runs such weights as
    their single calls, split-K kernels and folds in place of one unsplit
    multi dispatch, with the same bits."""
    k = 8192
    probe_env = {
        "KQ_QMM_LOG": "1",
        "KQ_DENSE_ROWS_MIN_M": "2",
        "KQ_GPU_CORES": "80",
        "KQ_QMV_SPLITK_ROWS": "0",
    }
    call = {"codec": codec, "n": 1536, "shape": [8, k], "multi": [2048, 3072]}
    calls = [{**call, "env": {"KQ_DENSE_ROWS_MULTI": "1"}}]
    res = run_probe(calls, env=probe_env, check=False)
    names = [name for name, _ in res[0]["kernels"]]
    assert res[0]["error"] is None, res[0]["error"]
    assert sum("_ks2" in n for n in names) == 3, names
    assert not any("_multi" in n for n in names), names
    monkeypatch.setenv("KQ_GPU_CORES", "80")
    levers(KQ_DENSE_ROWS_MIN_M=2)
    ws = [_weight(codec, n, k)[0] for n in (1536, 2048, 3072)]
    x = mx.random.normal((8, k), key=mx.random.key(15)).astype(mx.bfloat16)
    single = [_mm(x, w, codec) for w in ws]
    mx.eval(single)
    levers(KQ_DENSE_ROWS_MULTI=1)
    for count in (2, 3):
        ys = kq.quantized_matmul_multi(x, ws[:count], codec)
        for y, want in zip(ys, single, strict=False):
            assert mx.array_equal(y, want).item(), (codec, count)


@pytest.mark.parametrize("split", [2, 3, 8])
@pytest.mark.parametrize("form", ["nax", "chunk"])
@pytest.mark.parametrize("codec", ["q8_0", "q6_k", "q4_k", "iq3_xxs"])
def test_rows_ksplit(codec, form, split, levers):
    """KQ_DENSE_ROWS_SPLIT: K split over threadgroup rows, the shares added
    by the split-K fold. Against the float64 reference and the unsplit
    kernel at 16 rows, with shares of unequal unit counts (3 of 8 units),
    and every row's bits across the splits of 16 rows at one K split."""
    if form == "nax" and codec not in NAX_FORM:
        pytest.skip("no kq_verify_nax.h decode form")
    form, _ = FORMS[form]
    k = 1024
    w, wd = _weight(codec, N, k)
    x = mx.random.normal((16, k), key=mx.random.key(12)).astype(mx.bfloat16)
    levers(KQ_DENSE_ROWS_MIN_M=1, KQ_DENSE_ROWS_FORM=form)
    plain = _mm(x, w, codec)
    levers(KQ_DENSE_ROWS_SPLIT=split)
    full = _mm(x, w, codec)
    mx.eval(plain, full)
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T
    for y in (plain, full):
        got = np.array(y.astype(mx.float32)).astype(np.float64)
        assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < R1[mx.bfloat16]
    diff = mx.abs(full.astype(mx.float32) - plain.astype(mx.float32)).max().item()
    assert diff <= 2e-2 * mx.abs(plain.astype(mx.float32)).max().item(), diff
    for m in (1, 3, 8, 9):
        part = _mm(x[:m], w, codec)
        assert mx.array_equal(part, full[:m]).item(), (codec, form, split, m)


@pytest.mark.parametrize(
    "n, k, cores, kname",
    [
        (2112, 2816, None, "_nsg6"),
        (2560, 12800, "80", "_nsg7_ks2"),
    ],
    ids=["11_units_over_6", "25_units_a_share_over_7"],
)
def test_rows_simdgroups_that_do_not_divide_the_units(
    n, k, cores, kname, levers, monkeypatch
):
    """The starved-grid count need not divide the units (kq_rows_nsg): q4_k's
    11 units over 6 simdgroups, and at 80 cores a K split into shares of 25
    units over 7. Against the float64 reference, and every row's bits at 2
    and 3 of 4 rows."""
    env = {"KQ_QMM_LOG": "1"}
    if cores:
        env["KQ_GPU_CORES"] = cores
        monkeypatch.setenv("KQ_GPU_CORES", cores)
    res = run_probe([{"codec": "q4_k", "n": n, "shape": [4, k]}], env=env, check=False)
    names = [name for name, _ in res[0]["kernels"]]
    assert res[0]["error"] is None, res[0]["error"]
    assert any("_rows_" in nm and nm.endswith(kname) for nm in names), names
    w, wd = _weight("q4_k", n, k)
    x = mx.random.normal((4, k), key=mx.random.key(16)).astype(mx.bfloat16)
    full = _mm(x, w, "q4_k")
    mx.eval(full)
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T
    got = np.array(full.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < R1[mx.bfloat16]
    levers(KQ_DENSE_ROWS_MIN_M=2)
    for lo, m in ((0, 2), (1, 3), (2, 2)):
        part = _mm(x[lo : lo + m], w, "q4_k")
        assert mx.array_equal(part, full[lo : lo + m]).item(), (lo, m)
    _W.pop(("q4_k", n, k), None)


def test_rows_ksplit_dispatch_and_out_scale(levers):
    """A K split runs the row kernel on a (tiles, split) grid, and nvfp4's
    output scale lands once, in the split-K fold."""
    calls = [
        {
            "codec": "q8_0",
            "n": N,
            "shape": [6, 1024],
            "env": {"KQ_DENSE_ROWS_SPLIT": "4", "KQ_QMV_SPLITK_ROWS": "0"},
        }
    ]
    res = run_probe(calls, env={"KQ_QMM_LOG": "1"}, check=False)
    names = [name for name, _ in res[0]["kernels"]]
    assert res[0]["error"] is None, res[0]["error"]
    assert len(names) == 1 and "_rows_" in names[0] and "_ks4" in names[0], names
    assert res[0]["kernels"][0][1] == (7, 4, 1), res[0]["kernels"]
    k = 1024
    w, wd = _weight("nvfp4", N, k)
    s = mx.random.uniform(0.5, 2.0, (N,), key=mx.random.key(13)).astype(mx.float32)
    x = mx.random.normal((8, k), key=mx.random.key(14)).astype(mx.bfloat16)
    levers(KQ_DENSE_ROWS_SPLIT=4)
    y = _mm(x, w, "nvfp4", out_scale=s)
    ref = (np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T) * np.array(s)
    got = np.array(y.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < R1[mx.bfloat16]


def test_rows_nvfp4_2block_and_nsg8_routing():
    """In dense_rows, nvfp4 takes the 2-block (128-weight) kernel rather than
    nvfp4_sb and uses 8 simdgroups per threadgroup on >40-core trunk shapes
    (32 < tgs <= 1024, units >= 16), while keeping narrower grids, wider grids,
    fewer than 16 units, and <=40-core GPUs on their own nsg counts."""
    base_env = {
        "KQ_QMM_LOG": "1",
        "KQ_GPU_CORES": "80",
        "KQ_DENSE_ROWS_NSG": "0",
        "KQ_VERIFY_NAX_NVFP4_SB": "",
    }
    calls = [
        # Trunk where old rule picked 2 (tgs=512, units=16): new rule picks 8.
        {"codec": "nvfp4", "n": 16384, "shape": [16, 2048]},
        # Narrow grid (tgs=8 <= 32): stays on 16.
        {"codec": "nvfp4", "n": 256, "shape": [16, 2048]},
        # Wide grid (tgs=1152 > 1024): stays on 4, still 2-block (not sb).
        {"codec": "nvfp4", "n": 36864, "shape": [16, 2048]},
        # Fewer than 16 units (units=12, tgs=256): stays on 4.
        {"codec": "nvfp4", "n": 8192, "shape": [16, 1536]},
        # <=40 cores keeps the trunk shape on 2 (not 8).
        {
            "codec": "nvfp4",
            "n": 16384,
            "shape": [16, 2048],
            "env": {"KQ_GPU_CORES": "40"},
        },
        # Explicit KQ_VERIFY_NAX_NVFP4_SB=1 forces nvfp4_sb (last so env stays clean).
        {
            "codec": "nvfp4",
            "n": 4096,
            "shape": [16, 2048],
            "env": {"KQ_VERIFY_NAX_NVFP4_SB": "1", "KQ_GPU_CORES": "80"},
        },
    ]
    res = run_probe(calls, env=base_env, check=False)
    for item in res:
        assert item["error"] is None, item["error"]
    names = [[name for name, _ in item["kernels"]] for item in res]
    assert len(names[0]) == 1 and "kquant_nvfp4_rows_" in names[0][0], names[0]
    assert "_nsg8" in names[0][0] and "_r16_" in names[0][0], names[0]
    assert len(names[1]) == 1 and "kquant_nvfp4_rows_" in names[1][0], names[1]
    assert "_nsg16" in names[1][0], names[1]
    assert len(names[2]) == 1 and "kquant_nvfp4_rows_" in names[2][0], names[2]
    assert "_nsg4" in names[2][0], names[2]
    assert len(names[3]) == 1 and "kquant_nvfp4_rows_" in names[3][0], names[3]
    assert "_nsg4" in names[3][0], names[3]
    assert len(names[4]) == 1 and "kquant_nvfp4_rows_" in names[4][0], names[4]
    assert "_nsg2" in names[4][0], names[4]
    assert len(names[5]) == 1 and "kquant_nvfp4_sb_rows_" in names[5][0], names[5]


@pytest.mark.parametrize(
    "codec, nsg, extra_env",
    [
        ("nvfp4", 1, {}),
        ("nvfp4", 4, {}),
        ("nvfp4", 8, {}),
        ("nvfp4", 16, {}),
        ("nvfp4", 4, {"KQ_VERIFY_NAX_NVFP4_SB": 1}),
        ("q4_k", 8, {}),
        ("mxfp4", 8, {}),
    ],
)
def test_rows_one_barrier_store_and_large_nsg_fallback(codec, nsg, extra_env, levers):
    """M=9..16 uses the 1-barrier 512-float threadgroup store for nsg in 2..8
    and falls back to the 2-pass 256-float store for nsg=1 and nsg > 8; both
    match M <= 8 bit-for-bit and stay within tolerance of the float64
    reference."""
    k = 2048
    n = 256 if nsg > 8 else 1280
    w, wd = _weight(codec, n, k)
    s = (
        mx.random.uniform(0.5, 2.0, (n,), key=mx.random.key(17)).astype(mx.float32)
        if codec == "nvfp4"
        else None
    )
    x = mx.random.normal((16, k), key=mx.random.key(18)).astype(mx.bfloat16)
    levers(KQ_DENSE_ROWS_MIN_M=1, KQ_DENSE_ROWS_NSG=nsg, **extra_env)
    full = _mm(x, w, codec, out_scale=s)
    mx.eval(full)
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T
    if s is not None:
        ref = ref * np.array(s)
    got = np.array(full.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < R1[mx.bfloat16]
    for m in (1, 4, 8, 9, 13):
        part = _mm(x[:m], w, codec, out_scale=s)
        assert mx.array_equal(part, full[:m]).item(), (codec, nsg, m)
    _W.pop((codec, n, k), None)


def test_rows_multi_equal_nsg_16_rows(levers):
    """Equal-nsg dense_rows_multi at M=16 uses the 1-barrier 512-float store
    and matches single quantized_matmul bit-for-bit."""
    k = 2048
    n = 1280
    w0, _ = _weight("nvfp4", n, k)
    w1 = mx.array(np.roll(np.array(w0), 7, axis=0))
    s0 = mx.random.uniform(0.5, 2.0, (n,), key=mx.random.key(19)).astype(mx.float32)
    s1 = mx.random.uniform(0.5, 2.0, (n,), key=mx.random.key(20)).astype(mx.float32)
    x = mx.random.normal((16, k), key=mx.random.key(21)).astype(mx.bfloat16)
    levers(KQ_DENSE_ROWS_MIN_M=1, KQ_DENSE_ROWS_NSG=8, KQ_DENSE_ROWS_MULTI=1)
    y0, y1 = kq.quantized_matmul_multi(x, [w0, w1], "nvfp4", out_scales=[s0, s1])
    e0 = _mm(x, w0, "nvfp4", out_scale=s0)
    e1 = _mm(x, w1, "nvfp4", out_scale=s1)
    mx.eval(y0, y1, e0, e1)
    assert mx.array_equal(y0, e0).item()
    assert mx.array_equal(y1, e1).item()
    _W.pop(("nvfp4", n, k), None)


def test_rows_x8_preload_fallback_child():
    """KQ_VNAX_X16=0 exercises the non-x16 preload path in both
    kq_rows_nax_impl and kq_rows_gen_impl (including LW < 16 _gen1)."""
    import subprocess
    import sys

    code = (
        "import os, numpy as np, mlx.core as mx, mlx_kquant as kq\n"
        "from mlx_kquant.codec_geometry import CODEC_GEOMETRY\n"
        "rng = np.random.default_rng(31)\n"
        "z = mx.zeros((1,), mx.uint8)\n"
        "for codec, k, form in [('nvfp4', 512, '1'), ('q4_k', 512, '1'), "
        "('mxfp4', 512, '2'), ('q4_0', 320, '2')]:\n"
        "    os.environ['KQ_DENSE_ROWS_FORM'] = form\n"
        "    os.environ['KQ_DENSE_ROWS_MIN_M'] = '1'\n"
        "    n = 256\n"
        "    if codec in ('nvfp4', 'mxfp4'):\n"
        "        _, _, bpb, wpb = CODEC_GEOMETRY[codec]\n"
        "        arr = rng.integers(1, 120, (n, (k // wpb) * bpb), np.uint8)\n"
        "        if codec == 'mxfp4':\n"
        "            arr[:, 0::bpb] = 126\n"
        "        qw = mx.array(arr)\n"
        "    else:\n"
        "        w = mx.random.normal((n, k), key=mx.random.key(31)) * 0.1\n"
        "        qw, _ = kq.quantize(w, codec)\n"
        "    wd = np.array(\n"
        "        kq.dequantize(qw, z, codec, dtype=mx.float32), dtype=np.float64\n"
        "    )\n"
        "    x = mx.random.normal((16, k), key=mx.random.key(32)).astype(mx.bfloat16)\n"
        "    y = kq.quantized_matmul(x, qw, z, codec, transpose=True)\n"
        "    mx.eval(y)\n"
        "    ref = np.array(x.astype(mx.float32), dtype=np.float64) @ wd.T\n"
        "    got = np.array(y.astype(mx.float32), dtype=np.float64)\n"
        "    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)\n"
        "    assert err < 0.015, (codec, k, form, err)\n"
    )
    env = dict(os.environ, KQ_VNAX_X16="0", KQ_TUNE_LIVE="1")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

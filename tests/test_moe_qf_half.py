"""The half-lane layout of the q4_k slot-parallel score-mixed down with a
shared expert (KqQfHalf, kq_moe_qf.h). At K <= 512 the lanes 16 to 31 of
the q4_k loop take no superblock, so one simdgroup takes a routed slot's
four rows of a tile: lanes 0 to 15 two rows, lanes 16 to 31 the other two
on the lane map of lane % 16, whose partials move down before their
simd_sum. Each row's simd_sum then sees the vector of the pair layout.

On the Qwen4-35B-A3B down (N 2048, K 512, 8 routed slots, a q8_0 shared
expert; 16 experts here) and at K 256, with each shared codec the qf
kernels take, float16 and bfloat16, scores with and without the shared
weight, at 1 to 7 rows (the dense shared route from 4): the half-lane
layout (KQ_MOE_QF_HALF=1), the pair layout (KQ_MOE_QF_HALF=0), the
default (the pair at one row, the half-lane layout from two) and the loop
kernel (KQ_MOE_MIX_FORM=loop) give the same bytes, and the launch log
shows which layout ran at each row count. K 768 keeps the pair layout.
The levers are read once set, so each arm runs in a child.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="fused MoE gathers are Metal-only kernels; no CPU path.",
)

_SNIPPET = r"""
import hashlib
import json
import sys
import numpy as np
import mlx.core as mx
import mlx_kquant as kq

sx, K, dtype = sys.argv[1], int(sys.argv[2]), getattr(mx, sys.argv[3])
rng = np.random.default_rng(41)
E, N, R = 16, 2048, 8

def wire(lead, n, k, c):
    w = mx.array((rng.standard_normal((*lead, n, k)) * 0.02).astype(np.float32))
    wq, _ = kq.quantize(w, c)
    mx.eval(wq)
    return wq

dw = wire((E,), N, K, "q4_k")
sd = wire((), N, K, sx)
st = "" if sx == "q4_k" else sx
out = {}
for T in (1, 2, 3, 4, 7):
    h = (rng.standard_normal((T, R + 1, K)) * 0.1).astype(np.float32)
    h = mx.array(h).astype(dtype)
    ids = np.stack([rng.choice(E, R, False) for _ in range(T)])
    ids = mx.array(ids.astype(np.uint32))
    sc = mx.array(rng.uniform(0.02, 0.4, size=(T, R + 1)).astype(np.float32))
    for name, s in (("full", sc), ("unit", sc[:, :R])):
        y = kq.gather_qmv_mix_kq(h, dw, sd, "q4_k", ids, s, shexp_kquant_type=st)
        mx.eval(y)
        b = np.array(y.view(mx.uint16)).tobytes()
        out[f"{T}/{name}"] = hashlib.sha256(b).hexdigest()
print("RESULT " + json.dumps(out))
"""

_SP = {"KQ_MOE_SP": "1", "KQ_MOE_MIX_FORM": "sp"}
_ARMS = {
    "half": {**_SP, "KQ_MOE_QF_HALF": "1"},
    "pair": {**_SP, "KQ_MOE_QF_HALF": "0"},
    "default": _SP,
    "loop": {"KQ_MOE_MIX_FORM": "loop"},
}


_LAUNCH = r"\[kq qmm\] (kq_q4_k_qf_sx_\w+_gather_qmv_mix\w*) M=(\d+) .* tg=32,(\d+),1"


def _child(sx, k, dtype, env):
    r = subprocess.run(
        [sys.executable, "-c", _SNIPPET, sx, str(k), dtype],
        capture_output=True,
        text=True,
        env={**os.environ, "KQ_QMM_LOG": "1", **env},
    )
    assert r.returncode == 0, f"--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}"
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, r.stdout + r.stderr
    # [kq qmm] <name> M=<rows> N=.. K=.. grid=x,y,z tg=32,<simdgroups>,1 ...
    groups = set()
    for ln in r.stderr.splitlines():
        m = re.match(_LAUNCH, ln)
        if m:
            groups.add((m[1], int(m[2]), int(m[3])))
    return json.loads(line[-1][len("RESULT ") :]), groups


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("sx", ["q8_0", "q4_k", "q5_k", "q6_k"])
@pytest.mark.parametrize("k", [512, 256])
def test_half_lane_layout_gives_the_pair_layout_s_bytes(k, sx, dtype):
    """At K 512 and 256 the half-lane slot-parallel down, the pair one, the
    default and the loop kernel give the same bytes at 1 to 7 rows, with and
    without the shared slot's score. The half-lane launch has a simdgroup a
    routed slot and the shared pair (10 simdgroups for 9 slots), or the
    routed slots alone where the dense route took the shared expert (8 from
    4 rows). The default runs the pair at one row."""
    got = {arm: _child(sx, k, dtype, env) for arm, env in _ARMS.items()}
    want = got["loop"][0]
    assert all(got[a][0] == want for a in ("half", "pair", "default")), (k, sx, dtype)
    t = "bfloat16_t" if dtype == "bfloat16" else "float16_t"
    sp = f"kq_q4_k_qf_sx_{sx}_gather_qmv_mix_sp_{t}"
    rows = (1, 2, 3, 4, 7)
    half = {(sp, m, 10 if m < 4 else 8) for m in rows}
    pair = {(sp, m, 18 if m < 4 else 16) for m in rows}
    assert got["half"][1] == half, sorted(got["half"][1])
    assert got["pair"][1] == pair, sorted(got["pair"][1])
    default = {g for g in half if g[1] > 1} | {(sp, 1, 18)}
    assert got["default"][1] == default, sorted(got["default"][1])
    assert all("_mix_sp_" not in g[0] for g in got["loop"][1]), sorted(got["loop"][1])


def test_rows_of_three_superblocks_keep_the_pair_layout():
    """At K 768 lanes 16 to 23 take the third superblock, so the call keeps
    the pair layout, with the loop kernel's bytes."""
    half, groups = _child("q8_0", 768, "bfloat16", _ARMS["half"])
    loop, _ = _child("q8_0", 768, "bfloat16", _ARMS["loop"])
    assert half == loop
    sp = "kq_q4_k_qf_sx_q8_0_gather_qmv_mix_sp_bfloat16_t"
    assert {(n, g) for n, _, g in groups} == {(sp, 18), (sp, 16)}, sorted(groups)


def test_a_thread_cap_the_half_lane_layout_fits_keeps_it():
    """Eight routed slots and the shared pair are 10 simdgroups in the
    half-lane layout and 18 in the pair layout. Under a cap of 320 threads
    the half-lane layout still runs, the pair layout gives way to the loop
    kernel, and the bytes are the same."""
    cap = {"KQ_MOE_SP_THREAD_CAP": "320"}
    half, hg = _child("q8_0", 512, "bfloat16", {**_ARMS["half"], **cap})
    pair, pg = _child("q8_0", 512, "bfloat16", {**_ARMS["pair"], **cap})
    assert half == pair
    assert {(m, g) for n, m, g in hg if "_sp_" in n and m in (1, 2, 3)} == {
        (1, 10),
        (2, 10),
        (3, 10),
    }, hg
    assert not [n for n, m, g in pg if "_sp_" in n and m in (1, 2, 3)], pg

"""Split-K q8_0 mat-vec over rows (kq_q8_0_qmv_splitk_rows).

Transposed quantized_matmul on q8_0 runs the split-K mat-vec of one row
over several activation rows, with each weight step decoded once and
applied to every row: in place of the row-class kernel (a NAX GPU,
KQ_DENSE_ROWS not 0) past 40 GPU cores (KQ_GPU_CORES) at 2 rows where N is
1024 or under or K is at least 3072, and at exactly 80 cores also where N is
2048 or under and K is 1024 to 2560; and at 3 to 6 rows where N is 1024 or
under outside the bands of kq_q8_0_rows_bands, where the row-class kernel
runs; and at 2 to 8 rows under KQ_QMV_SPLITK_ROWS=1. KQ_QMV_SPLITK_ROWS=0
keeps the row-class kernel. A row's output does not depend on the row
count, and quantized_matmul_multi gives each weight the bits of
quantized_matmul on it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or mx.default_device() != mx.gpu,
    reason="Metal kernel routing",
)

LEVER = "KQ_QMV_SPLITK_ROWS"
NO_SCALES = mx.zeros((1,), mx.uint8)
MANTISSA = {mx.float16: 10, mx.bfloat16: 7}
# N, K: a latent projection 576 wide, an indexer key 128 wide, and a K of 3
# steps of 256, under the 8 the simdgroups of a threadgroup split.
SHAPES = [(576, 2048), (128, 1024), (66, 768)]


def _weight(n, k):
    rng = np.random.default_rng(n + k)
    wf = (rng.standard_normal((n, k)) * 0.1).astype(np.float32)
    w, _ = kq.quantize(mx.array(wf), "q8_0")
    mx.eval(w)
    return w


def _x(m, k, dtype, seed=3):
    rng = np.random.default_rng(seed)
    return mx.array((rng.standard_normal((1, m, k)) * 0.5).astype(np.float32)).astype(
        dtype
    )


def _qmm(x, w):
    y = kq.quantized_matmul(x, w, NO_SCALES, "q8_0", transpose=True)
    mx.eval(y)
    return np.array(y.astype(mx.float32))


@pytest.fixture(autouse=True)
def _lever(monkeypatch):
    monkeypatch.setenv(LEVER, "1")
    yield
    os.environ.pop(LEVER, None)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("m", [2, 5, 8])
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_the_decoded_product(shape, m, dtype):
    n, k = shape
    w = _weight(n, k)
    x = _x(m, k, dtype)
    got = _qmm(x, w)
    wd = np.array(kq.dequantize(w, NO_SCALES, "q8_0", dtype=mx.float32))
    wd = wd.astype(np.float64)
    ref = np.array(x.astype(mx.float32)).astype(np.float64) @ wd.T
    tol = np.abs(ref) * 2.0 ** -MANTISSA[dtype] + 1e-4 * float(np.abs(ref).max())
    assert got.shape == ref.shape
    assert np.all(np.abs(got - ref) <= tol)


# A verify step's rows hold the same bits at every row count.
def test_rows_do_not_depend_on_the_row_count():
    n, k = SHAPES[0]
    w = _weight(n, k)
    x = _x(8, k, mx.bfloat16)
    full = _qmm(x, w)
    for lo, hi in ((0, 2), (1, 4), (3, 8), (2, 7)):
        part = _qmm(x[:, lo:hi], w)
        assert np.array_equal(full[:, lo:hi], part)


def test_multi_matches_one_weight_calls():
    ws = [_weight(n, 2048) for n in (576, 128)]
    x = _x(4, 2048, mx.bfloat16)
    outs = kq.quantized_matmul_multi(x, ws, "q8_0")
    mx.eval(outs)
    for w, o in zip(ws, outs, strict=True):
        assert np.array_equal(np.array(o.astype(mx.float32)), _qmm(x, w))


_CHILD = r"""
import json, os, sys
import mlx.core as mx
import mlx_kquant as kq
for i, (n, k, m, lever, cores, rows, xt) in enumerate(json.loads(sys.argv[1])):
    os.environ.pop("KQ_QMV_SPLITK_ROWS", None)
    if lever is not None:
        os.environ["KQ_QMV_SPLITK_ROWS"] = lever
    os.environ["KQ_GPU_CORES"] = cores
    os.environ["KQ_DENSE_ROWS"] = rows
    w, _ = kq.quantize(mx.random.normal((n, k), key=mx.random.key(k)) * 0.1, "q8_0")
    x = mx.random.normal((1, m, k), key=mx.random.key(1)).astype(getattr(mx, xt))
    mx.eval(w, x)
    print(f"[case] {i}", file=sys.stderr, flush=True)
    mx.eval(kq.quantized_matmul(x, w, mx.zeros((1,), mx.uint8), "q8_0",
                                transpose=True))
"""
_LOG = re.compile(r"^\[kq qmm\] (\S+) ")
# N, K, activation rows, lever, KQ_GPU_CORES, KQ_DENSE_ROWS, whether the
# kernel runs, and the x type where it is not bfloat16.
ROUTES = [
    (576, 2048, 2, None, "80", "1", True),
    (576, 2048, 4, None, "80", "1", True),
    (576, 2048, 8, None, "80", "1", False),
    (576, 2048, 8, "1", "80", "1", True),
    (576, 2048, 9, "1", "80", "1", False),
    # The row-class kernel's bands (kq_q8_0_rows_bands) at 3 to 6 rows.
    # 6 rows: N 512 to 576 at K 1536 to 6144 (N 576 to K 7168), N 704 to
    # 1024 at K 2048 to 2304, N 832 to 1024 at K 2048 to 2816, N 1024 at K
    # 256 to 8192, 10752 and 16384 (K 9472, where the row-class kernel runs
    # 2 simdgroups, and K 8960 and 12544, on 14, keep split-K); under N 512,
    # N 128 at K 2560 to 3072, N 256 at K 768 to 1024 and 2304 to 3072, N
    # 384 at K 2304; N 768 at K 768.
    (576, 2048, 6, None, "80", "1", False),
    (512, 6144, 6, None, "80", "1", False),
    (576, 1536, 6, None, "80", "1", False),
    (512, 1536, 6, None, "80", "1", False),
    (576, 7168, 6, None, "80", "1", False),
    (512, 7168, 6, None, "80", "1", True),
    (576, 8192, 6, None, "80", "1", True),
    (640, 2048, 6, None, "80", "1", True),
    (672, 2304, 6, None, "80", "1", True),
    (704, 2048, 6, None, "80", "1", False),
    (640, 2560, 6, None, "80", "1", True),
    (768, 2304, 6, None, "80", "1", False),
    (768, 768, 6, None, "80", "1", False),
    (768, 1024, 6, None, "80", "1", True),
    (1024, 256, 6, None, "80", "1", False),
    (1024, 8192, 6, None, "80", "1", False),
    (1024, 8448, 6, None, "80", "1", True),
    (1024, 8960, 6, None, "80", "1", True),
    (1024, 9472, 6, None, "80", "1", True),
    (1024, 10752, 6, None, "80", "1", False),
    (1024, 12032, 6, None, "80", "1", True),
    (1024, 16384, 6, None, "80", "1", False),
    (1024, 16640, 6, None, "80", "1", True),
    (128, 2816, 6, None, "80", "1", False),
    (128, 4096, 6, None, "80", "1", True),
    (256, 1024, 6, None, "80", "1", False),
    (256, 2048, 6, None, "80", "1", True),
    (256, 2560, 6, None, "80", "1", False),
    (256, 5120, 6, None, "80", "1", True),
    (384, 2304, 6, None, "80", "1", False),
    (768, 2560, 6, None, "80", "1", True),
    (800, 2304, 6, None, "80", "1", False),
    (800, 2560, 6, None, "80", "1", True),
    (896, 2816, 6, None, "80", "1", False),
    (896, 3072, 6, None, "80", "1", True),
    (976, 2816, 6, None, "80", "1", False),
    (976, 3072, 6, None, "80", "1", True),
    (896, 2304, 6, None, "40", "1", False),
    # 5 rows: N 512 to 576 at K 2048 to 2560 (N 576 from K 1536), N 832 to
    # 1024 at K 2048 to 2304, N 992 to 1024 at K 2048 to 6144, N 1024 at K
    # 256 to 8192, 10752 and 16384.
    (512, 2560, 5, None, "80", "1", False),
    (576, 1536, 5, None, "80", "1", False),
    (576, 4096, 5, None, "80", "1", True),
    (800, 2048, 5, None, "80", "1", True),
    (896, 2304, 5, None, "80", "1", False),
    (960, 2560, 5, None, "80", "1", True),
    (976, 2304, 5, None, "80", "1", False),
    (976, 2560, 5, None, "80", "1", True),
    (1024, 256, 5, None, "80", "1", False),
    (1024, 8192, 5, None, "80", "1", False),
    (1024, 8448, 5, None, "80", "1", True),
    (1024, 8960, 5, None, "80", "1", True),
    (1024, 9472, 5, None, "80", "1", True),
    (1024, 10752, 5, None, "80", "1", False),
    (1024, 16384, 5, None, "80", "1", False),
    (800, 2048, 5, None, "40", "1", False),
    # 4 rows: N 992 to 1024 at K 2048 to 6144, N 1024 at K 256 to 8192,
    # 10752 and 16384, N 384 and 576 at K 2304.
    (896, 2048, 4, None, "80", "1", True),
    (976, 2048, 4, None, "80", "1", True),
    (1008, 2048, 4, None, "80", "1", False),
    (1024, 4096, 4, None, "80", "1", False),
    (1024, 8192, 4, None, "80", "1", False),
    (1024, 512, 4, None, "80", "1", False),
    (1024, 9472, 4, None, "80", "1", True),
    (1024, 10752, 4, None, "80", "1", False),
    (1024, 12544, 4, None, "80", "1", True),
    (1024, 16128, 4, None, "80", "1", True),
    (1008, 8192, 4, None, "80", "1", True),
    (384, 2304, 4, None, "80", "1", False),
    (576, 2304, 4, None, "80", "1", False),
    (512, 2304, 4, None, "80", "1", True),
    # 3 rows: N 992 to 1024 at K 2048 to 2560, N 992 at K 2816 to 3840, N 1024
    # at K 1536 to 3328.
    (992, 2048, 3, None, "80", "1", False),
    (1008, 3072, 3, None, "80", "1", True),
    (1024, 3072, 3, None, "80", "1", False),
    (1024, 3584, 3, None, "80", "1", True),
    (1024, 1536, 3, None, "80", "1", False),
    (1024, 1024, 3, None, "80", "1", True),
    (1024, 256, 3, None, "80", "1", True),
    (1024, 16384, 3, None, "80", "1", True),
    (992, 2816, 3, None, "80", "1", False),
    (992, 3840, 3, None, "80", "1", False),
    (992, 4096, 3, None, "80", "1", True),
    (1024, 2048, 2, None, "80", "1", True),
    # Past N 1024: 2 rows where K is at least 3072, and at exactly 80 cores
    # on bfloat16 x where N is 1056 to 2048 and K is 1024 to 2560.
    (2048, 4096, 2, None, "80", "1", True),
    (2048, 3072, 2, None, "80", "1", True),
    (2048, 4096, 3, None, "80", "1", False),
    (2048, 2560, 2, None, "80", "1", True),
    (2048, 2048, 2, None, "80", "1", True),
    (2048, 1024, 2, None, "80", "1", True),
    (1536, 1536, 2, None, "80", "1", True),
    (1056, 1024, 2, None, "80", "1", True),
    (1280, 2560, 2, None, "80", "1", True),
    (1040, 1024, 2, None, "80", "1", False),
    (2080, 1536, 2, None, "80", "1", False),
    (2048, 768, 2, None, "80", "1", False),
    (2048, 2816, 2, None, "80", "1", False),
    (2048, 2048, 3, None, "80", "1", False),
    (2048, 2048, 2, None, "40", "1", False),
    (2048, 2048, 2, None, "64", "1", False),
    (2048, 2048, 2, None, "79", "1", False),
    (2048, 2048, 2, None, "81", "1", False),
    (2048, 2048, 2, None, "96", "1", False),
    # The class was timed on bfloat16 x: float16 x keeps the row kernel.
    (2048, 2048, 2, None, "80", "1", False, "float16"),
    (2048, 4096, 2, None, "40", "1", False),
    (2048, 3072, 2, None, "40", "1", False),
    (576, 2048, 4, None, "40", "1", False),
    (576, 2048, 4, None, "20", "1", False),
    (576, 2048, 4, "0", "80", "1", False),
    (576, 2048, 4, "1", "40", "1", True),
    # With the row-class kernel off, the routes before it.
    (576, 2048, 4, None, "80", "0", False),
    (576, 2048, 4, "1", "80", "0", True),
    # K must hold whole steps of 256, N whole pairs of rows.
    (576, 2080, 4, "1", "80", "1", False),
    (577, 2048, 4, "1", "80", "1", False),
]


# The kernel name comes from KQ_QMM_LOG in a child process.
def test_routing():
    env = {k: v for k, v in os.environ.items() if not k.startswith("KQ_")}
    env["KQ_QMM_LOG"] = "1"
    spec = json.dumps(
        [list(r[:6]) + [r[7] if len(r) > 7 else "bfloat16"] for r in ROUTES]
    )
    r = subprocess.run(
        [sys.executable, "-c", _CHILD, spec],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    got = {}
    cur = None
    for line in r.stderr.splitlines():
        if line.startswith("[case] "):
            cur = int(line.split()[1])
            continue
        mt = _LOG.match(line)
        if mt and cur is not None:
            got.setdefault(cur, []).append(mt.group(1))
    for i, route in enumerate(ROUTES):
        names = got.get(i, [])
        assert names, f"no dispatch logged for {route}"
        took = any("qmv_splitk_rows" in nm for nm in names)
        # Unset, it runs only on a GPU with the row-class kernel.
        want = route[6] and (route[3] == "1" or kq.nax_available())
        assert took == want, f"{route}: {names}"

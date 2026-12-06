"""The BM=32 NAX qmm_t tile on small grids from M 129 (KQ_NAX_BM32_FILL).

Past the tuned core count a q8_0 call whose BM=64 grid holds at most half a
threadgroup a GPU core runs the BM=32 tile. The tests pin the dispatched
tile on both sides of every bound of the rule, on a core count set through
KQ_GPU_CORES, and check that the BM=32 output has the bits of the BM=64
tile and agrees with float64 on exact kq.dequantize weights.
"""

from __future__ import annotations

import pytest
from qmm_probe import force_cpu, run_probe, tile_of

import mlx_kquant as kq

R1 = {"bfloat16": 6e-3, "float16": 1e-3}
K = 256
LIVE = {"KQ_TUNE_LIVE": "1", "KQ_QMM_LOG": "1", "KQ_GPU_CORES": "80"}


def _nax_gpu():
    return not force_cpu() and kq.nax_available()


def _tile(res):
    assert res["error"] is None, res["error"]
    assert len(res["kernels"]) == 1, res["kernels"]
    name, grid = res["kernels"][0]
    assert "_splitk_" not in name, name
    return tile_of(name)[0], grid


def test_small_q8_0_grids_take_bm32():
    """80 cores: the rule takes BM=64 grids of up to 40 threadgroups."""
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    calls = [
        # 4 column tiles: 8 row tiles of 64 (32), 10 (40), 11 (44).
        {"codec": "q8_0", "shape": [500, K], "n": 256},
        {"codec": "q8_0", "shape": [640, K], "n": 256},
        {"codec": "q8_0", "shape": [641, K], "n": 256},
        # the first row count of the rule, and the last one below it
        {"codec": "q8_0", "shape": [129, K], "n": 256},
        {"codec": "q8_0", "shape": [128, K], "n": 256, "env": {"KQ_QMM_MIDM": "0"}},
        # one column tile: 40 row tiles, then 41
        {"codec": "q8_0", "shape": [2560, K], "n": 64, "env": {"KQ_QMM_MIDM": None}},
        {"codec": "q8_0", "shape": [2561, K], "n": 64},
        # a ragged N counts its last column tile
        {"codec": "q8_0", "shape": [640, K], "n": 257},
        {"codec": "q8_0", "shape": [512, K], "n": 257},
    ]
    res = run_probe(calls, env=LIVE)
    got = [_tile(r) for r in res]
    assert got == [
        (32, (4, 16, 1)),
        (32, (4, 20, 1)),
        (64, (4, 11, 1)),
        (32, (4, 5, 1)),
        (64, (4, 2, 1)),
        (32, (1, 80, 1)),
        (64, (1, 41, 1)),
        (64, (5, 10, 1)),
        (32, (5, 16, 1)),
    ], got
    for c, r in zip(calls, res, strict=True):
        assert r["rel"] < R1["bfloat16"], (c, r["rel"])


def test_the_rule_is_q8_0_past_the_tuned_cores():
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    call = {"codec": "q8_0", "shape": [500, K], "n": 256}
    other = {"codec": "q4_k", "shape": [500, K], "n": 256}
    calls = [
        # 40 cores, the tuned count: the BM=64 tile, at any grid
        dict(call, env={"KQ_GPU_CORES": "40"}),
        {"codec": "q8_0", "shape": [129, K], "n": 64},
        # 41 cores: a grid of at most 20
        {"codec": "q8_0", "shape": [320, K], "n": 256, "env": {"KQ_GPU_CORES": "41"}},
        {"codec": "q8_0", "shape": [321, K], "n": 256},
        # another codec keeps its tile at 80 cores
        dict(other, env={"KQ_GPU_CORES": "80"}),
        # 0 turns the rule off
        dict(call, env={"KQ_NAX_BM32_FILL": "0"}),
        # a set lever is the grid bound on any codec with the tile, at any
        # core count
        dict(other, env={"KQ_NAX_BM32_FILL": "32"}),
        dict(other, env={"KQ_NAX_BM32_FILL": "31"}),
        dict(call, env={"KQ_NAX_BM32_FILL": "32", "KQ_GPU_CORES": "40"}),
        dict(call, env={"KQ_NAX_BM32_FILL": "31"}),
        # a codec with no BM=32 tile keeps BM=64 under the lever
        {
            "codec": "iq2_xs",
            "shape": [500, K],
            "n": 256,
            "env": {"KQ_NAX_BM32_FILL": "32"},
        },
    ]
    res = run_probe(calls, env=LIVE)
    got = [_tile(r)[0] for r in res]
    assert got == [64, 64, 32, 64, 64, 64, 32, 64, 32, 64, 64], got
    for c, r in zip(calls, res, strict=True):
        assert r["rel"] < R1["bfloat16"], (c, r["rel"])


def test_the_lever_keeps_its_first_read():
    """Without KQ_TUNE_LIVE the lever is read once per process."""
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    call = {"codec": "q8_0", "shape": [500, K], "n": 256}
    calls = [dict(call), dict(call, env={"KQ_NAX_BM32_FILL": None})]
    res = run_probe(
        calls,
        env={"KQ_QMM_LOG": "1", "KQ_GPU_CORES": "80", "KQ_NAX_BM32_FILL": "0"},
        check=False,
    )
    assert [_tile(r)[0] for r in res] == [64, 64]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_bm32_has_the_bits_of_bm64(dtype):
    """Row counts with a full and a short last BM=32 tile, aligned and
    ragged N, and a K of many steps: the two tiles write the same bits."""
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    shapes = [
        ([129, K], 256),
        ([500, K], 256),
        ([640, K], 256),
        ([500, K], 100),
        ([333, K], 65),
        ([2, 250, K], 256),
        ([500, 2048], 64),
    ]
    calls = []
    for seed, (shape, n) in enumerate(shapes):
        call = {"codec": "q8_0", "shape": shape, "n": n, "dtype": dtype, "seed": seed}
        calls.append(dict(call, env={"KQ_NAX_BM32_FILL": None}))
        calls.append(dict(call, env={"KQ_NAX_BM32_FILL": "0"}))
    res = run_probe(calls, env=LIVE)
    for i in range(0, len(calls), 2):
        on, off = res[i], res[i + 1]
        assert _tile(on)[0] == 32 and _tile(off)[0] == 64, calls[i]
        assert on["digest"] == off["digest"], calls[i]
        assert on["rel"] < R1[dtype], (calls[i], on["rel"])
    # the outputs differ between the shapes: a digest is not a constant
    assert len({r["digest"] for r in res}) == len(shapes)


def test_small_bm_off_turns_the_rule_off():
    """KQ_NAX_SMALL_BM=0 keeps BM=64, as it does at small M."""
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    call = {"codec": "q8_0", "shape": [500, K], "n": 256}
    calls = [
        dict(call, env={"KQ_NAX_SMALL_BM": "0"}),
        dict(call, env={"KQ_NAX_SMALL_BM": None}),
    ]
    res = run_probe(calls, env=LIVE)
    assert [_tile(r)[0] for r in res] == [64, 32]


CODECS = [
    "q4_k",
    "q5_k",
    "q6_k",
    "q3_k",
    "q2_k",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "iq4_xs",
    "iq4_nl",
    "iq3_s",
    "iq2_xxs",
    "mxfp4",
    "nvfp4",
    "q8_0",
    "iq3_xxs",
    "iq1_s",
    "stq1_0",
    "pq2_0",
    "q2_0",
    "ptq1_0",
]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_every_codec_with_the_tile_keeps_its_bits(dtype):
    """Under the lever, the BM=32 tile writes the BM=64 tile's bits on
    every codec it serves."""
    if not _nax_gpu():
        pytest.skip("NAX tile policy")
    calls = []
    for seed, codec in enumerate(CODECS):
        for shape, n in (([300, 2048], 256), ([200, 4096], 100)):
            call = {
                "codec": codec,
                "shape": shape,
                "n": n,
                "dtype": dtype,
                "seed": seed,
            }
            calls.append(dict(call, env={"KQ_NAX_BM32_FILL": "1000"}))
            calls.append(dict(call, env={"KQ_NAX_BM32_FILL": "0"}))
    res = run_probe(calls, env=LIVE)
    for i in range(0, len(calls), 2):
        on, off = res[i], res[i + 1]
        assert _tile(on)[0] == 32 and _tile(off)[0] == 64, calls[i]
        assert on["digest"] == off["digest"], calls[i]

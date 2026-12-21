#!/usr/bin/env python3
"""kq.dsa_indexer_scores / kq.dsa_topk_indices validation.

Scores: independent f32 numpy reference of the lightning-indexer math
(sum_h relu(q_h . k_n) * w_h_m), both weight layouts, causal on/off,
explicit and derived (-1) q_offset. Masked -inf entries are compared
exactly; finite entries by relative norm.

Top-k: the radix select is checked with an exact tie-aware criterion on the
16-bit score values themselves -- every selected index must score >= the
topk-th largest value, and every index scoring strictly above it must be
selected. That is the full correctness contract (intra-row order is
unspecified); a plain sorted-reference overlap check would flag legitimate
threshold ties. The causal_valid_prefix arm covers both the identity-prefix
fast path (valid <= topk) and the clamped radix path in one [1,1,L,K] grid,
with poison values planted beyond each row's causal horizon.

The E2E case chains dsa_indexer_scores(skip_causal_future_store=True,
unused_causal_prefix_topk=topk) into dsa_topk_indices(causal_valid_prefix=
True) -- the production prefill wiring, where unwritten score tiles must
never influence the selection.

Metal-only kernels: skipped under KQUANT_FORCE_CPU.

Usage: test_dsa_indexer.py
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="kq DSA indexer kernels are Metal-only; no CPU path.",
)

REL_BOUND = {mx.bfloat16: 5e-3, mx.float16: 2e-3}

D = 128  # indexer head dim (fixed by the kernel contract)


# ---------------------------------------------------------------- scores


def _ref_scores(q, k, w, causal, q_offset, ratio=1):
    """f32 reference on the exact (already dtype-cast) input values. A key
    stands for ``ratio`` positions; above 1 the offset is read as given."""
    qf = np.array(q.astype(mx.float32))
    kf = np.array(k.astype(mx.float32))
    wf = np.array(w.astype(mx.float32))
    B, H, M, _ = qf.shape
    N = kf.shape[2]
    if wf.ndim == 4:  # [B, H, M, 1] -> [B, M, H]
        wf = wf[..., 0].transpose(0, 2, 1)
    off = q_offset if (q_offset >= 0 or ratio > 1) else N - M
    out = np.zeros((B, 1, M, N), dtype=np.float32)
    for b in range(B):
        dots = np.einsum("hmd,nd->hmn", qf[b], kf[b, 0])
        out[b, 0] = np.einsum("hmn,mh->mn", np.maximum(dots, 0.0), wf[b])
        if causal:
            m_idx = np.arange(M)[:, None]
            n_idx = np.arange(N)[None, :]
            out[b, 0][n_idx >= (off + m_idx + 1) // ratio] = -np.inf
    return out


def _make_qkw(B, H, M, N, dtype, weights_lh, seed):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((B, H, M, D)) * 0.4).astype(dtype)
    k = mx.array(rng.standard_normal((B, 1, N, D)) * 0.4).astype(dtype)
    wshape = (B, M, H) if weights_lh else (B, H, M, 1)
    w = mx.array(np.abs(rng.standard_normal(wshape)) * 0.2).astype(dtype)
    return q, k, w


SCORE_CASES = [
    # (name, M, N, causal, q_offset, weights_lh)
    ("prefill_causal", 128, 640, True, -1, True),
    ("prefill_offset", 64, 640, True, 300, True),
    ("noncausal_lh", 64, 256, False, -1, True),
    ("noncausal_hl", 64, 256, False, -1, False),
    ("decode_pad64", 64, 640, False, -1, True),
]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("case", SCORE_CASES, ids=[c[0] for c in SCORE_CASES])
def test_dsa_indexer_scores(case, dtype):
    name, M, N, causal, q_offset, weights_lh = case
    q, k, w = _make_qkw(1, 64, M, N, dtype, weights_lh, seed=3)
    if name == "decode_pad64":
        # The decode-v1 shape: one real query row broadcast to fill M=64.
        q = mx.broadcast_to(q[:, :, :1], q.shape)
        w = mx.broadcast_to(w[:, :1], w.shape)
    got = kq.dsa_indexer_scores(q, k, w, causal=causal, causal_q_offset=q_offset)
    mx.eval(got)
    g = np.array(got.astype(mx.float32))
    ref = _ref_scores(q, k, w, causal, q_offset)

    masked = np.isneginf(ref)
    assert np.all(np.isneginf(g[masked]) | (g[masked] <= -60000)), name
    rel = np.linalg.norm(g[~masked] - ref[~masked]) / (
        np.linalg.norm(ref[~masked]) + 1e-6
    )
    assert rel < REL_BOUND[dtype], f"{name} {dtype}: rel {rel:.3e}"

    if name == "decode_pad64":
        # All 64 padded rows share one query: identical scores per row.
        assert np.allclose(g[0, 0], g[0, 0, 0][None, :], atol=0), name


# ----------------------------------------------------------------- top-k


def _check_topk_row(vals, sel, topk, valid):
    """Exact tie-aware contract for one row.

    vals: f32-exact copy of the row's 16-bit scores; sel: kernel indices;
    valid: causal scan limit (len(vals) when unclamped).
    """
    if valid <= topk:
        expect = np.zeros(topk, dtype=np.uint32)
        expect[:valid] = np.arange(valid, dtype=np.uint32)
        np.testing.assert_array_equal(np.sort(sel), np.sort(expect))
        return
    assert np.all(sel < valid), "selected beyond the causal horizon"
    assert len(np.unique(sel)) == topk, "duplicate selections"
    v = vals[:valid]
    thr = np.partition(v, -topk)[-topk]
    assert np.all(v[sel] >= thr), "selected below the top-k threshold"
    above = np.flatnonzero(v > thr)
    assert np.isin(above, sel).all(), "missed a strictly-above-threshold idx"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("bucketed", [False, True], ids=["scan", "bucketed"])
def test_dsa_topk_indices_decode(dtype, bucketed):
    rng = np.random.default_rng(11)
    K, topk = 1500, 512
    # Heavy ties: quantized normal values so the threshold bucket is fat.
    scores = mx.array(np.round(rng.standard_normal((1, 1, 1, K)) * 8) / 8).astype(dtype)
    got = kq.dsa_topk_indices(scores, topk, bucketed=bucketed)
    mx.eval(got)
    assert got.shape == (1, 1, 1, topk) and got.dtype == mx.uint32
    vals = np.array(scores.astype(mx.float32)).reshape(-1)
    _check_topk_row(vals, np.array(got).reshape(-1), topk, K)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("bucketed", [False, True], ids=["scan", "bucketed"])
def test_dsa_topk_indices_deterministic_ties(dtype, bucketed):
    """Threshold ties must be admitted lowest-index-first, every run.

    The atomic tie admission raced the top-k boundary: with 16-bit score
    quantization the selected set differed run to run, making every
    QSA/DSA forward nondeterministic (greedy decode included).
    """
    rng = np.random.default_rng(17)
    K, topk = 4096, 512
    # Coarse quantization: hundreds of exact ties at the threshold value.
    scores = mx.array(np.round(rng.standard_normal((2, 1, 3, K)) * 2) / 2).astype(dtype)
    runs = []
    for _ in range(3):
        got = kq.dsa_topk_indices(scores, topk, bucketed=bucketed)
        mx.eval(got)
        runs.append(np.array(got))
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(runs[0], runs[2])
    vals = np.array(scores.astype(mx.float32))
    for b in range(2):
        for l in range(3):
            v = vals[b, 0, l]
            sel = runs[0][b, 0, l]
            _check_topk_row(v, sel, topk, K)
            thr = np.partition(v, -topk)[-topk]
            tie_sel = np.sort(sel[v[sel] == thr])
            tie_all = np.flatnonzero(v == thr)
            n_tie = len(tie_sel)
            np.testing.assert_array_equal(
                tie_sel, tie_all[:n_tie], "ties not admitted lowest-index-first"
            )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("K", [513, 1024, 70001, 262144])
def test_dsa_topk_indices_long_row_order(dtype, K):
    """Rows of any length emit the same array: keys above the threshold in
    index order, then threshold ties lowest-index-first. K covers a row the
    threads do not divide evenly and threads with an empty range."""
    rng = np.random.default_rng(K)
    topk = 512
    # + 0.0 drops the negative zeros: the kernel orders -0.0 below 0.0
    raw = np.round(rng.standard_normal((1, 1, 2, K)) * 16) / 16 + 0.0
    raw[0, 0, 1, -3:] = 50.0  # winners in the last thread's range
    scores = mx.array(raw).astype(dtype)
    got = kq.dsa_topk_indices(scores, topk, bucketed=True)
    mx.eval(got)
    vals = np.array(scores.astype(mx.float32))
    for l in range(2):
        v = vals[0, 0, l]
        thr = np.partition(v, -topk)[-topk]
        above = np.flatnonzero(v > thr)
        ties = np.flatnonzero(v == thr)[: topk - len(above)]
        np.testing.assert_array_equal(
            np.array(got)[0, 0, l], np.concatenate([above, ties]).astype(np.uint32)
        )


def _topk_forced(monkeypatch, chunks, scores, topk, **kw):
    """The select with the row split over `chunks` threadgroups. The op
    reads the count when it runs, so the eval happens under the setting."""
    monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", str(chunks))
    got = kq.dsa_topk_indices(scores, topk, bucketed=True, **kw)
    mx.eval(got)
    return np.array(got)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("topk", [511, 512, 2048])
@pytest.mark.parametrize("extra", [0, 1, 37, 3000, 68000])
def test_dsa_topk_indices_split_rows_emit_the_same_array(
    monkeypatch, dtype, topk, extra
):
    """A row split over 2, 4, 8 or 16 threadgroups emits the array the
    one-threadgroup kernel emits: keys above the threshold in index order,
    then threshold ties lowest-index-first. K covers chunks with no keys,
    chunks the threads do not divide evenly, and winners in the last chunk."""
    K = topk + extra
    rng = np.random.default_rng(K)
    raw = np.round(rng.standard_normal((2, 1, 3, K)) * 16) / 16 + 0.0
    raw[0, 0, 1, -3:] = 50.0
    # + 0.0 drops the negative zeros: the kernel orders -0.0 below 0.0
    raw[1, 0, 0] = np.round(raw[1, 0, 0]) + 0.0  # a fat threshold bucket
    raw[1, 0, 2] = np.sort(raw[1, 0, 2])  # every winner at the row's end
    scores = mx.array(raw).astype(dtype)
    vals = np.array(scores.astype(mx.float32))
    one = _topk_forced(monkeypatch, 1, scores, topk)
    for b in range(2):
        for l in range(3):
            v = vals[b, 0, l]
            thr = np.partition(v, -topk)[-topk]
            above = np.flatnonzero(v > thr)
            ties = np.flatnonzero(v == thr)[: topk - len(above)]
            np.testing.assert_array_equal(
                one[b, 0, l], np.concatenate([above, ties]).astype(np.uint32)
            )
    for chunks in (2, 4, 8, 16):
        np.testing.assert_array_equal(
            _topk_forced(monkeypatch, chunks, scores, topk), one, f"chunks={chunks}"
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("chunks", [1, 2, 4, 8, 16])
def test_dsa_topk_indices_split_rows_causal_prefix(monkeypatch, dtype, chunks):
    """Split rows keep the causal scan limit: rows at or under topk emit
    the identity prefix, longer rows never select past their horizon."""
    rng = np.random.default_rng(23)
    B, L, K, topk = 2, 700, 1300, 512
    scores = mx.array(rng.standard_normal((B, 1, L, K))).astype(dtype)
    sel = _topk_forced(monkeypatch, chunks, scores, topk, causal_valid_prefix=True)
    vals = np.array(scores.astype(mx.float32))
    for b in range(B):
        for q in range(0, L, 7):
            valid = min(K, max(0, K - L + q + 1))
            row = vals[b, 0, q].copy()
            row[valid:] = 100.0  # poison: must never be selected
            _check_topk_row(row, sel[b, 0, q], topk, valid)
    if chunks > 1:
        np.testing.assert_array_equal(
            sel,
            _topk_forced(monkeypatch, 1, scores, topk, causal_valid_prefix=True),
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dsa_topk_indices_causal_prefix(dtype):
    rng = np.random.default_rng(13)
    B, L, K, topk = 1, 640, 640, 512
    raw = rng.standard_normal((B, 1, L, K))
    scores = mx.array(raw).astype(dtype)
    got = kq.dsa_topk_indices(scores, topk, bucketed=True, causal_valid_prefix=True)
    mx.eval(got)
    vals = np.array(scores.astype(mx.float32))
    sel = np.array(got)
    for q in range(L):
        valid = min(K, max(0, K - L + q + 1))
        row = vals[0, 0, q].copy()
        row[valid:] = 100.0  # poison: must never be selected
        _check_topk_row(row, sel[0, 0, q], topk, valid)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dsa_indexer_e2e_prefill(dtype):
    """Production wiring: skip-store scores -> causal-prefix top-k."""
    M, N, topk = 640, 640, 512
    q, k, w = _make_qkw(1, 64, M, N, dtype, weights_lh=True, seed=17)
    scores = kq.dsa_indexer_scores(
        q,
        k,
        w,
        causal=True,
        unused_causal_prefix_topk=topk,
        skip_causal_future_store=True,
    )
    got = kq.dsa_topk_indices(scores, topk, bucketed=True, causal_valid_prefix=True)
    mx.eval(got)
    # Judge against the kernel's own 16-bit scores; each row's causal scan
    # range [0, m] is always written (only never-read tiles skip-store).
    vals = np.array(scores.astype(mx.float32))
    sel = np.array(got)
    for m in range(M):
        valid = m + 1  # q_offset = N - M = 0
        _check_topk_row(vals[0, 0, m], sel[0, 0, m], topk, valid)


def test_dsa_indexer_rejects_bad_shapes():
    q = mx.zeros((1, 64, 64, 128), dtype=mx.float16)
    k = mx.zeros((1, 1, 256, 128), dtype=mx.float16)
    w = mx.zeros((1, 64, 64), dtype=mx.float16)
    with pytest.raises(ValueError):  # M % 64 != 0
        kq.dsa_indexer_scores(q[:, :, :63], k, w[:, :63])
    with pytest.raises(ValueError):  # bad head count
        kq.dsa_indexer_scores(q[:, :12], k, w[:, :, :12])
    with pytest.raises(ValueError):  # a pooled key stands for 1 or more
        kq.dsa_indexer_scores(q, k, w, causal_ratio=0)
    scores = mx.zeros((1, 1, 1, 1024), dtype=mx.float16)
    with pytest.raises(ValueError):  # unsupported topk
        kq.dsa_topk_indices(scores, 100)
    with pytest.raises(ValueError):  # K < topk
        kq.dsa_topk_indices(scores[..., :256], 512)


# ------------------------------------- pooled keys and fp32 head weights


@pytest.fixture(params=["tensor-op", "simdgroup"])
def score_kernel(request, monkeypatch):
    """Both score kernels: the tensor-op one where the GPU has it, and the
    simdgroup one every GPU runs."""
    if request.param == "simdgroup":
        monkeypatch.setenv("KQ_DISABLE_INDEXER_MMA", "1")
    else:
        monkeypatch.delenv("KQ_DISABLE_INDEXER_MMA", raising=False)
    return request.param


def _pooled_qkw(M, N, dtype, seed, H=16):
    """A chunk's queries against pooled keys, head weights in fp32."""
    q, k, w = _make_qkw(1, H, M, N, dtype, True, seed)
    return q, k, w.astype(mx.float32)


def _same_scores(got, ref, dtype, where=None):
    """Hidden entries are -inf, the rest meet the fp32 reference."""
    g = np.array(got.astype(mx.float32))
    if where is not None:
        g, ref = g[where], ref[where]
    hidden = np.isneginf(ref)
    assert np.all(np.isneginf(g[hidden]))
    assert np.all(np.isfinite(g[~hidden]))
    rel = np.linalg.norm(g[~hidden] - ref[~hidden]) / (
        np.linalg.norm(ref[~hidden]) + 1e-6
    )
    assert rel < REL_BOUND[dtype], f"rel {rel:.3e}"


# Offsets of query row 0 at 4 positions a key: the first chunk (row m has
# completed m // 4 pools), a chunk whose rows each see part of the keys, one
# whose last rows see every key, and one far past them all.
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("q_offset", [-1, 300, 1150, 5000])
def test_a_row_sees_the_pooled_keys_completed_before_it(score_kernel, dtype, q_offset):
    q, k, w = _pooled_qkw(128, 320, dtype, seed=31)
    got = kq.dsa_indexer_scores(
        q, k, w, causal=True, causal_q_offset=q_offset, causal_ratio=4
    )
    assert got.dtype == dtype
    _same_scores(got, _ref_scores(q, k, w, True, q_offset, ratio=4), dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_pooled_keys_skip_the_tiles_no_consumer_reads(score_kernel, dtype):
    """The tiles past every row's keys and the tiles of the rows that see
    40 keys or fewer are left unwritten; the rest is the full result."""
    q, k, w = _pooled_qkw(256, 320, dtype, seed=37)
    got = kq.dsa_indexer_scores(
        q,
        k,
        w,
        causal=True,
        unused_causal_prefix_topk=40,
        skip_causal_future_store=True,
        causal_q_offset=-1,
        causal_ratio=4,
    )
    ref = _ref_scores(q, k, w, True, -1, ratio=4)
    # Rows 128 on see more than 40 keys; a row's own keys are always
    # written.
    read = np.zeros(ref.shape, dtype=bool)
    for m in range(128, 256):
        read[0, 0, m, : m // 4] = True
    _same_scores(got, ref, dtype, where=read)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fp32_head_weights_are_not_rounded_to_16_bits(score_kernel, dtype):
    """Every weight sits halfway between two 16-bit values, so a weight
    rounded to the score type moves the sum of the scores by that half
    step and a weight read in fp32 leaves it where it is."""
    q, k, _ = _pooled_qkw(64, 128, dtype, seed=41)
    step = 2.0**-11 if dtype == mx.float16 else 2.0**-8
    w = mx.full((1, 64, 16), 1.0 + step, dtype=mx.float32)
    ref = _ref_scores(q, k, w, False, -1).astype(np.float64).sum()

    def moved(weights):
        got = kq.dsa_indexer_scores(q, k, weights, causal=False)
        assert got.dtype == dtype
        g = np.array(got.astype(mx.float32)).astype(np.float64)
        return abs(g.sum() - ref) / ref

    assert moved(w) < step / 8
    assert moved(w.astype(dtype)) > step / 2


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_pooled_scores_feed_the_511_wide_select(score_kernel, dtype):
    """A chunk whose first rows see fewer than 511 pools and whose last
    rows see more: a row's picks hold every pool it sees, or its 511 best."""
    M, N, topk, q_offset = 128, 640, 511, 2000
    q, k, w = _pooled_qkw(M, N, dtype, seed=43)
    scores = kq.dsa_indexer_scores(
        q, k, w, causal=True, causal_q_offset=q_offset, causal_ratio=4
    )
    got = kq.dsa_topk_indices(scores, topk)
    mx.eval(got)
    vals = np.array(scores.astype(mx.float32))
    sel = np.array(got)
    seen = [(q_offset + m + 1) // 4 for m in range(M)]
    assert min(seen) < topk < max(seen)
    for m in range(M):
        _check_topk_row(vals[0, 0, m], sel[0, 0, m], topk, N)
        visible = sel[0, 0, m][sel[0, 0, m] < seen[m]]
        assert len(visible) == min(seen[m], topk)


# --------------------------------------------------------- decode scores


def _ref_scores_decode(q, k, w, q_offset, ratio):
    """f32 reference of the fused decode score with make_mask visibility.

    Masked entries carry the dtype's finite min, matching the kernel."""
    qf = np.array(q.astype(mx.float32))
    kf = np.array(k.astype(mx.float32))
    wf = np.array(w.astype(mx.float32))
    B, _, QL, _ = qf.shape
    P = kf.shape[1]
    dots = np.einsum("bhjd,bpd->bhjp", qf, kf)
    out = np.einsum("bjh,bhjp->bjp", wf, np.maximum(dots, 0.0))[:, None]
    mask = np.zeros(out.shape, dtype=bool)
    if QL > 1:
        for j in range(QL):
            vlim = min(P, (q_offset + j + 1) // ratio)
            mask[:, :, j, vlim:] = True
    return out, mask


def _make_decode_qkw(B, QL, P, dtype, seed, H=64, wdtype=None):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((B, H, QL, D)) * 0.4).astype(dtype)
    k = mx.array(rng.standard_normal((B, P, D)) * 0.4).astype(dtype)
    # Signed weights: relu is on the dot, not the weighted sum.
    w = mx.array(rng.standard_normal((B, QL, H)) * 0.2).astype(wdtype or dtype)
    return q, k, w


DECODE_SCORE_CASES = [
    # (name, QL, P, q_offset, ratio)
    ("decode_ql1", 1, 1024, 4095, 4),
    ("verify_ql2_min_p", 2, 512, 2047, 4),
    ("verify_ql3_ragged", 3, 1027, 4106, 4),
    ("verify_ql4_clipped", 4, 517, 2066, 4),
    ("verify_ql6_ragged", 6, 1027, 4106, 4),
    ("verify_ql8_clipped", 8, 517, 2062, 4),
    ("tiny_pool", 1, 33, 131, 4),
    ("deep_pool", 2, 16384, 65535, 4),
]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "case", DECODE_SCORE_CASES, ids=[c[0] for c in DECODE_SCORE_CASES]
)
def test_dsa_indexer_score_decode(case, dtype):
    name, QL, P, q_offset, ratio = case
    q, k, w = _make_decode_qkw(1, QL, P, dtype, seed=23)
    got = kq.dsa_indexer_score_decode(q, k, w, q_offset, ratio)
    mx.eval(got)
    assert got.shape == (1, 1, QL, P)
    g = np.array(got.astype(mx.float32))
    ref, mask = _ref_scores_decode(q, k, w, q_offset, ratio)
    if mask.any():
        assert np.all(g[mask] <= -60000), name
    rel = np.linalg.norm(g[~mask] - ref[~mask]) / (np.linalg.norm(ref[~mask]) + 1e-6)
    assert rel < REL_BOUND[dtype], f"{name} {dtype}: rel {rel:.3e}"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dsa_indexer_e2e_decode(dtype):
    """Production decode wiring: fused scores -> bucketed top-k."""
    QL, P, topk = 3, 4096, 512
    q, k, w = _make_decode_qkw(1, QL, P, dtype, seed=29)
    q_offset, ratio = P * 4 - QL, 4
    scores = kq.dsa_indexer_score_decode(q, k, w, q_offset, ratio)
    got = kq.dsa_topk_indices(scores, topk, bucketed=True)
    mx.eval(got)
    assert got.shape == (1, 1, QL, topk)
    vals = np.array(scores.astype(mx.float32))
    sel = np.array(got)
    for j in range(QL):
        _check_topk_row(vals[0, 0, j], sel[0, 0, j], topk, P)


@pytest.mark.parametrize("wf32", [False, True], ids=["w16", "wf32"])
@pytest.mark.parametrize("H", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "case", DECODE_SCORE_CASES, ids=[c[0] for c in DECODE_SCORE_CASES]
)
def test_dsa_indexer_score_decode_bands(case, dtype, H, wf32):
    """4-head (qwen4exp QSA), 16-head (hy4-flash pooled), 32-head (glm5
    pooled) and 64-head bands, 16-bit or fp32 head weights."""
    name, QL, P, q_offset, ratio = case
    q, k, w = _make_decode_qkw(
        1, QL, P, dtype, seed=31, H=H, wdtype=mx.float32 if wf32 else None
    )
    got = kq.dsa_indexer_score_decode(q, k, w, q_offset, ratio)
    mx.eval(got)
    assert got.shape == (1, 1, QL, P)
    assert got.dtype == dtype
    g = np.array(got.astype(mx.float32))
    ref, mask = _ref_scores_decode(q, k, w, q_offset, ratio)
    if mask.any():
        assert np.all(g[mask] <= -60000), name
    rel = np.linalg.norm(g[~mask] - ref[~mask]) / (np.linalg.norm(ref[~mask]) + 1e-6)
    assert rel < REL_BOUND[dtype], f"{name} {dtype}: rel {rel:.3e}"


def test_dsa_indexer_score_decode_rejects_bad_shapes():
    q = mx.zeros((1, 64, 1, 128), dtype=mx.float16)
    k = mx.zeros((1, 256, 128), dtype=mx.float16)
    w = mx.zeros((1, 1, 64), dtype=mx.float16)
    with pytest.raises(ValueError):  # qL > 8
        kq.dsa_indexer_score_decode(
            mx.zeros((1, 64, 9, 128), dtype=mx.float16),
            k,
            mx.zeros((1, 9, 64), dtype=mx.float16),
            100,
            4,
        )
    with pytest.raises(ValueError):  # bad head count (4, 8, 16, 32 and 64 only)
        kq.dsa_indexer_score_decode(q[:, :12], k, w[:, :, :12], 100, 4)
    with pytest.raises(ValueError):  # keys rank
        kq.dsa_indexer_score_decode(q, k[:, None], w, 100, 4)
    with pytest.raises(ValueError):  # negative q_offset
        kq.dsa_indexer_score_decode(q, k, w, -1, 4)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("H", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("wf32", [False, True], ids=["w16", "w32"])
def test_dsa_indexer_score_decode_rows_batched_match_rows_alone(dtype, H, wf32):
    """A query row scores the same beside other rows as alone, bit for bit,
    and columns past its visible pool score the finite min. With 4 heads, 2
    to 8 rows share query tiles and one read of the keys."""
    fmin = float(mx.finfo(dtype).min)
    for QL in (2, 3, 4, 5, 8):
        for P in (517, 4099):
            q, k, w = _make_decode_qkw(
                2, QL, P, dtype, seed=47 + QL, H=H, wdtype=mx.float32 if wf32 else None
            )
            q_offset = P * 4 - QL
            got = kq.dsa_indexer_score_decode(q, k, w, q_offset, 4)
            assert got.shape == (2, 1, QL, P)
            for j in range(QL):
                alone = kq.dsa_indexer_score_decode(
                    q[:, :, j : j + 1], k, w[:, j : j + 1], q_offset, 4
                )
                vlim = min(P, (q_offset + j + 1) // 4)
                assert mx.array_equal(got[:, 0, j, :vlim], alone[:, 0, 0, :vlim]).item()
                assert mx.all(got[:, 0, j, vlim:] == fmin).item(), (QL, P, j)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("QL", [2, 3, 4, 7, 8])
def test_dsa_indexer_score_decode_pair_switch(monkeypatch, dtype, QL):
    """KQ_DSA_SCORE_PAIR=0 keeps one query row per tile; the scores do not
    change."""
    q, k, w = _make_decode_qkw(2, QL, 1027, dtype, seed=53, H=4)
    paired = kq.dsa_indexer_score_decode(q, k, w, 4106, 4)
    mx.eval(paired)
    monkeypatch.setenv("KQ_DSA_SCORE_PAIR", "0")
    single = kq.dsa_indexer_score_decode(q, k, w, 4106, 4)
    mx.eval(single)
    assert mx.array_equal(paired, single).item()


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())


@pytest.mark.parametrize("B", [1, 2])
def test_dsa_indexer_score_decode_strided_keys_match(B):
    """A cache's prefix slice of the key buffer passes as a view at B == 1;
    at B > 1 the batch stride differs from P * D and the op copies. A
    transposed view (feature stride not 1) is copied too. All match."""
    QL, P = 2, 1027
    q, k, w = _make_decode_qkw(B, QL, P, mx.float16, seed=31)
    want = kq.dsa_indexer_score_decode(q, k, w, 4106, 4)
    kbuf = mx.concatenate(
        [mx.zeros((B, 5, D), dtype=k.dtype), k, mx.zeros((B, 300, D), dtype=k.dtype)],
        axis=1,
    )
    kt = mx.array(np.ascontiguousarray(np.swapaxes(np.array(k), 1, 2)))
    for keys in (kbuf[:, 5 : 5 + P], mx.swapaxes(kt, 1, 2)):
        got = kq.dsa_indexer_score_decode(q, keys, w, 4106, 4)
        assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "QL,P,NC,H,wf32",
    [
        (1, 4096, 1000, 64, False),
        (3, 1027, 517, 64, True),
        (2, 300, 64, 32, False),
        (2, 600, 100, 16, True),
        (4, 2066, 2048, 4, False),
        (6, 1027, 300, 4, True),
    ],
)
def test_dsa_indexer_score_decode_cand(dtype, QL, P, NC, H, wf32):
    """cand columns score exactly what the full scorer gives those rows;
    negative and out-of-range entries score the finite min."""
    q, k, w = _make_decode_qkw(
        2, QL, P, dtype, seed=41, H=H, wdtype=mx.float32 if wf32 else None
    )
    q_offset, ratio = 4106, 4
    rng = np.random.default_rng(5)
    cand = rng.integers(0, P, (2, QL, NC)).astype(np.int32)
    cand[:, :, :3] = np.array([-1, P, P + 9])
    full = kq.dsa_indexer_score_decode(q, k, w, q_offset, ratio)
    got = kq.dsa_indexer_score_decode(q, k, w, q_offset, ratio, cand=mx.array(cand))
    mx.eval(full, got)
    assert got.shape == (2, 1, QL, NC) and got.dtype == dtype
    g = np.array(got.astype(mx.float32))
    f = np.array(full.astype(mx.float32))
    fmin = float(mx.finfo(dtype).min)
    for b in range(2):
        for j in range(QL):
            for c in range(NC):
                r = int(cand[b, j, c])
                want = f[b, 0, j, r] if 0 <= r < P else fmin
                assert g[b, 0, j, c] == want, (b, j, c, r)
    same = kq.dsa_indexer_score_decode(
        q, k, w, q_offset, ratio, cand=mx.array(cand).astype(mx.uint32)
    )
    assert mx.array_equal(same, got).item()
    with pytest.raises(ValueError, match="cand"):
        kq.dsa_indexer_score_decode(
            q, k, w, q_offset, ratio, cand=mx.zeros((2, QL + 1, 8), mx.int32)
        )
    with pytest.raises(ValueError, match="cand"):
        kq.dsa_indexer_score_decode(
            q, k, w, q_offset, ratio, cand=mx.zeros((2, QL, 8), mx.int64)
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("QL,H", [(1, 4), (4, 4), (5, 4), (8, 4), (3, 64), (8, 16)])
@pytest.mark.parametrize("B", [1, 2])
def test_dsa_indexer_score_decode_tail_matches_one_buffer(dtype, QL, H, B):
    """A pool held as a base and a tail scores as one buffer of its rows,
    bit for bit, whether the boundary falls inside a key block or on one,
    with the tail a view of a larger buffer, and through cand."""
    for P, cuts in ((1031, (1, 5, 8, 512, 1024, 1030)), (100, (90, 93, 97))):
        _tail_case(dtype, QL, H, B, P, cuts)


def _tail_case(dtype, QL, H, B, P, cuts):
    # P 100 puts the block across the boundary and the last block of the
    # pool in one threadgroup, staged by two simdgroups at once.
    q, k, w = _make_decode_qkw(B, QL, P, dtype, seed=61 + QL, H=H)
    q_offset = P * 4 - QL
    want = kq.dsa_indexer_score_decode(q, k, w, q_offset, 4)
    for nb in cuts:
        spare = mx.zeros((B, 40, D), dtype=dtype) + 3
        tail = mx.concatenate([k[:, nb:], spare], axis=1)[:, : P - nb]
        got = kq.dsa_indexer_score_decode(q, k[:, :nb], w, q_offset, 4, keys_tail=tail)
        assert got.shape == (B, 1, QL, P)
        assert mx.array_equal(got, want).item(), nb
    rng = np.random.default_rng(7)
    cand = rng.integers(0, P, (B, QL, 64)).astype(np.int32)
    cand[:, :, :2] = np.array([-1, P])
    ref = kq.dsa_indexer_score_decode(q, k, w, q_offset, 4, cand=mx.array(cand))
    cut = P // 2 + 3
    got = kq.dsa_indexer_score_decode(
        q, k[:, :cut], w, q_offset, 4, cand=mx.array(cand), keys_tail=k[:, cut:]
    )
    assert mx.array_equal(got, ref).item()
    with pytest.raises(ValueError, match="keys_tail"):
        kq.dsa_indexer_score_decode(
            q, k, w, q_offset, 4, keys_tail=k.astype(mx.float32)
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("disable_mma", [False, True], ids=["mma", "steel"])
def test_dsa_indexer_scores_h4(monkeypatch, dtype, disable_mma):
    """4-head prefill indexer scoring matches the float32 reference."""
    if disable_mma:
        monkeypatch.setenv("KQ_DISABLE_INDEXER_MMA", "1")
    else:
        monkeypatch.delenv("KQ_DISABLE_INDEXER_MMA", raising=False)
    q, k, w = _make_qkw(2, 4, 128, 256, dtype, True, seed=71)
    got = kq.dsa_indexer_scores(
        q, k, w, causal=True, causal_q_offset=100, causal_ratio=4
    )
    mx.eval(got)
    g = np.array(got.astype(mx.float32))
    ref = _ref_scores(q, k, w, True, 100, ratio=4)
    masked = np.isneginf(ref)
    assert np.all(np.isneginf(g[masked]) | (g[masked] <= -60000))
    rel = np.linalg.norm(g[~masked] - ref[~masked]) / (
        np.linalg.norm(ref[~masked]) + 1e-6
    )
    assert rel < REL_BOUND[dtype], (
        f"h4 {dtype} disable_mma={disable_mma}: rel {rel:.3e}"
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("disable_mma", [False, True], ids=["mma", "steel"])
@pytest.mark.parametrize(
    "B,H,M,N,topk,causal,q_offset,ratio,slab,weights_lh,wf32",
    [
        # Single slab, ragged M and N, early causal rows (< topk visible)
        (1, 4, 37, 513, 512, True, 0, 4, 0, True, False),
        # Single slab, non-causal ragged N where first_pad > N (direct_k=False)
        (1, 4, 9, 513, 512, False, -1, 1, 0, True, False),
        # Multi-slab, ragged M and N with last slab n_live=52 < topk, B > 1
        (2, 4, 65, 2100, 512, True, 8400, 4, 1024, True, False),
        # Non-causal, weights [B, H, M, 1], fp32 weights, multi-slab
        (2, 16, 13, 2500, 512, False, -1, 1, 1024, False, True),
        # topk=2048 across multiple slabs
        (1, 4, 17, 4500, 2048, True, 12000, 4, 2048, True, False),
        # Exact N == topk boundary
        (1, 64, 5, 512, 512, False, -1, 1, 0, True, False),
    ],
)
def test_dsa_indexer_topk_streaming(
    monkeypatch,
    dtype,
    disable_mma,
    B,
    H,
    M,
    N,
    topk,
    causal,
    q_offset,
    ratio,
    slab,
    weights_lh,
    wf32,
):
    """Streaming slab-wise dsa_indexer_topk matches single-slab scoring and
    satisfies the exact tie-aware top-k contract on both MMA and steel paths."""
    if disable_mma:
        monkeypatch.setenv("KQ_DISABLE_INDEXER_MMA", "1")
    else:
        monkeypatch.delenv("KQ_DISABLE_INDEXER_MMA", raising=False)
    q, k, w = _make_qkw(B, H, M, N, dtype, weights_lh, seed=83 + M + N)
    if wf32:
        w = w.astype(mx.float32)

    got = kq.dsa_indexer_topk(
        q,
        k,
        w,
        topk=topk,
        causal=causal,
        causal_q_offset=q_offset,
        causal_ratio=ratio,
        slab_cols=slab,
    )
    mx.eval(got)
    assert got.shape == (B, 1, M, topk) and got.dtype == mx.uint32
    sel_np = np.array(got)

    # Single-slab reference via dsa_indexer_scores on padded [M_pad, N_pad].
    m_pad = ((M + 63) // 64) * 64
    n_pad = ((N + 63) // 64) * 64
    qp = mx.pad(q, [(0, 0), (0, 0), (0, m_pad - M), (0, 0)]) if m_pad != M else q
    kp = mx.pad(k, [(0, 0), (0, 0), (0, n_pad - N), (0, 0)]) if n_pad != N else k
    if m_pad != M:
        if weights_lh:
            wp = mx.pad(w, [(0, 0), (0, m_pad - M), (0, 0)])
        else:
            wp = mx.pad(w, [(0, 0), (0, 0), (0, m_pad - M), (0, 0)])
    else:
        wp = w
    scores = kq.dsa_indexer_scores(
        qp,
        kp,
        wp,
        causal=causal,
        causal_q_offset=q_offset if (q_offset >= 0 or ratio > 1) else N - M,
        causal_ratio=ratio,
    )[:, :, :M, :N]
    mx.eval(scores)
    s_np = np.array(scores.astype(mx.float32))
    for b in range(B):
        for m in range(M):
            _check_topk_row(s_np[b, 0, m], sel_np[b, 0, m], topk, N)


def test_dsa_indexer_topk_validation():
    """Input guards and CPU rejection for dsa_indexer_topk."""
    q, k, w = _make_qkw(1, 4, 8, 512, mx.bfloat16, True, seed=91)
    with pytest.raises(ValueError, match="heads"):
        kq.dsa_indexer_topk(
            mx.zeros((1, 12, 8, D), mx.bfloat16),
            k,
            mx.zeros((1, 8, 12), mx.bfloat16),
            topk=512,
        )
    with pytest.raises(ValueError, match="topk"):
        kq.dsa_indexer_topk(q, k, w, topk=256)
    with pytest.raises(ValueError, match="smaller than topk"):
        kq.dsa_indexer_topk(q, k[:, :, :256], w, topk=512)
    with pytest.raises(ValueError, match="positive"):
        kq.dsa_indexer_topk(q[:, :, :0], k, w[:, :0], topk=512)
    with pytest.raises(ValueError, match="positive"):
        kq.dsa_indexer_topk(q[:0], k[:0], w[:0], topk=512)
    with pytest.raises(ValueError, match="causal_ratio"):
        kq.dsa_indexer_topk(q, k, w, topk=512, causal_ratio=0)
    with pytest.raises(ValueError, match="slab_cols"):
        kq.dsa_indexer_topk(q, k, w, topk=512, slab_cols=-64)
    with pytest.raises(ValueError, match="fp16 or bf16"):
        kq.dsa_indexer_topk(q.astype(mx.float32), k.astype(mx.float32), w, topk=512)
    with pytest.raises(ValueError, match="GPU only"):
        kq.dsa_indexer_topk(q, k, w, topk=512, stream=mx.cpu)


@pytest.mark.parametrize("disable_mma", [False, True], ids=["mma", "steel"])
def test_dsa_indexer_topk_guards_ties_and_unaligned(monkeypatch, disable_mma):
    """Unaligned key/query views, cross-slab exact score ties (lowest index
    first), and large slab_cols near INT_MAX."""
    if disable_mma:
        monkeypatch.setenv("KQ_DISABLE_INDEXER_MMA", "1")
    else:
        monkeypatch.delenv("KQ_DISABLE_INDEXER_MMA", raising=False)
    B, H, M, N, topk = 1, 4, 8, 1500, 512
    q, k, w = _make_qkw(B, H, M, N, mx.bfloat16, True, seed=97)
    ref = kq.dsa_indexer_topk(q, k, w, topk=topk, causal=False, slab_cols=1024)
    # Build 6-byte-offset row-contiguous views (offset % 16 != 0) for q and k.
    q_flat = mx.concatenate([mx.zeros((3,), mx.bfloat16), q.reshape(-1)])
    k_flat = mx.concatenate([mx.zeros((3,), mx.bfloat16), k.reshape(-1)])
    mx.eval(q_flat, k_flat, ref)
    q_unaligned = q_flat[3:].reshape(q.shape)
    k_unaligned = k_flat[3:].reshape(k.shape)
    got = kq.dsa_indexer_topk(
        q_unaligned, k_unaligned, w, topk=topk, causal=False, slab_cols=1024
    )
    huge_slab = kq.dsa_indexer_topk(
        q, k, w, topk=topk, causal=False, slab_cols=(1 << 31) - 10
    )
    mx.eval(got, huge_slab)
    assert mx.array_equal(got, ref).item()
    assert set(np.array(huge_slab)[0, 0, 0].tolist()) == set(
        np.array(ref)[0, 0, 0].tolist()
    )

    # Deterministic cross-slab ties: every column ties at score 1.0 except two
    # higher-scoring columns in slab 1 (indices 1100 and 1499). Tie-breaking
    # must select {1100, 1499} plus the lowest 510 indices [0..509], never
    # any padding column >= N.
    qt = mx.zeros((1, 4, 4, D), mx.bfloat16)
    qt[:, :, :, 0] = 1.0
    kt_np = np.zeros((1, 1, 1500, D), dtype=np.float32)
    kt_np[:, :, :, 0] = 1.0
    kt_np[:, :, 1100, 0] = 4.0
    kt_np[:, :, 1499, 0] = 4.0
    kt = mx.array(kt_np).astype(mx.bfloat16)
    wt = mx.ones((1, 4, 4), mx.bfloat16)
    mx.eval(qt, kt, wt)
    sel_t = kq.dsa_indexer_topk(qt, kt, wt, topk=512, causal=False, slab_cols=1024)
    mx.eval(sel_t)
    want_set = set(range(510)) | {1100, 1499}
    for m in range(4):
        got_list = np.array(sel_t)[0, 0, m].tolist()
        assert all(idx < 1500 for idx in got_list)
        assert set(got_list) == want_set


@pytest.mark.parametrize(
    "pa_list",
    [
        [2048, 16384, 4096, 16384],
        [2048, 4096, 2048, 4096, 2048, 4096, 50000, 50000],
    ],
    ids=["b4_mixed_split", "b8_mixed_deep_split"],
)
def test_qsa_batch_sparse_select_concurrent_split_mixed(monkeypatch, pa_list):
    """Concurrent 3-pass split top-k across mixed single-chunk and deep
    split-chunk rows matches single-chunk selection on every row."""
    B, H, QL, topk, ratio = len(pa_list), 4, 1, 512, 4
    rng = np.random.default_rng(101 + B)
    q = mx.array(rng.standard_normal((B, H, QL, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    w = mx.array(rng.uniform(0.1, 1.0, size=(B, QL, H)).astype(np.float32))
    bbs = [
        mx.array(rng.standard_normal((1, pa, D)).astype(np.float32)).astype(mx.bfloat16)
        for pa in pa_list
    ]
    bts = [mx.zeros((1, 0, D), dtype=mx.bfloat16) for _ in pa_list]
    q_offs = [pa * ratio - 1 for pa in pa_list]
    mx.eval(q, w, *bbs, *bts)

    monkeypatch.setenv("KQ_DSA_TOPK_CHUNKS", "1")
    ref = kq.qsa_batch_sparse_select(q, bbs, bts, w, q_offs, ratio, topk)
    mx.eval(ref)

    monkeypatch.delenv("KQ_DSA_TOPK_CHUNKS", raising=False)
    got = kq.qsa_batch_sparse_select(q, bbs, bts, w, q_offs, ratio, topk)
    mx.eval(got)

    assert got.shape == ref.shape == (B, QL, topk)
    assert mx.array_equal(mx.sort(got, axis=-1), mx.sort(ref, axis=-1)).item()

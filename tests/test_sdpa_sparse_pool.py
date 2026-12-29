"""Tests for pooled sparse MLA decode and prefill ops:
- sdpa_sparse_decode_pool: unpacked D=512 (deepseek_v41), unpacked D=576 with
  score_tail=64 (hy_v4 / hy_v4_flash), FP4 packed codes+scales (tokens_per_row
  1 and 4), int32 & uint32 idx, sinks, win_mask, sel_mask, splits=1 (direct)
  and splits=4 (split+merge), tail-RoPE + rope_o_inv, o_groups + o_group_first,
  NAX + ALU (KQ_SDPA_SPARSE_NAX=0 / KQ_DISABLE_NAX=1), 1/4/16 extents, runtime
  NaN, cache_limit(0), direct replay, CPU + host guards.
- sdpa_sparse_prefill_pool: unpacked D=512 & D=576 (score_tail=64), FP4 packed
  codes+scales (tokens_per_row 1 and 4), band, sinks, sel_mask, left_padding,
  NAX + ALU prefill, 1/4/16 extents, runtime NaN, cache_limit(0), direct replay,
  CPU + host guards.

All tests run on the default device so KQUANT_FORCE_CPU=1 covers eval_cpu.
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

_HAS_METAL = mx.metal.is_available() and not os.environ.get("KQUANT_FORCE_CPU")
_REQUIRES_METAL = pytest.mark.skipif(
    not _HAS_METAL,
    reason="Metal GPU path disabled (KQUANT_FORCE_CPU or no Metal device).",
)

_ABS_TOL = {mx.float16: 5e-3, mx.bfloat16: 2.5e-2}
_FP4_E2M1 = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)


def _page_id(ext: int, slot: int) -> int:
    return (ext << 20) | slot


def _eval_or_skip(*arrays):
    try:
        mx.eval(*arrays)
    except RuntimeError as exc:
        if "pipeline limit" in str(exc):
            pytest.skip(str(exc))
        raise


def _pack_fp4_fixture(rng: np.random.Generator, raw: mx.array):
    """Pack [1, P, D] to FP4 codes + scales (Metal on GPU, random valid on CPU)."""
    if _HAS_METAL:
        codes, scales = kq.latent_fp4_pack(raw)
        mx.eval(codes, scales)
        return codes, scales
    _, p, d = raw.shape
    codes = mx.array(rng.integers(0, 256, size=(1, p, d // 2), dtype=np.uint8))
    scales = mx.array(rng.integers(32, 64, size=(1, p, d // 16), dtype=np.uint8))
    mx.eval(codes, scales)
    return codes, scales


def _decode_fp4_np(codes_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Decode uint8 codes [P, D/2] and E4M3 scales [P, D/16] to float32 [P, D]."""
    P, half_d = codes_u8.shape
    D = half_d * 2
    s_u32 = scales_u8.astype(np.uint32)
    e = (s_u32 >> 3) & 15
    m = s_u32 & 7
    sub = m.astype(np.float32) * 0.001953125
    norm_bits = ((e + 120) << 23) | (m << 20)
    norm = norm_bits.view(np.float32)
    sc = np.where(e == 0, sub, norm)  # [P, D/16]
    lo = _FP4_E2M1[codes_u8 & 15]
    hi = _FP4_E2M1[(codes_u8 >> 4) & 15]
    vals = np.empty((P, D), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    vals = vals.reshape(P, D // 16, 16) * sc[:, :, None]
    return vals.reshape(P, D)


def _make_sparse_pool(
    *,
    extent_pages: list[int],
    pool_page_rows: int,
    streams: list[kq.KVStream],
    table_rows: int,
    table_cols: int,
):
    slabs: list[mx.array] = []
    region_offsets: list[int] = []
    for ep in extent_pages:
        cursor = 0
        for st in streams:
            spr = pool_page_rows // st.tokens_per_row
            rbytes = st.heads * ep * spr * st.width * st.dtype.size
            # Align every stream region to 16 bytes.
            cursor = (cursor + 15) & ~15
            region_offsets.append(cursor)
            cursor += rbytes
        slabs.append(mx.zeros((max(16, cursor),), dtype=mx.uint8))
    table = mx.full((table_rows, table_cols), -1, dtype=mx.int32)
    mx.eval(*slabs, table)
    return slabs, region_offsets, table


def _assign_scattered_pages(
    rng: np.random.Generator,
    extent_pages: list[int],
    table_rows: int,
    table_cols: int,
    row_pages_needed: list[int],
):
    all_pids = [_page_id(e, s) for e, ep in enumerate(extent_pages) for s in range(ep)]
    rng.shuffle(all_pids)
    table_np = np.full((table_rows, table_cols), -1, dtype=np.int32)
    cursor = 0
    for r, n_p in enumerate(row_pages_needed):
        assert cursor + n_p <= len(all_pids)
        for p in range(n_p):
            table_np[r, p] = all_pids[cursor]
            cursor += 1
    table = mx.array(table_np, dtype=mx.int32)
    mx.eval(table)
    return table


def _scatter_sparse_rows(
    slabs: list[mx.array],
    extent_pages: list[int],
    region_offsets: list[int],
    streams: list[kq.KVStream],
    stream_indices: list[int],
    table: mx.array,
    pool_page_rows: int,
    per_row_tensors: list[list[mx.array]],
    trows: list[int],
):
    n_streams = len(streams)
    sub_roffs = [
        region_offsets[e * n_streams + si]
        for e in range(len(extent_pages))
        for si in stream_indices
    ]
    sub_streams = [streams[si] for si in stream_indices]
    cur = slabs
    for tensors, trow in zip(per_row_tensors, trows, strict=True):
        if tensors[0].shape[2] == 0:
            continue
        params = mx.array([trow], dtype=mx.int32)
        mx.eval(params)
        ref = kq.KVPoolRef(
            cur,
            extent_pages,
            sub_roffs,
            table,
            pool_page_rows,
            sub_streams,
            params,
            0,
            -1,
        )
        cur = kq.kv_pool_scatter(ref, tensors, 0)
    mx.eval(*cur)
    return cur


def _apply_tail_rope_np(
    x: np.ndarray, freqs: np.ndarray, pos: float, inverse: bool
) -> np.ndarray:
    out = x.copy()
    n_pairs = freqs.shape[0]
    nope_d = x.shape[-1] - 2 * n_pairs
    theta = pos / freqs
    sn = np.sin(theta)
    cs = np.cos(theta)
    x0 = out[..., nope_d::2]
    x1 = out[..., nope_d + 1 :: 2]
    if inverse:
        y0 = x0 * cs + x1 * sn
        y1 = -x0 * sn + x1 * cs
    else:
        y0 = x0 * cs - x1 * sn
        y1 = x0 * sn + x1 * cs
    out[..., nope_d::2] = y0
    out[..., nope_d + 1 :: 2] = y1
    return out


def _ref_sparse_decode_np(
    q_np: np.ndarray,
    win_np: np.ndarray,
    pool_rows_list: list[np.ndarray],
    idx_np: np.ndarray,
    scale: float,
    *,
    sinks_np: np.ndarray | None = None,
    wmask_np: np.ndarray | None = None,
    smask_np: np.ndarray | None = None,
    score_tail: int = 0,
    band: int = 0,
    left_padding: np.ndarray | None = None,
    rope_freqs: np.ndarray | None = None,
    rope_offsets: np.ndarray | None = None,
    rope_o_inv: bool = False,
):
    B, H, L, D = q_np.shape
    Do = D - score_tail
    S = win_np.shape[2]
    N = idx_np.shape[2]
    koff = S - L
    out = np.zeros((B, H, L, Do), dtype=np.float32)
    for b in range(B):
        wb = win_np[b % win_np.shape[0], 0]
        pb = pool_rows_list[b]
        P = pb.shape[0]
        ib = idx_np[b % idx_np.shape[0]]
        lp = (
            int(max(0, left_padding[b]))
            if (band > 0 and left_padding is not None)
            else 0
        )
        for l in range(L):
            ql = q_np[b, :, l].astype(np.float32)
            if rope_freqs is not None and rope_offsets is not None and score_tail == 0:
                ql = _apply_tail_rope_np(
                    ql, rope_freqs, float(rope_offsets[b] + l), inverse=False
                )
            rows = []
            if band > 0:
                pos = koff + l
                w0 = max(lp, pos - band + 1)
                for j in range(w0, pos + 1):
                    rows.append(wb[j])
            else:
                for j in range(S):
                    if (
                        wmask_np is not None
                        and not wmask_np[b % wmask_np.shape[0], l, j]
                    ):
                        continue
                    rows.append(wb[j])
            for n in range(N):
                if smask_np is not None and not smask_np[b % smask_np.shape[0], l, n]:
                    continue
                r = int(ib[l, n])
                if 0 <= r < P:
                    rows.append(pb[r])
            if not rows:
                continue
            kv = np.stack(rows, axis=0).astype(np.float32)
            scores = (ql * scale) @ kv.T
            if sinks_np is not None:
                scores = np.concatenate([sinks_np[:, None], scores], axis=1)
            scores = scores - np.max(scores, axis=1, keepdims=True)
            w = np.exp(scores)
            w = w / np.sum(w, axis=1, keepdims=True)
            if sinks_np is not None:
                w = w[:, 1:]
            ol = w @ kv[:, :Do]
            if (
                rope_o_inv
                and rope_freqs is not None
                and rope_offsets is not None
                and score_tail == 0
            ):
                ol = _apply_tail_rope_np(
                    ol, rope_freqs, float(rope_offsets[b] + l), inverse=True
                )
            out[b, :, l] = ol
    return out


# ============================================================================
# sdpa_sparse_decode_pool
# ============================================================================


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("idtype", [np.int32, np.uint32])
@pytest.mark.parametrize("D,score_tail", [(512, 0), (576, 64)])
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("nax_lever", ["1", "0"], ids=["nax_on", "nax_off"])
def test_sdpa_sparse_decode_pool_unpacked(
    dtype, idtype, D, score_tail, splits, nax_lever, monkeypatch
):
    if not _HAS_METAL and nax_lever == "0":
        pytest.skip("redundant on CPU")
    rng = np.random.default_rng(D * 17 + splits * 5 + int(idtype == np.uint32))
    B, H, L, W, N = 2, 36, 2, 16, 24
    pool_page_rows = 32
    row_Ps = [40, 56]
    max_P = max(row_Ps)
    pages_needed = [(p + pool_page_rows - 1) // pool_page_rows for p in row_Ps]
    extent_pages = [2, 2, 2, 2]  # 4 extents
    table_cols = max(pages_needed)

    # Place unpacked latent stream at index 1 (after dummy stream 0).
    streams = [
        kq.KVStream(1, 32, 1, mx.uint8),
        kq.KVStream(1, D, 1, dtype),
    ]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, pages_needed)
    pool_rows = [
        mx.array(rng.standard_normal((1, 1, p, D)).astype(np.float32) * 0.25).astype(
            dtype
        )
        for p in row_Ps
    ]
    slabs = _scatter_sparse_rows(
        slabs,
        extent_pages,
        roffs,
        streams,
        [1],
        table,
        pool_page_rows,
        [[r] for r in pool_rows],
        list(range(B)),
    )

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    sinks = mx.array(rng.standard_normal((H,)).astype(np.float32) * 0.2).astype(dtype)
    wm = rng.random((B, L, W)) > 0.2
    wm[:, :, :4] = True
    sm = rng.random((B, L, N)) > 0.25
    idx_np = np.zeros((B, L, N), dtype=np.int64)
    for b in range(B):
        for l in range(L):
            idx_np[b, l] = rng.choice(row_Ps[b], size=N, replace=False)
            idx_np[b, l, -2:] = (
                [-1, row_Ps[b] + 3]
                if idtype == np.int32
                else [row_Ps[b], row_Ps[b] + 5]
            )
    idx_mx = mx.array(idx_np.astype(idtype))
    params = mx.array(list(range(B)) + row_Ps, dtype=mx.int32)
    mx.eval(q, win, sinks, idx_mx, params)

    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax_lever)
    got = kq.sdpa_sparse_decode_pool(
        q,
        win,
        pool,
        idx_mx,
        scale,
        sinks=sinks,
        win_mask=mx.array(wm),
        sel_mask=mx.array(sm),
        splits=splits,
        score_tail=score_tail,
        pool_stream_idx=1,
        max_pool_rows=max_P,
    )
    _eval_or_skip(got)

    ref = _ref_sparse_decode_np(
        np.array(q.astype(mx.float32)),
        np.array(win.astype(mx.float32)),
        [np.array(r.astype(mx.float32))[0, 0] for r in pool_rows],
        idx_np,
        scale,
        sinks_np=np.array(sinks.astype(mx.float32)),
        wmask_np=wm,
        smask_np=sm,
        score_tail=score_tail,
    )
    assert float(np.abs(np.array(got.astype(mx.float32)) - ref).max()) < _ABS_TOL[dtype]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("tpr", [1, 4])
@pytest.mark.parametrize("n_extents", [1, 16])
@pytest.mark.parametrize("nax_lever", ["1", "0"], ids=["nax_on", "nax_off"])
def test_sdpa_sparse_decode_pool_fp4_packed(
    dtype, tpr, n_extents, nax_lever, monkeypatch
):
    if not _HAS_METAL and nax_lever == "0":
        pytest.skip("redundant on CPU")
    rng = np.random.default_rng(1313 + tpr * 7 + n_extents)
    B, H, L, D, W, N = 1, 32, 2, 512, 8, 28
    pool_page_rows = 32
    spr = pool_page_rows // tpr
    extent_pages = [1] * n_extents if n_extents > 1 else [4]
    total_pages = sum(extent_pages)
    row_P = total_pages * spr - 3
    raw_tok = row_P * tpr + (tpr - 1)  # floor(raw_tok / tpr) == row_P

    # 3-stream pool: dummy(0), fp4 codes(1), fp4 scales(2).
    streams = [
        kq.KVStream(1, 32, 1, mx.uint8),
        kq.KVStream(1, D // 2, tpr, mx.uint8),
        kq.KVStream(1, D // 16, tpr, mx.uint8),
    ]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=total_pages,
    )
    table = _assign_scattered_pages(rng, extent_pages, 1, total_pages, [total_pages])
    raw_latent = mx.array(
        rng.standard_normal((1, row_P, D)).astype(np.float32) * 0.4
    ).astype(dtype)
    codes, scales = _pack_fp4_fixture(rng, raw_latent)
    slabs = _scatter_sparse_rows(
        slabs,
        extent_pages,
        roffs,
        streams,
        [1, 2],
        table,
        pool_page_rows,
        [[codes[:, None, :, :], scales[:, None, :, :]]],
        [0],
    )

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    idx_np = np.stack(
        [rng.choice(row_P, size=N, replace=False) for _ in range(L)], axis=0
    ).astype(np.int32)[None]
    params = mx.array([0, raw_tok], dtype=mx.int32)
    idx_mx = mx.array(idx_np)
    mx.eval(q, win, idx_mx, params)

    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, 1
    )
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax_lever)
    got = kq.sdpa_sparse_decode_pool(
        q,
        win,
        pool,
        idx_mx,
        scale,
        splits=2,
        pool_stream_idx=1,
        scales_stream_idx=2,
        max_pool_rows=row_P,
    )
    _eval_or_skip(got)

    deq = _decode_fp4_np(np.array(codes)[0], np.array(scales)[0])
    ref = _ref_sparse_decode_np(
        np.array(q.astype(mx.float32)),
        np.array(win.astype(mx.float32)),
        [deq],
        idx_np,
        scale,
    )
    assert float(np.abs(np.array(got.astype(mx.float32)) - ref).max()) < _ABS_TOL[dtype]


@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.parametrize("o_group_first", [False, True])
def test_sdpa_sparse_decode_pool_rope_and_ogroups(splits, o_group_first, monkeypatch):
    rng = np.random.default_rng(1414 + splits + int(o_group_first))
    dtype = mx.float16
    B, H, L, D, W, N = 2, 32, 2, 512, 8, 16
    pool_page_rows = 32
    row_P = 48
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[4],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    table = _assign_scattered_pages(rng, [4], B, 2, [2, 2])
    pool_rows = [
        mx.array(
            rng.standard_normal((1, 1, row_P, D)).astype(np.float32) * 0.25
        ).astype(dtype)
        for _ in range(B)
    ]
    slabs = _scatter_sparse_rows(
        slabs,
        [4],
        roffs,
        streams,
        [0],
        table,
        pool_page_rows,
        [[r] for r in pool_rows],
        [0, 1],
    )
    # Strided q to exercise GPU stride path and CPU stride indexing.
    q = (
        mx.array(rng.standard_normal((B, L, H, D)).astype(np.float32) * 0.25)
        .astype(dtype)
        .transpose(0, 2, 1, 3)
    )
    win = mx.array(rng.standard_normal((B, 1, W, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    idx_np = (
        np.stack(
            [rng.choice(row_P, size=N, replace=False) for _ in range(B * L)], axis=0
        )
        .reshape(B, L, N)
        .astype(np.int32)
    )
    n_pairs = 32
    rope_freqs = mx.array(
        10000.0 ** (np.arange(n_pairs, dtype=np.float32) / n_pairs), dtype=mx.float32
    )
    rope_offsets = mx.array([5, 19], dtype=mx.int32)
    params = mx.array([0, 1, row_P, row_P], dtype=mx.int32)
    mx.eval(q, win, rope_freqs, rope_offsets, params)
    pool = kq.KVPoolRef(slabs, [4], roffs, table, pool_page_rows, streams, params, 0, B)
    scale = 1.0 / math.sqrt(D)
    o_groups = 4

    ref = _ref_sparse_decode_np(
        np.array(q.astype(mx.float32)),
        np.array(win.astype(mx.float32)),
        [np.array(r.astype(mx.float32))[0, 0] for r in pool_rows],
        idx_np,
        scale,
        rope_freqs=np.array(rope_freqs),
        rope_offsets=np.array(rope_offsets),
        rope_o_inv=True,
    )
    hpg = H // o_groups
    ref_g = ref.reshape(B, o_groups, hpg, L, D).transpose(0, 1, 3, 2, 4)
    if o_group_first:
        ref_g = ref_g.transpose(1, 0, 2, 3, 4).reshape(o_groups, B * L, hpg * D)
    else:
        ref_g = ref_g.reshape(B, o_groups, L, hpg * D)

    for nax_lever in ["1", "0"] if _HAS_METAL else ["1"]:
        monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax_lever)
        got = kq.sdpa_sparse_decode_pool(
            q,
            win,
            pool,
            mx.array(idx_np),
            scale,
            splits=splits,
            rope_freqs=rope_freqs,
            rope_offsets=rope_offsets,
            rope_o_inv=True,
            o_groups=o_groups,
            o_group_first=o_group_first,
            max_pool_rows=row_P,
        )
        _eval_or_skip(got)
        assert got.shape == ref_g.shape
        assert float(np.abs(np.array(got.astype(mx.float32)) - ref_g).max()) < 8e-3


# ============================================================================
# sdpa_sparse_prefill_pool
# ============================================================================


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "D,score_tail,packed,tpr",
    [
        (512, 0, False, 1),
        (576, 64, False, 1),
        (512, 0, True, 1),
        (512, 0, True, 4),
    ],
)
@pytest.mark.parametrize("nax_lever", ["1", "0"], ids=["nax_on", "nax_off"])
def test_sdpa_sparse_prefill_pool_parity(
    dtype, D, score_tail, packed, tpr, nax_lever, monkeypatch
):
    if not _HAS_METAL and nax_lever == "0":
        pytest.skip("redundant on CPU")
    rng = np.random.default_rng(1515 + D + int(packed) * 11 + tpr)
    B, H, L, S, N, band = 2, 32, 6, 14, 20, 8
    pool_page_rows = 32 * tpr
    spr = pool_page_rows // tpr
    extent_pages = [3, 3]
    row_Ps = [2 * spr - 2, 2 * spr]
    max_P = max(row_Ps)
    pages_needed = [(p + spr - 1) // spr for p in row_Ps]
    table_cols = max(pages_needed)

    if packed:
        streams = [
            kq.KVStream(1, D // 2, tpr, mx.uint8),
            kq.KVStream(1, D // 16, tpr, mx.uint8),
        ]
    else:
        streams = [kq.KVStream(1, D, tpr, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=extent_pages,
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=table_cols,
    )
    table = _assign_scattered_pages(rng, extent_pages, B, table_cols, pages_needed)
    ref_pool_rows: list[np.ndarray] = []
    scatter_items: list[list[mx.array]] = []
    for p in row_Ps:
        raw = mx.array(rng.standard_normal((1, p, D)).astype(np.float32) * 0.3).astype(
            dtype
        )
        if packed:
            c, sc = _pack_fp4_fixture(rng, raw)
            scatter_items.append([c[:, None, :, :], sc[:, None, :, :]])
            ref_pool_rows.append(_decode_fp4_np(np.array(c)[0], np.array(sc)[0]))
        else:
            mx.eval(raw)
            scatter_items.append([raw[:, None, :, :]])
            ref_pool_rows.append(np.array(raw.astype(mx.float32))[0])
    slabs = _scatter_sparse_rows(
        slabs,
        extent_pages,
        roffs,
        streams,
        [0, 1] if packed else [0],
        table,
        pool_page_rows,
        scatter_items,
        list(range(B)),
    )

    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, S, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    sinks = mx.array(rng.standard_normal((H,)).astype(np.float32) * 0.2).astype(dtype)
    sm = rng.random((B, L, N)) > 0.25
    lpad = np.array([0, 3], dtype=np.int32)
    idx_np = np.zeros((B, L, N), dtype=np.int32)
    for b in range(B):
        for l in range(L):
            idx_np[b, l] = rng.choice(row_Ps[b], size=N, replace=False)
            idx_np[b, l, -2:] = [-1, row_Ps[b] + 2]
    params = mx.array(list(range(B)) + [p * tpr for p in row_Ps], dtype=mx.int32)
    mx.eval(q, win, sinks, params)

    pool = kq.KVPoolRef(
        slabs, extent_pages, roffs, table, pool_page_rows, streams, params, 0, B
    )
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax_lever)
    got = kq.sdpa_sparse_prefill_pool(
        q,
        win,
        pool,
        mx.array(idx_np),
        scale,
        band,
        sinks=sinks,
        sel_mask=mx.array(sm),
        score_tail=score_tail,
        left_padding=mx.array(lpad),
        pool_stream_idx=0,
        scales_stream_idx=1 if packed else -1,
        max_pool_rows=max_P,
    )
    _eval_or_skip(got)

    ref = _ref_sparse_decode_np(
        np.array(q.astype(mx.float32)),
        np.array(win.astype(mx.float32)),
        ref_pool_rows,
        idx_np,
        scale,
        sinks_np=np.array(sinks.astype(mx.float32)),
        smask_np=sm,
        score_tail=score_tail,
        band=band,
        left_padding=lpad,
    )
    assert float(np.abs(np.array(got.astype(mx.float32)) - ref).max()) < _ABS_TOL[dtype]


# ============================================================================
# Runtime NaN, cache_limit(0), direct replay, and host guards
# ============================================================================


@pytest.mark.parametrize("mode", ["decode_direct", "decode_split", "prefill"])
@pytest.mark.parametrize("nax_lever", ["1", "0"], ids=["nax_on", "nax_off"])
def test_sdpa_sparse_pool_runtime_nan_and_cache0(mode, nax_lever, monkeypatch):
    if not _HAS_METAL and nax_lever == "0":
        pytest.skip("redundant on CPU")
    rng = np.random.default_rng(1616)
    dtype = mx.float16
    B, H, L, D = 2, 32, 2, 512
    pool_page_rows = 32
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=2,
        table_cols=2,
    )
    # Row 0 has page 1 unmapped (-1). Row 1 has both pages mapped.
    table = mx.array([[0, -1], [0, 1]], dtype=mx.int32)
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, 8, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    # Select rows in page 0 and page 1 (row 40 -> page 1 -> unmapped for row 0).
    idx_np = np.full((B, L, 16), 0, dtype=np.int32)
    idx_np[:, :, -1] = 40
    idx_mx = mx.array(idx_np)
    mx.eval(table, q, win, idx_mx)
    scale = 1.0 / math.sqrt(D)
    monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", nax_lever)

    def call_op(p_in):
        pref = kq.KVPoolRef(
            slabs, [2], roffs, table, pool_page_rows, streams, p_in, 0, 2
        )
        if mode == "prefill":
            return kq.sdpa_sparse_prefill_pool(
                q, win, pref, idx_mx, scale, band=4, max_pool_rows=64
            )
        return kq.sdpa_sparse_decode_pool(
            q,
            win,
            pref,
            idx_mx,
            scale,
            splits=1 if mode == "decode_direct" else 4,
            max_pool_rows=64,
        )

    # Unmapped page in active selection -> NaN for row 0, finite for row 1.
    lazy_p = mx.array([0, 1, 48, 48], dtype=mx.int32) + mx.zeros((4,), dtype=mx.int32)
    out = call_op(lazy_p)
    _eval_or_skip(out)
    out_np = np.array(out.astype(mx.float32))
    assert np.all(np.isnan(out_np[0])), f"{mode}/{nax_lever}: unmapped page must NaN"
    assert np.all(np.isfinite(out_np[1])), (
        f"{mode}/{nax_lever}: valid row must stay finite"
    )

    # Runtime OOB trow and OOB len -> NaN (even with W > 0).
    bad_p = mx.array([-1, 1, 32, 99], dtype=mx.int32) + mx.zeros((4,), dtype=mx.int32)
    out_bad = call_op(bad_p)
    _eval_or_skip(out_bad)
    assert np.all(np.isnan(np.array(out_bad.astype(mx.float32))))

    old_limit = mx.set_cache_limit(0)
    try:
        ok_p = mx.array([1, 1, 48, 48], dtype=mx.int32)
        mx.eval(ok_p)
        r1 = call_op(ok_p)
        r2 = mx.compile(call_op)(ok_p)
        _eval_or_skip(r1, r2)
        np.testing.assert_allclose(
            np.array(r1.astype(mx.float32)), np.array(r2.astype(mx.float32)), atol=1e-3
        )
    finally:
        mx.set_cache_limit(old_limit)


@_REQUIRES_METAL
def test_sdpa_sparse_pool_direct_replay():
    rng = np.random.default_rng(1717)
    dtype = mx.float16
    B, H, L, D = 1, 32, 2, 512
    pool_page_rows = 32
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[2],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=1,
        table_cols=2,
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    pool_row = mx.array(
        rng.standard_normal((1, 1, 64, D)).astype(np.float32) * 0.25
    ).astype(dtype)
    slabs = _scatter_sparse_rows(
        slabs, [2], roffs, streams, [0], table, pool_page_rows, [[pool_row]], [0]
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    win = mx.array(rng.standard_normal((B, 1, 8, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    idx_mx = mx.array(rng.integers(0, 60, size=(B, L, 12), dtype=np.int32))
    params_arr, params_mv = kq.arena_alloc([2], 4)
    params_i32 = params_arr.view(mx.int32)
    params_np = np.frombuffer(params_mv, dtype=np.int32)
    params_np[:] = [0, 32]
    mx.eval(q, win, idx_mx, params_i32)
    scale = 1.0 / math.sqrt(D)

    def build_dec(s0, tab, prm, q_in, w_in, ix_in):
        pref = kq.KVPoolRef([s0], [2], roffs, tab, pool_page_rows, streams, prm, 0, 1)
        return [
            kq.sdpa_sparse_decode_pool(q_in, w_in, pref, ix_in, scale, max_pool_rows=64)
        ]

    def build_pre(s0, tab, prm, q_in, w_in, ix_in):
        pref = kq.KVPoolRef([s0], [2], roffs, tab, pool_page_rows, streams, prm, 0, 1)
        return [
            kq.sdpa_sparse_prefill_pool(
                q_in, w_in, pref, ix_in, scale, band=4, max_pool_rows=64
            )
        ]

    was_env = kq.env_cache(True)
    handles: list = []
    try:
        ins0 = [slabs[0], table, params_i32, q, win, idx_mx]
        hd = kq.fuse_graph(ins0, build_dec(*ins0), direct=True)
        handles.append(hd)
        assert "KQSdpaSparseDecodePool" in kq.fused_info(hd)[0]

        hp = kq.fuse_graph(ins0, build_pre(*ins0), direct=True)
        handles.append(hp)
        assert "KQSdpaSparseDecodePool" in kq.fused_info(hp)[0]

        pad = mx.zeros((64,), dtype=mx.uint8)
        moved_buf = mx.concatenate([pad, slabs[0], pad])
        mx.eval(moved_buf)
        moved_slab = moved_buf[64 : 64 + slabs[0].nbytes]

        for s_in, cur_p in (
            (slabs[0], 32),
            (slabs[0], 48),
            (moved_slab, 64),
            (moved_slab, 40),
            (slabs[0], 56),
        ):
            params_np[:] = [0, cur_p]
            (yd,) = kq.fused_call(hd, [s_in, table, params_i32, q, win, idx_mx])
            (yp,) = kq.fused_call(hp, [s_in, table, params_i32, q, win, idx_mx])
            p_chk = mx.array([0, cur_p], dtype=mx.int32)
            mx.eval(yd, yp, p_chk)
            (ed,) = build_dec(s_in, table, p_chk, q, win, idx_mx)
            (ep,) = build_pre(s_in, table, p_chk, q, win, idx_mx)
            _eval_or_skip(ed, ep)
            assert mx.array_equal(yd, ed)
            assert mx.array_equal(yp, ep)

        for h in handles:
            info = kq.fused_direct_info(h)
            assert info["state"] == "replay", info
            assert info["plain_runs"] == 0, info
            assert info["replays"] >= 3, info
    finally:
        for h in handles:
            kq.fuse_release(h)
        kq.env_cache(was_env)


def test_sdpa_sparse_pool_guards():
    dtype = mx.float16
    D = 512
    streams = [
        kq.KVStream(1, D, 1, dtype),
        kq.KVStream(2, D, 1, dtype),
        kq.KVStream(1, D // 2, 1, mx.uint8),
        kq.KVStream(1, D // 16, 1, mx.uint8),
        kq.KVStream(1, D // 16, 2, mx.uint8),
    ]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[2], pool_page_rows=32, streams=streams, table_rows=1, table_cols=2
    )
    table = mx.array([[0, 1]], dtype=mx.int32)
    params = mx.array([0, 32], dtype=mx.int32)
    q = mx.zeros((1, 8, 2, D), dtype=dtype)
    win = mx.zeros((1, 1, 4, D), dtype=dtype)
    idx = mx.zeros((1, 2, 4), dtype=mx.int32)
    mx.eval(table, params, q, win, idx)
    pool = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, params, 0, 1)

    # Decode guards.
    with pytest.raises(ValueError, match="head_dim 512"):
        kq.sdpa_sparse_decode_pool(
            mx.zeros((1, 8, 2, 256), dtype=dtype),
            mx.zeros((1, 1, 4, 256), dtype=dtype),
            pool,
            idx,
            0.1,
        )
    with pytest.raises(ValueError, match="score_tail"):
        kq.sdpa_sparse_decode_pool(
            mx.zeros((1, 8, 2, 576), dtype=dtype),
            mx.zeros((1, 1, 4, 576), dtype=dtype),
            pool,
            idx,
            0.1,
            score_tail=64,
            pool_stream_idx=2,
            scales_stream_idx=3,
        )
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        kq.sdpa_sparse_decode_pool(
            mx.zeros((1, 8, 2, D), dtype=mx.float32), win, pool, idx, 0.1
        )
    with pytest.raises(ValueError, match="idx"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool, mx.zeros((1, 2, 4), dtype=mx.float32), 0.1
        )
    with pytest.raises(ValueError, match="splits"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, splits=33)
    with pytest.raises(ValueError, match="rope_freqs"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool, idx, 0.1, rope_freqs=mx.ones((8,), dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="rope_o_inv"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, rope_o_inv=True)
    with pytest.raises(ValueError, match="o_groups"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, o_groups=3)
    with pytest.raises(ValueError, match="o_group_first"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, o_group_first=True)
    with pytest.raises(ValueError, match="pool_stream_idx"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, pool_stream_idx=9)
    with pytest.raises(ValueError, match="scales_stream_idx"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool, idx, 0.1, pool_stream_idx=2, scales_stream_idx=2
        )
    with pytest.raises(ValueError, match="heads == 1"):
        kq.sdpa_sparse_decode_pool(q, win, pool, idx, 0.1, pool_stream_idx=1)
    with pytest.raises(ValueError, match="tokens_per_row"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool, idx, 0.1, pool_stream_idx=2, scales_stream_idx=4
        )
    with pytest.raises(ValueError, match="max_pool_rows"):
        lazy_p = mx.array([0, 32], dtype=mx.int32) + mx.zeros((2,), dtype=mx.int32)
        p_lazy = kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, lazy_p, 0, 1)
        kq.sdpa_sparse_decode_pool(q, win, p_lazy, idx, 0.1, max_pool_rows=0)
    with pytest.raises(ValueError, match="aligned"):
        bad_slab = mx.zeros((slabs[0].size + 8,), dtype=mx.uint8)[8:]
        mx.eval(bad_slab)
        p_bad = kq.KVPoolRef([bad_slab], [2], roffs, table, 32, streams, params, 0, 1)
        kq.sdpa_sparse_decode_pool(q, win, p_bad, idx, 0.1, max_pool_rows=64)

    # Prefill guards.
    with pytest.raises(ValueError, match="band"):
        kq.sdpa_sparse_prefill_pool(q, win, pool, idx, 0.1, band=0)
    with pytest.raises(ValueError, match="window needs at least L"):
        kq.sdpa_sparse_prefill_pool(
            q, mx.zeros((1, 1, 1, D), dtype=dtype), pool, idx, 0.1, band=2
        )
    with pytest.raises(ValueError, match="left_padding"):
        kq.sdpa_sparse_prefill_pool(
            q,
            win,
            pool,
            idx,
            0.1,
            band=2,
            left_padding=mx.zeros((2,), dtype=mx.int32),
        )
    with pytest.raises(ValueError, match="left_padding"):
        kq.sdpa_sparse_prefill_pool(
            q,
            win,
            pool,
            idx,
            0.1,
            band=2,
            left_padding=mx.zeros((1,), dtype=mx.float32),
        )
    with pytest.raises(ValueError, match="sel_mask"):
        kq.sdpa_sparse_prefill_pool(
            q,
            win,
            pool,
            idx,
            0.1,
            band=2,
            sel_mask=mx.zeros((1, 2, 4), dtype=mx.int32),
        )

    # FP4 packed alignment (% 4 != 0), width, and dtype guards.
    fp4_bad_streams = [
        kq.KVStream(1, D // 2, 1, mx.uint8),  # 0: valid codes
        kq.KVStream(1, D // 16, 1, mx.uint8),  # 1: valid scales
        kq.KVStream(1, D // 4, 1, mx.uint8),  # 2: wrong codes width
        kq.KVStream(1, D // 8, 1, mx.uint8),  # 3: wrong scales width
        kq.KVStream(1, D // 2, 1, mx.float16),  # 4: wrong codes dtype
        kq.KVStream(1, D // 16, 1, mx.float16),  # 5: wrong scales dtype
    ]
    slabs_f, roffs_f, _ = _make_sparse_pool(
        extent_pages=[2],
        pool_page_rows=32,
        streams=fp4_bad_streams,
        table_rows=1,
        table_cols=2,
    )
    pool_f = kq.KVPoolRef(
        slabs_f, [2], roffs_f, table, 32, fp4_bad_streams, params, 0, 1
    )
    with pytest.raises(ValueError, match="width|codes|D / 2"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool_f, idx, 0.1, pool_stream_idx=2, scales_stream_idx=1
        )
    with pytest.raises(ValueError, match="width|scales|D / 16"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool_f, idx, 0.1, pool_stream_idx=0, scales_stream_idx=3
        )
    with pytest.raises(ValueError, match="uint8"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool_f, idx, 0.1, pool_stream_idx=4, scales_stream_idx=1
        )
    with pytest.raises(ValueError, match="uint8"):
        kq.sdpa_sparse_decode_pool(
            q, win, pool_f, idx, 0.1, pool_stream_idx=0, scales_stream_idx=5
        )
    bad_fp4_slab = mx.zeros((slabs_f[0].size + 2,), dtype=mx.uint8)[2:]
    mx.eval(bad_fp4_slab)
    pool_f_mis = kq.KVPoolRef(
        [bad_fp4_slab], [2], roffs_f, table, 32, fp4_bad_streams, params, 0, 1
    )
    with pytest.raises(ValueError, match="aligned"):
        kq.sdpa_sparse_decode_pool(
            q,
            win,
            pool_f_mis,
            idx,
            0.1,
            pool_stream_idx=0,
            scales_stream_idx=1,
            max_pool_rows=64,
        )

    # Eval-time lazy misaligned / non-contiguous slab, table, and params guards.
    lazy_mis_slab = (mx.zeros((slabs[0].size + 8,), dtype=mx.uint8) + 0)[8:]
    out_lm = kq.sdpa_sparse_decode_pool(
        q,
        win,
        kq.KVPoolRef([lazy_mis_slab], [2], roffs, table, 32, streams, params, 0, 1),
        idx,
        0.1,
        max_pool_rows=64,
    )
    with pytest.raises(ValueError, match="aligned"):
        mx.eval(out_lm)

    lazy_nc_slab = (mx.zeros((2 * slabs[0].size,), dtype=mx.uint8) + 0)[::2]
    out_ls = kq.sdpa_sparse_decode_pool(
        q,
        win,
        kq.KVPoolRef([lazy_nc_slab], [2], roffs, table, 32, streams, params, 0, 1),
        idx,
        0.1,
        max_pool_rows=64,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_ls)

    lazy_nc_tab = (mx.zeros((4, 2), dtype=mx.int32) + 0)[::2]
    out_lt = kq.sdpa_sparse_decode_pool(
        q,
        win,
        kq.KVPoolRef(slabs, [2], roffs, lazy_nc_tab, 32, streams, params, 0, 1),
        idx,
        0.1,
        max_pool_rows=64,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_lt)

    lazy_nc_prm = (mx.zeros((4,), dtype=mx.int32) + 0)[::2]
    out_lp = kq.sdpa_sparse_decode_pool(
        q,
        win,
        kq.KVPoolRef(slabs, [2], roffs, table, 32, streams, lazy_nc_prm, 0, 1),
        idx,
        0.1,
        max_pool_rows=64,
    )
    with pytest.raises(ValueError, match="row-contiguous"):
        mx.eval(out_lp)


@pytest.mark.parametrize("band", [100, 2_147_483_647], ids=["band_gt_S", "band_intmax"])
def test_sdpa_sparse_prefill_large_band_and_left_pad_pos_lt_lp(band, monkeypatch):
    """Covers:
    1. band > S and band = INT_MAX on both sdpa_sparse_prefill_pool and
       contiguous sdpa_sparse_prefill across NAX, ALU (KQ_SDPA_SPARSE_NAX=0 and
       KQ_DISABLE_NAX=1), and CPU (must NOT overflow total = W + N to silent zeros).
    2. Prefill queries with pos < left_padding whose own window row holds NaN/Inf
       must stay finite and match reference without reading own_row."""
    rng = np.random.default_rng(1919 + (band % 97))
    dtype = mx.float16
    B, H, L, S, D = 2, 32, 4, 8, 512
    pool_page_rows = 32
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[4],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    table = mx.array([[0, 1], [2, 3]], dtype=mx.int32)
    pool_rows = [
        mx.array(rng.standard_normal((1, 1, 48, D)).astype(np.float32) * 0.2).astype(
            dtype
        )
        for _ in range(B)
    ]
    slabs = _scatter_sparse_rows(
        slabs,
        [4],
        roffs,
        streams,
        [0],
        table,
        pool_page_rows,
        [[r] for r in pool_rows],
        [0, 1],
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.2).astype(
        dtype
    )
    win_np = rng.standard_normal((B, 1, S, D)).astype(np.float32) * 0.2
    # Row 1 has left_padding = 6 (S=8, L=4 -> koff=4, so l=0,1 have pos=4,5 < lp=6).
    # Put NaN/Inf in row 1's padded window slots 0..5 to prove left-padded
    # queries never stage own_row.
    win_np[1, 0, :6, :] = np.nan
    win_np[1, 0, 0, :] = np.inf
    win = mx.array(win_np).astype(dtype)
    idx_np = rng.integers(0, 40, size=(B, L, 12), dtype=np.int32)
    idx_mx = mx.array(idx_np)
    lpad = mx.array([0, 6], dtype=mx.int32)
    params = mx.array([0, 1, 48, 48], dtype=mx.int32)
    mx.eval(table, q, win, idx_mx, lpad, params)

    pool = kq.KVPoolRef(slabs, [4], roffs, table, pool_page_rows, streams, params, 0, B)
    scale = 1.0 / math.sqrt(D)

    ref_cpu = kq.sdpa_sparse_prefill_pool(
        q,
        win,
        pool,
        idx_mx,
        scale,
        band=band,
        left_padding=lpad,
        max_pool_rows=64,
        stream=mx.cpu,
    )
    mx.eval(ref_cpu)
    ref_np = np.array(ref_cpu.astype(mx.float32))
    assert np.all(np.isfinite(ref_np))
    assert np.linalg.norm(ref_np) > 1.0

    # Test NAX, ALU via KQ_SDPA_SPARSE_NAX=0, and ALU via KQ_DISABLE_NAX=1.
    configs = [("1", "0"), ("0", "0"), ("1", "1")] if _HAS_METAL else [("1", "0")]
    pool_contig = mx.concatenate([r[:, 0] for r in pool_rows], axis=0)
    mx.eval(pool_contig)
    for sp_nax, dis_nax in configs:
        monkeypatch.setenv("KQ_SDPA_SPARSE_NAX", sp_nax)
        monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got = kq.sdpa_sparse_prefill_pool(
            q,
            win,
            pool,
            idx_mx,
            scale,
            band=band,
            left_padding=lpad,
            max_pool_rows=64,
        )
        _eval_or_skip(got)
        got_np = np.array(got.astype(mx.float32))
        assert np.all(np.isfinite(got_np))
        np.testing.assert_allclose(got_np, ref_np, atol=_ABS_TOL[dtype], rtol=1e-2)

        if _HAS_METAL:
            got_c = kq.sdpa_sparse_prefill(
                q,
                win,
                pool_contig,
                idx_mx,
                scale,
                band=band,
                left_padding=lpad,
            )
            _eval_or_skip(got_c)
            got_c_np = np.array(got_c.astype(mx.float32))
            assert np.all(np.isfinite(got_c_np))
            np.testing.assert_allclose(
                got_c_np, ref_np, atol=_ABS_TOL[dtype], rtol=1e-2
            )


@pytest.mark.parametrize("empty_side", ["W0", "N0"])
def test_sdpa_sparse_decode_pool_empty_window_or_idx_and_disable_nax(
    empty_side, monkeypatch
):
    """Cover W=0 (pool-only) and N=0 (window-only) decode on NAX, KQ_DISABLE_NAX=1
    ALU, and CPU."""
    rng = np.random.default_rng(2021 if empty_side == "W0" else 2022)
    dtype = mx.float16
    B, H, L, D = 2, 32, 2, 512
    pool_page_rows = 32
    streams = [kq.KVStream(1, D, 1, dtype)]
    slabs, roffs, _ = _make_sparse_pool(
        extent_pages=[4],
        pool_page_rows=pool_page_rows,
        streams=streams,
        table_rows=B,
        table_cols=2,
    )
    table = mx.array([[0, 1], [2, 3]], dtype=mx.int32)
    pool_rows = [
        mx.array(rng.standard_normal((1, 1, 48, D)).astype(np.float32) * 0.25).astype(
            dtype
        )
        for _ in range(B)
    ]
    slabs = _scatter_sparse_rows(
        slabs,
        [4],
        roffs,
        streams,
        [0],
        table,
        pool_page_rows,
        [[r] for r in pool_rows],
        [0, 1],
    )
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.25).astype(
        dtype
    )
    if empty_side == "W0":
        win = mx.zeros((B, 1, 0, D), dtype=dtype)
        idx = mx.array(rng.integers(0, 48, size=(B, L, 16), dtype=np.int32))
    else:
        win = mx.array(
            rng.standard_normal((B, 1, 8, D)).astype(np.float32) * 0.25
        ).astype(dtype)
        idx = mx.zeros((B, L, 0), dtype=mx.int32)
    params = mx.array([0, 1, 48, 48], dtype=mx.int32)
    mx.eval(table, q, win, idx, params)
    pool = kq.KVPoolRef(slabs, [4], roffs, table, pool_page_rows, streams, params, 0, B)
    scale = 1.0 / math.sqrt(D)
    ref_cpu = kq.sdpa_sparse_decode_pool(
        q, win, pool, idx, scale, max_pool_rows=64, stream=mx.cpu
    )
    mx.eval(ref_cpu)
    ref_np = np.array(ref_cpu.astype(mx.float32))
    assert np.all(np.isfinite(ref_np)) and np.linalg.norm(ref_np) > 1.0

    for dis_nax in ["0", "1"] if _HAS_METAL else ["0"]:
        monkeypatch.setenv("KQ_DISABLE_NAX", dis_nax)
        got = kq.sdpa_sparse_decode_pool(q, win, pool, idx, scale, max_pool_rows=64)
        _eval_or_skip(got)
        np.testing.assert_allclose(
            np.array(got.astype(mx.float32)), ref_np, atol=_ABS_TOL[dtype], rtol=1e-2
        )

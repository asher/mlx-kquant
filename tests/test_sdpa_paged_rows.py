#!/usr/bin/env python3
"""kq.sdpa_paged_rows against an independent float32 reference.

The reference gathers each query's listed pages row by row in numpy, drops
the rows at or past the query's end, and runs a float32 softmax. It shares no
code with the kernel.

The page lists are the ones a block-sparse attention model builds for a
verify block: every query selects its own complete pages and adds its own
partial tail page. Queries share some pages and differ in others, the
newest rows live in a tail segment, and a page may straddle the two.

The kernel is Metal-only, so the module is skipped under KQUANT_FORCE_CPU.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="kq.sdpa_paged_rows is a Metal-only kernel; no CPU path.",
)


@pytest.fixture(autouse=True, params=["tensor_ops", "simdgroup"])
def _shared_form(request, monkeypatch):
    """Both shared-tile forms: the tensor-op kernel where the GPU has the
    units (else the simdgroup kernel again), and the simdgroup kernel."""
    monkeypatch.setenv(
        "KQ_PAGED_ROWS_NAX", "1" if request.param == "tensor_ops" else "0"
    )


# rel-norm bound per dtype: bf16 has ~8 mantissa bits, fp16 ~11.
REL_BOUND = {mx.bfloat16: 5e-3, mx.float16: 2e-3}
TILE = {64: 32, 128: 32, 256: 16, 512: 8}


def _eval_or_skip(*arrays):
    # A GPU whose pipeline caps the dispatch width raises the eval_gpu guard
    # (as tests/test_sdpa.py): a capability skip. Raised inside numpy's
    # buffer read instead, it aborts the process.
    try:
        mx.eval(*arrays)
    except RuntimeError as e:
        if "pipeline limit" in str(e):
            pytest.skip(str(e))
        raise


def _f32(a):
    _eval_or_skip(a)
    return np.array(a.astype(mx.float32))


def _ref(q, k, v, scale, pages, ends, page_rows):
    """q [B, Hq, L, D], k/v [B, Hkv, N, D] float32 numpy over the whole
    logical key axis, pages [B, L, P] or [B, Hkv, L, P], ends [B, L]."""
    B, Hq, L, D = q.shape
    Hkv = k.shape[1]
    g = Hq // Hkv
    N = k.shape[2]
    out = np.zeros_like(q)
    for b in range(B):
        for h in range(Hq):
            kv = h // g
            for l in range(L):
                pl = pages[b, kv, l] if pages.ndim == 4 else pages[b, l]
                rows = [
                    p * page_rows + i for p in pl if p >= 0 for i in range(page_rows)
                ]
                rows = [r for r in rows if r < min(ends[b, l], N)]
                if not rows:
                    continue
                kk, vv = k[b, kv, rows], v[b, kv, rows]
                s = (kk @ q[b, h, l]) * scale
                w = np.exp(s - s.max())
                out[b, h, l] = (w / w.sum()) @ vv
    return out


def _rel(got, ref):
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))


def _verify_pages(rng, L, n_sel, offset, page_rows, shared):
    """Page lists of a verify block at ``offset``: query l picks ``n_sel``
    complete pages, ``shared`` of them common to every query, and adds its
    own tail page. Returns (pages [L, n_sel + 1], ends [L])."""
    ends = offset + np.arange(L) + 1
    complete = ends // page_rows
    common = rng.choice(int(complete.min()), size=shared, replace=False)
    pages = np.zeros((L, n_sel + 1), np.int32)
    for l in range(L):
        rest = np.setdiff1d(np.arange(complete[l]), common)
        own = rng.choice(rest, size=n_sel - shared, replace=False)
        pages[l, :n_sel] = rng.permutation(np.concatenate([common, own]))
        pages[l, n_sel] = complete[l]
    return pages, ends.astype(np.int32)


def _make(rng, B, Hq, Hkv, L, N, D, dtype):
    q = mx.array(rng.standard_normal((B, Hq, L, D)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal((B, Hkv, N, D)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.standard_normal((B, Hkv, N, D)).astype(np.float32)).astype(dtype)
    return q, k, v


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "D,page_rows,Hq,Hkv",
    [
        (64, 0, 8, 4),
        (128, 0, 16, 2),
        (256, 0, 24, 2),
        (256, 4, 24, 2),
        (512, 0, 8, 1),
        (256, 4, 16, 1),
        (128, 0, 4, 4),
    ],
)
@pytest.mark.parametrize("L", [2, 5, 16])
@pytest.mark.parametrize("window", [0, 3, 32])
def test_paged_rows_base_and_tail(D, page_rows, Hq, Hkv, L, dtype, window):
    # a base plus a tail segment whose first row is not on a page boundary,
    # so one page straddles the two and the verify rows sit in the tail
    rng = np.random.default_rng(D * 131 + L * 7 + Hq)
    pr = page_rows or TILE[D]
    B = 1
    base_len = 20 * pr + 3
    T = 3 * pr + 5
    N = base_len + T
    offset = N - L
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, dtype)
    pages, ends = _verify_pages(rng, L, 12, offset, pr, shared=6)
    scale = 1.0 / D**0.5
    spare = 7  # the base holds spare rows past base_len the kernel must skip
    junk = mx.zeros((B, Hkv, spare, D), dtype) + 9
    kb = mx.concatenate([k[:, :, :base_len], junk], axis=2)
    vb = mx.concatenate([v[:, :, :base_len], junk], axis=2)
    got = kq.sdpa_paged_rows(
        q,
        kb,
        vb,
        scale,
        mx.array(pages[None]),
        mx.array(ends[None]),
        k[:, :, base_len:],
        v[:, :, base_len:],
        base_len,
        page_rows=page_rows,
        window=window,
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, pages[None], ends[None], pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[dtype], f"rel {rel:.3e}"
    # one buffer holds the same rows: the answer does not depend on the split
    one = kq.sdpa_paged_rows(
        q,
        k,
        v,
        scale,
        mx.array(pages[None]),
        mx.array(ends[None]),
        page_rows=page_rows,
        window=window,
    )
    _eval_or_skip(one)
    assert mx.array_equal(one, got).item()


@pytest.mark.parametrize("splits", [0, 1, 3, 32])
@pytest.mark.parametrize("window", [0, 2])
def test_paged_rows_splits_and_padding(splits, window):
    # skipped pages, a list shorter than a tile, any split count
    rng = np.random.default_rng(5)
    B, Hq, Hkv, L, D, pr = 2, 24, 2, 3, 256, 4
    N = 400
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages = np.stack(
        [_verify_pages(rng, L, 9, N - L, pr, shared=4)[0] for _ in range(B)]
    )
    ends = np.stack([N - L + np.arange(L) + 1] * B).astype(np.int32)
    pages[0, 1, 2:5] = -1
    pages[1, 0, 0] = -1
    scale = 1.0 / D**0.5
    got = kq.sdpa_paged_rows(
        q,
        k,
        v,
        scale,
        mx.array(pages),
        mx.array(ends),
        splits=splits,
        page_rows=pr,
        window=window,
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, pages, ends, pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"rel {rel:.3e}"


@pytest.mark.parametrize("window", [0, 4])
def test_paged_rows_per_head_lists_and_views(window):
    # a page list per kv head, K and V read in place through a strided view
    rng = np.random.default_rng(11)
    B, Hq, Hkv, L, D, pr = 2, 16, 4, 4, 128, 32
    N = 640
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.float16)
    pages = np.stack(
        [
            [_verify_pages(rng, L, 5, N - L, pr, shared=2)[0] for _ in range(Hkv)]
            for _ in range(B)
        ]
    )
    ends = np.stack([N - L + np.arange(L) + 1] * B).astype(np.int32)
    scale = 1.0 / D**0.5
    wide = mx.concatenate([k, v], axis=2)  # one buffer, two row ranges
    mx.eval(wide)
    got = kq.sdpa_paged_rows(
        q,
        wide[:, :, :N],
        wide[:, :, N:],
        scale,
        mx.array(pages),
        mx.array(ends),
        window=window,
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, pages, ends, pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.float16], f"rel {rel:.3e}"


def test_paged_rows_one_query_matches_paged_decode():
    # a lone query with every row visible is the paged decode kernel's case
    rng = np.random.default_rng(3)
    B, Hq, Hkv, D, pr = 2, 24, 2, 256, 4
    N = 1024
    q, k, v = _make(rng, B, Hq, Hkv, 1, N, D, mx.bfloat16)
    pg = np.stack(
        [rng.choice(N // pr, size=64, replace=False) for _ in range(B)]
    ).astype(np.int32)
    scale = 1.0 / D**0.5
    got = kq.sdpa_paged_rows(q, k, v, scale, mx.array(pg[:, None]), page_rows=pr)
    dec = kq.sdpa_decode_gqa_paged(
        q, k, v, scale, mx.array(np.repeat(pg[:, None], Hkv, axis=1)), tile_c=pr
    )
    assert _rel(_f32(got), _f32(dec)) < REL_BOUND[mx.bfloat16]


def test_paged_rows_rejects_bad_operands():
    q = mx.zeros((1, 24, 2, 256), mx.bfloat16)
    k = mx.zeros((1, 2, 64, 256), mx.bfloat16)
    pages = mx.zeros((1, 2, 3), mx.int32)
    with pytest.raises(ValueError, match="page_rows"):
        kq.sdpa_paged_rows(q, k, k, 1.0, pages, page_rows=8)
    with pytest.raises(ValueError, match="pages must be int32"):
        kq.sdpa_paged_rows(q, k, k, 1.0, mx.zeros((1, 3, 3), mx.int32))
    with pytest.raises(ValueError, match="come together"):
        kq.sdpa_paged_rows(q, k, k, 1.0, pages, None, k)
    with pytest.raises(ValueError, match="base_len"):
        kq.sdpa_paged_rows(q, k, k, 1.0, pages, None, k, k, 65)
    with pytest.raises(ValueError, match="share a dtype"):
        kq.sdpa_paged_rows(q, k.astype(mx.float16), k, 1.0, pages)


@pytest.mark.parametrize("D,page_rows", [(64, 0), (256, 4), (256, 0), (512, 0)])
@pytest.mark.parametrize("L", [1, 3, 8])
@pytest.mark.parametrize("window", [0, 8])
def test_paged_rows_implied_tail_page(D, page_rows, L, window):
    # tail_page adds page ends // page_rows to every list: the same call as
    # listing it, including ends on a page boundary, where it holds no row
    rng = np.random.default_rng(D + L)
    pr = page_rows or TILE[D]
    B, Hq, Hkv = 2, 8, 2
    base_len = 9 * pr + 1
    N = base_len + 2 * pr + 3
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages, ends = _verify_pages(rng, L, 6, N - L, pr, shared=3)
    pages = np.stack([pages, pages])
    ends = np.stack([ends, ends - (ends[-1] % pr)])
    pages[1, :, -1] = ends[1] // pr
    scale = 1.0 / D**0.5
    args = (k[:, :, :base_len], v[:, :, :base_len], scale)
    tails = (k[:, :, base_len:], v[:, :, base_len:], base_len)
    listed = kq.sdpa_paged_rows(
        q,
        *args,
        mx.array(pages),
        mx.array(ends),
        *tails,
        page_rows=page_rows,
        window=window,
    )
    implied = kq.sdpa_paged_rows(
        q,
        *args,
        mx.array(np.ascontiguousarray(pages[..., :-1])),
        mx.array(ends),
        *tails,
        page_rows=page_rows,
        tail_page=True,
        window=window,
    )
    _eval_or_skip(listed, implied)
    assert mx.array_equal(listed, implied).item()


@pytest.mark.parametrize("splits", [1, 16])
def test_paged_rows_shared_form_covers_a_long_key_axis(splits):
    # a split walks its pages 512 at a time: one split covers a key axis of
    # 2100 pages in 5 rounds
    rng = np.random.default_rng(17)
    B, Hq, Hkv, L, D, pr = 1, 24, 2, 8, 256, 4
    N = 2100 * pr + 2
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages, ends = _verify_pages(rng, L, 300, N - L, pr, shared=200)
    scale = 1.0 / D**0.5
    got = kq.sdpa_paged_rows(
        q,
        k,
        v,
        scale,
        mx.array(pages[None]),
        mx.array(ends[None]),
        splits=splits,
        page_rows=pr,
        window=8,
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, pages[None], ends[None], pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"rel {rel:.3e}"


@pytest.mark.parametrize("splits", [0, 2])
def test_paged_rows_prefill_chunk(splits):
    # a prefill chunk past the sparse boundary: 213 queries (ragged last
    # window), each with its own selected pages and its tail page implied
    rng = np.random.default_rng(23)
    B, Hq, Hkv, L, D, pr = 1, 24, 2, 213, 256, 4
    offset = 2100
    N = offset + L
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages, ends = _verify_pages(rng, L, 64, offset, pr, shared=16)
    scale = 1.0 / D**0.5
    got = kq.sdpa_paged_rows(
        q,
        k,
        v,
        scale,
        mx.array(np.ascontiguousarray(pages[None, :, :-1])),
        mx.array(ends[None]),
        splits=splits,
        page_rows=pr,
        tail_page=True,
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, pages[None], ends[None], pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"rel {rel:.3e}"


@pytest.mark.parametrize("spare", ["stale", "nan"])
@pytest.mark.parametrize("window,splits", [(0, 0), (4, 0), (4, 4), (8, 1)])
@pytest.mark.parametrize("L", [2, 3, 4, 8])
def test_paged_rows_cache_segments_change_no_bit(window, splits, L, spare):
    # A decode cache read in place: the base ends off a page boundary and
    # both buffers hold spare rows past their live ones (rows a rollback
    # left, or NaN), the tail as many as its capacity leaves. Every bit
    # equals the one-buffer call over the live rows: no split depends on
    # the capacity and no spare row is read.
    rng = np.random.default_rng(L * 10 + window + splits)
    B, Hq, Hkv, D, pr = 1, 24, 2, 256, 4
    N, tl, cap = 8101, 38, 1024
    base_len = N - tl
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages, ends = _verify_pages(rng, L, 512, N - L, pr, shared=400)
    scale = 1.0 / D**0.5
    fill = rng.standard_normal((B, Hkv, cap - tl, D)) if spare == "stale" else np.nan
    pad = mx.array(np.broadcast_to(fill, (B, Hkv, cap - tl, D)).astype(np.float32))
    pad = pad.astype(mx.bfloat16)
    kb = mx.concatenate([k[:, :, :base_len], pad[:, :, :61]], axis=2)
    vb = mx.concatenate([v[:, :, :base_len], pad[:, :, :61]], axis=2)
    kt = mx.concatenate([k[:, :, base_len:], pad], axis=2)
    vt = mx.concatenate([v[:, :, base_len:], pad], axis=2)
    lists = (mx.array(np.ascontiguousarray(pages[None, :, :-1])), mx.array(ends[None]))
    opts = dict(splits=splits, page_rows=pr, tail_page=True, window=window)
    seg = kq.sdpa_paged_rows(q, kb, vb, scale, *lists, kt, vt, base_len, **opts)
    one = kq.sdpa_paged_rows(q, k, v, scale, *lists, **opts)
    _eval_or_skip(seg, one)
    assert mx.array_equal(seg, one).item()


def test_paged_rows_window_bounds():
    q = mx.zeros((1, 24, 2, 256), mx.bfloat16)
    k = mx.zeros((1, 2, 64, 256), mx.bfloat16)
    with pytest.raises(ValueError, match="window"):
        kq.sdpa_paged_rows(q, k, k, 1.0, mx.zeros((1, 2, 3), mx.int32), window=33)


def _first_only(row):
    """The list with every page after its first listing skipped (-1)."""
    seen, out = set(), []
    for p in row:
        out.append(-1 if p >= 0 and p in seen else p)
        seen.add(p)
    return out


@pytest.mark.parametrize("D,page_rows", [(128, 0), (256, 4)])
@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("window", [0, 3])
@pytest.mark.parametrize("splits", [0, 1, 2])
@pytest.mark.parametrize("order", ["permuted", "ascending"])
def test_paged_rows_count_a_repeated_page_once(D, page_rows, L, window, splits, order):
    # A page listed three times, and the page each query's end falls in
    # listed while tail_page adds it too: every form counts each page once.
    # At one and two splits the lists run to several tiles a split, so the
    # repeats land past a split's first tile, where the per-query walk
    # searches only past the list's ascending prefix. The ascending lists
    # hold a -1 before a repeat of their first page: a page after a -1 ends
    # that prefix.
    rng = np.random.default_rng(D + 3 * L)
    pr = page_rows or TILE[D]
    B, Hq, Hkv = 1, 8, 2
    base_len = 40 * pr + 1
    N = base_len + 2 * pr + 3
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    pages, ends = _verify_pages(rng, L, 20, N - L, pr, shared=3)
    sel = pages[:, :-1]
    if order == "ascending":
        sel = np.sort(sel, axis=1)
        gap = np.full((L, 1), -1, np.int32)
        sel = np.concatenate([sel[:, :8], gap, sel[:, :1], sel[:, 8:]], axis=1)
    lists = np.concatenate([sel, sel[:, :1], sel[:, :1], pages[:, -1:]], axis=1).astype(
        np.int32
    )
    scale = 1.0 / D**0.5
    got = kq.sdpa_paged_rows(
        q,
        k[:, :, :base_len],
        v[:, :, :base_len],
        scale,
        mx.array(lists[None]),
        mx.array(ends[None]),
        k[:, :, base_len:],
        v[:, :, base_len:],
        base_len,
        splits=splits,
        page_rows=page_rows,
        tail_page=True,
        window=window,
    )
    once = np.array([_first_only(list(lists[i]) + [ends[i] // pr]) for i in range(L)])
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, once[None], ends[None], pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"rel {rel:.3e}"


def test_paged_rows_params_checks():
    rng = np.random.default_rng(5)
    D, pr, S, T = 256, 4, 64, 8
    q, k, v = _make(rng, 1, 4, 2, 2, S + T, D, mx.bfloat16)
    pages = mx.array(np.arange(4, dtype=np.int32).reshape(1, 1, 4).repeat(2, 1))
    ends = mx.array(np.array([[S + 1, S + 2]], np.int32))
    kb, vb, kt, vt = k[:, :, :S], v[:, :, :S], k[:, :, S:], v[:, :, S:]
    # base_len from the block past the S rows of the base reads past it.
    p = mx.array(np.array([0, S + 5], np.int32))
    mx.eval(p)
    out = kq.sdpa_paged_rows(
        q,
        kb,
        vb,
        0.0625,
        pages,
        ends,
        kt,
        vt,
        S,
        page_rows=pr,
        params=p,
        base_len_slot=1,
    )
    with pytest.raises(ValueError, match="base_len must be in"):
        mx.eval(out)
    # The default ends hold the key count of the base_len the call was
    # built with, which a block that moves it would leave behind.
    with pytest.raises(ValueError, match="needs ends"):
        kq.sdpa_paged_rows(
            q,
            kb,
            vb,
            0.0625,
            pages,
            None,
            kt,
            vt,
            S,
            page_rows=pr,
            params=p,
            base_len_slot=1,
        )


@pytest.mark.parametrize("D,page_rows", [(128, 0), (256, 0), (256, 4)])
@pytest.mark.parametrize("tail_listed", [False, True], ids=["apart", "listed"])
@pytest.mark.parametrize("pad", [0, 3], ids=["no pad", "padded"])
@pytest.mark.parametrize("splits", [1, 0])
def test_paged_rows_ascending_lists(D, page_rows, tail_listed, pad, splits):
    # An ascending list, which may end in a run of -1 entries and may hold
    # the tail page among pages past the query's end: the per-query walk
    # takes it as ascending. At one split the tail page lands past the
    # split's first tile and is found by a binary search; at the default
    # splits each split's first tile searches by a scan. The call equals
    # listing the tail page last, and the reference.
    rng = np.random.default_rng(D + 7 * pad + int(tail_listed))
    pr = page_rows or TILE[D]
    B, Hq, Hkv, L = 1, 8, 2, 1
    base_len = 9 * pr + 1
    N = base_len + 2 * pr + 3
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    end = N - 1
    tail = end // pr
    below = rng.choice(tail, size=6, replace=False)
    row = sorted(below.tolist() + ([tail, tail + 1] if tail_listed else []))
    row += [-1] * pad
    lists = np.array([row], np.int32)
    ends = np.array([end], np.int32)
    scale = 1.0 / D**0.5

    def run(pages, tail_page):
        return kq.sdpa_paged_rows(
            q,
            k[:, :, :base_len],
            v[:, :, :base_len],
            scale,
            mx.array(pages[None]),
            mx.array(ends[None]),
            k[:, :, base_len:],
            v[:, :, base_len:],
            base_len,
            splits=splits,
            page_rows=page_rows,
            tail_page=tail_page,
            window=0,
        )

    got = run(lists, True)
    listed = run(np.concatenate([lists, [[tail]]], axis=1).astype(np.int32), False)
    _eval_or_skip(got, listed)
    assert mx.array_equal(got, listed).item()
    once = np.array([_first_only(row + [tail])])
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, once[None], ends[None], pr)
    rel = _rel(_f32(got), ref)
    assert rel < REL_BOUND[mx.bfloat16], f"rel {rel:.3e}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tail_page", [False, True], ids=["no_tail", "tail_page"])
@pytest.mark.parametrize("splits", [1, 2])
def test_paged_rows_deep_bitonic_union_matches_bucket_and_ref(dtype, tail_page, splits):
    """Deep context (nr > 2 * KQ_PR_UNION_MAX = 1024) takes the O(1)-depth
    bitonic page union for W <= 4 and matches both the real bucket-scan path
    (L = 5, window = 5 so W = 5 > 4) and the float32 reference."""
    rng = np.random.default_rng(107 + int(tail_page) * 13 + splits)
    B, Hq, Hkv, L, D, pr = 1, 16, 2, 5, 256, 4
    # NP = 2304; at splits=2, nr = 1152 > 1024, triggering bitonic union.
    base_len = 2290 * pr + 2
    N = base_len + 13 * pr + 2
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, dtype)
    pages, ends = _verify_pages(rng, L, 36, N - L, pr, shared=10)
    # Plant unsorted pages, duplicates, and -1 skips across queries.
    sel = pages[:, :-1].copy()
    sel[0, 3] = sel[0, 0]
    sel[1, 5] = -1
    sel[2, 2] = pages[2, -1]  # tail page also explicitly listed
    scale = 1.0 / D**0.5

    def run(win):
        return kq.sdpa_paged_rows(
            q,
            k[:, :, :base_len],
            v[:, :, :base_len],
            scale,
            mx.array(sel[None]),
            mx.array(ends[None]),
            k[:, :, base_len:],
            v[:, :, base_len:],
            base_len,
            splits=splits,
            page_rows=pr,
            tail_page=tail_page,
            window=win,
        )

    bitonic = run(4)  # W = 4 <= 4 -> bitonic union (windows [0..3] and [4])
    bucket = run(5)  # W = 5 > 4 -> bucket-scan union
    _eval_or_skip(bitonic, bucket)
    b_f32 = _f32(bitonic)
    s_f32 = _f32(bucket)
    assert _rel(b_f32, s_f32) < REL_BOUND[dtype]
    once = np.array(
        [
            _first_only(list(sel[i]) + ([ends[i] // pr] if tail_page else []))
            for i in range(L)
        ]
    )
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, once[None], ends[None], pr)
    rel = _rel(b_f32, ref)
    assert rel < REL_BOUND[dtype], f"rel {rel:.3e}"


def test_paged_rows_bitonic_capacity_boundary_and_fallback():
    """Guard test: 4 * 512 disjoint pages plus 4 distinct tail pages hits
    ubuf's exact 2052-entry bound; 4 * 513 > 2048 falls back to bucket-scan."""
    rng = np.random.default_rng(131)
    B, Hq, Hkv, L, D, pr = 1, 8, 2, 5, 256, 4
    N = 2100 * pr  # NP = 2100 >= 2052, splits=1 -> nr = 2100 > 1024
    q, k, v = _make(rng, B, Hq, Hkv, L, N, D, mx.bfloat16)
    # Four distinct tail pages (2048..2051) for queries 0..3, plus query 4.
    ends = np.array(
        [2048 * pr + 1, 2049 * pr + 2, 2050 * pr + 3, 2051 * pr + 1, 2052 * pr + 2],
        dtype=np.int32,
    )
    scale = 1.0 / D**0.5
    for n_pages in (512, 513):  # 4*512 == 2048 (bitonic), 4*513 > 2048 (fallback)
        sel = np.zeros((L, n_pages), dtype=np.int32)
        if n_pages == 512:
            for l in range(4):
                sel[l] = np.arange(l * 512, (l + 1) * 512, dtype=np.int32)
            sel[4] = np.arange(0, 512, dtype=np.int32)
        else:
            for l in range(L):
                sel[l] = rng.choice(2048, size=n_pages, replace=False)
        got = kq.sdpa_paged_rows(
            q,
            k,
            v,
            scale,
            mx.array(sel[None]),
            mx.array(ends[None]),
            splits=1,
            page_rows=pr,
            tail_page=True,
            window=4,
        )
        bucket = kq.sdpa_paged_rows(
            q,
            k,
            v,
            scale,
            mx.array(sel[None]),
            mx.array(ends[None]),
            splits=1,
            page_rows=pr,
            tail_page=True,
            window=5,
        )
        _eval_or_skip(got, bucket)
        g_f32 = _f32(got)
        b_f32 = _f32(bucket)
        assert _rel(g_f32, b_f32) < REL_BOUND[mx.bfloat16], n_pages
        once = np.array([_first_only(list(sel[i]) + [ends[i] // pr]) for i in range(L)])
        ref = _ref(_f32(q), _f32(k), _f32(v), scale, once[None], ends[None], pr)
        assert _rel(g_f32, ref) < REL_BOUND[mx.bfloat16], n_pages


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B,qL,N,page_heads", [(1, 85, 381, 1), (2, 67, 515, 2)])
def test_paged_rows_bmask_and_1pass_prefill_parity(
    dtype, B, qL, N, page_heads, monkeypatch
):
    """Covers both 1-pass NAX prefill paths (bmask with empty/full/mixed tiles
    and page-union 1pass) against the independent float32 numpy reference."""
    rng = np.random.default_rng(209 + B + qL + N + page_heads)
    Hq, Hkv, D, pr = 16, 2, 256, 4
    npages_total = (N + pr - 1) // pr
    n_sel = 24
    q, k, v = _make(rng, B, Hq, Hkv, qL, N, D, dtype)
    ends = np.zeros((B, qL), dtype=np.int32)
    for b in range(B):
        ends[b] = np.clip(N - qL + np.arange(qL, dtype=np.int32) + 1 - b * 3, 1, N)
    # Build pages so tile 0 (pages 0..7) is full/causal (meta == 0x1FF),
    # tile 2 (16..23) is empty (meta == 0), and remaining tiles are mixed.
    ph = Hkv if page_heads > 1 else 1
    sel_shape = (B, ph, qL, n_sel) if page_heads > 1 else (B, qL, n_sel)
    sel = np.full(sel_shape, -1, dtype=np.int32)
    pool = [p for p in range(8, npages_total - 1) if not (16 <= p < 24)]
    for b in range(B):
        for h in range(ph):
            for l in range(qL):
                row = np.empty(n_sel, dtype=np.int32)
                row[:8] = np.arange(8, dtype=np.int32)
                max_p = max(9, ends[b, l] // pr)
                avail = [p for p in pool if p < max_p]
                pick = rng.choice(avail, size=min(n_sel - 8, len(avail)), replace=False)
                row[8 : 8 + len(pick)] = pick
                row[8 + len(pick) :] = -1
                if page_heads > 1:
                    sel[b, h, l] = row
                else:
                    sel[b, l] = row
    scale = 1.0 / D**0.5
    ref_pages = (
        np.concatenate(
            [sel, (ends[:, None, :] // pr)[..., None].repeat(ph, axis=1)], axis=-1
        )
        if page_heads > 1
        else np.concatenate([sel, (ends // pr)[..., None]], axis=-1)
    )
    # Deduplicate per query for _ref (which sums duplicates).
    ref_clean = np.full_like(ref_pages, -1)
    for b in range(B):
        if page_heads > 1:
            for h in range(ph):
                for l in range(qL):
                    u = _first_only(list(ref_pages[b, h, l]))
                    ref_clean[b, h, l, : len(u)] = u
        else:
            for l in range(qL):
                u = _first_only(list(ref_pages[b, l]))
                ref_clean[b, l, : len(u)] = u
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, ref_clean, ends, pr)

    for bmask_on, onepass_on in ((1, 1), (0, 1)):
        monkeypatch.setenv("KQ_PAGED_ROWS_BMASK", str(bmask_on))
        monkeypatch.setenv("KQ_PAGED_ROWS_1PASS", str(onepass_on))
        got = kq.sdpa_paged_rows(
            q, k, v, scale, mx.array(sel), mx.array(ends), page_rows=pr, tail_page=True
        )
        g_f32 = _f32(got)
        rel = _rel(g_f32, ref)
        assert rel < REL_BOUND[dtype], f"bmask={bmask_on} 1p={onepass_on} rel={rel:.3e}"


def test_paged_rows_bmask_nan_tail_and_unselected_pages(monkeypatch):
    """bmask must not read NaN/Inf from unwritten tail rows (>= max_end) or
    unselected pages inside mixed tiles."""
    rng = np.random.default_rng(401)
    B, Hq, Hkv, qL, D, pr = 1, 16, 2, 80, 256, 4
    N_live, N_cap = 263, 320  # capacity N_cap > max_end = 263
    q, k, v = _make(rng, B, Hq, Hkv, qL, N_cap, D, mx.bfloat16)
    k_np = _f32(k).copy()
    v_np = _f32(v).copy()
    # Plant NaN/Inf past max_end, in an all-empty tile (pages 16..23), and
    # in an unselected page inside a mixed tile (page 9 of tile 1 = pages 8..15).
    k_np[:, :, N_live:, :] = np.nan
    v_np[:, :, N_live:, :] = np.inf
    k_np[:, :, 16 * pr : 24 * pr, :] = np.nan
    v_np[:, :, 16 * pr : 24 * pr, :] = -np.inf
    k_np[:, :, 9 * pr : 10 * pr, :] = np.nan
    v_np[:, :, 9 * pr : 10 * pr, :] = np.nan
    k_bad = mx.array(k_np).astype(mx.bfloat16)
    v_bad = mx.array(v_np).astype(mx.bfloat16)

    ends = np.array([N_live - qL + i + 1 for i in range(qL)], dtype=np.int32)[None]
    # Select pages 0..7 (full tile 0) and 8, 10, 11 (mixed tile 1, skipping page 9).
    sel = np.tile(
        np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 24], dtype=np.int32), (B, qL, 1)
    )
    scale = 1.0 / D**0.5
    ref_pages = np.concatenate([sel, (ends // pr)[..., None]], axis=-1)
    ref = _ref(_f32(q), k_np, v_np, scale, ref_pages, ends, pr)

    monkeypatch.setenv("KQ_PAGED_ROWS_BMASK", "1")
    monkeypatch.setenv("KQ_PAGED_ROWS_1PASS", "1")
    got = kq.sdpa_paged_rows(
        q,
        k_bad,
        v_bad,
        scale,
        mx.array(sel),
        mx.array(ends),
        page_rows=pr,
        tail_page=True,
    )
    g_f32 = _f32(got)
    assert np.all(np.isfinite(g_f32))
    assert _rel(g_f32, ref) < REL_BOUND[mx.bfloat16]


def test_paged_rows_window_override_and_negative_ends(monkeypatch):
    """Explicit window=0 and KQ_PAGED_ROWS_WINDOW must not be hijacked by
    bmask or 1pass; negative/zero ends produce clean zero rows."""
    rng = np.random.default_rng(409)
    B, Hq, Hkv, qL, D, pr = 1, 16, 2, 85, 256, 4
    N = 320
    q, k, v = _make(rng, B, Hq, Hkv, qL, N, D, mx.bfloat16)
    ends = np.array([N - qL + i + 1 for i in range(qL)], dtype=np.int32)[None]
    ends[0, 0] = -1
    ends[0, 1] = 0
    sel = np.zeros((B, qL, 12), dtype=np.int32)
    for l in range(qL):
        sel[0, l] = np.arange(12, dtype=np.int32)
    scale = 1.0 / D**0.5
    tail_col = np.where(ends > 0, ends // pr, -1)[..., None]
    ref_pages = np.concatenate([sel, tail_col], axis=-1)
    ref = _ref(_f32(q), _f32(k), _f32(v), scale, ref_pages, ends, pr)

    # Explicit window=0 and KQ_PAGED_ROWS_WINDOW=0/4 bypass bmask and 1pass.
    monkeypatch.setenv("KQ_PAGED_ROWS_BMASK", "1")
    monkeypatch.setenv("KQ_PAGED_ROWS_1PASS", "1")
    mx.eval(q, k, v)
    sel_mx, ends_mx = mx.array(sel), mx.array(ends)
    mx.eval(sel_mx, ends_mx)
    for win_arg, env_val in ((0, None), (-1, "0"), (-1, "4")):
        if env_val is None:
            monkeypatch.delenv("KQ_PAGED_ROWS_WINDOW", raising=False)
        else:
            monkeypatch.setenv("KQ_PAGED_ROWS_WINDOW", env_val)
        mx.synchronize()
        kq.encoder_trace_begin()
        got = kq.sdpa_paged_rows(
            q,
            k,
            v,
            scale,
            sel_mx,
            ends_mx,
            page_rows=pr,
            tail_page=True,
            window=win_arg,
        )
        mx.async_eval(got)
        trace = kq.encoder_trace_end()
        g_f32 = _f32(got)
        assert not any("bmask" in ln or "1pass" in ln for ln in trace), trace
        assert np.all(g_f32[:, :, :2, :] == 0.0)
        assert _rel(g_f32, ref) < REL_BOUND[mx.bfloat16]

    # Auto path (1pass and bmask) also returns zero rows for ends <= 0.
    monkeypatch.delenv("KQ_PAGED_ROWS_WINDOW", raising=False)
    for bm in ("1", "0"):
        monkeypatch.setenv("KQ_PAGED_ROWS_BMASK", bm)
        got = kq.sdpa_paged_rows(
            q,
            k,
            v,
            scale,
            sel_mx,
            ends_mx,
            page_rows=pr,
            tail_page=True,
        )
        g_f32 = _f32(got)
        assert np.all(g_f32[:, :, :2, :] == 0.0)
        assert _rel(g_f32, ref) < REL_BOUND[mx.bfloat16]


def test_paged_rows_1pass_deep_bitonic_parity(monkeypatch):
    """Exercises kq_sdpa_paged_rows_1pass_nax's bitonic union branch (NP > 4096,
    N > 7168 so bmask does not intercept)."""
    rng = np.random.default_rng(313)
    B, Hq, Hkv, qL, D, pr = 1, 16, 2, 164, 256, 4
    N = 17000  # NP = 4250 > 4096 (bitonic branch) and > 7168 (skips bmask)
    n_sel = 64
    q, k, v = _make(rng, B, Hq, Hkv, qL, N, D, mx.bfloat16)
    ends = np.array([N - qL + i + 1 for i in range(qL)], dtype=np.int32)[None]
    sel = np.zeros((B, qL, n_sel), dtype=np.int32)
    for l in range(qL):
        sel[0, l] = rng.choice(ends[0, l] // pr, size=n_sel, replace=False)
    scale = 1.0 / D**0.5
    monkeypatch.setenv("KQ_PAGED_ROWS_BMASK", "1")
    monkeypatch.setenv("KQ_PAGED_ROWS_1PASS", "1")
    got = kq.sdpa_paged_rows(
        q, k, v, scale, mx.array(sel), mx.array(ends), page_rows=pr, tail_page=True
    )
    monkeypatch.setenv("KQ_PAGED_ROWS_1PASS", "0")
    ref2p = kq.sdpa_paged_rows(
        q, k, v, scale, mx.array(sel), mx.array(ends), page_rows=pr, tail_page=True
    )
    g_f32, r_f32 = _f32(got), _f32(ref2p)
    rel = _rel(g_f32, r_f32)
    assert rel < REL_BOUND[mx.bfloat16], f"bitonic 1pass vs 2pass rel={rel:.3e}"

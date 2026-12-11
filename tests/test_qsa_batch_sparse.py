"""Validation of kq.qsa_batch_sparse_attend and kq.qsa_batch_sparse_select.

qsa_batch_sparse_attend runs on both GPU and CPU (so KQUANT_FORCE_CPU covers
eval_cpu too). qsa_batch_sparse_select is Metal-only and rejects CPU streams
at call time.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

_IS_CPU = bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available()
REL_BOUND = {mx.bfloat16: 5e-3, mx.float16: 2e-3, mx.float32: 2e-3}


def _ref_sparse_attend(
    q, kbs, kts, vbs, vts, bls, lens, pages, scale, pr, tail_page, causal
):
    B, H, L, D = q.shape
    Hkv = kbs[0].shape[1]
    G = H // Hkv
    out = np.zeros_like(q, dtype=np.float32)
    for b in range(B):
        bl, ln = bls[b], lens[b]
        kb = kbs[b][0, :, :bl]
        vb = vbs[b][0, :, :bl]
        tl = ln - bl
        kt = kts[b][0, :, :tl] if tl > 0 else np.zeros((Hkv, 0, D), np.float32)
        vt = vts[b][0, :, :tl] if tl > 0 else np.zeros((Hkv, 0, D), np.float32)
        k_full = np.concatenate([kb, kt], axis=1)
        v_full = np.concatenate([vb, vt], axis=1)
        for h in range(H):
            kvh = h // G
            for l in range(L):
                key_end = (ln - L + l + 1) if causal else ln
                pgs = [int(p) for p in pages[b, l] if int(p) >= 0]
                if tail_page and key_end > 0 and (key_end % pr != 0):
                    pgs.append(key_end // pr)
                rows = []
                for pg in pgs:
                    for r in range(pr):
                        row = pg * pr + r
                        if row >= key_end:
                            break
                        rows.append(row)
                if not rows:
                    continue
                kk = k_full[kvh, rows]
                vv = v_full[kvh, rows]
                s = (kk @ q[b, h, l]) * scale
                w = np.exp(s - s.max())
                out[b, h, l] = (w / w.sum()) @ vv
    return out


@pytest.mark.parametrize(
    "B,H,Hkv,L,D,pr,tail_page,causal",
    [
        # GQA-shared G=8, splits > 1 and segmented caches (Qwen4 geometry)
        (4, 16, 2, 1, 256, 4, True, False),
        # GQA-shared G=8, B=8, multi-query causal verify
        (8, 16, 2, 3, 256, 4, True, True),
        # GQA-shared G=12 (g_tile=6, g_blocks=2)
        (2, 12, 1, 1, 128, 4, False, False),
        # Non-GQA path G=2 (falls back to kq_qsa_batch_sparse)
        (3, 4, 2, 2, 128, 4, True, True),
        # Smaller D=64, non-4 page_rows=8, exact multiple len (no partial tail)
        (2, 8, 2, 1, 64, 8, True, False),
    ],
)
@pytest.mark.parametrize("kv_dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("q_f32", [False, True], ids=["q16", "qf32"])
def test_qsa_batch_sparse_attend_matches_ref(
    B, H, Hkv, L, D, pr, tail_page, causal, kv_dt, q_f32
):
    rng = np.random.default_rng(B * 31 + H * 7 + D + pr + int(q_f32))
    q_dt = mx.float32 if q_f32 else kv_dt
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.4).astype(
        q_dt
    )
    n_pages = 36
    kbs, kts, vbs, vts, bls, lens = [], [], [], [], [], []
    pages_np = np.full((B, L, n_pages), -1, dtype=np.int32)
    for b in range(B):
        bl = 40 * pr + (b % 3) * 2
        tl = 0 if (b == 1 and not causal) else (5 * pr + (b % pr))
        ln = bl + tl
        kb_cap = bl + 7
        kt_cap = max(tl + 5, 0)
        kbs.append(
            mx.array(
                rng.standard_normal((1, Hkv, kb_cap, D)).astype(np.float32) * 0.4
            ).astype(kv_dt)
        )
        kts.append(
            mx.array(
                rng.standard_normal((1, Hkv, kt_cap, D)).astype(np.float32) * 0.4
            ).astype(kv_dt)
        )
        vbs.append(
            mx.array(
                rng.standard_normal((1, Hkv, kb_cap, D)).astype(np.float32) * 0.4
            ).astype(kv_dt)
        )
        vts.append(
            mx.array(
                rng.standard_normal((1, Hkv, kt_cap, D)).astype(np.float32) * 0.4
            ).astype(kv_dt)
        )
        bls.append(bl)
        lens.append(ln)
        for l in range(L):
            key_end = (ln - L + l + 1) if causal else ln
            n_complete = key_end // pr
            chosen = rng.choice(n_complete, size=n_pages - 2, replace=False)
            pages_np[b, l, : n_pages - 2] = chosen
            # Leave last 2 slots as -1 to test skipped pages.

    pages = mx.array(pages_np)
    mx.eval(q, pages, *kbs, *kts, *vbs, *vts)
    scale = D**-0.5
    got = kq.qsa_batch_sparse_attend(
        q,
        kbs,
        kts,
        vbs,
        vts,
        bls,
        lens,
        pages,
        scale,
        page_rows=pr,
        tail_page=tail_page,
        causal=causal,
    )
    mx.eval(got)
    assert got.shape == q.shape and got.dtype == q_dt

    ref = _ref_sparse_attend(
        np.array(q.astype(mx.float32)),
        [np.array(a.astype(mx.float32)) for a in kbs],
        [np.array(a.astype(mx.float32)) for a in kts],
        [np.array(a.astype(mx.float32)) for a in vbs],
        [np.array(a.astype(mx.float32)) for a in vts],
        bls,
        lens,
        pages_np,
        scale,
        pr,
        tail_page,
        causal,
    )
    g = np.array(got.astype(mx.float32))
    rel = float(np.linalg.norm(g - ref) / max(np.linalg.norm(ref), 1e-12))
    assert rel < REL_BOUND[kv_dt], f"rel={rel:.3e}"


def test_qsa_batch_sparse_attend_validation():
    q = mx.zeros((2, 8, 1, 64), mx.bfloat16)
    kb = [mx.zeros((1, 2, 16, 64), mx.bfloat16) for _ in range(2)]
    kt = [mx.zeros((1, 2, 8, 64), mx.bfloat16) for _ in range(2)]
    pg = mx.zeros((2, 1, 4), mx.int32)
    with pytest.raises(ValueError, match="page_rows"):
        kq.qsa_batch_sparse_attend(
            q, kb, kt, kb, kt, [8, 8], [10, 10], pg, 0.1, page_rows=0
        )
    with pytest.raises(ValueError, match="pages"):
        kq.qsa_batch_sparse_attend(
            q, kb, kt, kb, kt, [8, 8], [10, 10], mx.zeros((2, 1, 4), mx.int64), 0.1
        )
    with pytest.raises(ValueError, match="multiple of 32"):
        kq.qsa_batch_sparse_attend(
            mx.zeros((2, 8, 1, 48), mx.bfloat16),
            kb,
            kt,
            kb,
            kt,
            [8, 8],
            [10, 10],
            pg,
            0.1,
        )
    with pytest.raises(ValueError, match="bl and len"):
        kq.qsa_batch_sparse_attend(q, kb, kt, kb, kt, [20, 8], [22, 10], pg, 0.1)
    with pytest.raises(ValueError, match="kb must be"):
        kq.qsa_batch_sparse_attend(
            q,
            [mx.zeros((4,), mx.bfloat16), kb[1]],
            kt,
            kb,
            kt,
            [0, 8],
            [0, 10],
            pg,
            0.1,
        )


def test_qsa_batch_sparse_attend_edge_cases():
    """Guard tests: unaligned (offset % 16 == 8) and non-contiguous KV views at
    D=256 G=8, n_pages=0, splits=1 in GQA, empty kt_cap=0/kb_cap=0, uint32
    pages, and key_end=0 / all-skipped pages."""
    rng = np.random.default_rng(173)
    B, H, Hkv, L, D, pr = 2, 16, 2, 1, 256, 4
    scale = D**-0.5
    q = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )

    # 1. Unaligned KV views (offset % 16 == 8) + non-contiguous KV + splits == 1
    #    (n_pages = 10 -> max_by_pages = 1) + uint32 pages + truly empty kt_cap=0.
    n_pages = 10
    kbs, kts, vbs, vts, bls, lens = [], [], [], [], [], []
    pages_np = np.zeros((B, L, n_pages), dtype=np.int32)
    for b in range(B):
        bl = 20 * pr + 2
        tl = 0 if b == 0 else 3 * pr + 1
        ln = bl + tl
        kb_raw = mx.array(
            rng.standard_normal((1, Hkv, bl + 4, D)).astype(np.float32) * 0.4
        ).astype(mx.bfloat16)
        vb_raw = mx.array(
            rng.standard_normal((1, Hkv, bl + 4, D)).astype(np.float32) * 0.4
        ).astype(mx.bfloat16)
        # Offset by 4 bf16 elems = 8 bytes (8-byte aligned, NOT 16-byte aligned).
        kb_flat = mx.concatenate([mx.zeros((4,), mx.bfloat16), kb_raw.reshape(-1)])
        vb_flat = mx.concatenate([mx.zeros((4,), mx.bfloat16), vb_raw.reshape(-1)])
        mx.eval(kb_flat, vb_flat)
        kb_v = kb_flat[4:].reshape(kb_raw.shape)
        if b == 1:
            # Make row 1's vb non-contiguous via transpose.
            vb_v = mx.swapaxes(mx.contiguous(mx.swapaxes(vb_raw, 1, 2)), 1, 2)
        else:
            vb_v = vb_flat[4:].reshape(vb_raw.shape)
        kt_v = mx.array(
            rng.standard_normal((1, Hkv, tl, D)).astype(np.float32) * 0.4
        ).astype(mx.bfloat16)
        vt_v = mx.array(
            rng.standard_normal((1, Hkv, tl, D)).astype(np.float32) * 0.4
        ).astype(mx.bfloat16)
        kbs.append(kb_v)
        kts.append(kt_v)
        vbs.append(vb_v)
        vts.append(vt_v)
        bls.append(bl)
        lens.append(ln)
        pages_np[b, 0] = rng.choice(ln // pr, size=n_pages, replace=False)

    pages_u32 = mx.array(pages_np.astype(np.uint32))
    mx.eval(q, pages_u32, *kbs, *kts, *vbs, *vts)
    got = kq.qsa_batch_sparse_attend(
        q, kbs, kts, vbs, vts, bls, lens, pages_u32, scale, page_rows=pr, tail_page=True
    )
    mx.eval(got)
    ref = _ref_sparse_attend(
        np.array(q.astype(mx.float32)),
        [np.array(a.astype(mx.float32)) for a in kbs],
        [np.array(a.astype(mx.float32)) for a in kts],
        [np.array(a.astype(mx.float32)) for a in vbs],
        [np.array(a.astype(mx.float32)) for a in vts],
        bls,
        lens,
        pages_np,
        scale,
        pr,
        True,
        False,
    )
    g = np.array(got.astype(mx.float32))
    assert (
        float(np.linalg.norm(g - ref) / max(np.linalg.norm(ref), 1e-12))
        < REL_BOUND[mx.bfloat16]
    )

    # 2. n_pages == 0 (both G=8 GQA and G=2 non-GQA), with tail_page True/False.
    empty_pages = mx.zeros((B, L, 0), mx.int32)
    for H_case in (16, 4):
        q_c = q[:, :H_case]
        for tp in (True, False):
            out_z = kq.qsa_batch_sparse_attend(
                q_c,
                kbs,
                kts,
                vbs,
                vts,
                bls,
                lens,
                empty_pages,
                scale,
                page_rows=pr,
                tail_page=tp,
            )
            mx.eval(out_z)
            ref_z = _ref_sparse_attend(
                np.array(q_c.astype(mx.float32)),
                [np.array(a.astype(mx.float32)) for a in kbs],
                [np.array(a.astype(mx.float32)) for a in kts],
                [np.array(a.astype(mx.float32)) for a in vbs],
                [np.array(a.astype(mx.float32)) for a in vts],
                bls,
                lens,
                np.zeros((B, L, 0), dtype=np.int32),
                scale,
                pr,
                tp,
                False,
            )
            oz = np.array(out_z.astype(mx.float32))
            if not tp:
                assert np.all(oz == 0.0)
            else:
                assert (
                    float(
                        np.linalg.norm(oz - ref_z) / max(np.linalg.norm(ref_z), 1e-12)
                    )
                    < REL_BOUND[mx.bfloat16]
                )

    # 3. key_end == 0 and all -1 pages -> exact zeros, no NaN.
    z_kb = [mx.zeros((1, Hkv, 0, D), mx.bfloat16) for _ in range(B)]
    z_kt = [mx.zeros((1, Hkv, 0, D), mx.bfloat16) for _ in range(B)]
    skip_pg = mx.full((B, L, 4), -1, mx.int32)
    out_empty = kq.qsa_batch_sparse_attend(
        q, z_kb, z_kt, z_kb, z_kt, [0, 0], [0, 0], skip_pg, scale, page_rows=pr
    )
    mx.eval(out_empty)
    assert np.all(np.array(out_empty.astype(mx.float32)) == 0.0)


@pytest.mark.skipif(_IS_CPU, reason="qsa_batch_sparse_select is Metal-only.")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("wf32", [False, True], ids=["w16", "wf32"])
@pytest.mark.parametrize(
    "B,H,L,topk,p_base",
    [
        (4, 4, 1, 512, 700),
        (10, 4, 1, 512, 800),
        (4, 4, 4, 512, 650),
        (2, 16, 1, 512, 13000),  # exercises narrow deep split-topk branch
        (2, 4, 1, 2048, 2200),
        (2, 4, 1, 511, 700),
        (2, 64, 1, 511, 700),
    ],
)
def test_qsa_batch_sparse_select_matches_per_row(dtype, wf32, B, H, L, topk, p_base):
    rng = np.random.default_rng(B * 53 + H * 11 + L + topk)
    q = mx.array(rng.standard_normal((B, H, L, 128)).astype(np.float32) * 0.4).astype(
        dtype
    )
    w_dt = mx.float32 if wf32 else dtype
    w = mx.array(
        np.abs(rng.standard_normal((B, L, H)).astype(np.float32)) * 0.2
    ).astype(w_dt)
    bbs, bts, offs = [], [], []
    for b in range(B):
        # Cover PT==0 (row 0), P==0 (row 1 when B>=2), and segmented base+tail.
        if b == 0:
            p, pt = p_base + 17, 0
        elif b == 1 and p_base < 5000:
            p, pt = 0, p_base + 23
        else:
            p, pt = p_base + b * 11, 7 + b
        bbs.append(
            mx.array(rng.standard_normal((1, p, 128)).astype(np.float32) * 0.4).astype(
                dtype
            )
        )
        bts.append(
            mx.array(rng.standard_normal((1, pt, 128)).astype(np.float32) * 0.4).astype(
                dtype
            )
        )
        offs.append((p + pt) * 4 - L)
    mx.eval(q, w, *bbs, *bts)

    got = kq.qsa_batch_sparse_select(q, bbs, bts, w, offs, 4, topk)
    mx.eval(got)
    assert got.shape == (B, L, topk) and got.dtype == mx.int32

    for b in range(B):
        bb, bt = bbs[b], bts[b]
        if bb.shape[1] == 0:
            s = kq.dsa_indexer_score_decode(q[b : b + 1], bt, w[b : b + 1], offs[b], 4)
        elif bt.shape[1] == 0:
            s = kq.dsa_indexer_score_decode(q[b : b + 1], bb, w[b : b + 1], offs[b], 4)
        else:
            s = kq.dsa_indexer_score_decode(
                q[b : b + 1], bb, w[b : b + 1], offs[b], 4, keys_tail=bt
            )
        want = kq.dsa_topk_indices(s, topk, True)[:, 0].view(mx.int32)
        mx.eval(want)
        assert mx.array_equal(got[b : b + 1], want).item(), f"mismatch at row {b}"


def test_qsa_batch_sparse_select_validation_and_cpu():
    q = mx.zeros((2, 4, 1, 128), mx.bfloat16)
    w = mx.ones((2, 1, 4), mx.bfloat16)
    bbs = [mx.zeros((1, 512, 128), mx.bfloat16) for _ in range(2)]
    bts = [mx.zeros((1, 0, 128), mx.bfloat16) for _ in range(2)]
    with pytest.raises(ValueError, match="GPU only"):
        kq.qsa_batch_sparse_select(q, bbs, bts, w, [2048, 2048], 4, 512, stream=mx.cpu)
    if _IS_CPU:
        return
    with pytest.raises(ValueError, match="topk"):
        kq.qsa_batch_sparse_select(q, bbs, bts, w, [2048, 2048], 4, 256)
    with pytest.raises(ValueError, match="at least topk"):
        kq.qsa_batch_sparse_select(
            q,
            [mx.zeros((1, 100, 128), mx.bfloat16) for _ in range(2)],
            bts,
            w,
            [2048, 2048],
            4,
            512,
        )
    with pytest.raises(ValueError, match="non-negative"):
        kq.qsa_batch_sparse_select(q, bbs, bts, w, [-1, 2048], 4, 512)


@pytest.mark.skipif(_IS_CPU, reason="qsa_batch_sparse_select is Metal-only.")
def test_qsa_batch_sparse_select_mixed_single_and_split_rows():
    """In a narrow batch (B*L < 8), a short row takes single-chunk top-k while
    a deep row takes the split-topk pass in the same call."""
    rng = np.random.default_rng(199)
    B, H, L, topk = 2, 4, 1, 512
    q = mx.array(rng.standard_normal((B, H, L, 128)).astype(np.float32) * 0.4).astype(
        mx.bfloat16
    )
    w = mx.array(
        np.abs(rng.standard_normal((B, L, H)).astype(np.float32)) * 0.2
    ).astype(mx.float32)
    bbs = [
        mx.array(rng.standard_normal((1, 700, 128)).astype(np.float32) * 0.4).astype(
            mx.bfloat16
        ),
        mx.array(rng.standard_normal((1, 13000, 128)).astype(np.float32) * 0.4).astype(
            mx.bfloat16
        ),
    ]
    bts = [
        mx.array(rng.standard_normal((1, 12, 128)).astype(np.float32) * 0.4).astype(
            mx.bfloat16
        ),
        mx.array(rng.standard_normal((1, 19, 128)).astype(np.float32) * 0.4).astype(
            mx.bfloat16
        ),
    ]
    offs = [712 * 4 - 1, 13019 * 4 - 1]
    mx.eval(q, w, *bbs, *bts)
    got = kq.qsa_batch_sparse_select(q, bbs, bts, w, offs, 4, topk)
    mx.eval(got)
    for b in range(B):
        s = kq.dsa_indexer_score_decode(
            q[b : b + 1], bbs[b], w[b : b + 1], offs[b], 4, keys_tail=bts[b]
        )
        want = kq.dsa_topk_indices(s, topk, True)[:, 0].view(mx.int32)
        mx.eval(want)
        assert mx.array_equal(got[b : b + 1], want).item(), f"row {b}"

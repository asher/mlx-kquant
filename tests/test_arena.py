"""Writable zero-copy host buffers (arena_alloc).

The feeder's staging memory (docs/feeder/DESIGN.md): one allocation seen as a
writable memoryview by the CPU feeder and as a uint8 array by kernels. Tests
cover both sides observing the same bytes, disk reads landing directly in the
buffer via os.preadv, a kquant kernel consuming arena-backed wire bytes
identically to a normal array, the full staged handoff ordered by the
shared-event pair, a residency commit on a worker thread leaving the other
threads running, residency calls from two threads at once, and residency
calls refusing an array that was never evaluated.
"""

import os
import sys
import tempfile
import threading
import time

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

metal = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="requires the Metal device",
)


def test_cpu_write_device_read():
    arr, mv = kq.arena_alloc([4, 16])
    assert arr.shape == (4, 16) and arr.dtype == mx.uint8
    assert len(mv) == 64 and not mv.readonly
    mv[:] = bytes(range(64))
    assert mx.all(arr.reshape(-1) == mx.arange(64, dtype=mx.uint8))
    total = arr.astype(mx.uint32).sum()
    mx.eval(total)
    assert total.item() == sum(range(64))


def test_page_table_int32_view():
    arr, mv = kq.arena_alloc([8, 16], 4)
    assert arr.shape == (8, 16) and arr.dtype == mx.uint32
    assert len(mv) == 8 * 16 * 4 and not mv.readonly
    host = np.frombuffer(mv, dtype=np.int32).reshape(8, 16)
    expected = (np.arange(128, dtype=np.int32) - 64).reshape(8, 16)
    host[...] = expected
    table = arr.view(mx.int32)
    got = table + 0
    mx.eval(got)
    assert np.array_equal(np.array(got), expected)


def test_preadv_lands_in_buffer():
    arr, mv = kq.arena_alloc([256])
    payload = bytes(reversed(range(256)))
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(payload)
        path = f.name
    fd = os.open(path, os.O_RDONLY)
    try:
        assert os.preadv(fd, [mv], 0) == 256
    finally:
        os.close(fd)
        os.unlink(path)
    assert bytes(mv) == payload
    got = arr + 0
    mx.eval(got)
    assert np.array_equal(np.array(got), np.frombuffer(payload, np.uint8))


def test_kernel_consumes_arena_wire_bytes():
    # quantize a weight, stage its wire bytes through an arena buffer, and
    # check dequantize matches the normal-array path bit-for-bit
    w = mx.random.normal((8, 256))
    wq, sc = kq.quantize(w, "q5_k")
    mx.eval(wq, sc)
    ref = kq.dequantize(wq, sc, "q5_k")
    arr, mv = kq.arena_alloc(list(wq.shape))
    mv[:] = bytes(np.array(wq).reshape(-1))
    got = kq.dequantize(arr, sc, "q5_k")
    mx.eval(ref, got)
    assert np.array_equal(np.array(ref), np.array(got))


@metal
def test_staged_handoff_through_event_pair():
    # feeder writes the buffer THEN signals; compute is gated on the wait
    arr, mv = kq.arena_alloc([1024])
    evt = kq.shared_event_create()

    def feeder():
        mv[:] = bytes([7]) * 1024
        kq.shared_event_set(evt, 1)

    with mx.stream(mx.gpu):
        gated = kq.event_wait(arr, evt, 1)
        total = gated.astype(mx.uint32).sum()
    t = threading.Thread(target=feeder)
    t.start()
    mx.eval(total)
    t.join()
    assert total.item() == 7 * 1024
    kq.shared_event_destroy(evt)


def test_alloc_validation():
    with pytest.raises(ValueError):
        kq.arena_alloc([0, 4])
    with pytest.raises(ValueError):
        kq.arena_alloc([-1])
    with pytest.raises(ValueError):
        kq.arena_alloc([4], 3)
    with pytest.raises(ValueError, match="overflows"):
        kq.arena_alloc([1 << 30, 1 << 30, 1 << 30])


@metal
def test_residency_lifecycle():
    if not kq.residency_commit():
        pytest.skip("no Metal residency set (needs macOS 15)")
    arr, mv = kq.arena_alloc([128, 64], 4)
    host = np.frombuffer(mv, dtype=np.int32).reshape(128, 64)
    expected = np.arange(128 * 64, dtype=np.int32).reshape(128, 64)
    host[...] = expected
    assert kq.residency_insert(arr)
    assert kq.residency_commit()
    got = arr.view(mx.int32) + 0
    mx.eval(got)
    assert np.array_equal(np.array(got), expected)
    assert kq.residency_erase(arr)
    assert kq.residency_commit()


def _commit_stall():
    # A worker wires a fresh arena while this thread keeps running Python.
    # Returns this thread's longest pause and the commit's length.
    arr, _ = kq.arena_alloc([1 << 30])
    took = {}

    def worker():
        kq.residency_insert(arr)
        t0 = time.perf_counter()
        kq.residency_commit()
        took["commit"] = time.perf_counter() - t0
        kq.residency_erase(arr)
        kq.residency_commit()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        th = threading.Thread(target=worker)
        gap, last = 0.0, time.perf_counter()
        th.start()
        while th.is_alive():
            now = time.perf_counter()
            gap = max(gap, now - last)
            last = now
        th.join()
    finally:
        sys.setswitchinterval(interval)
    return gap, took["commit"]


@metal
def test_residency_commit_lets_other_threads_run():
    # A commit that held the GIL would stall this thread for its whole length.
    # Up to five tries keep a scheduler hiccup from failing it.
    if not kq.residency_commit():
        pytest.skip("no Metal residency set (needs macOS 15)")
    tries = []
    for _ in range(5):
        gap, commit = _commit_stall()
        tries.append((gap, commit))
        if commit >= 0.005 and gap < commit / 2:
            return
    if all(commit < 0.005 for _, commit in tries):
        pytest.skip("commits too short to tell")
    pytest.fail(f"other threads stalled for the commit: {tries}")


@metal
def test_residency_calls_from_two_threads():
    # Metal's residency set is not thread-safe. Without the lock, two threads
    # staging the same buffer crash in addAllocation.
    if not kq.residency_commit():
        pytest.skip("no Metal residency set (needs macOS 15)")
    arr, _ = kq.arena_alloc([1 << 16])
    go = threading.Barrier(2)

    def churn():
        go.wait()
        # A loaded machine hands the GIL over slowly. Stop after 2 s there.
        end = time.perf_counter() + 2.0
        for i in range(100_000):
            kq.residency_insert(arr)
            kq.residency_erase(arr)
            if not i & 1023 and time.perf_counter() > end:
                break

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=churn) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert kq.residency_erase(arr)
    assert kq.residency_commit()


def test_residency_calls_refuse_an_unevaluated_array():
    a = mx.arange(4) + 1
    assert not kq.residency_insert(a)
    assert not kq.residency_erase(a)

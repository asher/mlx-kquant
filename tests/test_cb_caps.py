"""Command-buffer caps: global, per thread, and the commits they make.

The commit tests count the command buffers an eval of a fixed graph used:
twelve one-dispatch adds, each followed by cb_probe. With an ops cap of k a
buffer holds k + 1 dispatches, so probe i (from 1) sits in buffer
i // (k + 1). The graph stays under mlx's limit of ten buffers in flight,
past which mlx commits on its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading

import mlx.core as mx
import pytest

import mlx_kquant as kq

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="cb caps live on the Metal device; no CPU path.",
)

HIGH = 1 << 20
FINE = 3

# Shared with the child processes below.
CHAIN = textwrap.dedent(
    """
    import mlx.core as mx
    import mlx_kquant as kq

    N_ADDS = 12

    def commits(marks=()):
        x = mx.zeros((256,), dtype=mx.float32)
        mx.eval(x)
        mx.synchronize()
        kq.cb_probe_log()
        h = x
        for i in range(N_ADDS):
            h = kq.cb_probe(h + 1.0)
            if i in marks:
                h = kq.cb_commit_mark(h)
        mx.eval(h)
        log = kq.cb_probe_log()
        assert len(log) == N_ADDS, log
        assert mx.all(h == N_ADDS).item()
        return log
    """
)
_ns: dict = {}
exec(CHAIN, _ns)
commits = _ns["commits"]
N_ADDS = _ns["N_ADDS"]
ONE_BUFFER = [0] * N_ADDS


def split(k):
    return [i // (k + 1) for i in range(1, N_ADDS + 1)]


@pytest.fixture
def global_caps():
    kq.clear_thread_cb_caps()
    prev = kq.get_cb_caps()
    yield prev
    kq.clear_thread_cb_caps()
    kq.set_cb_caps(*prev)


def run_child(code, env_extra=None, drop=()):
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_extra or {})
    r = subprocess.run(
        [sys.executable, "-c", CHAIN + textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def sparse(at):
    """The log of the same chain with a probe after the adds numbered in
    `at` (from 1) alone."""
    x = mx.zeros((256,), dtype=mx.float32)
    mx.eval(x)
    mx.synchronize()
    kq.cb_probe_log()
    h = x
    for i in range(1, N_ADDS + 1):
        h = h + 1.0
        if i in at:
            h = kq.cb_probe(h)
    mx.eval(h)
    assert mx.all(h == N_ADDS).item()
    return kq.cb_probe_log()


@pytest.mark.parametrize("at", [(1, 9), (2, 6, 12), (12,)], ids=str)
def test_sparse_probes_count_every_commit(global_caps, at):
    # Two or more commits between two probes count as that many.
    kq.set_cb_caps(FINE, HIGH)
    dense = split(FINE)
    assert sparse(at) == [dense[i - 1] - dense[at[0] - 1] for i in at]


def test_roundtrip(global_caps):
    ops, mb = global_caps
    assert ops > 0 and mb > 0
    prev = kq.set_cb_caps(ops + 7, mb + 13)
    assert prev == (ops, mb)
    assert kq.get_cb_caps() == (ops + 7, mb + 13)
    assert kq.set_cb_caps(ops, mb) == (ops + 7, mb + 13)
    assert kq.get_cb_caps() == (ops, mb)


def test_rejects_implausible():
    for setter in (kq.set_cb_caps, kq.set_thread_cb_caps):
        with pytest.raises(ValueError):
            setter(0, 40)
        with pytest.raises(ValueError):
            setter(400, -1)
        with pytest.raises(ValueError):
            setter((1 << 30) + 1, 40)


def test_set_cb_caps_splits_buffers(global_caps):
    kq.set_cb_caps(FINE, HIGH)
    assert commits() == split(FINE)
    kq.set_cb_caps(HIGH, HIGH)
    assert commits() == ONE_BUFFER


@pytest.mark.parametrize("env_ops", [None, "1000"])
def test_set_cb_caps_wins_over_env(env_ops):
    # A server sets the env caps before mlx first reads them, evaluates on
    # them (a load), then sets the caps it serves with.
    env = {} if env_ops is None else {"MLX_MAX_OPS_PER_BUFFER": env_ops}
    out = run_child(
        """
        import json
        first = commits()
        prev = kq.set_cb_caps(3, 1 << 20)
        fine = commits()
        back = kq.set_cb_caps(*prev)
        again = commits()
        print(json.dumps(dict(
            first=first, prev=prev, fine=fine, back=back, again=again)))
        """,
        env_extra=env,
        drop=("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"),
    )
    assert out["fine"] == split(FINE)
    assert tuple(out["back"]) == (FINE, HIGH)
    assert out["again"] == out["first"]
    if env_ops is not None:
        assert out["prev"][0] == int(env_ops)
        assert out["first"] == ONE_BUFFER


def test_thread_caps_win_over_global(global_caps):
    kq.set_cb_caps(HIGH, HIGH)
    assert kq.set_thread_cb_caps(FINE, HIGH) == (HIGH, HIGH)
    assert kq.get_cb_caps() == (FINE, HIGH)
    assert commits() == split(FINE)
    # A global write reaches only threads with no caps of their own, and
    # returns the global caps, not this thread's.
    assert kq.set_cb_caps(HIGH - 1, HIGH) == (HIGH, HIGH)
    assert kq.get_cb_caps() == (FINE, HIGH)
    assert commits() == split(FINE)
    assert kq.set_thread_cb_caps(5, HIGH) == (FINE, HIGH)
    assert commits() == split(5)
    kq.clear_thread_cb_caps()
    assert kq.get_cb_caps() == (HIGH - 1, HIGH)
    assert commits() == ONE_BUFFER
    kq.clear_thread_cb_caps()  # holds none: a no-op
    assert kq.get_cb_caps() == (HIGH - 1, HIGH)


def test_set_cb_caps_keeps_the_order_of_a_thread_s_scopes(global_caps):
    # set_cb_caps reads the global caps past this thread's own; a scope
    # opened over them still wins after the read.
    kq.set_cb_caps(HIGH, HIGH)
    kq.set_thread_cb_caps(FINE, HIGH)
    with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=5):
        assert kq.get_cb_caps() == (5, HIGH)
        kq.set_cb_caps(HIGH - 1, HIGH)
        assert kq.get_cb_caps() == (5, HIGH)
        assert commits() == split(5)
    assert kq.get_cb_caps() == (FINE, HIGH)
    assert kq.set_cb_caps(HIGH, HIGH) == (HIGH - 1, HIGH)
    assert commits() == split(FINE)
    kq.clear_thread_cb_caps()


def test_two_threads_keep_their_own_caps(global_caps):
    kq.set_cb_caps(HIGH, HIGH)
    held = threading.Barrier(2)
    done = threading.Barrier(2)
    logs, errors = {}, []

    def worker(name, caps):
        try:
            kq.set_thread_cb_caps(*caps)
            held.wait(timeout=60)
            logs[name] = commits()
            done.wait(timeout=60)
            logs[name + "_caps"] = kq.get_cb_caps()
            kq.clear_thread_cb_caps()
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            held.abort()
            done.abort()

    threads = [
        threading.Thread(target=worker, args=("fine", (FINE, HIGH))),
        threading.Thread(target=worker, args=("coarse", (HIGH, HIGH))),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    assert logs["fine"] == split(FINE)
    assert logs["coarse"] == ONE_BUFFER
    assert logs["fine_caps"] == (FINE, HIGH)
    assert logs["coarse_caps"] == (HIGH, HIGH)
    # This thread held no caps and still encodes with the global ones.
    assert kq.get_cb_caps() == (HIGH, HIGH)


def test_thread_exit_holding_caps():
    out = run_child(
        """
        import json, threading
        kq.set_cb_caps(1 << 20, 1 << 20)
        seen = {}

        def leave_holding():
            kq.set_thread_cb_caps(3, 1 << 20)
            seen["worker"] = commits()

        t = threading.Thread(target=leave_holding)
        t.start()
        t.join()

        def fresh():
            seen["fresh_caps"] = kq.get_cb_caps()
            seen["fresh"] = commits()

        t = threading.Thread(target=fresh)
        t.start()
        t.join()
        seen["main"] = commits()
        # The main thread exits holding caps too.
        kq.set_thread_cb_caps(7, 1 << 20)
        commits()
        print(json.dumps(seen))
        """
    )
    assert out["worker"] == split(FINE)
    assert tuple(out["fresh_caps"]) == (HIGH, HIGH)
    assert out["fresh"] == ONE_BUFFER
    assert out["main"] == ONE_BUFFER

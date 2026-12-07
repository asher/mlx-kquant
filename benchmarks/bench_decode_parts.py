"""Decode and verify parts of one model at 1 to 8 rows: GPU time, read rate
and launch shape of each call a forward makes, at the model's own shapes.

A part is one call of a forward (or a short fixed group of them, such as the
shared expert's gate, up and down) on synthetic weights in the model's
codecs: kq ops for the quantized weights, and the stock op the model runs
for its float weights (the fp32 router as a row-split Metal kernel or a
plain matmul, the 16-bit head as a plain matmul).

Forms:
  chain  calls of one part in one eval, each call's first input tied to the
         last call's output by one dispatch, so the calls serialize the way a
         forward orders them. The tie alone is timed the same way (the glue
         arm) and subtracted.
  free   the same calls with no tie: calls of one eval overlap on the GPU,
         which reads the kernel's own rate without the launch and drain of
         a dependent call.

Each chain is recorded once with kq.fuse_graph (direct replay, levers
cached) and replayed by kq.fused_call, so the host cost of a chain is one
call and the GPU runs it back to back. Each eval feeds the next its output,
so evals serialize too. A sample is this process's own GPU time (IOKit
accumulatedGPUTime) over pipelined evals of about --chain-ms each, about
--sample-ms in all, right after a --preroll-ms run of the same chain; the
wall time sits beside it. The weights of a part cycle through distinct
copies past --stream-mb, and the routed experts route every call to its own
random experts, so each call reads its weights from DRAM. Routed experts at T
rows route to the distinct expert counts of --distinct (rows share the
rest), the overlap a verify block of the model shows, or replay the real
routes of --routes in turn.

The moe_block parts run a layer's whole MoE block in the model's order
(router logits, top-k, routed down, routed GLU and score-mixed down, routed
up, the shared expert beside it), so a routed-expert lever is timed with
the shared expert's launches sharing its phases as in a forward; the
router's logits carry a table that steers top-k to the block's routes.
moe_block_sf writes the shared expert first.

Arms set kq levers around their recording and evals, as
name:KEY=VAL[,KEY=VAL]. The default arms are the device as it is and
cores40:KQ_GPU_CORES=40, which takes the launch rules of a 40-core GPU (an
M5 Max) on a larger one. Arm order rotates every round and reverses on odd
rounds; the reported time is the median over --rounds and the spread is the
lowest and highest round. Before timing, a --soak-s soak runs the first
part.

Clock keeper: a chain of one memory-bound part leaves the arithmetic units
idle, and the GPU governor then lowers the clock far below the one a whole
forward holds (a 16-bit head chain read 350 GB/s at about 400 MHz on an M5
Ultra, against about 1600 MHz in a forward). So the chain tie is a spin
kernel on every core, sized to about --keep-frac of the part's own time
(from a probe chain), which holds the clock up; the glue arm runs the same
spin alone and is subtracted. The spin is arithmetic only: besides one
value of the last output it reads the first input and writes the next
call's input as its copy, at most a few hundred KB. --keep-frac 0 ties by
one elementwise op instead. Each sample's start and end epoch is in the
JSON, to join with a clock log.

Launch shapes come from one call under kq's encoder trace: each dispatch's
kernel, threadgroups, threads a threadgroup, and threadgroups a core at the
device's own core count.

Columns: us a call; GB/s of the part's weight bytes over that time; the
floor at --gbps (the read of the weight bytes alone) and the time over it;
and ms a step: the time over the floor times the part's calls a forward.

Out: --md-out Markdown and --json-out JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time

# Levers kq caches at first read unless set: present (empty) from the start,
# so an arm can name them.
for _name in ("KQ_MOE_MIX_FORM", "KQ_MOE_NX", "KQ_MOE_SP"):
    os.environ.setdefault(_name, "")

import mlx.core as mx  # noqa: E402

import mlx_kquant as kq  # noqa: E402

# Hy4-flash (42 layers, hidden 3072, 41 MoE layers; 30 sliding-window layers
# of 64 heads and 12 sparse layers of 32 heads with an indexer; experts q6_k
# 1536 x 1536, 512 of them, top 16, at a latent width of 1536).
# Dense: name -> (N, K, calls a forward). Per head: name -> (heads, N, K,
# calls a forward).
HY4_FLASH = {
    "dense": {
        "attn_gate_64h": (16384, 3072, 30),
        "attn_gate_32h": (8192, 3072, 12),
        "o_proj_64h": (3072, 16384, 30),
        "o_proj_32h": (3072, 8192, 12),
        "q_b_64h": (16384, 1024, 30),
        "q_b_32h": (8192, 1024, 12),
        "q_a": (1024, 3072, 42),
        "kv_a": (576, 3072, 42),
        "routed_down": (1536, 3072, 41),
        "routed_up": (3072, 1536, 41),
        "shexp_gate": (1536, 3072, 41),
        "shexp_up": (1536, 3072, 41),
        "shexp_down": (3072, 1536, 41),
        "idx_wq_b": (2048, 1024, 12),
        "idx_wk": (128, 3072, 12),
        "engram_wkv": (15360, 1536, 4),
    },
    "per_head": {
        "embed_q_64h": (64, 512, 192, 30),
        "embed_q_32h": (32, 512, 192, 12),
        "unembed_64h": (64, 256, 512, 30),
        "unembed_32h": (32, 256, 512, 12),
    },
    # gate, up and down of the shared expert, SwiGLU between.
    "shexp": {"shexp": (1536, 3072, 41)},
    "experts": {
        "codec": "q6_k",
        "E": 512,
        "top_k": 16,
        "N": 1536,
        "K": 1536,
        "limit": 10.0,
        "calls": 41,
    },
    "router": {"E": 512, "K": 3072, "calls": 41},
    # The MoE block a layer runs: router, top-k, routed down to the expert
    # width, the routed experts, routed up, and the shared expert beside.
    "moe_block": {"I": 1536, "D": 3072, "scale": 2.5, "calls": 41},
    "head": {"N": 120832, "K": 3072, "calls": 1},
    "codec": "q8_0",
}
PRESETS = {"hy4-flash": HY4_FLASH}

# Distinct experts of a verify block of T rows, Hy4-flash at top 16 (T 1 to 6
# measured in a real verify forward; 7 and 8 extrapolated).
DISTINCT = {1: 16, 2: 27, 3: 36, 4: 45, 5: 51, 6: 63, 7: 70, 8: 78}

# The router logits kernel of a decode step: a threadgroup of 64 threads a
# (row, expert) pair, each thread a 64th of the fp32 gate row.
ROUTER_SRC = """
        uint tid = thread_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x;
        uint e = row % E;
        uint t = row / E;
        constexpr uint CH = K / 64;
        const device float* wr = w + e * K + tid * CH;
        const device T* xr = x + t * K + tid * CH;
        float acc = 0;
        for (uint i = 0; i < CH; i += 4) {
            float4 wv = *(const device packed_float4*)(wr + i);
            acc += wv.x * float(xr[i]) + wv.y * float(xr[i + 1])
                + wv.z * float(xr[i + 2]) + wv.w * float(xr[i + 3]);
        }
        acc = simd_sum(acc);
        threadgroup float part[2];
        if (thread_index_in_simdgroup == 0) {
            part[simdgroup_index_in_threadgroup] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            out[row] = part[0] + part[1];
        }
"""


def own_gpu_s():
    """This process's accumulated GPU time in seconds (IOKit)."""
    o = subprocess.run(
        ["ioreg", "-r", "-c", "AGXDeviceUserClient", "-l", "-w0"],
        capture_output=True,
        text=True,
    ).stdout
    tot = 0
    for blk in o.split("+-o AGXDeviceUserClient")[1:]:
        if f'"IOUserClientCreator" = "pid {os.getpid()},' in blk:
            tot += sum(int(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', blk))
    return tot / 1e9


def hw_cores():
    saved = os.environ.pop("KQ_GPU_CORES", None)
    try:
        return kq.gpu_core_count()
    finally:
        if saved is not None:
            os.environ["KQ_GPU_CORES"] = saved


class Env:
    """Sets an arm's levers for the duration of a with block. kq caches its
    levers (kq.env_cache, which direct replay needs); each switch starts a
    new cache epoch so the next read sees the arm's values."""

    def __init__(self, env):
        self.env = env
        self.saved = {}

    def __enter__(self):
        for k, v in self.env.items():
            self.saved[k] = os.environ.get(k)
            os.environ[k] = v
        kq.env_cache(True)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        kq.env_cache(True)


# The vestigial scales argument of the kq matmuls.
_S0 = mx.zeros((1,), dtype=mx.uint8)
mx.eval(_S0)


@mx.compile
def _tie(o, x0):
    # One dispatch: the first value of the last output gates the next input.
    t = o.reshape(-1)[:1]
    return mx.where(t > 3e38, t.astype(x0.dtype), x0)


# The clock keeper: ITERS dependent fma pairs a thread, then x0 copied out,
# gated by the first value of the last output.
_SPIN_SRC = """
    uint gid = thread_position_in_grid.x;
    uint grid = threads_per_grid.x;
    float acc = float(gid) * 1e-7f;
    const float m = 1.0000001f;
    for (int i = 0; i < ITERS; i++) {
        acc = fma(acc, m, 1e-7f);
        acc = fma(acc, m, -1e-7f);
    }
    float t = float(o[0]);
    bool pass = acc == 12345.0f || t > 3e38f;
    for (uint j = gid; j < NX; j += grid) {
        out[j] = pass ? T(t) : x0[j];
    }
"""
_spin = mx.fast.metal_kernel(
    name="bench_decode_parts_spin",
    input_names=["o", "x0"],
    output_names=["out"],
    source=_SPIN_SRC,
)
_SPIN_THREADS = [80 * 1024]


def spin_tie(o, x0, iters):
    return _spin(
        inputs=[o.reshape(-1), x0],
        template=[("T", x0.dtype), ("ITERS", iters), ("NX", x0.size)],
        grid=(_SPIN_THREADS[0], 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x0.shape],
        output_dtypes=[x0.dtype],
    )[0]


def tie(o, x0, iters):
    return spin_tie(o, x0, iters) if iters else _tie(o, x0)


def quantize_rows(codec, rows, K, seed):
    wf = mx.random.normal((rows, K), key=mx.random.key(seed)) * 0.02
    im = mx.ones((K,), dtype=mx.float32) if codec.startswith("iq") else None
    w, _ = kq.quantize(wf.astype(mx.float32), codec, im)
    mx.eval(w)
    return w


def tiled(w, n):
    reps = -(-n // w.shape[0])
    out = mx.contiguous(mx.tile(w, (reps,) + (1,) * (w.ndim - 1))[:n])
    mx.eval(out)
    return out


def copies(w, stream_mb):
    n = max(2, -(-stream_mb * 2**20 // w.nbytes))
    ws = [w] + [mx.array(w) + 0 for _ in range(n - 1)]
    mx.eval(ws)
    return ws


class Part:
    """One call of a forward: build(M) returns (x0, call(x, i));
    bytes_fn(M) the weight bytes of a call; state holds the weights, which
    release() drops."""

    def __init__(self, name, kind, calls, build, bytes_fn, state):
        self.name = name
        self.kind = kind
        self.calls = calls
        self.build = build
        self.bytes_fn = bytes_fn
        self.state = state

    def release(self):
        self.state.clear()
        mx.clear_cache()


@mx.compile
def _swiglu(a, b):
    return mx.sigmoid(a) * a * b


def dense_part(name, N, K, calls, codec, args, dt):
    state = {}

    def ensure():
        if "ws" not in state:
            w = tiled(quantize_rows(codec, args.seed_rows, K, N * 7 + K), N)
            state["ws"] = copies(w, args.stream_mb)
            state["nbytes"] = w.nbytes

    def build(M):
        ensure()
        ws = state["ws"]
        x0 = (mx.random.normal((M, K), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(x0)

        def call(x, i):
            return kq.quantized_matmul(x, ws[i % len(ws)], _S0, codec)

        return x0, call

    def nbytes(M):
        ensure()
        return state["nbytes"]

    return Part(name, "dense", calls, build, nbytes, state)


def per_head_part(name, H, N, K, calls, codec, args, dt):
    state = {}

    def ensure():
        if "ws" not in state:
            w = tiled(quantize_rows(codec, args.seed_rows, K, H * 13 + N + K), H * N)
            w = w.reshape(H, N, w.shape[-1])
            state["ws"] = copies(w, args.stream_mb)
            state["nbytes"] = w.nbytes
            state["lhs"] = mx.arange(H, dtype=mx.uint32).reshape(1, H)
            state["rhs"] = mx.arange(H, dtype=mx.uint32).reshape(1, H)
            mx.eval(state["lhs"], state["rhs"])

    def build(M):
        ensure()
        ws, lhs, rhs = state["ws"], state["lhs"], state["rhs"]
        x0 = (mx.random.normal((1, H, M, K), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(x0)

        def call(x, i):
            return kq.gather_qmm(
                x, ws[i % len(ws)], _S0, codec, lhs_indices=lhs, rhs_indices=rhs
            )

        return x0, call

    def nbytes(M):
        ensure()
        return state["nbytes"]

    return Part(name, "per_head", calls, build, nbytes, state)


def shexp_part(name, I, D, calls, codec, args, dt):
    state = {}

    def ensure():
        if "ws" not in state:
            g = tiled(quantize_rows(codec, args.seed_rows, D, 11), I)
            u = tiled(quantize_rows(codec, args.seed_rows, D, 12), I)
            d = tiled(quantize_rows(codec, args.seed_rows, I, 13), D)
            n = max(2, -(-args.stream_mb * 2**20 // (g.nbytes + u.nbytes + d.nbytes)))
            trip = [(g, u, d)] + [
                (mx.array(g) + 0, mx.array(u) + 0, mx.array(d) + 0)
                for _ in range(n - 1)
            ]
            mx.eval(trip)
            state["ws"] = trip
            state["nbytes"] = g.nbytes + u.nbytes + d.nbytes

    def build(M):
        ensure()
        ws = state["ws"]
        x0 = (mx.random.normal((M, D), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(x0)

        def call(x, i):
            g, u, d = ws[i % len(ws)]
            a = kq.quantized_matmul(x, g, _S0, codec)
            b = kq.quantized_matmul(x, u, _S0, codec)
            return kq.quantized_matmul(_swiglu(a, b), d, _S0, codec)

        return x0, call

    def nbytes(M):
        ensure()
        return state["nbytes"]

    return Part(name, "shexp", calls, build, nbytes, state)


_REAL = {}


def real_routes(args, T):
    """The [T, k] expert ids of every block of T rows in --routes (an npz
    of S{T}_w{j}_inds arrays, [layers, T, k] each), or None."""
    import numpy as np

    if not args.routes:
        return None
    if args.routes not in _REAL:
        _REAL[args.routes] = dict(np.load(args.routes))
    z = _REAL[args.routes]
    out = []
    for key in sorted(z):
        if key.startswith(f"S{T}_") and key.endswith("_inds"):
            out.extend(np.asarray(a, dtype=np.uint32) for a in z[key])
    return out or None


def mean_distinct(routes):
    return sum(len(set(r.reshape(-1).tolist())) for r in routes) / len(routes)


def route_rows(rng, E, k, T, distinct):
    """[T, k] expert ids whose union holds `distinct` experts."""
    import numpy as np

    D = max(k, min(distinct, k * T))
    pool = rng.choice(E, size=D, replace=False)
    rows = [[] for _ in range(T)]
    # Every pool expert lands in some row; the rest of each row repeats
    # experts other rows hold.
    for j, e in enumerate(pool):
        rows[j % T].append(int(e))
    out = []
    for r in rows:
        r = r[:k]
        have = set(r)
        rest = [int(e) for e in rng.permutation(pool) if int(e) not in have]
        out.append(r + rest[: k - len(r)])
    return np.array(out, dtype=np.uint32)


def experts_part(name, cfg, args, dt, which):
    """which: glu (gate and up), down (score-mixed down) or both."""
    import numpy as np

    state = {}
    E, k, N, K = cfg["E"], cfg["top_k"], cfg["N"], cfg["K"]
    codec = cfg["codec"]

    def ensure():
        if "g" not in state:
            # gate and up map K to N, the down N back to K.
            for key, seed, rows, cols in (
                ("g", 21, N, K),
                ("u", 22, N, K),
                ("d", 23, K, N),
            ):
                w = tiled(quantize_rows(codec, args.seed_rows, cols, seed), E * rows)
                state[key] = w.reshape(E, rows, w.shape[-1])
                mx.eval(state[key])
            state["ebytes"] = state["g"].nbytes // E

    def build(M):
        ensure()
        rng = np.random.default_rng(1000 + M)
        dist = args.distinct.get(M, DISTINCT.get(M, k * M))
        real = real_routes(args, M)
        if real:
            routes = [mx.array(r) for r in real]
        else:
            routes = [mx.array(route_rows(rng, E, k, M, dist)) for _ in range(64)]
        n_routes = len(routes)
        sc = mx.array(rng.random((M, k)).astype(np.float32))
        sc = sc / sc.sum(axis=-1, keepdims=True)
        x0 = (mx.random.normal((M, K), key=mx.random.key(M)) * 0.5).astype(dt)
        h0 = (mx.random.normal((M, k, N), key=mx.random.key(M + 50)) * 0.5).astype(dt)
        mx.eval(routes, sc, x0, h0)
        g, u, d = state["g"], state["u"], state["d"]
        lim = cfg["limit"]

        def glu(x, idx):
            return kq.moe_glu_gather_kq(
                x, g, u, codec, idx, act="silu_limit", limit=lim
            )

        def down(h, idx):
            return kq.gather_qmv_mix_ns_kq(h, d, codec, idx, sc)

        if which == "glu":

            def call(x, i):
                return glu(x, routes[i % n_routes])

            return x0, call
        if which == "down":

            def call(x, i):
                return down(x.reshape(M, k, N), routes[i % n_routes])

            return h0, call

        def call(x, i):
            idx = routes[i % n_routes]
            return down(glu(x, idx), idx)

        return x0, call

    def nbytes(M):
        ensure()
        real = real_routes(args, M)
        dist = (
            mean_distinct(real)
            if real
            else args.distinct.get(M, DISTINCT.get(M, k * M))
        )
        per = {"glu": 2, "down": 1, "both": 3}[which]
        return per * dist * state["ebytes"]

    return Part(name, "experts", cfg["calls"], build, nbytes, state)


# The router logits kernel with a steering table added to each logit: the
# block part's top-k then picks the routes the table names.
ROUTER_TAB_SRC = ROUTER_SRC.replace(
    "out[row] = part[0] + part[1];", "out[row] = part[0] + part[1] + tab[row];"
)


def moe_block_part(name, preset, args, dt, shexp_first):
    """The whole MoE block of a layer in the order the model writes it:
    logits, top-k (sigmoid, renormalized, scaled), routed down, the routed
    experts' GLU and score-mixed down, routed up, plus the shared expert's
    gate, up, SwiGLU and down. The logits carry a table that steers top-k to
    the routes of --distinct. shexp_first writes the shared expert's sum
    first, which changes the order the block encodes its dispatches."""
    import numpy as np

    state = {}
    cfg, ex = preset["moe_block"], preset["experts"]
    I, D, E, k = cfg["I"], cfg["D"], ex["E"], ex["top_k"]
    codec, ecodec = preset["codec"], ex["codec"]

    def ensure():
        if "dense" in state:
            return
        rd = tiled(quantize_rows(codec, args.seed_rows, D, 61), I)
        sg = tiled(quantize_rows(codec, args.seed_rows, D, 62), I)
        su = tiled(quantize_rows(codec, args.seed_rows, D, 63), I)
        ru = tiled(quantize_rows(codec, args.seed_rows, I, 64), D)
        sd = tiled(quantize_rows(codec, args.seed_rows, I, 65), D)
        wr = (mx.random.normal((E, D), key=mx.random.key(66)) * 0.02).astype(mx.float32)
        one = rd.nbytes + sg.nbytes + su.nbytes + ru.nbytes + sd.nbytes + wr.nbytes
        n = max(2, -(-args.stream_mb * 2**20 // one))
        sets = [(rd, sg, su, ru, sd, wr)] + [
            tuple(mx.array(a) + 0 for a in (rd, sg, su, ru, sd, wr))
            for _ in range(n - 1)
        ]
        mx.eval(sets)
        state["dense"] = sets
        state["dense_bytes"] = one
        for key, seed in (("g", 21), ("u", 22), ("d", 23)):
            w = tiled(quantize_rows(ecodec, args.seed_rows, I, seed), E * I)
            state[key] = w.reshape(E, I, w.shape[-1])
            mx.eval(state[key])
        state["ebytes"] = state["g"].nbytes // E
        state["kern"] = mx.fast.metal_kernel(
            name="bench_router_logits_tab",
            input_names=["w", "x", "tab"],
            output_names=["out"],
            source=ROUTER_TAB_SRC,
            ensure_row_contiguous=True,
        )
        state["bias"] = mx.zeros((E,), dtype=mx.float32)

    def build(M):
        ensure()
        rng = np.random.default_rng(2000 + M)
        dist = args.distinct.get(M, DISTINCT.get(M, k * M))
        real = real_routes(args, M)
        tabs = []
        for j in range(len(real) if real else 64):
            r = real[j] if real else route_rows(rng, E, k, M, dist)
            t = np.zeros((M, E), dtype=np.float32)
            for row in range(M):
                t[row, r[row]] = 60.0 + rng.random(k).astype(np.float32)
            tabs.append(mx.array(t))
        x0 = (mx.random.normal((M, D), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(tabs, x0)
        sets, kern, bias = state["dense"], state["kern"], state["bias"]
        g, u, dn = state["g"], state["u"], state["d"]

        def call(x, i):
            rd, sg, su, ru, sd, wr = sets[i % len(sets)]

            def shared():
                a = kq.quantized_matmul(x, sg, _S0, codec)
                b = kq.quantized_matmul(x, su, _S0, codec)
                return kq.quantized_matmul(_swiglu(a, b), sd, _S0, codec)

            sh = shared() if shexp_first else None
            logits = kern(
                inputs=[wr, x, tabs[i % len(tabs)]],
                template=[("T", x.dtype), ("E", E), ("K", D)],
                grid=(M * E * 64, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(M, E)],
                output_dtypes=[mx.float32],
            )[0]
            inds, sc = kq.moe_router_topk(
                logits,
                k,
                True,
                shared_gate=False,
                bias=bias,
                scoring="sigmoid",
                scale=cfg["scale"],
            )
            xr = kq.quantized_matmul(x, rd, _S0, codec)
            h = kq.moe_glu_gather_kq(
                xr, g, u, ecodec, inds, act="silu_limit", limit=ex["limit"]
            )
            y = kq.gather_qmv_mix_ns_kq(h, dn, ecodec, inds, sc)
            y = kq.quantized_matmul(y, ru, _S0, codec)
            if shexp_first:
                return sh + y
            return y + shared()

        return x0, call

    def nbytes(M):
        ensure()
        real = real_routes(args, M)
        dist = (
            mean_distinct(real)
            if real
            else args.distinct.get(M, DISTINCT.get(M, k * M))
        )
        return state["dense_bytes"] + 3 * dist * state["ebytes"]

    return Part(name, "moe_block", cfg["calls"], build, nbytes, state)


def router_part(name, cfg, args, dt, form):
    state = {}
    E, K = cfg["E"], cfg["K"]

    def ensure():
        if "ws" not in state:
            w = mx.random.normal((E, K), key=mx.random.key(31)) * 0.02
            mx.eval(w)
            state["ws"] = copies(w.astype(mx.float32), args.stream_mb)
            state["nbytes"] = w.nbytes
            state["kern"] = mx.fast.metal_kernel(
                name="bench_router_logits",
                input_names=["w", "x"],
                output_names=["out"],
                source=ROUTER_SRC,
                ensure_row_contiguous=True,
            )

    def build(M):
        ensure()
        ws, kern = state["ws"], state["kern"]
        x0 = (mx.random.normal((M, K), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(x0)

        if form == "split":

            def call(x, i):
                return kern(
                    inputs=[ws[i % len(ws)], x],
                    template=[("T", x.dtype), ("E", E), ("K", K)],
                    grid=(M * E * 64, 1, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(M, E)],
                    output_dtypes=[mx.float32],
                )[0]
        else:

            def call(x, i):
                return x.astype(mx.float32) @ ws[i % len(ws)].T

        return x0, call

    def nbytes(M):
        ensure()
        return state["nbytes"]

    return Part(name, "router", cfg["calls"], build, nbytes, state)


def head_part(name, cfg, args, dt):
    state = {}
    N, K = cfg["N"], cfg["K"]

    def ensure():
        if "ws" not in state:
            w = (mx.random.normal((N, K), key=mx.random.key(41)) * 0.02).astype(dt)
            mx.eval(w)
            state["ws"] = copies(w, args.stream_mb)
            state["nbytes"] = w.nbytes

    def build(M):
        ensure()
        ws = state["ws"]
        x0 = (mx.random.normal((M, K), key=mx.random.key(M)) * 0.5).astype(dt)
        mx.eval(x0)

        def call(x, i):
            return x @ ws[i % len(ws)].T

        return x0, call

    def nbytes(M):
        ensure()
        return state["nbytes"]

    return Part(name, "head", cfg["calls"], build, nbytes, state)


def make_parts(preset, args, dt):
    codec = preset["codec"]
    parts = []
    for name, (N, K, calls) in preset["dense"].items():
        parts.append(dense_part(name, N, K, calls, codec, args, dt))
    for name, (H, N, K, calls) in preset["per_head"].items():
        parts.append(per_head_part(name, H, N, K, calls, codec, args, dt))
    for name, (I, D, calls) in preset["shexp"].items():
        parts.append(shexp_part(name, I, D, calls, codec, args, dt))
    ex = preset["experts"]
    # --expert-codecs: the expert parts again in each codec, named part@codec.
    for c in [None] + [c for c in args.expert_codecs.split(",") if c]:
        cfg = ex if c is None else {**ex, "codec": c}
        sfx = "" if c is None else "@" + c
        parts.append(experts_part("experts" + sfx, cfg, args, dt, "both"))
        parts.append(experts_part("experts_glu" + sfx, cfg, args, dt, "glu"))
        parts.append(experts_part("experts_down" + sfx, cfg, args, dt, "down"))
    parts.append(router_part("router_split", preset["router"], args, dt, "split"))
    parts.append(router_part("router_matmul", preset["router"], args, dt, "matmul"))
    parts.append(head_part("head", preset["head"], args, dt))
    parts.append(moe_block_part("moe_block", preset, args, dt, False))
    parts.append(moe_block_part("moe_block_sf", preset, args, dt, True))
    return parts


def chain_graph(x0, call, n, iters):
    x = x0
    for i in range(n):
        x = tie(call(x, i), x0, iters)
    return [x]


def free_graph(x0, call, n, iters):
    # The calls all read x0; the last output ties the eval's own output.
    outs = [call(x0, i) for i in range(n)]
    return outs + [_tie(outs[-1], x0)]


def glue_graph(x0, n, iters):
    x = x0
    for _ in range(n):
        x = tie(x, x0, iters)
    return [x]


class Record:
    """A graph of one part recorded for replay: run(x) gives the eval's own
    output, shaped as x."""

    def __init__(self, fn, x0, call, n, iters=0):
        args = (x0, n, iters) if call is None else (x0, call, n, iters)
        self.handle = kq.fuse_graph([x0], fn(*args), direct=True)
        self.x0 = x0

    def run(self, x):
        return kq.fused_call(self.handle, [x])[-1]

    def info(self):
        return kq.fused_direct_info(self.handle)

    def release(self):
        kq.fuse_release(self.handle)


def timed(rec, evals, pre=0):
    """GPU ms and wall ms an eval over `evals` pipelined evals of a record,
    each fed the last one's output, after `pre` pipelined untimed evals that
    bring the clock up (the GPU idles only for the host's sync between)."""
    cur = rec.run(rec.x0)
    mx.async_eval(cur)
    for _ in range(pre):
        nx = rec.run(cur)
        mx.async_eval(nx)
        mx.eval(cur)
        cur = nx
    mx.eval(cur)
    e0 = time.time()
    g0, t0 = own_gpu_s(), time.perf_counter()
    for _ in range(evals):
        nx = rec.run(cur)
        mx.async_eval(nx)
        mx.eval(cur)
        cur = nx
    mx.eval(cur)
    t1 = time.perf_counter()
    g = 1e3 * (own_gpu_s() - g0) / evals
    return g, 1e3 * (t1 - t0) / evals, (e0, time.time())


def trace(call, x0):
    kq.encoder_trace_begin()
    o = call(x0, 0)
    mx.async_eval(o)
    calls = kq.encoder_trace_end()
    mx.eval(o)
    out, cur = [], None
    for c in calls:
        if c.startswith("pso "):
            cur = {"kernel": c.split()[1]}
            out.append(cur)
        elif c.startswith("barrier") and cur is not None:
            cur["barrier"] = True
        elif cur is not None and (c.startswith("threads ") or c.startswith("groups ")):
            m = re.match(r"(threads|groups) (\d+)x(\d+)x(\d+) by (\d+)x(\d+)x(\d+)", c)
            kind = m.group(1)
            g = [int(m.group(i)) for i in (2, 3, 4)]
            t = [int(m.group(i)) for i in (5, 6, 7)]
            tgs = 1
            for gi, ti in zip(g, t, strict=True):
                tgs *= gi if kind == "groups" else -(-gi // ti)
            cur.update(
                {
                    "grid": g,
                    "tg": t,
                    "threadgroups": tgs,
                    "threads_tg": t[0] * t[1] * t[2],
                }
            )
    return out


def parse_arms(specs):
    arms = []
    for s in specs:
        name, _, rest = s.partition(":")
        env = {}
        for kv in filter(None, rest.split(",")):
            k, _, v = kv.partition("=")
            env[k] = v
        arms.append((name, env))
    return arms


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--preset", default="hy4-flash", choices=sorted(PRESETS))
    ap.add_argument(
        "--parts", default="", help="comma-separated part names (default all)"
    )
    ap.add_argument("--ms", default="1,2,3,4,5,6", help="rows M (tokens T for experts)")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["base:", "cores40:KQ_GPU_CORES=40"],
        help="name:KEY=VAL[,KEY=VAL] lever sets, read live by kq",
    )
    ap.add_argument("--forms", default="chain", help="chain, free or both")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument(
        "--evals", type=int, default=3, help="pipelined evals a sample, at least"
    )
    ap.add_argument(
        "--sample-ms", type=float, default=120.0, help="GPU ms of a sample, about"
    )
    ap.add_argument(
        "--preroll-ms",
        type=float,
        default=60.0,
        help="untimed GPU ms run straight before each sample",
    )
    ap.add_argument(
        "--chain-ms", type=float, default=8.0, help="GPU ms of one chain, about"
    )
    ap.add_argument("--max-links", type=int, default=2000)
    ap.add_argument("--soak-s", type=float, default=10.0)
    ap.add_argument(
        "--keep-frac",
        type=float,
        default=0.6,
        help="clock keeper spin as a fraction of the part's time (0: none)",
    )
    ap.add_argument("--keep-max-iters", type=int, default=32768)
    ap.add_argument("--stream-mb", type=int, default=768)
    ap.add_argument("--seed-rows", type=int, default=256)
    ap.add_argument("--gbps", type=float, default=1200.0, help="floor bandwidth")
    ap.add_argument(
        "--distinct",
        default="",
        help="T:D[,T:D] distinct experts of a block of T rows (default: Hy4-flash)",
    )
    ap.add_argument(
        "--routes",
        default="",
        help="npz of real routes, S{T}_w{j}_inds [layers, T, k], replayed in turn",
    )
    ap.add_argument(
        "--expert-codecs",
        default="",
        help="comma-separated codecs: adds the expert parts in each, as part@codec",
    )
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--md-out", required=True)
    args = ap.parse_args()
    args.distinct = {
        int(a): int(b)
        for a, b in (p.split(":") for p in filter(None, args.distinct.split(",")))
    }
    dt = mx.bfloat16 if args.dtype == "bfloat16" else mx.float16
    preset = PRESETS[args.preset]
    ms = [int(m) for m in args.ms.split(",")]
    forms = args.forms.split(",")
    arms = parse_arms(args.arms)
    cores = hw_cores()
    _SPIN_THREADS[0] = max(1, cores) * 1024
    mx.random.seed(0)

    parts = make_parts(preset, args, dt)
    if args.parts:
        want = args.parts.split(",")
        unknown = set(want) - {p.name for p in parts}
        if unknown:
            raise SystemExit(f"unknown parts: {sorted(unknown)}")
        parts = [p for p in parts if p.name in want]

    res = {
        "args": {k: v for k, v in vars(args).items()},
        "device": mx.device_info().get("device_name"),
        "hw_cores": cores,
        "mlx": mx.__version__,
        "kq": getattr(kq, "__version__", ""),
        "env": {k: v for k, v in os.environ.items() if k.startswith("KQ_")},
        "cells": [],
    }

    def save():
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=1)

    kq.env_cache(True)
    graphs = {"chain": chain_graph, "free": free_graph}

    def learn(rec):
        # The recording eval and two replays.
        for _ in range(3):
            mx.eval(rec.run(rec.x0))
        return rec

    # Soak: the first part at its first M, chained under a keeper, for
    # --soak-s; then the keeper's cost an iteration, from a spin chain.
    x0, call = parts[0].build(ms[0])
    soak_iters = 1024 if args.keep_frac > 0 else 0
    rec = learn(Record(chain_graph, x0, call, 128, soak_iters))
    t_end = time.perf_counter() + args.soak_s
    while time.perf_counter() < t_end:
        timed(rec, 4)
    rec.release()
    spin_us_iter = 0.0
    if args.keep_frac > 0:
        rec = learn(Record(glue_graph, x0, None, 256, 1024))
        g = statistics.median(timed(rec, 3, 4)[0] for _ in range(3))
        rec.release()
        spin_us_iter = 1e3 * g / 256 / 1024
    res["spin_us_an_iter"] = spin_us_iter

    def keeper_iters(part_us):
        if args.keep_frac <= 0:
            return 0
        want = args.keep_frac * part_us / spin_us_iter
        it = 256
        while it < want and it < args.keep_max_iters:
            it *= 2
        return it

    for p in parts:
        for M in ms:
            x0, call = p.build(M)
            nbytes = p.bytes_fn(M)
            # The part's time from a probe chain with the plain tie (an
            # overestimate where the clock drops), which sizes the keeper;
            # then the chain from a probe under the keeper.
            probe_n = 32
            rec = learn(Record(chain_graph, x0, call, probe_n))
            g = timed(rec, 2)[0]
            rec.release()
            iters = keeper_iters(1e3 * g / probe_n)
            if iters:
                rec = learn(Record(chain_graph, x0, call, probe_n, iters))
                g = timed(rec, 2, 2)[0]
                rec.release()
            links = int(
                min(args.max_links, max(16, args.chain_ms / max(g / probe_n, 1e-4)))
            )
            g_eval = max(g / probe_n * links, 1e-3)
            n_evals = max(args.evals, round(args.sample_ms / g_eval))
            n_pre = max(1, round(args.preroll_ms / g_eval))
            cell = {
                "part": p.name,
                "kind": p.kind,
                "M": M,
                "bytes": nbytes,
                "calls_a_forward": p.calls,
                "links": links,
                "keeper_iters": iters,
                "evals": n_evals,
                "preroll_evals": n_pre,
                "arms": {},
            }
            recs = {}
            for name, env in arms:
                with Env(env):
                    tr = trace(call, x0)
                    for f in forms:
                        recs[(name, f)] = learn(
                            Record(graphs[f], x0, call, links, iters)
                        )
                for d in tr:
                    if "threadgroups" in d:
                        d["per_core"] = d["threadgroups"] / cores if cores else None
                cell["arms"][name] = {
                    "env": env,
                    "trace": tr,
                    "direct": {f: recs[(name, f)].info().get("state") for f in forms},
                    "samples": {f: [] for f in forms},
                    "epochs": {f: [] for f in forms},
                }
            glue_rec = learn(Record(glue_graph, x0, None, links, iters))
            glue = []
            glue_epochs = []
            order = list(range(len(arms)))
            for rnd in range(args.rounds):
                k = rnd % len(order)
                o = order[k:] + order[:k]
                if rnd % 2:
                    o = o[::-1]
                for ai in o:
                    name, env = arms[ai]
                    with Env(env):
                        for f in forms:
                            g, w, ep = timed(recs[(name, f)], n_evals, n_pre)
                            cell["arms"][name]["samples"][f].append((g, w))
                            cell["arms"][name]["epochs"][f].append(ep)
                if "chain" in forms:
                    g, w, ep = timed(glue_rec, n_evals, n_pre)
                    glue.append((g, w))
                    glue_epochs.append(ep)
            for name, _ in arms:
                cell["arms"][name]["direct_after"] = {
                    f: recs[(name, f)].info().get("state") for f in forms
                }
            for r in list(recs.values()) + [glue_rec]:
                r.release()
            glue_ms = statistics.median(g for g, _ in glue) if glue else 0.0
            glue_wall = statistics.median(w for _, w in glue) if glue else 0.0
            cell["glue_gpu_ms"] = glue_ms
            cell["glue_wall_ms"] = glue_wall
            cell["glue_epochs"] = glue_epochs
            floor_us = 1e6 * nbytes / (args.gbps * 1e9)
            cell["floor_us"] = floor_us
            for name, _ in arms:
                a = cell["arms"][name]
                for f in forms:
                    gs = [g for g, _ in a["samples"][f]]
                    ws = [w for _, w in a["samples"][f]]
                    sub = glue_ms if f == "chain" else 0.0
                    subw = glue_wall if f == "chain" else 0.0
                    us = [1e3 * (g - sub) / links for g in gs]
                    med = statistics.median(us)
                    a[f] = {
                        "us": med,
                        "us_lo": min(us),
                        "us_hi": max(us),
                        "wall_us": 1e3 * (statistics.median(ws) - subw) / links,
                        "gbps": nbytes / (med * 1e3) if med > 0 else None,
                        "over_floor_us": med - floor_us,
                        "over_floor_ms_forward": (med - floor_us) * p.calls / 1e3,
                        "ms_forward": med * p.calls / 1e3,
                    }
            res["cells"].append(cell)
            save()
            line = [f"[{p.name} M={M}] floor {floor_us:.2f} us"]
            for name, _ in arms:
                a = cell["arms"][name]
                tr = a["trace"]
                k0 = tr[0] if tr else {}
                for f in forms:
                    line.append(
                        f"{name}/{f} {a[f]['us']:.2f} us ({a[f]['gbps'] or 0:.0f} GB/s)"
                    )
                line.append(
                    f"{name} {len(tr)}d {k0.get('kernel', '')[:40]} "
                    f"{k0.get('threadgroups')}tg"
                )
            print("; ".join(line), flush=True)
        p.release()

    # Markdown.
    an = [n for n, _ in arms]
    md = [
        f"Decode parts of {args.preset} at M rows ({os.path.basename(__file__)}); "
        f"{res['device']}, {cores} cores, mlx {res['mlx']}, kq {res['kq']}. "
        f"Floor: weight bytes at {args.gbps:.0f} GB/s. us a call: median of "
        f"{args.rounds} rounds (lowest-highest), own GPU time, chain form less "
        f"the tie (keeper spin at {args.keep_frac} of the part's time). Over: "
        "(us - floor) x calls a forward, ms.",
        "",
    ]
    hdr = ["part", "M", "MB", "floor us"]
    for n in an:
        for f in forms:
            hdr += [f"{n} {f} us", f"{n} {f} GB/s"]
        hdr += [f"{n} over ms"]
    hdr += [f"{n} kernels (threadgroups, a core)" for n in an]
    md.append("| " + " | ".join(hdr) + " |")
    md.append("|" + "---|" * len(hdr))
    for c in res["cells"]:
        row = [
            c["part"],
            str(c["M"]),
            f"{c['bytes'] / 1e6:.2f}",
            f"{c['floor_us']:.2f}",
        ]
        for n in an:
            a = c["arms"][n]
            for f in forms:
                row += [
                    f"{a[f]['us']:.2f} ({a[f]['us_lo']:.2f}-{a[f]['us_hi']:.2f})",
                    f"{a[f]['gbps'] or 0:.0f}",
                ]
            row += [f"{a[forms[0]]['over_floor_ms_forward']:.3f}"]
        for n in an:
            tr = c["arms"][n]["trace"]
            row.append(
                "; ".join(
                    f"{d['kernel'][:48]} {d.get('threadgroups')} "
                    f"({(d.get('per_core') or 0):.2f})"
                    for d in tr[:4]
                )
                + (f"; +{len(tr) - 4}" if len(tr) > 4 else "")
            )
        md.append("| " + " | ".join(row) + " |")
    with open(args.md_out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

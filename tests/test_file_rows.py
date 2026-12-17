"""file_rows: table rows read from a file as a lazy node on a CPU stream."""

import mlx.core as mx
import numpy as np
import pytest

import mlx_kquant as kq

ROWS, ROW_BYTES, OFFSET = 5000, 96, 4096 + 17


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, (ROWS, ROW_BYTES), dtype=np.uint8)
    path = tmp_path_factory.mktemp("rows") / "table.bin"
    with open(path, "wb") as f:
        f.write(b"\x5a" * OFFSET)
        f.write(data.tobytes())
    return str(path), data


@pytest.mark.parametrize("shape", [(1,), (64,), (2, 3, 16), (4097,), (0,)])
def test_rows_match_the_file(table, shape):
    path, data = table
    ids = np.random.default_rng(1).integers(0, ROWS, shape)
    got = kq.file_rows(mx.array(ids), path, OFFSET, ROW_BYTES, ROWS)
    assert got.dtype == mx.uint8
    assert got.shape == (*shape, ROW_BYTES)
    assert np.array_equal(np.array(got), data[ids])


def test_ids_computed_on_the_default_device_and_strided(table):
    path, data = table
    base = mx.arange(0, 2 * 64).reshape(2, 64).astype(mx.int32)
    ids = (base * 37 % ROWS)[:, ::3]
    got = kq.file_rows(ids, path, OFFSET, ROW_BYTES, ROWS)
    assert np.array_equal(np.array(got), data[np.array(ids)])


def test_the_read_is_lazy_and_feeds_later_ops(table):
    path, data = table
    ids = mx.array([3, 1, 4, 1, 5])
    rows = kq.file_rows(ids, path, OFFSET, ROW_BYTES, ROWS)
    total = rows.astype(mx.float32).sum(axis=-1)
    mx.async_eval(total)
    want = data[[3, 1, 4, 1, 5]].astype(np.float32).sum(axis=-1)
    assert np.array_equal(np.array(total), want)


def test_a_row_out_of_range_is_zeros_and_is_counted(table):
    path, data = table
    before = kq.file_rows_failures()
    got = np.array(
        kq.file_rows(mx.array([7, ROWS, -1, 9]), path, OFFSET, ROW_BYTES, ROWS)
    )
    assert np.array_equal(got[[0, 3]], data[[7, 9]])
    assert not got[[1, 2]].any()
    assert kq.file_rows_failures() == before + 2


def test_bad_arguments_fail_at_the_call(table, tmp_path):
    path, _ = table
    ids = mx.array([0])
    with pytest.raises(RuntimeError, match="cannot open"):
        kq.file_rows(ids, str(tmp_path / "missing.bin"), 0, ROW_BYTES, ROWS)
    with pytest.raises(ValueError, match="ends before row"):
        kq.file_rows(ids, path, OFFSET, ROW_BYTES, ROWS + 1)
    with pytest.raises(ValueError, match="integer"):
        kq.file_rows(mx.array([0.5]), path, OFFSET, ROW_BYTES, ROWS)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs a GPU stream")
def test_a_gpu_stream_fails_at_the_call(table):
    path, _ = table
    with pytest.raises(ValueError, match="CPU stream"):
        kq.file_rows(mx.array([0]), path, OFFSET, ROW_BYTES, ROWS, stream=mx.gpu)


_CACHE_CHILD = r"""
import sys
import mlx.core as mx
import numpy as np
import mlx_kquant as kq

path = sys.argv[1]
offset, row_bytes, rows = (int(v) for v in sys.argv[2:5])
data = np.fromfile(path, dtype=np.uint8, offset=offset).reshape(rows, row_bytes)
rng = np.random.default_rng(2)
for step in range(40):
    # Few distinct ids, so rows repeat; ids 64 apart share a slot.
    ids = rng.integers(0, 200, (3, 8))
    ids[0, 0], ids[0, 1] = 7, 7 + 64
    got = kq.file_rows(mx.array(ids), path, offset, row_bytes, rows)
    assert np.array_equal(np.array(got), data[ids]), step
hits, misses, held = kq.file_rows_cache_stats()
assert hits > 0 and misses > 0, (hits, misses)
assert hits + misses == 40 * 24, (hits, misses)
assert 0 < held <= 64 * row_bytes, held
print("ok", hits, misses, held)
"""


@pytest.mark.parametrize("bound", ["slots", "bytes"])
def test_cached_rows_are_the_file_rows(table, bound):
    """KQ_FILE_ROWS_CACHE (slots) and KQ_FILE_ROWS_CACHE_BYTES (bytes, ids
    included) are read once a process, so the cache runs in a child:
    repeated ids and ids that share a slot give the file's bytes."""
    import os
    import subprocess
    import sys

    path, _ = table
    env = dict(os.environ)
    if bound == "slots":
        env["KQ_FILE_ROWS_CACHE"] = "64"
    else:
        env["KQ_FILE_ROWS_CACHE_BYTES"] = str(64 * (ROW_BYTES + 8))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _CACHE_CHILD,
            path,
            str(OFFSET),
            str(ROW_BYTES),
            str(ROWS),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.startswith("ok")


def test_the_cache_is_off_by_default(table):
    path, data = table
    before = kq.file_rows_cache_stats()
    ids = np.array([3, 3, 3])
    got = kq.file_rows(mx.array(ids), path, OFFSET, ROW_BYTES, ROWS)
    assert np.array_equal(np.array(got), data[ids])
    assert kq.file_rows_cache_stats() == before


def test_duplicate_adjacent_and_bad_rows_scatter_correctly(table):
    path, data = table
    before = kq.file_rows_failures()
    # Adjacent rows coalesce across block boundaries. Duplicates scatter to all
    # output positions. Repeated invalid ids are zeroed and counted each time.
    ids = np.array(
        [
            40,
            41,
            42,
            40,
            -1,
            4999,
            4998,
            4999,
            ROWS,
            ROWS,
            0,
            1,
            2,
            3,
            4,
            5,
            42,
            -5,
            41,
            0,
        ]
    )
    got = np.array(kq.file_rows(mx.array(ids), path, OFFSET, ROW_BYTES, ROWS))
    valid = (ids >= 0) & (ids < ROWS)
    assert np.array_equal(got[valid], data[ids[valid]])
    assert not got[~valid].any()
    assert kq.file_rows_failures() == before + int((~valid).sum())


def test_wide_rows_past_coalesce_buffer(tmp_path):
    rows, rb, off = 6, 70000, 13
    rng = np.random.default_rng(9)
    data = rng.integers(0, 256, (rows, rb), dtype=np.uint8)
    path = tmp_path / "wide.bin"
    with open(path, "wb") as f:
        f.write(b"\x33" * off)
        f.write(data.tobytes())
    ids = np.array([5, 0, 5, 2, 1, 2])
    got = np.array(kq.file_rows(mx.array(ids), str(path), off, rb, rows))
    assert np.array_equal(got, data[ids])


def test_merged_read_failure_only_zeroes_bad_row(tmp_path):
    """If a coalesced pread fails (e.g., file truncated inside the last row
    after opening), good rows in the same merged range are retried individually
    and returned intact; only the failing row is zeroed and counted."""
    import os

    rows, rb = 64, 16384
    rng = np.random.default_rng(11)
    data = rng.integers(1, 256, (rows, rb), dtype=np.uint8)
    path = tmp_path / "trunc.bin"
    path.write_bytes(data.tobytes())

    ids = np.array(list(range(rows)) + [rows - 2, rows - 1], dtype=np.int64)
    before = kq.file_rows_failures()
    lazy = kq.file_rows(mx.array(ids), str(path), 0, rb, rows)

    # Truncate inside the last row before evaluation so the last worker chunk's
    # merged pread fails while rows 0..rows-2 remain completely intact on disk.
    os.truncate(path, (rows - 1) * rb + 100)

    got = np.array(lazy)
    assert np.array_equal(got[: rows - 1], data[: rows - 1])
    assert np.array_equal(got[rows], data[rows - 2])
    assert not got[rows - 1].any()
    assert not got[rows + 1].any()
    assert kq.file_rows_failures() == before + 2


_CACHE_TRUNC_CHILD = r"""
import os
import sys
import mlx.core as mx
import numpy as np
import mlx_kquant as kq

path = sys.argv[1]
rows, rb = 64, 16384
rng = np.random.default_rng(12)
data = rng.integers(1, 256, (rows, rb), dtype=np.uint8)
with open(path, "wb") as f:
    f.write(data.tobytes())

ids1 = np.array(list(range(rows)) + [rows - 2, rows - 1], dtype=np.int64)
ids2 = np.array([rows - 4, rows - 3, rows - 2, rows - 1], dtype=np.int64)
lazy1 = kq.file_rows(mx.array(ids1), path, 0, rb, rows)
lazy2 = kq.file_rows(mx.array(ids2), path, 0, rb, rows)

os.truncate(path, (rows - 1) * rb + 100)

got1 = np.array(lazy1)
assert np.array_equal(got1[: rows - 1], data[: rows - 1])
assert np.array_equal(got1[rows], data[rows - 2])
assert not got1[rows - 1].any() and not got1[rows + 1].any()
assert kq.file_rows_failures() == 2
hits1, misses1, held1 = kq.file_rows_cache_stats()
assert (hits1, misses1, held1) == (1, rows - 1, (rows - 1) * rb), (
    hits1,
    misses1,
    held1,
)

# Second read hits the cache for retried intact rows and still fails on the bad row.
got2 = np.array(lazy2)
assert np.array_equal(got2[:3], data[rows - 4 : rows - 1])
assert not got2[3].any()
assert kq.file_rows_failures() == 3
hits2, misses2, held2 = kq.file_rows_cache_stats()
assert (hits2, misses2, held2) == (4, rows - 1, (rows - 1) * rb), (
    hits2,
    misses2,
    held2,
)
print("ok", hits2, misses2, held2)
"""


def test_merged_read_failure_caches_only_intact_rows(tmp_path):
    """Under KQ_FILE_ROWS_CACHE, retried intact rows from a failed merged read
    populate the cache while the failed row is never cached."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["KQ_FILE_ROWS_CACHE"] = "64"
    out = subprocess.run(
        [sys.executable, "-c", _CACHE_TRUNC_CHILD, str(tmp_path / "trunc_cache.bin")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.startswith("ok")

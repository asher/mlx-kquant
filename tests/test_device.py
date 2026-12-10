import re
import subprocess
import sys

import mlx_kquant as kq


def _ioreg_core_count():
    """The count ioreg shows for the accelerator, 0 when the entry or the
    property is absent (a virtual machine), None when ioreg is unavailable."""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'"gpu-core-count" = (\d+)', out)
    return int(m.group(1)) if m else 0


def test_gpu_core_count_probe(monkeypatch):
    monkeypatch.delenv("KQ_GPU_CORES", raising=False)
    n = kq.gpu_core_count()
    assert isinstance(n, int) and n >= 0
    if sys.platform == "darwin":
        expected = _ioreg_core_count()
        if expected is not None:
            assert n == expected


def test_gpu_core_count_override(monkeypatch):
    monkeypatch.setenv("KQ_GPU_CORES", "8")
    assert kq.gpu_core_count() == 8
    monkeypatch.setenv("KQ_GPU_CORES", "0")
    assert kq.gpu_core_count() >= 0


def test_fine_ceiling_calibrated_unless_opted_in(monkeypatch):
    # Unset, a GPU with 40 cores or fewer keeps the calibrated ceiling, and
    # a larger one scales it as KQ_GPU_CORES at its count does.
    if sys.platform != "darwin":
        return
    monkeypatch.delenv("KQ_GPU_CORES", raising=False)
    cores = kq.gpu_core_count()
    got = {c: kq.qmv_fine_max_n(c) for c in ("q6_k", "q8_0", "nvfp4")}
    if cores <= 40:
        assert got == {"q6_k": 16384, "q8_0": 2048, "nvfp4": 32768}
    else:
        monkeypatch.setenv("KQ_GPU_CORES", str(cores))
        assert got == {c: kq.qmv_fine_max_n(c) for c in got}


def test_fine_ceiling_scales_with_cores(monkeypatch):
    if sys.platform != "darwin":
        return
    monkeypatch.setenv("KQ_GPU_CORES", "40")
    assert kq.qmv_fine_max_n("q6_k") == 16384
    assert kq.qmv_fine_max_n("q8_0") == 2048
    monkeypatch.setenv("KQ_GPU_CORES", "10")
    assert kq.qmv_fine_max_n("q6_k") == 4096
    assert kq.qmv_fine_max_n("q8_0") == 512
    monkeypatch.setenv("KQ_GPU_CORES", "8")
    assert kq.qmv_fine_max_n("q6_k") == 3072
    monkeypatch.setenv("KQ_GPU_CORES", "80")
    assert kq.qmv_fine_max_n("q6_k") == 32768
    assert kq.qmv_fine_max_n("mxfp4") == 0


def test_max_threadgroup_memory():
    n = kq.max_threadgroup_memory()
    if sys.platform == "darwin":
        # Every Apple GPU with Metal 3 has at least 32 KiB.
        assert n >= 32768
    else:
        assert n == 0

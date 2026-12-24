"""Tests for scripts/gate.py and scripts/build-wheels.py."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import subprocess
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = _load("kq_gate", ROOT / "scripts" / "gate.py")
build_wheels = _load("kq_build_wheels", ROOT / "scripts" / "build-wheels.py")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(tmp_path: Path, version: str = "0.6.2") -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "mlx_kquant").mkdir()
    (repo / "mlx_kquant" / "_version.py").write_text(f'__version__ = "{version}"\n')
    (repo / "README.md").write_text("hello\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    return repo, head, tree


def _pass_blob(commit: str, *, when: datetime | None = None, **extra) -> dict:
    now = when or datetime.now(UTC)
    blob = {
        "kind": "gate",
        "pass": True,
        "commit": commit,
        "chip": "M5 Ultra",
        "when": now.isoformat(timespec="seconds"),
        "duration_s": 180,
        "tiers": ["static", "gpu", "cpu", "cpu-3.11"],
        "metallib_loads": True,
        "mlx": {"version": gate.MLX_PIN},
    }
    blob.update(extra)
    return blob


def test_pins_match_pyproject_and_cmake():
    mlx_v, nb_v = gate.read_pins(ROOT)
    assert mlx_v == gate.MLX_PIN
    assert nb_v == gate.NANOBIND_PIN
    cmake = (ROOT / "CMakeLists.txt").read_text()
    m = re.search(r'set\(KQ_NANOBIND_PIN\s+"([^"]+)"\)', cmake)
    assert m and m.group(1) == gate.NANOBIND_PIN


def test_decide_pending_pass_fail_and_missing_tiers(tmp_path):
    repo, head, tree = _init_repo(tmp_path)
    assert gate.decide(head, cwd=repo)["state"] == "pending"

    # Missing cpu-3.11 tier stays pending.
    gate.record(
        _pass_blob(head, tiers=["static", "gpu", "cpu"]),
        tree,
        cwd=repo,
    )
    dec = gate.decide(head, cwd=repo)
    assert dec["state"] == "pending"
    assert "cpu-3.11" in dec["description"]

    # Newer passing result with all tiers passes.
    later = datetime.now(UTC) + timedelta(seconds=5)
    gate.record(_pass_blob(head, when=later), tree, cwd=repo)
    assert gate.decide(head, cwd=repo)["state"] == "success"

    # Newer failure flips to failure.
    even_later = later + timedelta(seconds=5)
    gate.record(_pass_blob(head, when=even_later, **{"pass": False}), tree, cwd=repo)
    assert gate.decide(head, cwd=repo)["state"] == "failure"


def test_decide_docs_only_inheritance_and_metallib_guard(tmp_path):
    repo, base, base_tree = _init_repo(tmp_path)
    # A pass without metallib_loads=True does not qualify for code.
    gate.record(_pass_blob(base, metallib_loads=False), base_tree, cwd=repo)
    assert gate.decide(base, cwd=repo)["state"] == "pending"

    later = datetime.now(UTC) + timedelta(seconds=5)
    gate.record(_pass_blob(base, when=later), base_tree, cwd=repo)
    assert gate.decide(base, cwd=repo)["state"] == "success"

    # Docs-only commit inherits the passing gate.
    (repo / "README.md").write_text("updated docs\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "docs: update readme")
    docs_head = _git(repo, "rev-parse", "HEAD")
    dec = gate.decide(docs_head, base, cwd=repo)
    assert dec["state"] == "success"
    assert dec["inherits"] == base

    # Code commit cannot inherit.
    (repo / "mlx_kquant" / "mod.py").write_text("x = 1\n")
    _git(repo, "add", "mlx_kquant/mod.py")
    _git(repo, "commit", "-m", "feat: code")
    code_head = _git(repo, "rev-parse", "HEAD")
    assert gate.decide(code_head, base, cwd=repo)["state"] == "pending"


def test_verify_wheels_checks_manifest_sha_and_sizes(tmp_path):
    repo, head, tree = _init_repo(tmp_path, version="0.6.3")
    gate.record(_pass_blob(head), tree, cwd=repo)
    _git(repo, "tag", "v0.6.3")

    dist = tmp_path / "dist"
    dist.mkdir()
    artifacts = {}
    for name in gate.expected_artifact_names("0.6.3"):
        data = f"fake payload for {name}\n".encode()
        (dist / name).write_bytes(data)
        artifacts[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    manifest = {
        "kind": "wheels",
        "version": "0.6.3",
        "commit": head,
        "tree": tree,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "artifacts": artifacts,
    }
    gate.record(manifest, tree, cwd=repo, prefix="wheels-")
    # Wheel manifest must not confuse test gate decide().
    assert gate.decide("v0.6.3", cwd=repo)["state"] == "success"

    verified = gate.verify_wheels("v0.6.3", dist, cwd=repo)
    assert sorted(verified["artifacts"]) == gate.expected_artifact_names("0.6.3")

    # Unknown tag fails loudly instead of falling back to HEAD.
    with pytest.raises(SystemExit, match="is not a commit or tag"):
        gate.verify_wheels("v9.9.9", dist, cwd=repo)

    # Tampering with one byte fails verification.
    first = dist / gate.expected_artifact_names("0.6.3")[0]
    first.write_bytes(first.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        gate.verify_wheels("v0.6.3", dist, cwd=repo)


def test_metallib_cache_key_tracks_recursive_mlx_headers(tmp_path):
    src = tmp_path / "src"
    (src / "metal").mkdir(parents=True)
    (src / "CMakeLists.txt").write_text("# cmake\n")
    (src / "metal" / "a.metal").write_text("// a\n")
    mlx_dir = tmp_path / "site-packages" / "mlx"
    sub_hdr = (
        mlx_dir
        / "include"
        / "mlx"
        / "backend"
        / "metal"
        / "kernels"
        / "steel"
        / "gemm"
        / "params.h"
    )
    sub_hdr.parent.mkdir(parents=True)
    (mlx_dir / "include" / "mlx" / "version.h").write_text("#define MLX 1\n")
    sub_hdr.write_text("// v1\n")

    k1 = gate.metallib_cache_key(src, mlx_dir, mlx_pin="0.32.5")
    sub_hdr.write_text("// v2\n")
    k2 = gate.metallib_cache_key(src, mlx_dir, mlx_pin="0.32.5")
    assert k1 != k2


def test_parse_otool_and_audit_rejects_homebrew_and_libmlx(tmp_path, monkeypatch):
    deps = build_wheels._parse_otool_deps(
        "libmlx_kquant_ext.dylib:\n"
        "\t@rpath/libmlx_kquant_ext.dylib (compatibility version 0.0.0)\n"
        "\t@rpath/libmlx.dylib (compatibility version 0.0.0)\n"
        "\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
        "\t/opt/homebrew/opt/foo/lib/libfoo.dylib (compatibility version 1.0.0)\n",
        "libmlx_kquant_ext.dylib",
    )
    assert "/opt/homebrew/opt/foo/lib/libfoo.dylib" in deps
    assert "@rpath/libmlx.dylib" in deps

    bad_whl = tmp_path / "mlx_kquant-0.6.2-cp312-cp312-macosx_26_0_arm64.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("mlx_kquant/_ext.cpython-312-darwin.so", b"fake")
        zf.writestr("mlx_kquant/libmlx.dylib", b"forbidden")

    class _FakeRun:
        def __init__(self, stdout: str):
            self.stdout = stdout

    def fake_run(cmd, *a, **k):
        if "-L" in cmd:
            return _FakeRun(
                "_ext.so:\n"
                "\t@loader_path/libmlx_kquant_ext.dylib (compatibility version 0.0.0)\n"
                "\t@rpath/libstray.dylib (compatibility version 1.0.0)\n"
                "\t/opt/homebrew/lib/libomp.dylib (compatibility version 5.0.0)\n"
                "\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal "
                "(compatibility version 1.0.0)\n"
            )
        return _FakeRun(
            "Load command 12\n"
            "          cmd LC_RPATH\n"
            "      cmdsize 48\n"
            "         path /opt/homebrew/lib (offset 12)\n"
        )

    monkeypatch.setattr(build_wheels.subprocess, "run", fake_run)
    errs = build_wheels.audit_wheel_dylibs(bad_whl)
    assert any("libmlx.dylib" in e for e in errs)
    assert any("/opt/homebrew/lib/libomp.dylib" in e for e in errs)
    assert any("libstray.dylib" in e for e in errs)
    assert any("LC_RPATH /opt/homebrew/lib" in e for e in errs)

    # Wrong deployment platform tag (26_2 instead of 26_0) is also rejected.
    wrong_tag = tmp_path / "mlx_kquant-0.6.2-cp312-cp312-macosx_26_2_arm64.whl"
    with zipfile.ZipFile(wrong_tag, "w") as zf:
        zf.writestr("mlx_kquant/_ext.cpython-312-darwin.so", b"fake")
    errs_tag = build_wheels.audit_wheel_dylibs(wrong_tag)
    assert any("macosx_26_0_arm64.whl" in e for e in errs_tag)


def test_compare_wheel_sets_detects_missing_files(tmp_path):
    da, db = tmp_path / "a", tmp_path / "b"
    da.mkdir()
    db.mkdir()
    name = "mlx_kquant-0.6.2-cp312-cp312-macosx_26_0_arm64.whl"
    with zipfile.ZipFile(da / name, "w") as zf:
        zf.writestr("mlx_kquant/__init__.py", b"")
        zf.writestr("mlx_kquant-0.6.2.dist-info/RECORD", b"a")
    with zipfile.ZipFile(db / name, "w") as zf:
        zf.writestr("mlx_kquant/__init__.py", b"")
        zf.writestr("mlx_kquant-0.6.2.dist-info/RECORD", b"b")
    assert build_wheels.compare_wheel_sets(da, db) == []

    with zipfile.ZipFile(db / name, "a") as zf:
        zf.writestr("mlx_kquant/extra.py", b"")
    diffs = build_wheels.compare_wheel_sets(da, db)
    assert len(diffs) == 1 and "extra.py" in diffs[0]

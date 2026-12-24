#!/usr/bin/env python3
"""Run the local test gate on this Mac and share its result through git.

  python scripts/gate.py setup          # once per clone: push and fetch results
  python scripts/gate.py run            # test HEAD in clean uv venvs and record
  python scripts/gate.py run --full     # add Python 3.12 and 3.13 before release
  python scripts/gate.py status         # show gate results for HEAD
  python scripts/gate.py prune          # drop results older than four weeks
  python scripts/gate.py decide --head SHA [--base SHA]
  python scripts/gate.py verify-wheels --tag vX.Y.Z --dir dist

`run` builds clean uv venvs from a git archive of HEAD with pinned mlx and
nanobind wheels: Python 3.14 for static checks, the GPU suite, and the CPU
suite, and Python 3.11 for a second clean build and CPU suite. `run --full`
adds clean builds and CPU suites on Python 3.12 and 3.13. The compiled
metallib is cached by a hash of metal/, CMakeLists.txt, MLX headers and the
Metal compiler version so clean venvs on the same kernel tree build quickly.

A result is a JSON blob under refs/kq-gate-mine/<tree>/<run>, where <run> is
a random name so a ref never names a machine. After `setup`, a plain
`git push` publishes results on origin as refs/kq-gate/<tree>/<run>, and a
fetch pulls them down to refs/kq-gate/*.

Stdlib only, plus git.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINE = "refs/kq-gate-mine"
MIRROR = "refs/kq-gate"
PUSH = f"+{MINE}/*:{MIRROR}/*"
FETCH = f"+{MIRROR}/*:{MIRROR}/*"
WINDOW = timedelta(days=28)
DESCRIPTION_MAX = 140
DEFAULT_WORKERS = 8
MAX_WORKERS = 8
MLX_PIN = "0.32.5"
NANOBIND_PIN = "3.1.0"
RUFF_PIN = "0.15.16"
CLANG_FORMAT_PIN = "19.1.5"
UV_PIN = "0.9.17"
MACOS_DEPLOYMENT_TARGET = "26.2"
GATE_PYTHON = "3.14"
EXTRA_PYTHON = "3.11"
FULL_EXTRA_PYTHONS = ("3.11", "3.12", "3.13")
WHEEL_PYTHONS = ("3.11", "3.12", "3.13", "3.14")
MAX_WHEEL_MB = 95.0
PYPI_LIMIT_MB = 100.0
METALLIB_CACHE_KEEP = 4

CODE_TIERS = frozenset({"static", "gpu", "cpu", f"cpu-{EXTRA_PYTHON}"})
DOCS_TIERS = frozenset({"static"})

CPU_SUITE_FILES = (
    "tests/test_cpu_decode.py",
    "tests/test_cpu_neon.py",
    "tests/test_dequant.py",
    "tests/test_matmul.py",
    "tests/test_codecs.py",
    "tests/test_gather.py",
    "tests/test_nn.py",
    "tests/test_gguf.py",
    "tests/test_mxfp8.py",
    "tests/test_vjp.py",
    "tests/test_encode.py",
    "tests/test_loader.py",
    "tests/test_cli.py",
    "tests/test_lora_patch.py",
    "tests/test_fuse_cli.py",
)

CPU_ENV = {
    "KQUANT_FORCE_CPU": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "KQ_CPU_THREADS": "1",
}

_PRINT_LOCK = threading.Lock()
_CLEAN_ENV_DROP = frozenset(
    {
        "KQUANT_TEST_GGUF",
        "KQUANT_TEST_GGUF_DIR",
        "KQUANT_TEST_MODEL",
        "KQUANT_BIG_TESTS",
        "KQUANT_FORCE_CPU",
        "KQ_CPU_NEON",
        "KQ_DISABLE_NAX",
        "KQ_PROBE_KERNELS",
        "MLX_ENABLE_TF32",
        "MLX_DISABLE_COMPILE",
        "MLX_METAL_DEBUG",
        "_PYTHON_HOST_PLATFORM",
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CMAKE_ARGS",
        "UV_FIND_LINKS",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_OVERRIDE",
        "UV_CONSTRAINT",
    }
)

_PROBE_CODE = r"""
import importlib.metadata as md, json, sys
from pathlib import Path
import mlx.core as mx
import mlx_kquant as kq

prefix = Path(sys.prefix).resolve()
kq_file = Path(kq.__file__).resolve()
in_venv = kq_file.is_relative_to(prefix)
if not in_venv:
    raise SystemExit(f"mlx_kquant imported outside venv: {kq_file}")
print(json.dumps({
    "python": {"version": sys.version.split()[0], "path": sys.executable},
    "mlx": {"version": md.version("mlx"), "path": mx.__file__},
    "nanobind": {"version": md.version("nanobind")},
    "mlx_kquant": {
        "version": kq.__version__,
        "path": str(kq_file),
        "metallib_loads": bool(kq.metallib_loads()),
    },
}))
"""


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def git(
    *args: str,
    cwd: Path | str | None = None,
    check: bool = True,
    stdin: str | None = None,
) -> str:
    p = subprocess.run(
        ["git", *args],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
        input=stdin,
    )
    if check and p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout.strip() if p.returncode == 0 else ""


def chip() -> str:
    brand = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
    ).stdout
    return brand.strip().removeprefix("Apple ") or platform.machine()


def _memory_gib() -> int:
    if sys.platform == "darwin":
        out = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if out.isdigit():
            return int(out) // (1024**3)
    return 16


def tree_of(rev: str, cwd=None) -> str | None:
    out = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{tree}}"],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() or None


def _sanitize_home(text: str) -> str:
    home = str(Path.home())
    if len(home) <= 1:
        return text
    return re.sub(re.escape(home) + r"(?![A-Za-z0-9._-])", "~", text)


def _when(result: dict) -> datetime:
    try:
        return datetime.fromisoformat(result["when"])
    except (KeyError, TypeError, ValueError):
        return datetime.min.replace(tzinfo=UTC)


def is_docs_path(path: str) -> bool:
    p = path.lstrip("/")
    if p.startswith("docs/") or p.endswith(".md"):
        return True
    return p in ("LICENSE", ".gitignore")


def is_docs_only(paths: list[str] | None) -> bool:
    return bool(paths) and all(is_docs_path(p) for p in paths)


def package_version(root: Path | None = None) -> str:
    root = root or ROOT
    text = (root / "mlx_kquant" / "_version.py").read_text()
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not m:
        raise SystemExit("could not parse __version__ from mlx_kquant/_version.py")
    return m.group(1)


def read_pins(root: Path | None = None) -> tuple[str, str]:
    """Read pinned (mlx, nanobind) versions from pyproject.toml."""
    root = root or ROOT
    data = tomllib.loads((root / "pyproject.toml").read_text())
    reqs = list(data.get("build-system", {}).get("requires", []))
    mlx_v = nb_v = ""
    for item in reqs:
        m = re.match(r"^mlx==([0-9A-Za-z._-]+)$", item.strip())
        if m:
            mlx_v = m.group(1)
        m = re.match(r"^nanobind==([0-9A-Za-z._-]+)$", item.strip())
        if m:
            nb_v = m.group(1)
    return mlx_v or MLX_PIN, nb_v or NANOBIND_PIN


def _all_blobs(cwd=None, namespaces=(MINE, MIRROR)) -> dict[tuple[str, str], dict]:
    listing = git(
        "for-each-ref",
        "--format=%(refname) %(objectname) %(objecttype)",
        *[f"{n}/" for n in namespaces],
        cwd=cwd,
    )
    found: dict[tuple[str, str], dict] = {}
    for line in listing.splitlines():
        ref, sha, kind = line.split()
        parts = ref.split("/")
        if kind != "blob" or len(parts) != 4:
            continue
        try:
            result = json.loads(git("cat-file", "blob", sha, cwd=cwd))
        except ValueError:
            continue
        key = (parts[2], parts[3])
        result["ref"] = ref
        if key not in found or _when(result) > _when(found[key]):
            found[key] = result
    return found


def results(cwd=None, namespaces=(MINE, MIRROR)) -> dict[tuple[str, str], dict]:
    """Every readable test-gate result (excluding wheel manifests)."""
    return {
        k: r
        for k, r in _all_blobs(cwd, namespaces).items()
        if r.get("kind", "gate") == "gate"
    }


def wheel_manifests(cwd=None, namespaces=(MINE, MIRROR)) -> dict[tuple[str, str], dict]:
    """Every readable wheel-manifest blob, keyed by (tree, run)."""
    return {
        k: r
        for k, r in _all_blobs(cwd, namespaces).items()
        if r.get("kind") == "wheels"
    }


def _fresh(found: dict, now: datetime) -> dict:
    return {k: r for k, r in found.items() if now - _when(r) <= WINDOW}


def _duration(result: dict) -> str:
    return f"{round(result.get('duration_s', 0) / 60)}m"


def _missing_tiers(result: dict, *, docs_change: bool) -> list[str]:
    tiers = set(result.get("tiers") or ())
    if CODE_TIERS <= tiers:
        return []
    if docs_change and DOCS_TIERS <= tiers:
        return []
    need = DOCS_TIERS if docs_change else CODE_TIERS
    return sorted(need - tiers)


def _qualifies(result: dict, *, docs_change: bool) -> bool:
    if not result.get("pass"):
        return False
    if not docs_change and result.get("metallib_loads") is not True:
        return False
    return not _missing_tiers(result, docs_change=docs_change)


def _decide_one(
    head_tree: str,
    own: list[dict],
    passing: list[tuple[str, dict]],
    docs_change: bool,
    cwd,
) -> dict:
    if own:
        newest = max(own, key=_when)
        if not newest.get("pass"):
            return {"state": "failure", "description": "failed"}
        if not docs_change and newest.get("metallib_loads") is not True:
            return {
                "state": "pending",
                "description": "metallib did not load; rerun on Apple Silicon",
            }
        missing = _missing_tiers(newest, docs_change=docs_change)
        if missing:
            return {
                "state": "pending",
                "description": f"missing tiers: {', '.join(missing)}",
            }
        return {"state": "success", "description": f"passed in {_duration(newest)}"}
    for tree, r in sorted(passing, key=lambda tr: _when(tr[1]), reverse=True):
        diff = subprocess.run(
            ["git", "diff-tree", "-r", "--name-only", "--no-renames", tree, head_tree],
            cwd=cwd or ROOT,
            capture_output=True,
            text=True,
        )
        if diff.returncode != 0:
            continue
        paths = diff.stdout.split()
        if paths and all(is_docs_path(p) for p in paths):
            commit = r.get("commit", tree)
            return {
                "state": "success",
                "description": f"inherited from {commit[:10]}, docs-only delta",
                "inherits": commit,
            }
    return {"state": "pending", "description": "no gate result for this tree"}


def changed_files(base: str, head: str, cwd=None) -> list[str]:
    out = git("diff", "--name-only", f"{base}...{head}", cwd=cwd, check=False)
    return [ln for ln in out.splitlines() if ln]


def decide(
    head: str,
    base: str = "",
    cwd=None,
    now: datetime | None = None,
) -> dict:
    """The gate/gpu status for ``head``."""
    now = now or datetime.now(UTC)
    head_tree = tree_of(head, cwd)
    if head_tree is None:
        raise SystemExit(f"{head} is not a commit here")
    found = _fresh(results(cwd), now)
    paths = changed_files(base, head, cwd=cwd) if base else None
    docs_change = is_docs_only(paths)
    own = [r for (tree, _), r in found.items() if tree == head_tree]
    passing = [
        (tree, r)
        for (tree, _), r in found.items()
        if tree != head_tree and _qualifies(r, docs_change=docs_change)
    ]
    status = _decide_one(head_tree, own, passing, docs_change, cwd)
    status["description"] = status["description"][:DESCRIPTION_MAX]
    return {"context": "gate/gpu", **status}


def record(result: dict, tree: str, cwd=None, prefix: str = "") -> str:
    blob = git(
        "hash-object",
        "-w",
        "--stdin",
        stdin=json.dumps(result, indent=1) + "\n",
        cwd=cwd,
    )
    run_id = f"{prefix}{secrets.token_hex(6)}"
    ref = f"{MINE}/{tree}/{run_id}"
    git("update-ref", ref, blob, cwd=cwd)
    return ref


def prune_local(
    now: datetime | None = None,
    namespaces=(MINE, MIRROR),
    cwd=None,
) -> list[str]:
    now = now or datetime.now(UTC)
    old = [
        r["ref"]
        for r in _all_blobs(cwd, namespaces).values()
        if now - _when(r) > WINDOW
    ]
    for ref in old:
        git("update-ref", "-d", ref, cwd=cwd)
    return old


def _config_values(key: str, cwd=None) -> list[str]:
    return git("config", "--get-all", key, cwd=cwd, check=False).splitlines()


def setup(a) -> int:
    wanted = [
        ("remote.origin.push", "HEAD"),
        ("remote.origin.push", PUSH),
        ("remote.origin.fetch", FETCH),
    ]
    for key, value in wanted:
        if value in _config_values(key):
            print(f"{key} {value}: already set")
        else:
            git("config", "--add", key, value)
            print(f"{key} {value}: added")
    print(
        "A plain `git push` now pushes the current branch and this Mac's gate results."
    )
    return 0


def _state_dir() -> Path:
    return (
        Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "kq-gate"
    )


def _uv_bin() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit(
            f"uv is not on PATH. Install uv {UV_PIN} (for example: brew install uv) "
            "so gate.py can build clean test venvs."
        )
    return uv


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _CLEAN_ENV_DROP}


def _extract_archive(rev: str, dest: Path, cwd: Path | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "archive", "--format=tar", rev],
        cwd=cwd or ROOT,
        capture_output=True,
        check=True,
    )
    import io

    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        tf.extractall(dest, filter="data")


def _metal_compiler_version() -> str:
    if not shutil.which("xcrun"):
        return "no-xcrun"
    metal = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        text=True,
    )
    sdk = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--show-sdk-build-version"],
        capture_output=True,
        text=True,
    )
    return "\n".join([metal.stdout.strip(), metal.stderr.strip(), sdk.stdout.strip()])


def metallib_cache_key(
    src_dir: Path,
    mlx_cmake_dir: Path,
    *,
    mlx_pin: str,
    probe: bool = False,
) -> str:
    """Content hash for mlx_kquant.metallib across clean venvs and wheels."""
    h = hashlib.sha256()
    h.update(f"mlx={mlx_pin}\nprobe={int(probe)}\n".encode())
    h.update(f"target={MACOS_DEPLOYMENT_TARGET}\n".encode())
    h.update(_metal_compiler_version().encode())
    cmake_file = src_dir / "CMakeLists.txt"
    if cmake_file.is_file():
        h.update(b"CMakeLists.txt\0")
        h.update(cmake_file.read_bytes())
    metal_dir = src_dir / "metal"
    if metal_dir.is_dir():
        for p in sorted(metal_dir.rglob("*")):
            if p.is_file():
                h.update(p.relative_to(src_dir).as_posix().encode() + b"\0")
                h.update(p.read_bytes())
    mlx_inc = mlx_cmake_dir / "include"
    if mlx_inc.is_dir():
        kernels_dir = mlx_inc / "mlx" / "backend" / "metal" / "kernels"
        hdrs = sorted(
            [p for p in [mlx_inc / "mlx" / "version.h"] if p.is_file()]
            + (list(kernels_dir.rglob("*.h")) if kernels_dir.is_dir() else [])
        )
        for p in hdrs:
            h.update(p.relative_to(mlx_inc).as_posix().encode() + b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()[:24]


def _prune_metallib_cache(cache_dir: Path, keep: int = METALLIB_CACHE_KEEP) -> None:
    if not cache_dir.is_dir():
        return
    files = sorted(
        cache_dir.glob("*.metallib"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in files[keep:]:
        old.unlink(missing_ok=True)


def _create_venv_and_build(
    py_version: str,
    venv_dir: Path,
    src_dir: Path,
    log: Path,
    *,
    metallib_cache: Path,
    mlx_pin: str,
    nanobind_pin: str,
    include_lint: bool = False,
) -> tuple[Path, dict]:
    uv = _uv_bin()
    env = _clean_env()
    if sys.platform == "darwin":
        env["MACOSX_DEPLOYMENT_TARGET"] = MACOS_DEPLOYMENT_TARGET
    env["KQ_PROBE_KERNELS"] = "OFF"
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    py = venv_dir / "bin" / "python"

    base_pkgs = [
        "setuptools>=77",
        "wheel",
        "cmake>=3.27",
        f"mlx=={mlx_pin}",
        f"nanobind=={nanobind_pin}",
        "gguf",
        "numpy",
        "pytest",
        "pytest-xdist",
        "mlx-lm>=0.27",
        "transformers!=5.13.0",
    ]
    if include_lint:
        base_pkgs.extend([f"ruff=={RUFF_PIN}", f"clang-format=={CLANG_FORMAT_PIN}"])

    with open(log, "w") as f:
        for cmd in (
            [uv, "venv", str(venv_dir), "--python", py_version],
            [
                uv,
                "pip",
                "install",
                "--python",
                str(py),
                "--only-binary",
                "mlx",
                *base_pkgs,
            ],
        ):
            f.write("+ " + " ".join(cmd) + "\n")
            f.flush()
            rc = subprocess.run(
                cmd, cwd=src_dir, env=env, stdout=f, stderr=subprocess.STDOUT
            ).returncode
            if rc != 0:
                raise SystemExit(
                    f"venv setup for Python {py_version} failed (exit {rc}); see {log}"
                )

        mlx_cmake = subprocess.run(
            [str(py), "-m", "mlx", "--cmake-dir"],
            cwd=venv_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        key = metallib_cache_key(src_dir, Path(mlx_cmake), mlx_pin=mlx_pin, probe=False)
        metallib_cache.mkdir(parents=True, exist_ok=True)
        cached_lib = metallib_cache / f"{key}.metallib"
        build_env = dict(env)
        if cached_lib.is_file():
            build_env["CMAKE_ARGS"] = f"-DKQ_PREBUILT_METALLIB={cached_lib}"
            f.write(f"# reusing cached metallib {cached_lib.name}\n")
        else:
            f.write(f"# building metallib for cache key {key}\n")
        f.flush()

        install_cmd = [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "--no-build-isolation",
            "--no-deps",
            str(src_dir),
        ]
        f.write("+ " + " ".join(install_cmd) + "\n")
        f.flush()
        rc = subprocess.run(
            install_cmd,
            cwd=src_dir,
            env=build_env,
            stdout=f,
            stderr=subprocess.STDOUT,
        ).returncode
        if rc != 0:
            raise SystemExit(
                f"mlx-kquant build for Python {py_version} failed "
                f"(exit {rc}); see {log}"
            )

    probe = _probe_env(py, cwd=venv_dir)
    built_lib = (
        Path(probe["mlx_kquant"]["path"]).expanduser().parent / "mlx_kquant.metallib"
    )
    if not cached_lib.is_file() and built_lib.is_file():
        tmp_dst = metallib_cache / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        shutil.copy2(built_lib, tmp_dst)
        os.replace(tmp_dst, cached_lib)
        _prune_metallib_cache(metallib_cache)
    return py, probe


def _probe_env(py: Path, *, cwd: Path) -> dict:
    proc = subprocess.run(
        [str(py), "-c", _PROBE_CODE],
        cwd=cwd,
        env=_clean_env(),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"environment probe failed for {py}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    for key in ("python", "mlx", "mlx_kquant"):
        if isinstance(info.get(key), dict) and isinstance(info[key].get("path"), str):
            info[key]["path"] = _sanitize_home(info[key]["path"])
    return info


def _verify_fixture_checksums(src_dir: Path) -> tuple[bool, str]:
    manifest = src_dir / "tests" / "fixtures" / "SHA256SUMS"
    if not manifest.is_file():
        return False, f"missing {manifest}"
    lines = [
        ln.strip()
        for ln in manifest.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    checked = 0
    for ln in lines:
        parts = ln.split()
        if len(parts) < 2:
            return False, f"malformed SHA256SUMS line: {ln}"
        want, rel = parts[0], parts[-1].lstrip("*")
        target = src_dir / rel
        if not target.is_file():
            return False, f"missing fixture {rel}"
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != want:
            return False, f"checksum mismatch for {rel}: got {got}, want {want}"
        checked += 1
    return True, f"SHA256SUMS ok ({checked} files)"


def _clang_format_files(src_dir: Path) -> list[str]:
    files: list[str] = []
    if (src_dir / "bindings.cpp").is_file():
        files.append("bindings.cpp")
    for pat in (
        "src/*.cpp",
        "src/*.h",
        "metal/*.metal",
        "metal/mlx/backend/metal/kernels/*.h",
    ):
        files.extend(
            p.relative_to(src_dir).as_posix() for p in sorted(src_dir.glob(pat))
        )
    return files


def _run_static(
    py: Path, src_dir: Path, log: Path, *, check_wheel_size: bool = True
) -> tuple[int, float, float | None]:
    bin_dir = py.parent
    env = _clean_env()
    env["PYTHONSAFEPATH"] = "1"
    start = time.monotonic()
    wheel_mb: float | None = None

    cmds: list[tuple[str, list[str]]] = [
        ("ruff check", [str(bin_dir / "ruff"), "check", "."]),
        ("ruff format", [str(bin_dir / "ruff"), "format", "--check", "."]),
        (
            "clang-format",
            [
                str(bin_dir / "clang-format"),
                "--dry-run",
                "--Werror",
                *_clang_format_files(src_dir),
            ],
        ),
        (
            "check-codecs",
            [str(py), str(src_dir / "scripts" / "check-codecs.py"), "--check"],
        ),
    ]
    if check_wheel_size:
        cmds.append(
            (
                "check-wheel-size",
                [str(py), str(src_dir / "scripts" / "check-wheel-size.py"), "--check"],
            )
        )

    rc = 0
    with open(log, "w") as f:
        for label, cmd in cmds:
            f.write(f"=== {label} ===\n+ " + " ".join(cmd) + "\n")
            f.flush()
            proc = subprocess.run(
                cmd,
                cwd=src_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            f.write(proc.stdout)
            f.write(proc.stderr)
            f.write(f"exit {proc.returncode}\n")
            if label == "check-wheel-size":
                m = re.search(r"wheel estimate ([0-9.]+) MB", proc.stdout)
                if m:
                    wheel_mb = float(m.group(1))
            if proc.returncode != 0:
                rc = proc.returncode
                break
        if rc == 0:
            ok, msg = _verify_fixture_checksums(src_dir)
            f.write(f"=== fixtures ===\n{msg}\n")
            if not ok:
                rc = 1
        f.write(f"exit {rc}\n")
    return rc, time.monotonic() - start, wheel_mb


def _junit_counts(junit: Path) -> dict[str, int] | None:
    if not junit.exists():
        return None
    try:
        root = ET.parse(junit)
    except ET.ParseError:
        return None
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for case in root.iter("testcase"):
        tags = {child.tag for child in case}
        if "error" in tags:
            counts["errors"] += 1
        elif "failure" in tags:
            counts["failed"] += 1
        elif "skipped" in tags:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    return counts


def _summary_lines(log: Path) -> list[str]:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    keep = [ln for ln in lines if ln.startswith(("FAILED", "ERROR"))][:20]
    tail = [ln for ln in lines[-3:] if ln.strip()]
    return [_sanitize_home(ln) for ln in keep + tail]


def _format_counts(counts: dict[str, int] | None) -> str:
    if not counts:
        return ""
    return (
        f" ({counts['passed']} passed, "
        f"{counts['failed'] + counts['errors']} failed, "
        f"{counts['skipped']} skipped)"
    )


def _run_pytest_tier(
    tier: str,
    py: Path,
    src_dir: Path,
    venv_dir: Path,
    workers: int,
    log: Path,
) -> tuple[int, float, dict[str, int] | None]:
    env = _clean_env()
    # Keep src_dir off sys.path so tests always import the installed wheel/pkg
    # in venv_dir, while tests/ helpers (qmm_probe) stay importable.
    env["PYTHONPATH"] = str(src_dir / "tests")
    junit = log.with_suffix(".xml")
    cache_dir = log.with_name(f"{log.stem}-cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    if tier == "gpu":
        targets = [str(src_dir / "tests")]
    elif tier == "cpu":
        env.update(CPU_ENV)
        targets = [str(src_dir / "tests")]
    else:
        env.update(CPU_ENV)
        targets = [
            str(src_dir / rel) for rel in CPU_SUITE_FILES if (src_dir / rel).is_file()
        ]

    cmd = [
        str(py),
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-rfE",
        "-c",
        str(src_dir / "pyproject.toml"),
        "-o",
        f"cache_dir={cache_dir}",
        "-n",
        str(workers),
        "--dist",
        "loadgroup",
        f"--junitxml={junit}",
        *targets,
    ]
    start = time.monotonic()
    with open(log, "w") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(
            cmd,
            cwd=venv_dir,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        ).returncode
        f.write(f"exit {rc}\n")
    return rc, time.monotonic() - start, _junit_counts(junit)


def _changed_since_main() -> list[str] | None:
    base = git("merge-base", "HEAD", "origin/main", check=False) or git(
        "merge-base", "HEAD", "main", check=False
    )
    return changed_files(base, "HEAD") if base else None


def _default_workers(requested: int | None) -> int:
    if requested is not None:
        return max(1, requested)
    cpus = os.cpu_count() or DEFAULT_WORKERS
    mem = _memory_gib()
    return max(1, min(MAX_WORKERS, cpus // 2, mem // 4))


def run(a) -> int:
    if git("status", "--porcelain"):
        raise SystemExit("the tree has uncommitted changes; commit or stash them first")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    mlx_pin, nb_pin = read_pins()
    docs_only = not a.full and is_docs_only(_changed_since_main())
    workers = _default_workers(a.workers)
    extra_pys = list(FULL_EXTRA_PYTHONS) if a.full else [EXTRA_PYTHON]

    state = _state_dir()
    logs = state / "logs"
    venvs_dir = state / "venvs"
    metallib_cache = state / "metallib"
    logs.mkdir(parents=True, exist_ok=True)
    venvs_dir.mkdir(parents=True, exist_ok=True)
    metallib_cache.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    done_by_tier: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="kq-gate-", dir=venvs_dir) as tmp:
        tmp_path = Path(tmp)
        src314 = tmp_path / "src-314"
        _extract_archive(head, src314)

        vlog314 = logs / f"{tree[:12]}-venv-{GATE_PYTHON}.log"
        _log(f"venv {GATE_PYTHON}: log {vlog314}")
        t0 = time.monotonic()
        py314, probe314 = _create_venv_and_build(
            GATE_PYTHON,
            tmp_path / f"py{GATE_PYTHON}",
            src314,
            vlog314,
            metallib_cache=metallib_cache,
            mlx_pin=mlx_pin,
            nanobind_pin=nb_pin,
            include_lint=True,
        )
        _log(f"venv {GATE_PYTHON}: ready in {time.monotonic() - t0:.1f}s")
        _log(f"python {probe314['python']['version']}: {probe314['python']['path']}")
        _log(f"mlx {probe314['mlx']['version']}: {probe314['mlx']['path']}")
        _log(
            f"mlx-kquant {probe314['mlx_kquant']['version']} "
            f"(metallib={probe314['mlx_kquant']['metallib_loads']}): "
            f"{probe314['mlx_kquant']['path']}"
        )

        slog = logs / f"{tree[:12]}-static.log"
        _log(f"static: log {slog}")
        scode, stook, wheel_mb = _run_static(py314, src314, slog)
        _log(f"static: exit {scode} in {stook:.1f}s")
        done_by_tier["static"] = {
            "tier": "static",
            "exit": scode,
            "duration_s": round(stook),
            "log": str(slog),
            "summary": _summary_lines(slog),
            "counts": None,
        }
        if scode != 0:
            _log(slog.read_text(errors="replace"))
            _log("static checks failed; fix them before running test tiers.")
            return 1

        extra_probes: dict[str, dict] = {}
        tier_order = ["static"]

        if not docs_only:
            if not probe314["mlx_kquant"]["metallib_loads"]:
                raise SystemExit(
                    "mlx_kquant.metallib_loads() returned False on Python 3.14"
                )
            tier_order.extend(["gpu", "cpu"])

            def setup_extra(ver: str) -> tuple[str, Path, Path, Path, dict]:
                src_e = tmp_path / f"src-{ver}"
                _extract_archive(head, src_e)
                venv_e = tmp_path / f"py{ver}"
                vlog_e = logs / f"{tree[:12]}-venv-{ver}.log"
                _log(f"venv {ver}: log {vlog_e}")
                t_e = time.monotonic()
                py_e, probe_e = _create_venv_and_build(
                    ver,
                    venv_e,
                    src_e,
                    vlog_e,
                    metallib_cache=metallib_cache,
                    mlx_pin=mlx_pin,
                    nanobind_pin=nb_pin,
                    include_lint=False,
                )
                _log(f"venv {ver}: ready in {time.monotonic() - t_e:.1f}s")
                return ver, py_e, src_e, venv_e, probe_e

            # Build extra Python venvs (reusing the cached metallib) while GPU runs.
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(extra_pys)
            ) as ex:
                extra_futs = [ex.submit(setup_extra, v) for v in extra_pys]

                glog = logs / f"{tree[:12]}-gpu.log"
                _log(f"gpu: log {glog} (workers={workers})")
                gcode, gtook, gcounts = _run_pytest_tier(
                    "gpu", py314, src314, tmp_path / f"py{GATE_PYTHON}", workers, glog
                )
                done_by_tier["gpu"] = {
                    "tier": "gpu",
                    "exit": gcode,
                    "duration_s": round(gtook),
                    "log": str(glog),
                    "summary": _summary_lines(glog),
                    "counts": gcounts,
                }
                _log(
                    f"gpu: exit {gcode} in {gtook / 60:.1f} min"
                    f"{_format_counts(gcounts)}"
                )

                clog = logs / f"{tree[:12]}-cpu.log"
                _log(f"cpu: log {clog} (workers={workers})")
                ccode, ctook, ccounts = _run_pytest_tier(
                    "cpu", py314, src314, tmp_path / f"py{GATE_PYTHON}", workers, clog
                )
                done_by_tier["cpu"] = {
                    "tier": "cpu",
                    "exit": ccode,
                    "duration_s": round(ctook),
                    "log": str(clog),
                    "summary": _summary_lines(clog),
                    "counts": ccounts,
                }
                _log(
                    f"cpu: exit {ccode} in {ctook / 60:.1f} min"
                    f"{_format_counts(ccounts)}"
                )

                built_extras = [f.result() for f in extra_futs]

            for ver, py_e, src_e, venv_e, probe_e in built_extras:
                extra_probes[ver] = probe_e
                tier = f"cpu-{ver}"
                tier_order.append(tier)
                elog = logs / f"{tree[:12]}-{tier}.log"
                _log(f"{tier}: log {elog} (workers={workers})")
                # Verify runtime codec check on each extra Python version too.
                codec_rc = subprocess.run(
                    [str(py_e), str(src_e / "scripts" / "check-codecs.py"), "--check"],
                    cwd=src_e,
                    env={**_clean_env(), "PYTHONSAFEPATH": "1"},
                    capture_output=True,
                    text=True,
                ).returncode
                if codec_rc != 0 or not probe_e["mlx_kquant"]["metallib_loads"]:
                    ml = probe_e["mlx_kquant"]["metallib_loads"]
                    elog.write_text(f"check-codecs rc={codec_rc} metallib={ml}\n")
                    done_by_tier[tier] = {
                        "tier": tier,
                        "exit": 1,
                        "duration_s": 0,
                        "log": str(elog),
                        "summary": _summary_lines(elog),
                        "counts": None,
                    }
                    _log(f"{tier}: FAILED codec/metallib check")
                    continue
                ecode, etook, ecounts = _run_pytest_tier(
                    tier, py_e, src_e, venv_e, workers, elog
                )
                done_by_tier[tier] = {
                    "tier": tier,
                    "exit": ecode,
                    "duration_s": round(etook),
                    "log": str(elog),
                    "summary": _summary_lines(elog),
                    "counts": ecounts,
                }
                _log(
                    f"{tier}: exit {ecode} in {etook / 60:.1f} min"
                    f"{_format_counts(ecounts)}"
                )

        done = [done_by_tier[t] for t in tier_order]
        passed = all(t["exit"] == 0 for t in done)
        total = time.monotonic() - t_start
        prune_local(namespaces=(MINE,))
        result: dict = {
            "kind": "gate",
            "pass": passed,
            "commit": head,
            "chip": chip(),
            "when": datetime.now(UTC).isoformat(timespec="seconds"),
            "duration_s": round(total),
            "tiers": [t["tier"] for t in done],
            "tier_durations_s": {t["tier"]: t["duration_s"] for t in done},
            "python": probe314["python"],
            "mlx": probe314["mlx"],
            "nanobind": probe314["nanobind"],
            "mlx_kquant": probe314["mlx_kquant"],
            "metallib_loads": probe314["mlx_kquant"]["metallib_loads"],
            "wheel_estimate_mb": wheel_mb,
            "counts": {t["tier"]: t["counts"] for t in done if t["counts"] is not None},
            "log": [
                line
                for t in done
                for line in [f"{t['tier']}: exit {t['exit']}", *t["summary"]]
            ],
        }
        for ver, probe_e in extra_probes.items():
            result[f"python_{ver.replace('.', '')}"] = probe_e["python"]

        ref = record(result, tree)
        label = "passed" if passed else "failed"
        _log(f"{label} in {total / 60:.1f} min; recorded {ref}")
        _log("Push it with a plain `git push` (after `scripts/gate.py setup`).")
        return 0 if passed else 1


def expected_artifact_names(version: str) -> list[str]:
    names = [f"mlx_kquant-{version}.tar.gz"]
    for py in WHEEL_PYTHONS:
        tag = f"cp{py.replace('.', '')}"
        names.append(f"mlx_kquant-{version}-{tag}-{tag}-macosx_26_0_arm64.whl")
    return sorted(names)


def _version_at_rev(rev: str, cwd=None) -> str:
    text = git("show", f"{rev}:mlx_kquant/_version.py", cwd=cwd)
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not m:
        raise SystemExit(
            f"could not parse __version__ from {rev}:mlx_kquant/_version.py"
        )
    return m.group(1)


def verify_wheels(
    tag: str,
    dist_dir: Path,
    *,
    cwd=None,
    now: datetime | None = None,
    require_gate: bool = True,
) -> dict:
    """Verify release artifacts in ``dist_dir`` against the gated commit's refs."""
    version = tag.removeprefix("v")
    tree = tree_of(tag, cwd)
    if tree is None:
        raise SystemExit(f"{tag} is not a commit or tag here")
    pkg_ver = _version_at_rev(tag, cwd=cwd)
    if version != pkg_ver:
        raise SystemExit(
            f"tag {tag} ({version}) does not match {tag}:mlx_kquant/_version.py "
            f"({pkg_ver})"
        )
    if require_gate:
        gate = decide(tag, cwd=cwd, now=now)
        if gate["state"] != "success":
            raise SystemExit(
                f"commit {tag} has not passed gate/gpu: "
                f"{gate['state']} ({gate['description']})"
            )
    manifests = [
        r
        for (t, _), r in wheel_manifests(cwd=cwd).items()
        if t == tree and r.get("version") == version
    ]
    if not manifests:
        raise SystemExit(
            f"no recorded wheel SHA-256 manifest for tree {tree[:12]} "
            f"version {version}; run scripts/build-wheels.py and push refs/kq-gate/*"
        )
    newest = max(manifests, key=_when)
    recorded = newest.get("artifacts") or {}
    expected = expected_artifact_names(version)
    if sorted(recorded) != expected:
        raise SystemExit(
            f"recorded manifest files {sorted(recorded)} do not match "
            f"expected {expected}"
        )

    present = sorted(
        p.name
        for p in dist_dir.iterdir()
        if p.is_file() and p.name.endswith((".whl", ".tar.gz"))
    )
    if present != expected:
        raise SystemExit(
            f"dist directory {dist_dir} has {present}; expected exactly {expected}"
        )

    verified: dict[str, dict] = {}
    for name in expected:
        path = dist_dir / name
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        size = len(raw)
        rec = recorded[name]
        if sha != rec.get("sha256"):
            raise SystemExit(
                f"SHA-256 mismatch for {name}: got {sha}, recorded {rec.get('sha256')}"
            )
        if rec.get("bytes") is not None and size != rec["bytes"]:
            raise SystemExit(
                f"size mismatch for {name}: got {size} B, recorded {rec['bytes']} B"
            )
        if name.endswith(".whl") and size / 1e6 > MAX_WHEEL_MB:
            raise SystemExit(
                f"wheel {name} is {size / 1e6:.1f} MB "
                f"(limit {MAX_WHEEL_MB:.0f} MB, PyPI {PYPI_LIMIT_MB:.0f} MB)"
            )
        verified[name] = {"sha256": sha, "bytes": size}
    return {"version": version, "tree": tree, "artifacts": verified}


def status(a) -> int:
    if not a.offline:
        subprocess.run(
            ["git", "fetch", "--prune", "--quiet", "origin", FETCH], cwd=ROOT
        )
    head = git("rev-parse", a.sha)
    tree = git("rev-parse", f"{head}^{{tree}}")
    mirror = results(namespaces=(MIRROR,))
    own = [(key, r) for key, r in results().items() if key[0] == tree]
    for key, r in sorted(own, key=lambda kr: _when(kr[1])):
        where = "on origin" if key in mirror else "only on this Mac"
        mb = r.get("wheel_estimate_mb")
        mb_note = f", wheel {mb:.1f} MB" if isinstance(mb, (int, float)) else ""
        print(
            f"{'passed' if r.get('pass') else 'failed'} {r.get('when')} on "
            f"{r.get('chip', 'a Mac')} in {_duration(r)}, "
            f"{', '.join(r.get('tiers', []))}{mb_note}; {where}"
        )
    wheels = [r for (t, _), r in wheel_manifests().items() if t == tree]
    for w in sorted(wheels, key=_when):
        print(
            f"wheels {w.get('version')} recorded {w.get('when')} on "
            f"{w.get('chip', 'a Mac')} ({len(w.get('artifacts') or {})} artifacts)"
        )
    base = git("merge-base", head, "origin/main", check=False) or git(
        "merge-base", head, "main", check=False
    )
    gate = decide(head, base)
    if "inherits" in gate:
        print(
            f"inherits from {gate['inherits'][:10]}: "
            "a docs-only delta over a gated tree needs no run"
        )
    print(f"gate/gpu would be {gate['state']}: {gate['description']}")
    return 0


def prune(a) -> int:
    subprocess.run(["git", "fetch", "--prune", "--quiet", "origin", FETCH], cwd=ROOT)
    old_mirror = [
        r["ref"]
        for r in _all_blobs(namespaces=(MIRROR,)).values()
        if datetime.now(UTC) - _when(r) > WINDOW
    ]
    removed = prune_local()
    if old_mirror and not a.local:
        git("push", "origin", *[f":{ref}" for ref in old_mirror])
    print(
        f"removed {len(removed)} local result(s)"
        + ("" if a.local else f" and {len(old_mirror)} on origin")
    )
    return 0


def decide_cmd(a) -> int:
    print(json.dumps(decide(a.head, a.base), indent=1))
    return 0


def verify_wheels_cmd(a) -> int:
    res = verify_wheels(a.tag, Path(a.dir), require_gate=not a.skip_gate)
    print(json.dumps(res, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="configure git push and fetch refspecs for gate refs")
    r = sub.add_parser(
        "run", help="run static, GPU and CPU gate tiers in clean uv venvs"
    )
    r.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            f"pytest-xdist workers (default: up to {MAX_WORKERS}, "
            "sized from cores and RAM)"
        ),
    )
    r.add_argument(
        "--full",
        action="store_true",
        help="also build and run CPU checks on Python 3.12 and 3.13",
    )
    s = sub.add_parser("status", help="print recorded gate status for a commit")
    s.add_argument(
        "sha", nargs="?", default="HEAD", help="commit to inspect (default: HEAD)"
    )
    s.add_argument(
        "--offline", action="store_true", help="skip fetching refs from origin"
    )
    p = sub.add_parser("prune", help="delete gate refs older than 28 days")
    p.add_argument("--local", action="store_true", help="prune local refs only")
    d = sub.add_parser("decide", help="print gate/gpu status JSON for a commit")
    d.add_argument("--head", required=True, help="commit SHA to evaluate")
    d.add_argument("--base", default="", help="base commit SHA for docs-only detection")
    vw = sub.add_parser(
        "verify-wheels",
        help="verify release wheels and sdist against recorded SHA-256 sums",
    )
    vw.add_argument("--tag", required=True, help="release tag, e.g. v0.6.3")
    vw.add_argument(
        "--dir", required=True, help="directory containing downloaded release artifacts"
    )
    vw.add_argument(
        "--skip-gate",
        action="store_true",
        help="verify wheel SHA-256 manifest without requiring a passing test gate",
    )
    a = ap.parse_args(argv)
    return {
        "setup": setup,
        "run": run,
        "status": status,
        "prune": prune,
        "decide": decide_cmd,
        "verify-wheels": verify_wheels_cmd,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

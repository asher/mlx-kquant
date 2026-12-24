#!/usr/bin/env python3
"""Build, repair, audit and smoke-test mlx-kquant release wheels and sdist.

  python scripts/build-wheels.py --out dist/
  python scripts/build-wheels.py --out dist/ --compare-dir other-wheelhouse/

Builds the sdist and four macOS arm64 wheels (Python 3.11 to 3.14) from a
clean git archive of HEAD with MACOSX_DEPLOYMENT_TARGET=26.2,
_PYTHON_HOST_PLATFORM=macosx-26.0-arm64 and KQ_PROBE_KERNELS=OFF. Each wheel
is repaired with delocate-wheel, audited via otool -L so zero external
Homebrew, /usr/local or home-directory links leak in, verified <= 95 MB, and
smoke-tested in a fresh uv venv with only the pinned mlx wheel. Records all
five SHA-256 sums in dist/SHA256SUMS and under refs/kq-gate-mine/<tree>/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate  # noqa: E402

ROOT = gate.ROOT
HOST_PLATFORM = "macosx-26.0-arm64"
EXPECTED_WHEEL_SUFFIX = "-macosx_26_0_arm64.whl"
FORBIDDEN_WHEEL_BASENAMES = frozenset({"libmlx.dylib"})

_SMOKE_CODE = r"""
import sys
from pathlib import Path
import mlx.core as mx
import mlx_kquant as kq

want = sys.argv[1]
assert kq.__version__ == want, (kq.__version__, want)
kq_file = Path(kq.__file__).resolve()
assert kq_file.is_relative_to(Path(sys.prefix).resolve()), (
    f"imported outside venv: {kq_file}"
)
assert kq.metallib_loads() is True, "metallib_loads() returned False"
# Run one real GPU op on the default Metal device.
w = mx.random.normal((32, 32)).astype(mx.float16)
q, scales = kq.quantize(w, "q8_0")
out = kq.dequantize(q, scales, "q8_0", dtype=mx.float16)
mx.eval(out)
assert out.shape == (32, 32), out.shape
print(
    f"smoke ok: mlx-kquant {kq.__version__}, metallib=True, codecs={len(kq.codecs())}"
)
"""


def _parse_otool_deps(otool_output: str, binary_name: str) -> list[str]:
    """Extract linked dylib install names from `otool -L` output."""
    deps: list[str] = []
    lines = otool_output.splitlines()
    for idx, line in enumerate(lines[1:], start=1):
        s = line.strip()
        if not s:
            continue
        path = s.split(" (", 1)[0].strip()
        # First entry for a shared library is often its own install name (ID).
        if (
            idx == 1
            and Path(path).name == binary_name
            and path.startswith(("@rpath/", "@loader_path/", binary_name))
        ):
            continue
        deps.append(path)
    return deps


def _parse_otool_rpaths(otool_l_output: str) -> list[str]:
    """Extract LC_RPATH path strings from `otool -l` output."""
    rpaths: list[str] = []
    in_rpath = False
    for line in otool_l_output.splitlines():
        s = line.strip()
        if s.startswith("cmd "):
            in_rpath = s == "cmd LC_RPATH"
        elif in_rpath and s.startswith("path "):
            rpaths.append(s[5:].split(" (offset", 1)[0].strip())
    return rpaths


def audit_wheel_dylibs(whl_path: Path) -> list[str]:
    """Return a list of audit errors for ``whl_path`` (empty means clean)."""
    errors: list[str] = []
    if not whl_path.name.endswith(EXPECTED_WHEEL_SUFFIX):
        errors.append(f"{whl_path.name}: expected tag suffix {EXPECTED_WHEEL_SUFFIX}")
    size_mb = whl_path.stat().st_size / 1e6
    if size_mb > gate.MAX_WHEEL_MB:
        errors.append(
            f"{whl_path.name}: {size_mb:.1f} MB exceeds {gate.MAX_WHEEL_MB:.0f} MB "
            f"(PyPI limit {gate.PYPI_LIMIT_MB:.0f} MB)"
        )

    with tempfile.TemporaryDirectory(prefix="kq-audit-") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(whl_path) as zf:
            names = zf.namelist()
            for n in names:
                if Path(n).name in FORBIDDEN_WHEEL_BASENAMES:
                    errors.append(f"{whl_path.name}: bundles forbidden {n}")
            zf.extractall(tmp_path)

        binaries = sorted(
            p
            for p in tmp_path.rglob("*")
            if p.is_file() and p.suffix in (".so", ".dylib")
        )
        if not binaries:
            errors.append(f"{whl_path.name}: no .so or .dylib binaries found")
        allowed_rel_names = {"libmlx.dylib"} | {b.name for b in binaries}
        for b in binaries:
            rel_b = b.relative_to(tmp_path)
            proc = subprocess.run(
                ["otool", "-L", str(b)],
                capture_output=True,
                text=True,
                check=True,
            )
            deps = _parse_otool_deps(proc.stdout, b.name)
            for dep in deps:
                if dep.startswith(("/usr/lib/", "/System/Library/")):
                    continue
                if dep.startswith(("@loader_path/", "@rpath/")):
                    if Path(dep).name not in allowed_rel_names:
                        errors.append(
                            f"{whl_path.name} ({rel_b}): "
                            f"unbundled relative dylib link {dep}"
                        )
                    continue
                errors.append(f"{whl_path.name} ({rel_b}): disallowed dylib link {dep}")
            rproc = subprocess.run(
                ["otool", "-l", str(b)],
                capture_output=True,
                text=True,
                check=True,
            )
            for rp in _parse_otool_rpaths(rproc.stdout):
                if not rp.startswith(("@loader_path", "@executable_path")):
                    errors.append(
                        f"{whl_path.name} ({rel_b}): disallowed LC_RPATH {rp}"
                    )
    return errors


def compare_wheel_sets(dir_a: Path, dir_b: Path) -> list[str]:
    """Compare wheel filenames and internal non-dist-info file sets."""
    diffs: list[str] = []
    a_whls = {p.name: p for p in sorted(dir_a.glob("*.whl"))}
    b_whls = {p.name: p for p in sorted(dir_b.glob("*.whl"))}
    if set(a_whls) != set(b_whls):
        diffs.append(f"wheel names differ: {sorted(a_whls)} vs {sorted(b_whls)}")
        return diffs
    for name in sorted(a_whls):
        with zipfile.ZipFile(a_whls[name]) as za, zipfile.ZipFile(b_whls[name]) as zb:
            fa = {n for n in za.namelist() if ".dist-info/" not in n}
            fb = {n for n in zb.namelist() if ".dist-info/" not in n}
        if fa != fb:
            only_a = sorted(fa - fb)
            only_b = sorted(fb - fa)
            diffs.append(f"{name}: only in {dir_a}={only_a}, only in {dir_b}={only_b}")
    return diffs


def _smoke_test_wheel(
    py_version: str,
    whl_path: Path,
    src_dir: Path,
    tmp_path: Path,
    *,
    version: str,
    mlx_pin: str,
) -> None:
    uv = gate._uv_bin()
    env = gate._clean_env()
    smoke_venv = tmp_path / f"smoke-{py_version}"
    py = smoke_venv / "bin" / "python"
    subprocess.run(
        [uv, "venv", str(smoke_venv), "--python", py_version],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "--only-binary",
            "mlx",
            f"mlx=={mlx_pin}",
            str(whl_path),
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    proc = subprocess.run(
        [str(py), "-c", _SMOKE_CODE, version],
        cwd=smoke_venv,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"smoke test failed for {whl_path.name}:\n{proc.stdout}\n{proc.stderr}"
        )
    print(f"  [{py_version}] {proc.stdout.strip()}", flush=True)

    codec_proc = subprocess.run(
        [str(py), str(src_dir / "scripts" / "check-codecs.py"), "--check"],
        cwd=src_dir,
        env={**env, "PYTHONSAFEPATH": "1"},
        capture_output=True,
        text=True,
    )
    if codec_proc.returncode != 0:
        raise SystemExit(
            f"check-codecs failed for {whl_path.name}:\n"
            f"{codec_proc.stdout}\n{codec_proc.stderr}"
        )


def _build_one_wheel(
    py_version: str,
    src_dir: Path,
    raw_dir: Path,
    out_dir: Path,
    tmp_path: Path,
    *,
    metallib_cache: Path,
    mlx_pin: str,
    nanobind_pin: str,
) -> Path:
    uv = gate._uv_bin()
    env = gate._clean_env()
    env["MACOSX_DEPLOYMENT_TARGET"] = gate.MACOS_DEPLOYMENT_TARGET
    env["_PYTHON_HOST_PLATFORM"] = HOST_PLATFORM
    env["KQ_PROBE_KERNELS"] = "OFF"

    bvenv = tmp_path / f"build-{py_version}"
    py = bvenv / "bin" / "python"
    subprocess.run(
        [uv, "venv", str(bvenv), "--python", py_version],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "--only-binary",
            "mlx",
            "setuptools>=77",
            "wheel",
            "build",
            "cmake>=3.27",
            "delocate",
            f"mlx=={mlx_pin}",
            f"nanobind=={nanobind_pin}",
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    mlx_cmake = subprocess.run(
        [str(py), "-m", "mlx", "--cmake-dir"],
        cwd=bvenv,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    key = gate.metallib_cache_key(
        src_dir, Path(mlx_cmake), mlx_pin=mlx_pin, probe=False
    )
    metallib_cache.mkdir(parents=True, exist_ok=True)
    cached_lib = metallib_cache / f"{key}.metallib"
    if cached_lib.is_file():
        env["CMAKE_ARGS"] = f"-DKQ_PREBUILT_METALLIB={cached_lib}"
        print(f"  [{py_version}] reusing cached metallib {cached_lib.name}", flush=True)
    else:
        print(f"  [{py_version}] compiling metallib (cache key {key})", flush=True)

    py_src = tmp_path / f"src-{py_version}"
    shutil.copytree(src_dir, py_src)
    py_raw = raw_dir / py_version
    py_raw.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    subprocess.run(
        [str(py), "-m", "build", "--wheel", "--no-isolation", "--outdir", str(py_raw)],
        cwd=py_src,
        env=env,
        check=True,
    )
    built = list(py_raw.glob("*.whl"))
    if len(built) != 1:
        raise SystemExit(f"expected 1 raw wheel for Python {py_version}, got {built}")
    raw_whl = built[0]

    if not cached_lib.is_file():
        with zipfile.ZipFile(raw_whl) as zf:
            for member in zf.namelist():
                if member.endswith("mlx_kquant.metallib"):
                    tmp_dst = metallib_cache / f"{key}.{os.getpid()}.tmp"
                    tmp_dst.write_bytes(zf.read(member))
                    os.replace(tmp_dst, cached_lib)
                    gate._prune_metallib_cache(metallib_cache)
                    break

    delocate = bvenv / "bin" / "delocate-wheel"
    subprocess.run(
        [
            str(delocate),
            "--require-archs",
            "arm64",
            "--ignore-missing-dependencies",
            "--exclude",
            "libmlx.dylib",
            "-w",
            str(out_dir),
            "-v",
            str(raw_whl),
        ],
        env=env,
        check=True,
    )
    repaired = out_dir / raw_whl.name
    if not repaired.is_file():
        raise SystemExit(f"delocate-wheel did not produce {repaired}")
    print(
        f"  [{py_version}] built & delocated {repaired.name} "
        f"({repaired.stat().st_size / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return repaired


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--out",
        default="dist",
        help="output directory for wheels, sdist and SHA256SUMS (default: dist)",
    )
    ap.add_argument(
        "--pythons",
        default=",".join(gate.WHEEL_PYTHONS),
        help=(
            "comma-separated Python versions to build "
            f"(default: {','.join(gate.WHEEL_PYTHONS)})"
        ),
    )
    ap.add_argument(
        "--no-record",
        action="store_true",
        help="do not record the SHA-256 manifest in refs/kq-gate-mine",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow uncommitted changes (implies --no-record; still builds from HEAD)",
    )
    ap.add_argument(
        "--compare-dir",
        default="",
        help="optional second wheelhouse directory to compare file sets against",
    )
    a = ap.parse_args(argv)

    if sys.platform != "darwin":
        raise SystemExit(
            "scripts/build-wheels.py builds macOS arm64 wheels and must run on macOS"
        )
    if not a.allow_dirty and gate.git("status", "--porcelain"):
        raise SystemExit("the tree has uncommitted changes; commit or stash them first")
    if a.allow_dirty:
        a.no_record = True

    head = gate.git("rev-parse", "HEAD")
    tree = gate.git("rev-parse", "HEAD^{tree}")
    version = gate.package_version()
    mlx_pin, nb_pin = gate.read_pins()
    py_list = [p.strip() for p in a.pythons.split(",") if p.strip()]
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("*.whl")) + list(out_dir.glob("*.tar.gz")):
        old.unlink()

    state = gate._state_dir()
    metallib_cache = state / "metallib"
    metallib_cache.mkdir(parents=True, exist_ok=True)

    print(
        f"building mlx-kquant {version} (commit {head[:10]}, tree {tree[:10]}, "
        f"mlx=={mlx_pin}, nanobind=={nb_pin}) -> {out_dir}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="kq-wheels-", dir=state) as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        raw_dir = tmp_path / "raw"
        gate._extract_archive(head, src_dir)

        # Build sdist first in a clean build venv.
        sdist_venv = tmp_path / "sdist-venv"
        sdist_py = sdist_venv / "bin" / "python"
        uv = gate._uv_bin()
        env = gate._clean_env()
        subprocess.run(
            [uv, "venv", str(sdist_venv), "--python", py_list[-1]],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(sdist_py),
                "--only-binary",
                "mlx",
                "build",
                "setuptools>=77",
                "cmake>=3.27",
                f"mlx=={mlx_pin}",
                f"nanobind=={nb_pin}",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                str(sdist_py),
                "-m",
                "build",
                "--sdist",
                "--no-isolation",
                "--outdir",
                str(out_dir),
            ],
            cwd=src_dir,
            env=env,
            check=True,
        )
        sdists = list(out_dir.glob("*.tar.gz"))
        if len(sdists) != 1:
            raise SystemExit(f"expected 1 sdist, got {sdists}")
        print(
            f"  [sdist] built {sdists[0].name} "
            f"({sdists[0].stat().st_size / 1e3:.1f} KB)",
            flush=True,
        )

        # Build, delocate, audit and smoke-test each wheel.
        built_wheels: list[Path] = []
        for py_ver in py_list:
            whl = _build_one_wheel(
                py_ver,
                src_dir,
                raw_dir,
                out_dir,
                tmp_path,
                metallib_cache=metallib_cache,
                mlx_pin=mlx_pin,
                nanobind_pin=nb_pin,
            )
            audit_errors = audit_wheel_dylibs(whl)
            if audit_errors:
                raise SystemExit(
                    "wheel dylib audit failed:\n  " + "\n  ".join(audit_errors)
                )
            print(
                f"  [{py_ver}] otool -L audit ok (no external dylibs, no libmlx)",
                flush=True,
            )
            _smoke_test_wheel(
                py_ver,
                whl,
                src_dir,
                tmp_path,
                version=version,
                mlx_pin=mlx_pin,
            )
            built_wheels.append(whl)

    artifacts: dict[str, dict] = {}
    sum_lines: list[str] = []
    for p in sorted([*sdists, *built_wheels], key=lambda x: x.name):
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        artifacts[p.name] = {"sha256": sha, "bytes": len(raw)}
        sum_lines.append(f"{sha}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n")
    print(f"wrote {out_dir / 'SHA256SUMS'} ({len(artifacts)} artifacts)", flush=True)

    if a.compare_dir:
        diffs = compare_wheel_sets(out_dir, Path(a.compare_dir))
        if diffs:
            raise SystemExit("wheel set comparison failed:\n  " + "\n  ".join(diffs))
        print(f"wheel set matches {a.compare_dir}", flush=True)

    if not a.no_record:
        if tuple(py_list) != gate.WHEEL_PYTHONS:
            raise SystemExit(
                f"refusing to record partial wheel manifest for {py_list}; "
                f"build all of {list(gate.WHEEL_PYTHONS)} or pass --no-record"
            )
        manifest = {
            "kind": "wheels",
            "version": version,
            "commit": head,
            "tree": tree,
            "chip": gate.chip(),
            "when": datetime.now(UTC).isoformat(timespec="seconds"),
            "mlx": mlx_pin,
            "nanobind": nb_pin,
            "deployment_target": gate.MACOS_DEPLOYMENT_TARGET,
            "host_platform": HOST_PLATFORM,
            "artifacts": artifacts,
        }
        ref = gate.record(manifest, tree, prefix="wheels-")
        print(f"recorded wheel manifest {ref}", flush=True)
        print(
            "Push it with `git push` (after `scripts/gate.py setup`), "
            "then create and publish the GitHub release with "
            "dist/*.whl and dist/*.tar.gz attached.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

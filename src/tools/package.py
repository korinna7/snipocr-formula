#!/usr/bin/env python3
"""Make the three release zips from a built runtime folder.

  snipocr-formula-<version>-windows-x64-full.zip   plus-M FP16 + INT8, detectors, PP-OCR
  snipocr-formula-<version>-windows-x64-fast.zip   plus-M INT8 (+ the FP16 cross_kv it shares), detectors, PP-OCR
  snipocr-formula-<version>-windows-x64-text.zip   detectors + PP-OCR, no plus-M

Each zip has one top folder, snipocr-formula/, with the exe, the runtime DLLs and models/ laid out
as CMakeLists.txt copies them into src/build/, and LICENSE, README.md, THIRD_PARTY_NOTICES.md and
LICENSE-Apache-2.0.txt at the top. Never packed:
cache/, head_kv.*, test executables, .ilk / .pdb / .lib / .exp / .obj files.

  python3 -I src/tools/package.py --version v1.0.0 [--runtime src/build] [--out dist]
                                  [--platform-check] [--smoke] [--variants full,fast,text]

--platform-check (the release workflow sets it) requires the Windows names: snipocr.exe,
snipocr-live.exe and the six OpenVINO / TBB DLLs of CMakeLists.txt. Without it the runtime folder
may be a Linux bundle folder (no .exe, libs instead of DLLs, no live host) so the
packaging can be tested on Linux.

--smoke extracts every zip to a temporary folder and runs its exe: --self-test-merge, then OCR of
a generated PNG in the modes of that package (full: default and --fast, fast: --fast, text: --text).
Each run must exit 0 and its log must have no "fallback:" line (snipocr logs one when a file of
the requested mode is missing and another mode or precision is used instead).
Python standard library only.
"""
import argparse
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOP = "snipocr-formula"

WIN_DLLS = ["openvino.dll", "openvino_intel_cpu_plugin.dll", "openvino_onnx_frontend.dll",
            "openvino_ir_frontend.dll", "tbb12.dll", "tbbmalloc.dll"]  # SNIPOCR_OV_DLLS in CMakeLists.txt
DOCS = ["LICENSE", "README.md", "THIRD_PARTY_NOTICES.md", "LICENSE-Apache-2.0.txt"]

COMMON_MODELS = [
    "models/pipeline.tuning.json", "models/mfd.onnx", "models/mfd.tuning.json",
    "models/ppocr/det.onnx", "models/ppocr/det.json", "models/ppocr/det.tuning.json",
    "models/ppocr/rec.onnx", "models/ppocr/rec.json", "models/ppocr/rec.tuning.json",
    "models/ppocr/ppocr_keys.txt",
]
PLUSM_TEXT = ["vocab.tsv", "model.json", "tuning.json"]
FP16_IR = [f"{n}.{e}" for n in ("backbone", "cross_kv", "head_step") for e in ("xml", "bin")]
CROSS_IR = [f"cross_kv.{e}" for e in ("xml", "bin")]
INT8_REQUIRED = [f"{n}.{e}" for n in ("backbone", "head_step") for e in ("xml", "bin")]

VARIANTS = {
    "full": "snipocr-formula full: plus-M FP16 and INT8, default and --fast",
    "fast": "snipocr-formula fast: plus-M INT8, --fast",
    "text": "snipocr-formula text: PP-OCR and the formula detector, --text",
}
# Smoke modes per variant: extra arguments of snipocr.
SMOKE_MODES = {"full": [[], ["--fast"]], "fast": [["--fast"]], "text": [["--text"]]}


def die(msg: str) -> None:
    sys.exit(f"package: {msg}")


def collect(runtime: pathlib.Path, variant: str, platform_check: bool, repo: pathlib.Path):
    """Returns [(source path, name inside the top folder)]; dies on a missing file."""
    files, missing = [], []

    def add(src: pathlib.Path, rel: str) -> None:
        if src.is_file():
            files.append((src, rel))
        else:
            missing.append(rel if src.is_relative_to(runtime) else str(src))

    exe = "snipocr.exe" if (runtime / "snipocr.exe").is_file() else "snipocr"
    live = "snipocr-live.exe" if (runtime / "snipocr-live.exe").is_file() else "snipocr-live"
    if platform_check:
        exe, live = "snipocr.exe", "snipocr-live.exe"
    add(runtime / exe, exe)
    if platform_check or (runtime / live).is_file():  # the overlay host is Windows only
        add(runtime / live, live)

    # Runtime libraries: every top-level .dll / .so in the runtime folder; the Windows ones are required.
    libs = sorted(p.name for p in runtime.iterdir()
                  if p.is_file() and (p.name.endswith(".dll") or ".so" in p.name))
    for n in libs:
        add(runtime / n, n)
    if platform_check:
        for n in WIN_DLLS:
            if n not in libs:
                missing.append(n)
    elif not libs:
        missing.append("OpenVINO libraries (*.dll or *.so*)")

    for rel in COMMON_MODELS:
        add(runtime / rel, rel)

    plus = runtime / "models/plus-M"
    int8 = runtime / "models/plus-M-int8"
    if variant in ("full", "fast"):
        for n in (FP16_IR if variant == "full" else CROSS_IR):
            add(plus / n, f"models/plus-M/{n}")
        for n in PLUSM_TEXT:
            add(plus / n, f"models/plus-M/{n}")
        for n in INT8_REQUIRED:
            add(int8 / n, f"models/plus-M-int8/{n}")
        if int8.is_dir():  # everything else of the INT8 folder except the legacy head
            have = {rel for _, rel in files}
            for p in sorted(int8.iterdir()):
                rel = f"models/plus-M-int8/{p.name}"
                if p.is_file() and not p.name.startswith("head_kv.") and rel not in have:
                    add(p, rel)

    for d in DOCS:
        add(repo / d, d)

    if missing:
        die(f"{variant}: missing files:\n  " + "\n  ".join(missing))
    # Safety net: nothing from the never-pack list.
    for _, rel in files:
        parts = pathlib.PurePosixPath(rel).parts
        if "cache" in parts or pathlib.PurePosixPath(rel).name.startswith("head_kv.") \
                or rel.endswith((".ilk", ".pdb", ".lib", ".exp")) or "live_model_test" in rel:
            die(f"internal error: {rel} must not be packed")
    seen = set()
    out = []
    for src, rel in files:
        if rel not in seen:
            seen.add(rel)
            out.append((src, rel))
    return sorted(out, key=lambda t: t[1])


def write_zip(path: pathlib.Path, files) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, rel in files:
            zi = zipfile.ZipInfo.from_file(src, f"{TOP}/{rel}")
            zi.compress_type = zipfile.ZIP_DEFLATED
            with open(src, "rb") as f, z.open(zi, "w", force_zip64=True) as dst:
                while chunk := f.read(1 << 20):
                    dst.write(chunk)


def tree_summary(path: pathlib.Path) -> str:
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
    total = sum(i.file_size for i in infos)
    return f"{len(infos)} files, {total / 1e6:.0f} MB unpacked, {path.stat().st_size / 1e6:.0f} MB zip"


def make_png(path: pathlib.Path, w: int = 640, h: int = 160) -> None:
    """White RGB PNG with a few black rectangles (stdlib only)."""
    rects = [(40, 40, 200, 60), (40, 90, 360, 108), (420, 40, 600, 120)]
    rows = bytearray()
    for y in range(h):
        row = bytearray(b"\xff" * (w * 3))
        for x0, y0, x1, y1 in rects:
            if y0 <= y < y1:
                row[x0 * 3:x1 * 3] = b"\x00" * ((x1 - x0) * 3)
        rows += b"\x00" + row  # filter type 0

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))


def run(cmd, env, timeout, log: pathlib.Path) -> int:
    with open(log, "wb") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode


def smoke(zip_path: pathlib.Path, variant: str, work: pathlib.Path) -> bool:
    ok = True
    dest = work / variant
    dest.mkdir()
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():  # zip-slip guard
            if not n.startswith(TOP + "/") or ".." in pathlib.PurePosixPath(n).parts:
                die(f"{zip_path.name}: unexpected entry {n!r}")
        z.extractall(dest)
        for i in z.infolist():  # restore the executable bit (Linux test bundles)
            mode = i.external_attr >> 16
            if mode:
                os.chmod(dest / i.filename, mode & 0o777)
    top = dest / TOP
    exe = top / ("snipocr.exe" if (top / "snipocr.exe").is_file() else "snipocr")
    env = dict(os.environ, SNIPOCR_LIVE="0", TMPDIR=str(work), LD_LIBRARY_PATH="")
    env.pop("PYTHONPATH", None)
    png = work / "smoke.png"
    make_png(png)

    def check(name: str, cmd, require_no_fallback: bool) -> None:
        nonlocal ok
        log = work / f"{variant}-{name}.log"
        try:
            rc = run(cmd, env, 900, log)
        except subprocess.TimeoutExpired:
            rc = -1
        text = log.read_text(encoding="utf-8", errors="replace")
        fallbacks = [l for l in text.splitlines() if "fallback:" in l] if require_no_fallback else []
        good = rc == 0 and not fallbacks
        ok &= good
        print(f"smoke {variant:5} {name:12} {'ok' if good else 'FAILED'} (exit {rc})")
        if not good:
            for l in (fallbacks or text.splitlines()[-15:]):
                print(f"    {l}")

    check("self-test", [str(exe), "--self-test-merge"], False)
    for extra in SMOKE_MODES[variant]:
        name = " ".join(extra) or "default"
        out = work / f"{variant}-{name.replace(' ', '_').replace('-', '')}.txt"
        check(name, [str(exe), str(png), str(out), *extra], True)
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", required=True, help="label in the zip names, e.g. the tag v1.0.0")
    p.add_argument("--runtime", type=pathlib.Path, default=ROOT / "src/build", help="built runtime folder")
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "dist", help="output folder (created)")
    p.add_argument("--repo", type=pathlib.Path, default=ROOT, help="folder with LICENSE and README.md")
    p.add_argument("--variants", default="full,fast,text")
    p.add_argument("--platform-check", action="store_true", help="require the Windows exe names and DLLs")
    p.add_argument("--smoke", action="store_true", help="unpack each zip and run its exe")
    p.add_argument("--work", type=pathlib.Path, help="folder for the smoke test unpacking (new or empty, kept); default: a temporary folder, removed afterwards")
    a = p.parse_args()

    variants = [v for v in a.variants.split(",") if v]
    for v in variants:
        if v not in VARIANTS:
            die(f"unknown variant {v!r} (full, fast, text)")
    if not a.runtime.is_dir():
        die(f"runtime folder not found: {a.runtime}")
    if any(c in a.version for c in "/\\ "):
        die(f"bad --version {a.version!r}")
    a.out.mkdir(parents=True, exist_ok=True)

    zips = []
    for v in variants:
        files = collect(a.runtime, v, a.platform_check, a.repo)
        z = a.out / f"snipocr-formula-{a.version}-windows-x64-{v}.zip"
        write_zip(z, files)
        zips.append((v, z))
        print(f"{z.name}: {tree_summary(z)}")

    if a.smoke:
        ok = True
        if a.work:
            if a.work.exists() and any(a.work.iterdir()):
                die(f"--work {a.work} is not empty")
            a.work.mkdir(parents=True, exist_ok=True)
            for v, z in zips:
                ok &= smoke(z, v, a.work)
        else:
            with tempfile.TemporaryDirectory(prefix="snipocr-smoke-") as tmp:
                for v, z in zips:
                    ok &= smoke(z, v, pathlib.Path(tmp))
        if not ok:
            die("smoke test failed")
        print("smoke: all ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

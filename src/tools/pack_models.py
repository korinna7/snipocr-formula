#!/usr/bin/env python3
"""Write the assets of the models-only GitHub release `models-v2` from the local models/ folders.

  plus-M-ov.zip        backbone, cross_kv, head_step (.xml + .bin), vocab.tsv, model.json from
                       models/formula-rec/plus-M-ov/ (a complete folder of the model-file contract, fast-pp-formulanet MODEL_FILES.md)
  plus-M-ov-int8.zip   backbone, head_step (.xml + .bin) from models/formula-rec/plus-M-ov-int8/
                       Both zips also carry NOTICE.md (src/tools/plus-M-NOTICE.md: the files are a modified
                       PP-FormulaNet, Apache-2.0 section 4) and LICENSE (LICENSE-Apache-2.0.txt).
  mfd.onnx             models/formula-det/mfd-yolo26s-v9e/mfd.onnx
  SHA256SUMS           sha256sum format, one line per asset

head_kv (the legacy head) is not shipped. The zips have the files at the top level (no folder),
so the release workflow unpacks plus-M-ov.zip straight into models/formula-rec/plus-M-ov/ and
plus-M-ov-int8.zip into models/formula-rec/plus-M-ov-int8/. vocab.tsv and model.json come from
make_assets.py (or fast-pp-formulanet's convert.py --install); model.json must carry the contract key, so
run make_assets.py before packing. The release workflow writes the same two files again.

The script fails when an expected file is missing, and when the metadata of mfd.onnx contains an
absolute local path (the Ultralytics export can record the training paths).

Usage: python3 -I src/tools/pack_models.py --out <dir> [--models <models dir>]
Python standard library only.
"""
import argparse
import hashlib
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

PLUSM_FP16 = ["backbone", "cross_kv", "head_step"]
PLUSM_INT8 = ["backbone", "head_step"]
PATH_MARKERS = ("/home/", "C:\\", "c:\\", "/Users/")  # publish: allow abs-path


def die(msg: str) -> None:
    sys.exit(f"pack_models: {msg}")


def varint(buf: bytes, i: int):
    v = shift = 0
    while True:
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << shift
        if not b & 0x80:
            return v, i
        shift += 7


def onnx_metadata(path: pathlib.Path) -> dict:
    """metadata_props (ModelProto field 14, repeated StringStringEntryProto) without the onnx package:
    walk the top-level protobuf fields and skip everything else (the graph, field 7, is skipped by length)."""
    buf = path.read_bytes()
    i, n, out = 0, len(buf), {}
    while i < n:
        tag, i = varint(buf, i)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            _, i = varint(buf, i)
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        elif wire == 2:
            ln, i = varint(buf, i)
            if field == 14:
                j, end, key, val = i, i + ln, "", ""
                while j < end:
                    t, j = varint(buf, j)
                    l2, j = varint(buf, j)
                    s = buf[j:j + l2].decode("utf-8", "replace")
                    j += l2
                    if t >> 3 == 1:
                        key = s
                    elif t >> 3 == 2:
                        val = s
                out[key] = val
            i += ln
        else:
            die(f"{path}: unsupported protobuf wire type {wire}; cannot read the ONNX metadata")
    if i != n:
        die(f"{path}: truncated ONNX file")
    return out


def check_mfd(path: pathlib.Path) -> None:
    meta = onnx_metadata(path)
    bad = [k for k, v in meta.items() if any(m in v or m in k for m in PATH_MARKERS)]
    if bad:
        die(f"{path}: metadata contains an absolute path in key(s) {bad}; re-export or clean it")
    print(f"mfd.onnx metadata: {len(meta)} keys, no absolute path")


def need(folder: pathlib.Path, names, what: str):
    files = []
    for n in names:
        for ext in (".xml", ".bin"):
            f = folder / (n + ext)
            if not f.is_file():
                die(f"{what}: missing {f}")
            files.append(f)
    return files


def write_zip(out: pathlib.Path, files) -> None:
    # Fixed timestamps, so the same inputs give the same zip bytes. An entry is a path (stored under
    # its name) or a (path, name in the zip) pair.
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            f, arcname = f if isinstance(f, tuple) else (f, f.name)
            zi = zipfile.ZipInfo(arcname, (2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with open(f, "rb") as src, z.open(zi, "w", force_zip64=True) as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, required=True, help="output folder (created)")
    p.add_argument("--models", type=pathlib.Path, default=ROOT / "models", help="models/ tree (default: repo)")
    a = p.parse_args()

    fp16 = need(a.models / "formula-rec/plus-M-ov", PLUSM_FP16, "plus-M-ov")
    for name in ("vocab.tsv", "model.json"):
        f = a.models / "formula-rec/plus-M-ov" / name
        if not f.is_file():
            die(f"plus-M-ov: missing {f} (run src/tools/make_assets.py)")
        fp16.append(f)
    if '"contract"' not in (a.models / "formula-rec/plus-M-ov/model.json").read_text(encoding="utf-8"):
        die("plus-M-ov/model.json has no contract key: run src/tools/make_assets.py first")
    int8 = need(a.models / "formula-rec/plus-M-ov-int8", PLUSM_INT8, "plus-M-ov-int8")
    mfd = a.models / "formula-det/mfd-yolo26s-v9e/mfd.onnx"
    if not mfd.is_file():
        die(f"missing {mfd}")
    check_mfd(mfd)

    notices = [(ROOT / "src/tools/plus-M-NOTICE.md", "NOTICE.md"), (ROOT / "LICENSE-Apache-2.0.txt", "LICENSE")]
    for f, _ in notices:
        if not f.is_file():
            die(f"missing {f}")

    a.out.mkdir(parents=True, exist_ok=True)
    write_zip(a.out / "plus-M-ov.zip", fp16 + notices)
    write_zip(a.out / "plus-M-ov-int8.zip", int8 + notices)
    (a.out / "mfd.onnx").write_bytes(mfd.read_bytes())

    names = ["plus-M-ov.zip", "plus-M-ov-int8.zip", "mfd.onnx"]
    (a.out / "SHA256SUMS").write_text("".join(f"{sha256(a.out / n)}  {n}\n" for n in names), encoding="utf-8")
    for n in names + ["SHA256SUMS"]:
        print(f"{(a.out / n).stat().st_size:>12}  {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

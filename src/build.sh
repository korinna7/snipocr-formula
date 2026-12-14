#!/usr/bin/env bash
# Linux/WSL2 build for snipocr. Uses the active Python environment: activate one with
# requirements.txt installed first (OpenVINO, CMake, Ninja, ...), for example
#   uv venv && uv pip install -r requirements.txt && source .venv/bin/activate
#   bash src/build.sh                  build src/build/snipocr, then verify (self-test + live_model_test)
#   bash src/build.sh --no-test        build only
#   bash src/build.sh --bundle <dir>   also copy a relocatable runtime into <dir>: the exe
#                                      (RPATH $ORIGIN), models, and only the OpenVINO libs
#                                      the CPU/ONNX/IR path needs (no GPU/NPU/auto/hetero/
#                                      batch plugins, no other frontends). cache/ is not copied.
set -euo pipefail

BUNDLE=""
TEST=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle) BUNDLE="${2:?usage: build.sh [--no-test] [--bundle <dir>]}"; shift 2 ;;
    --no-test) TEST=0; shift ;;
    *) echo "usage: build.sh [--no-test] [--bundle <dir>]" >&2; exit 2 ;;
  esac
done
# A relative --bundle dir is relative to the caller's folder, not to src/ where the build runs.
[[ -n "$BUNDLE" && "$BUNDLE" != /* ]] && BUNDLE="$PWD/$BUNDLE"

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BUILD="${SNIPOCR_BUILD_DIR:-$HERE/build}"

# OpenVINO, CMake and Ninja come from the active Python environment (requirements.txt).
ENV_HINT="activate a Python environment with requirements.txt installed, e.g. uv venv && uv pip install -r requirements.txt"
PY="$(command -v python3 || command -v python || true)"
OV_CMAKE=""
[[ -n "$PY" ]] && OV_CMAKE="$("$PY" -c "import openvino, pathlib; print(pathlib.Path(openvino.__file__).parent / 'cmake')" 2>/dev/null || true)"
if [[ -z "$OV_CMAKE" ]] || ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  echo "build.sh: $ENV_HINT" >&2
  exit 1
fi

MFD_LOCAL="$ROOT/models/formula-det/mfd-yolo26s-v9e/mfd.onnx"
if [[ -n "${SNIPOCR_MFD_ONNX:-}" ]]; then
  MFD="$SNIPOCR_MFD_ONNX"
elif [[ -f "$MFD_LOCAL" ]]; then
  MFD="$MFD_LOCAL"
else
  echo "build.sh: formula detector not found: set SNIPOCR_MFD_ONNX or put mfd.onnx at $MFD_LOCAL" >&2
  exit 1
fi
[[ -f "$MFD" ]] || { echo "build.sh: SNIPOCR_MFD_ONNX does not exist: $MFD" >&2; exit 1; }

echo "mfd model: $MFD"
cd "$HERE"
B_ARGS=()
[[ -n "${SNIPOCR_BUILD_DIR:-}" ]] && B_ARGS=(-B "$BUILD")
cmake --preset linux ${B_ARGS[@]+"${B_ARGS[@]}"} -DOpenVINO_DIR="$OV_CMAKE" -DSNIPOCR_MFD_ONNX="$MFD"
cmake --build "$BUILD"
echo "$BUILD/snipocr"

if [[ $TEST == 1 ]]; then
  echo "verify: snipocr --self-test-merge"
  "$BUILD/snipocr" --self-test-merge
  echo "verify: live_model_test"
  cmake --build "$BUILD" --target live_model_test
  "$BUILD/live_model_test"
  echo "verify: ok"
fi

if [[ -n "$BUNDLE" ]]; then
  OV_LIBS="$(dirname "$OV_CMAKE")/libs"
  mkdir -p "$BUNDLE"
  cp -f "$BUILD/snipocr" "$BUNDLE/snipocr"
  command -v patchelf >/dev/null 2>&1 || { echo "build.sh: --bundle needs patchelf on PATH or in the active environment (requirements.txt installs it)" >&2; exit 1; }
  patchelf --set-rpath '$ORIGIN' "$BUNDLE/snipocr"
  mkdir -p "$BUNDLE/models/ppocr" "$BUNDLE/models/plus-M"
  for f in models/mfd.onnx models/ppocr/det.onnx models/ppocr/rec.onnx models/ppocr/ppocr_keys.txt \
           models/plus-M/vocab.tsv models/plus-M/model.json models/plus-M/backbone.xml models/plus-M/backbone.bin \
           models/plus-M/cross_kv.xml models/plus-M/cross_kv.bin \
           models/plus-M/head_step.xml models/plus-M/head_step.bin; do
    [[ -f "$BUILD/$f" ]] && cp -f "$BUILD/$f" "$BUNDLE/$f" || echo "bundle: missing $f (skipped)"
  done
  # Text det / rec model settings (written by make_assets.py) and the tuning files (src/config/).
  for f in models/ppocr/det.json models/ppocr/rec.json \
           models/mfd.tuning.json models/pipeline.tuning.json models/plus-M/tuning.json \
           models/ppocr/det.tuning.json models/ppocr/rec.tuning.json; do
    [[ -f "$BUILD/$f" ]] && cp -f "$BUILD/$f" "$BUNDLE/$f" || echo "bundle: missing $f (skipped)"
  done
  # Runtime set: core, CPU plugin, ONNX + IR frontends, tbb, tbbmalloc, hwloc (tbb NUMA).
  for pat in 'libopenvino.so.*' 'libopenvino_intel_cpu_plugin.so' 'libopenvino_onnx_frontend.so.*' \
             'libopenvino_ir_frontend.so.*' 'libtbb.so.*' 'libtbbmalloc.so.*' 'libhwloc.so.*'; do
    found=0
    for f in "$OV_LIBS"/$pat; do
      [[ -f "$f" ]] || continue
      cp -f "$f" "$BUNDLE/"
      found=1
    done
    [[ $found == 1 ]] || { echo "bundle: no $pat in $OV_LIBS" >&2; exit 1; }
  done
  echo "bundle: $BUNDLE ($(du -sh "$BUNDLE" | cut -f1))"
fi

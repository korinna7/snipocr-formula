# snipocr: developer readme

`snipocr` is a C++17 CLI for the Tesseract slot of Snipaste PRO: `snipocr <input|stdin> <output|stdout> [flags]`, image in, markdown out (formulas as LaTeX).

A `yolo26s` formula detector and the `PP-OCRv6` small text detector find the regions; `PP-OCRv6` small reads text, `PP-FormulaNet plus-M` reads formulas. All inference runs on the CPU with OpenVINO.

`snipocr-live.exe` is the Live Text overlay for Snipaste pins. Product target: Windows x64; the `snipocr` command line program also builds on Linux (see [Linux](#linux)). Usage: [README.md](README.md).

```
.github/workflows/   release workflow
src/
  snipocr.cpp        main()
  core/              pipeline: detectors, text and formula recognition, tiling, output
  live/              Live Text overlay host and its selection model
  config/            *.tuning.json, copied beside the models by the build
  tools/             make_assets.py, pack_models.py, package.py
  tests/             live_model_test.cpp
  build.ps1, build.sh, CMakeLists.txt, CMakePresets.json
models/<folder>/     README.md per model: source, license, download
requirements.txt     build environment
```

## Dependencies

- Visual Studio 2022 or later, or Build Tools for Visual Studio, with the C++ workload (found with `vswhere`).
- A Python environment with [requirements.txt](requirements.txt) (OpenVINO 2026.4.1, CMake, Ninja, PyYAML), active when building:

  ```powershell
  uv venv --python 3.12
  uv pip install -r requirements.txt
  .venv\Scripts\Activate.ps1
  ```

## Models

Not in the repository. Each folder's `README.md` says where to get it (the `hf` commands need `uv pip install huggingface_hub`):

- [models/text-det/PP-OCRv6_small_det/](models/text-det/PP-OCRv6_small_det/README.md), [models/text-rec/PP-OCRv6_small_rec/](models/text-rec/PP-OCRv6_small_rec/README.md)
- [models/formula-det/mfd-yolo26s-v9e/](models/formula-det/mfd-yolo26s-v9e/README.md)
- [models/formula-rec/plus-M-ov/](models/formula-rec/plus-M-ov/README.md)
    - [models/formula-rec/plus-M-ov-int8/](models/formula-rec/plus-M-ov-int8/README.md) (optional, `--fast`)
    - our own files (these two and `mfd.onnx`) are in the [models-v2 release](https://github.com/korinna7/snipocr-formula/releases/tag/models-v2); the plus-M IR can also be converted with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet) (`convert.py`, in its own environment)
- [models/formula-rec/PP-FormulaNet_plus-M/](models/formula-rec/PP-FormulaNet_plus-M/README.md): only its `inference.yml` (for `make_assets.py`), unless the IR is converted locally

Then `python -I src/tools/make_assets.py` writes `vocab.tsv`, `ppocr_keys.txt` and the `model.json` files from the models' `inference.yml` (`--check` compares instead).

## Build

```powershell
pwsh -File src\build.ps1
```

Configures with the `windows` preset (Ninja, Release), builds `src\build\snipocr.exe` and `snipocr-live.exe`, copies the OpenVINO DLLs, models and tuning files beside them, then runs `snipocr --self-test-merge` and `live_model_test`. `-NoTest` skips the checks. A missing model or tuning file stops the configure step; without the plus-M IR the exe runs as `--text`.

| variable | default |
|---|---|
| `SNIPOCR_BUILD_DIR` | `src\build` (use a local disk when the checkout is on a network path) |
| `SNIPOCR_MFD_ONNX` | `models\formula-det\mfd-yolo26s-v9e\mfd.onnx` |
| `SNIPOCR_DET_ONNX`, `SNIPOCR_REC_ONNX` | `models\text-det\...`, `models\text-rec\...` |
| `SNIPOCR_IR_DIR`, `SNIPOCR_IR_INT8_DIR` | `models\formula-rec\plus-M-ov`, `plus-M-ov-int8` |
| `SNIPOCR_KEYS_FILE`, `SNIPOCR_VOCAB_FILE` | `ppocr_keys.txt` beside the text rec model, `vocab.tsv` in `SNIPOCR_IR_DIR` |
| `SNIPOCR_CONFIG_DIR` | `src\config` |

## Linux

The same `snipocr` command line program builds from the same sources and `CMakeLists.txt` on Linux (preset `linux` in `src/CMakePresets.json`). Only the Live Text overlay (`snipocr-live`, a Windows GUI on Snipaste pins) is Windows-only.

```bash
bash src/build.sh
```

In a Python environment with [requirements.txt](requirements.txt) installed (OpenVINO, CMake, Ninja), this builds `src/build/snipocr` and runs `--self-test-merge` and `live_model_test`. `--no-test` skips the checks; `--bundle <dir>` also writes a self-contained runtime folder (executable, models, tuning files and only the OpenVINO libraries the CPU path needs; needs `patchelf`, installed with requirements.txt). The model folders and `SNIPOCR_MFD_ONNX` are the same as for the Windows build.

## Release

[.github/workflows/release.yml](.github/workflows/release.yml) runs on a `v*` tag (manual runs upload artifacts only): it downloads the public models, fetches our own models from the `models-v2` release (made once with `src/tools/pack_models.py`), runs `make_assets.py` and `build.ps1`, then `src/tools/package.py --version <v> --smoke` writes and tests the `full`, `fast` and `text` zips and attaches them to the release.

## Configuration

- Model settings (input size, token ids, pre/postprocess names): `model.json` beside each model.
- Tuning values (threads, thresholds, tiling, decode limits): [src/config/](src/config/), one `// key` comment per entry; editable beside the models without rebuilding.
- `SNIPOCR_*` environment variables override both. A missing or invalid value logs a `warning:` and uses the built-in default.

## Developer flags

| flag or variable | effect |
|---|---|
| `--json` | span boxes and per-character ranges instead of markdown (overlay input) |
| `--det-only` | detectors only (implies `--json`) |
| `--tile`, `--no-tile` | force or disable tiling of wide snips |
| `--columns`, `--no-columns` | column split on or off (overrides `column_split` and `SNIPOCR_COLUMN_SPLIT`) |
| `--overlay <png>` | draw the detections |
| `--formula-list <list> <out>` | one formula crop per listed image, one LaTeX line each |
| `--self-test-merge` | model-free self-test |
| `SNIPOCR_PLUSM_*`, `SNIPOCR_PCORE_ONLY` | override tuning keys (named in each key's comment) |
| `SNIPOCR_PLUSM_INT8` | `1` INT8 files, `0` FP16 files; overrides `--fast` |
| `SNIPOCR_PLUSM_STEPLOG` | one log line per decode step |
| `SNIPOCR_FP_GATE`, `SNIPOCR_FP_GATE_THR` | text probe on inline formula boxes (off) |
| `SNIPOCR_AUTO_WHOLE` | whole-snip shortcut for one large formula (off) |
| `SNIPOCR_DEBUG` | keep the last stdin image in `%TEMP%\snipocr_last.bin` |
| `SNIPOCR_LIVE=0`, `SNIPOCR_LIVE_WORKER=0`, `SNIPOCR_LIVE_DEBUG=1` | overlay off, OCR in process, overlay debug view |

Log: `%TEMP%\snipocr.log` (overlay: `%TEMP%\snipocr-live.log`), appended per run: resolved configuration, fallbacks, warnings, timings.

# plus-M-ov

Our OpenVINO IR (FP16) of [PP-FormulaNet_plus-M](../PP-FormulaNet_plus-M/README.md), the formula recognizer. License: Apache-2.0 (as the source model).

- Files: `backbone.{xml,bin}` (encoder), `cross_kv.{xml,bin}` + `head_step.{xml,bin}` (decoder head), and `vocab.tsv` + `model.json` (model facts from the source model's `inference.yml`, written by the conversion or by `src/tools/make_assets.py`). Optional: `head_kv.{xml,bin}`, a legacy fallback decoder head used only when `cross_kv` / `head_step` are missing (slower); it is not in the models-v2 release and not covered by fast-pp-formulanet's model-file contract (`MODEL_FILES.md`).
- Download: `plus-M-ov.zip` from the [models-v2 release](https://github.com/korinna7/snipocr-formula/releases/tag/models-v2) (checksums in `SHA256SUMS`), unzipped into this folder (it includes `vocab.tsv` and `model.json`).
- Or convert it from the source model with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet) (setup in its `DEVELOPMENT.md`), in that repo:
  ```bash
  python convert.py --config configs/plus-m.yaml --fp16 --install <path to this folder>
  ```
- `head_step` here has two exact passes on top of the conversion, which `convert.py` runs (`head_passes` in its `configs/plus-m.yaml`): `head_passes.py --split-kv` (per-layer KV inputs) and `--argmax` (token id as output 0); see [fast-pp-formulanet `DEVELOPMENT.md`](https://github.com/korinna7/fast-pp-formulanet/blob/main/DEVELOPMENT.md#head-passes-plus-m), "Head passes". The files of the models-v2 release already have these passes applied.
- Used by: `src/build.ps1` (copied to `models/plus-M/` of the build).

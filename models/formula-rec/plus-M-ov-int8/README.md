# plus-M-ov-int8

Our INT8 copy of the plus-M IR, loaded by `--fast` file by file (a missing file falls back to the FP16 one in [`../plus-M-ov/`](../plus-M-ov/README.md)). License: Apache-2.0 (as the source model).

- Files: `head_step.{xml,bin}` (weight-only INT8, no calibration) and `backbone.{xml,bin}` (full INT8, calibrated on public UniMER-Test images). `cross_kv` stays FP16 and is taken from `../plus-M-ov/`; `vocab.tsv` and `model.json` are shared with it. Optional: `head_kv.{xml,bin}` (weight-only INT8 of the legacy fallback head); it is not in the models-v2 release and not covered by fast-pp-formulanet's model-file contract (`MODEL_FILES.md`).
- Download: `plus-M-ov-int8.zip` from the [models-v2 release](https://github.com/korinna7/snipocr-formula/releases/tag/models-v2) (checksums in `SHA256SUMS`), unzipped into this folder.
- Or convert it with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet) (sections Setup and Steps one by one of its `DEVELOPMENT.md`), in that repo:
  ```bash
  python convert.py --config configs/plus-m.yaml --fp16 --int8 --sce-dir <sce png folder> \
      --install-int8 <path to this folder>
  ```
- `head_step` here has two passes on top of `quantize_int8.py head`, which `convert.py` runs (`head_passes` in its `configs/plus-m.yaml`): `head_passes.py --split-kv` (per-layer KV inputs, exact) and `--prune` (output layer cut to the 13,494 ids of its `configs/plus-m-vocab-keep.json`, token id as output 0; lossy by decision, same holdout scores); see [fast-pp-formulanet `DEVELOPMENT.md`](https://github.com/korinna7/fast-pp-formulanet/blob/main/DEVELOPMENT.md#head-passes-plus-m), "Head passes". The files of the models-v2 release already have these passes applied.
- Used by: `src/build.ps1` (copied to `models/plus-M-int8/` of the build).

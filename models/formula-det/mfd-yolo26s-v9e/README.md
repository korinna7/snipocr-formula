# mfd-yolo26s-v9e

Our trained formula detector (yolo26s, two classes: `0 inline_formula`, `1 isolated_formula`) as `mfd.onnx`. License: AGPL-3.0-only.

- Base: fine-tuned from the yolo26s document-layout model of the [yolo_doc_layout](https://github.com/Armaggheddon/yolo_doc_layout) project (weights: Hugging Face [`Armaggheddon/yolo26-document-layout`](https://huggingface.co/Armaggheddon/yolo26-document-layout)).
- Source: trained and exported in the separate repo [formula-det-yolo](https://github.com/korinna7/formula-det-yolo).
- Download: `mfd.onnx` from the [models-v2 release](https://github.com/korinna7/snipocr-formula/releases/tag/models-v2) (checksums in `SHA256SUMS`), into this folder.
- Settings: `snipocr` reads imgsz, stride, class names, end2end and task from the Ultralytics metadata inside `mfd.onnx`.
- Used by: `src/build.ps1` and `src/build.sh` (copied to `models/mfd.onnx` of the build; override with `SNIPOCR_MFD_ONNX`).

# PP-OCRv6_small_det

PaddleOCR PP-OCRv6 small text detector, ONNX build: the text detector of the pipeline (it also decides when a large snip is tiled). License: Apache-2.0.

- Source: Hugging Face [`PaddlePaddle/PP-OCRv6_small_det_onnx`](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx) (`inference.onnx`, `inference.json`, `inference.yml`).
- Download:
  ```bash
  hf download PaddlePaddle/PP-OCRv6_small_det_onnx --local-dir models/text-det/PP-OCRv6_small_det
  ```
- `src/tools/make_assets.py` writes `model.json` here from `inference.yml` (preprocess and DB postprocess settings).
- Used by: `src/build.ps1` (copied to `models/ppocr/det.onnx` and `det.json` of the build; override with `SNIPOCR_DET_ONNX`).

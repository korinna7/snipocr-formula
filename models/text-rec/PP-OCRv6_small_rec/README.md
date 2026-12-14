# PP-OCRv6_small_rec

PaddleOCR PP-OCRv6 small text recognizer, ONNX build (18,708-character multi-language dictionary). License: Apache-2.0.

- Source: Hugging Face [`PaddlePaddle/PP-OCRv6_small_rec_onnx`](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) (`inference.onnx`, `inference.json`, `inference.yml`).
- Download:
  ```bash
  hf download PaddlePaddle/PP-OCRv6_small_rec_onnx --local-dir models/text-rec/PP-OCRv6_small_rec
  ```
- `src/tools/make_assets.py` writes `ppocr_keys.txt` (the `character_dict` of `inference.yml`) and `model.json` (input height, color order, pipeline names) here.
- Used by: `src/build.ps1` (copied to `models/ppocr/rec.onnx` and `rec.json` of the build; override with `SNIPOCR_REC_ONNX`).

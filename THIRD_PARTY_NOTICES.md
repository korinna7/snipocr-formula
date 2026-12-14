# Third-party notices

snipocr-formula is Copyright (C) 2026 korinna7 and licensed under the GNU Affero General Public License v3.0 only ([LICENSE](LICENSE)). Its release packages also contain the components below; each keeps its own license. The Apache License 2.0 text is in [LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt).

| component | in the package | license | source | changes |
|---|---|---|---|---|
| PP-OCRv6 small text detection and recognition (PaddleOCR, PaddlePaddle Authors) | `models/ppocr/det.onnx`, `rec.onnx`; `ppocr_keys.txt`, `det.json`, `rec.json` written from their `inference.yml` | Apache-2.0 | [PP-OCRv6_small_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx), [PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) | none to the models |
| PP-FormulaNet plus-M (PaddleOCR, PaddlePaddle Authors) | `models/plus-M/`, `models/plus-M-int8/` | Apache-2.0 | [PP-FormulaNet_plus-M](https://huggingface.co/PaddlePaddle/PP-FormulaNet_plus-M) | modified by korinna7 with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet): converted to OpenVINO IR with FP16 weights, the decoder exported as one step with a KV cache and split into `cross_kv` and `head_step`, graph passes on `head_step`; the INT8 files are quantized and their output layer is cut to 13,494 tokens. All changes: its [MODIFICATIONS.md](https://github.com/korinna7/fast-pp-formulanet/blob/main/MODIFICATIONS.md) |
| OpenVINO runtime | `openvino*.dll` | Apache-2.0 | [openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino) | none |
| oneTBB | `tbb12.dll`, `tbbmalloc.dll` | Apache-2.0 | [uxlfoundation/oneTBB](https://github.com/uxlfoundation/oneTBB) | none |
| formula detector (formula-det-yolo, built on Ultralytics YOLO) | `models/mfd.onnx` | AGPL-3.0-only | [formula-det-yolo](https://github.com/korinna7/formula-det-yolo) | none; its training data and their licenses are listed in its README |
| stb_image, stb_image_resize2 (Sean Barrett) | compiled into the executables | MIT or public domain (choice of the licensee; text at the end of each header) | [nothings/stb](https://github.com/nothings/stb) | none |

Ported code (re-implemented in C++, no files copied): the formula preprocessing and post-processing of [PaddleX](https://github.com/PaddlePaddle/PaddleX) (Apache-2.0), the LaTeX normalization of [UniMERNet](https://github.com/opendatalab/UniMERNet) (Apache-2.0), and the GPT-2 byte-level BPE byte map (OpenAI, MIT).

The tuning files (`*.tuning.json`) and `model.json` / `vocab.tsv` of plus-M are written by this project from the models' `inference.yml` and its own settings.

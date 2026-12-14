# PP-FormulaNet plus-M, converted model files

These files are a modified version of PP-FormulaNet plus-M by the PaddlePaddle Authors ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [model card](https://huggingface.co/PaddlePaddle/PP-FormulaNet_plus-M)), licensed under the Apache License 2.0 (`LICENSE` in this folder).

Modified in 2026 by korinna7 with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet):

- `plus-M-ov` (FP16): converted from Paddle to OpenVINO IR with FP16 weights; the decoder exported as one step with a KV cache and split into `cross_kv` (once per image) and `head_step` (one decoding step); graph passes on `head_step` (one key and one value input per layer, argmax inside the graph); `vocab.tsv` and `model.json` written from the model's `inference.yml`.
- `plus-M-ov-int8` (INT8): `head_step` with weight-only INT8 weights and its output layer cut to 13,494 tokens; `backbone` quantized to INT8, calibrated on 300 UniMER-Test `sce` images.

Every change and its effect: [MODIFICATIONS.md](https://github.com/korinna7/fast-pp-formulanet/blob/main/MODIFICATIONS.md). What the folders hold and how the graphs are called: [MODEL_FILES.md](https://github.com/korinna7/fast-pp-formulanet/blob/main/MODEL_FILES.md).

# PP-FormulaNet_plus-M

PaddlePaddle formula recognizer (PaddleOCR / PaddleX), the source of our plus-M OpenVINO IR. License: Apache-2.0.

- Source: Hugging Face [`PaddlePaddle/PP-FormulaNet_plus-M`](https://huggingface.co/PaddlePaddle/PP-FormulaNet_plus-M) (inference package: `inference.json`, `inference.pdiparams`, `inference.yml`, `config.json`) and the PaddleX training weights `pretrained.pdparams`.
- Download:
  ```bash
  hf download PaddlePaddle/PP-FormulaNet_plus-M --local-dir models/formula-rec/PP-FormulaNet_plus-M
  curl -L -o models/formula-rec/PP-FormulaNet_plus-M/pretrained.pdparams \
    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-FormulaNet_plus-M_pretrained.pdparams
  ```
- `pretrained.pdparams` is not a copy of `inference.pdiparams`: the ONNX export needs the dygraph weights.
- Used by: [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet) (re-export to ONNX; `PPF_WEIGHTS_DIR` set to this repo's `models/formula-rec/`; fast-pp-formulanet is a separate clone, so with both clones side by side, run from the fast-pp-formulanet folder with `PPF_WEIGHTS_DIR=../snipocr-formula/models/formula-rec`, or give an absolute path) and `src/tools/make_assets.py` (`vocab.tsv` and `model.json` of `../plus-M-ov/` from `inference.yml`).

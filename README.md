# snipocr-formula

Formula-aware OCR add-on for Snipaste PRO. Snip anything and snipocr copies it as markdown: text stays text, formulas come back as LaTeX (`$...$`, `$$...$$`). On pinned images the text becomes selectable.

It plugs into Snipaste's Tesseract slot and runs offline on the CPU: no GPU, no cloud, no account.

## Demo

The clips are sped up; real timings are under [Speed](#speed).

<img src="media/formula.gif" alt="Formulas pasted as LaTeX" width="560">

*Snip a page of math, pin it and choose **Extract text and copy**. Paste it into a markdown editor and every formula comes back as LaTeX.*<br>
<sub>Sample: the Compose Multiplatform screenshot from the [RaTeX](https://github.com/erweixin/RaTeX) README (MIT).</sub>

<img src="media/multilingual.gif" alt="Japanese and Chinese with math" width="560">

*Japanese and Chinese mixed with math work the same way, with no language to pick.*<br>
<sub>Sample: the case study in Appendix D of Luo et al., [MMATH: A Multilingual Benchmark for Mathematical Reasoning](https://arxiv.org/abs/2505.19126) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).</sub>

<img src="media/workflow.gif" alt="Text selected on a pin" width="560">

*It's not only for math: pin an error dialog, select the message right on the pin and search for it.*<br>
<sub>Sample: a [PowerToys](https://github.com/microsoft/PowerToys) error dialog (MIT).</sub>

## Requirements

- [Snipaste](https://www.snipaste.com/) PRO on Windows (OCR is a PRO feature).
- An x86-64 CPU with AVX2; 4 or more cores recommended. No GPU.
- About 1 GB of free RAM for text, 2-3 GB while formulas are read (less with `--fast`). It is only used for the few seconds a snip takes and released afterwards.

## Install

Download a package from the [releases page](https://github.com/korinna7/snipocr-formula/releases) and unzip it to a permanent folder:

| package | contains | Snipaste Options |
|---|---|---|
| **fast** (recommended) | text and INT8 formula models | `--fast` |
| **full** | text and formula models (FP16 and INT8) | empty (most accurate) or `--fast` |
| **text** | text models and the formula detector; formulas are left out | `--text` |

## Snipaste setup

1. Open Snipaste **Preferences → Output → Text Recognition**.
2. Set **OCR engine** to **Tesseract** (Tesseract itself is not needed).
3. Set **Executable** to `snipocr.exe`.
4. Put the package's argument in **Options**, for example `--fast`.

<img src="media/snipaste-preferences.png" alt="Snipaste text recognition settings" width="480">

## Usage

- **Snip → text recognition button:** the result is copied as markdown: text in reading order, inline formulas as `$...$`, display formulas as `$$...$$`.
- **Pin → right-click → Extract text and copy:** copies the same and puts a Live Text overlay on the pin. Drag to select (a formula is selected as a whole, as LaTeX), Ctrl+C / Ctrl+A, right-click for copy, select all, hide and the Snipaste pin menu, Esc hides the overlay (right-click → Show Live Text brings it back), D shows the detection boxes.

<img src="media/formula-frames.png" alt="Detection boxes on a pin" width="300">

The first snip after starting Snipaste takes a moment while the models load.

| Options | what it does |
|---|---|
| `--auto` | default: text and formulas |
| `--text` | text only, no formula model |
| `--formula` | the whole snip as one formula, raw LaTeX |
| `--fast` | INT8 formula model, can be combined with the others |
| `--no-columns` | read every line straight across; by default side-by-side columns and panels are read one after the other |

Problems: see `%TEMP%\snipocr.log`.

## Speed

Each snip starts snipocr, reads the image and exits; formulas take most of the time. Typical figures for a whole snip on a recent desktop CPU:

| snip | time | time `--fast` | peak RAM | peak RAM `--fast` |
|---|---:|---:|---:|---:|
| text only | 1.1 s | 1.1 s | 0.9 GB | 0.9 GB |
| 10 formulas | 3.3 s | 2.2 s | 2.6 GB | 1.9 GB |
| a dense page with 38 formulas | 7.2 s | 4.0 s | 3.2 GB | 2.2 GB |

The memory is released as soon as the snip is done; nothing stays in the background. The first snips after installing or restarting the computer take a little longer while the models are read from disk. Older or laptop CPUs are slower.

## Known limitations

- Formula recognition is tuned for English material. In Chinese and Japanese documents some inline formulas are missed or split, and now and then a CJK text line is taken for a formula.
- Snips, not full pages: tables and complex layouts are not understood.

## Credits and license

Copyright (C) 2026 korinna7. snipocr-formula is AGPL-3.0-only ([LICENSE](LICENSE)). Bundled components keep their own licenses; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which every release package carries, lists them with their sources and changes:

- [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR) text detection and recognition and [PP-FormulaNet](https://github.com/PaddlePaddle/PaddleOCR) plus-M formula recognition (PaddleOCR, Apache-2.0), converted to OpenVINO (plus-M with [fast-pp-formulanet](https://github.com/korinna7/fast-pp-formulanet));
- the [OpenVINO](https://github.com/openvinotoolkit/openvino) runtime (Apache-2.0);
- the formula detector from [formula-det-yolo](https://github.com/korinna7/formula-det-yolo) (Ultralytics YOLO, AGPL-3.0); its training data and their licenses are listed in the [formula-det-yolo README](https://github.com/korinna7/formula-det-yolo#training-data);
- [UniMERNet](https://github.com/opendatalab/UniMERNet) and the [UniMER dataset](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) (Apache-2.0): their LaTeX normalization is ported into the C++ post-processing, and UniMER-Test `sce` images calibrated the INT8 plus-M model;
- [PaddleX](https://github.com/PaddlePaddle/PaddleX) (Apache-2.0): its formula preprocessing and postprocessing are ported to C++;
- [stb_image](https://github.com/nothings/stb) (public domain / MIT);
- [FahNos/pp_formula_to_onnx](https://github.com/FahNos/pp_formula_to_onnx) (Apache-2.0), the PP-FormulaNet ONNX exporter whose export code is copied into fast-pp-formulanet (`export/fahnos/`);
- [sp-oneocr](https://github.com/Coxxs/sp-oneocr), which showed how to use Snipaste's OCR slot (not bundled).

Building from source: [DEVELOPMENT.md](DEVELOPMENT.md).

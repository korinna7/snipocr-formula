#!/usr/bin/env python3
"""Make the text assets and the formula model config snipocr needs from the downloaded PaddlePaddle model folders.

  vocab.tsv       PP-FormulaNet plus-M/S token table (id <TAB> token, \\ \\n \\t escaped), from
                  PostProcess.character_dict.fast_tokenizer_file in the model's inference.yml.
  model.json      Flat config of the formula model next to vocab.tsv (read by snipocr, which takes the
                  structure -- layers, heads, head_dim, encoder width, vocab size -- from the IR):
                  input_size [h, w], bos_id / eos_id / pad_id (looked up by token content <s>,
                  </s>, <pad>), special_max_id (largest added-token id), max_new (max_seq_len),
                  preprocess / postprocess (implementation names) and model (Global.model_name).
                  contract: version of the model-file contract (fast-pp-formulanet MODEL_FILES.md).
  ppocr_keys.txt  PP-OCRv6 rec dictionary, one entry per line plus the trailing space entry
                  (PaddleOCR use_space_char), from PostProcess.character_dict in inference.yml.
  model.json      (text-det and text-rec folders) Flat config of the PP-OCR det / rec model, copied by the
                  build to models/ppocr/det.json / rec.json (see make_det_json / make_rec_json: which keys
                  are written from inference.yml and which are our tuning values in src/config/).

Default paths follow the models/ layout of DEVELOPMENT.md; outputs go next to the converted models that the build
copies (models/formula-rec/plus-M-ov/vocab.tsv, models/text-rec/PP-OCRv6_small_rec/ppocr_keys.txt,
models/text-det/PP-OCRv6_small_det/model.json, models/text-rec/PP-OCRv6_small_rec/model.json).
Run with python3 -I (needs PyYAML).
"""
import argparse
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]


def escape(tok: str) -> str:
    return tok.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def make_vocab(yml: pathlib.Path) -> str:
    tok = yaml.safe_load(yml.read_text(encoding="utf-8"))["PostProcess"]["character_dict"][
        "fast_tokenizer_file"
    ]
    by_id = {i: t for t, i in tok["model"]["vocab"].items()}
    for t in tok.get("added_tokens", []):
        by_id[t["id"]] = t["content"]
    n = max(by_id) + 1
    lines = [f"# n={n}"] + [f"{i}\t{escape(by_id[i])}" for i in sorted(by_id)]
    return "\n".join(lines) + "\n"


# inference.yml names -> the implementation names snipocr knows (src/core/model_config.cpp).
PREPROCESS = {"UniMERNetImgDecode": "unimernet"}
POSTPROCESS = {"UniMERNetDecode": "unimer_latex"}


def make_model_json(yml: pathlib.Path) -> str:
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    ops = {}
    for op in cfg["PreProcess"]["transform_ops"]:
        ops.update(op if isinstance(op, dict) else {op: None})
    pre = [n for n in ops if n in PREPROCESS]
    if len(pre) != 1:
        sys.exit(f"{yml}: no known image preprocess op (found {sorted(ops)}; known {sorted(PREPROCESS)})")
    post = cfg["PostProcess"]["name"]
    if post not in POSTPROCESS:
        sys.exit(f"{yml}: unknown PostProcess.name {post!r} (known {sorted(POSTPROCESS)})")
    added = cfg["PostProcess"]["character_dict"]["fast_tokenizer_file"]["added_tokens"]
    by_content = {t["content"]: t["id"] for t in added}
    ids = {}
    for key, content in (("bos_id", "<s>"), ("eos_id", "</s>"), ("pad_id", "<pad>")):
        if content not in by_content:
            sys.exit(f"{yml}: added_tokens has no {content!r}")
        ids[key] = by_content[content]
    h, w = ops[pre[0]]["input_size"]
    out = {
        "model": cfg["Global"]["model_name"],
        "contract": 1,  # model-file contract version (fast-pp-formulanet MODEL_FILES.md); snipocr reads up to kFormulaContract
        "input_size": [h, w],
        **ids,
        "special_max_id": max(t["id"] for t in added),
        "max_new": ops["UniMERNetLabelEncode"]["max_seq_len"],
        "preprocess": PREPROCESS[pre[0]],
        "postprocess": POSTPROCESS[post],
    }
    # One key per line (input_size stays on one line).
    return "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n"


def dump_flat(out: dict) -> str:
    # One key per line (arrays stay on one line).
    return "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n"


def find_op(cfg: dict, known: dict, yml: pathlib.Path):
    ops = {}
    for op in cfg["PreProcess"]["transform_ops"]:
        ops.update(op if isinstance(op, dict) else {op: None})
    pre = [n for n in ops if n in known]
    if len(pre) != 1:
        sys.exit(f"{yml}: no known image preprocess op (found {sorted(ops)}; known {sorted(known)})")
    return ops, pre[0]


def parse_scale(v) -> float:
    # NormalizeImage.scale is a string such as "1./255." (or a plain number).
    if isinstance(v, str):
        num, _, den = v.partition("/")
        return float(num) / float(den) if den else float(num)
    return float(v)


# PP-OCR det / rec preprocess and postprocess ops -> the implementation names snipocr knows.
DET_PRE = {"NormalizeImage": "ppocr_det"}
DET_POST = {"DBPostProcess": "db"}
REC_PRE = {"RecResizeImg": "ppocr_rec"}
REC_POST = {"CTCLabelDecode": "ctc"}


def make_det_json(yml: pathlib.Path) -> str:
    """Text det config from inference.yml. Values where our tuning deliberately differs from the yml
    are NOT written: they live only in src/config/det.tuning.json (copied to models/ppocr/) and are
    not hidden by the yml:
      limit           the yml has none (DetResizeForTest: null); we resize the long side to 1280.
      color_order     the yml says BGR; we feed RGB to the model.
      box_thresh      yml 0.45; we gate components by their mean score at 0.35.
      max_candidates  yml 3000; we have no cap (0).
    """
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    ops, pre = find_op(cfg, DET_PRE, yml)
    post = cfg["PostProcess"]["name"]
    if post not in DET_POST:
        sys.exit(f"{yml}: unknown PostProcess.name {post!r} (known {sorted(DET_POST)})")
    n = ops[pre]
    out = {
        "model": cfg["Global"]["model_name"],
        "mean": n["mean"],
        "std": n["std"],
        "scale": parse_scale(n["scale"]),
        "thresh": cfg["PostProcess"]["thresh"],
        "unclip_ratio": cfg["PostProcess"]["unclip_ratio"],
        "preprocess": DET_PRE[pre],
        "postprocess": DET_POST[post],
    }
    return dump_flat(out)


def make_rec_json(yml: pathlib.Path) -> str:
    """Text rec config from inference.yml. Not written (our tuning in src/config/rec.tuning.json):
      max_width    yml image_shape[2] is 320; we let the width follow the crop up to 3200
                   (the Hpi dynamic shapes), so wide lines are not squeezed.
    The CTC blank is always id 0 (CTCLabelDecode); only that is implemented.
    The normalisation (x / 255 - 0.5) / 0.5 is PaddleOCR code, not in the yml: it is what the
    "ppocr_rec" preprocess name stands for.
    """
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    ops, pre = find_op(cfg, REC_PRE, yml)
    post = cfg["PostProcess"]["name"]
    if post not in REC_POST:
        sys.exit(f"{yml}: unknown PostProcess.name {post!r} (known {sorted(REC_POST)})")
    mode = ops["DecodeImage"]["img_mode"]
    if mode not in ("BGR", "RGB"):
        sys.exit(f"{yml}: DecodeImage.img_mode {mode!r} is not BGR or RGB")
    out = {
        "model": cfg["Global"]["model_name"],
        "input_h": ops[pre]["image_shape"][1],
        "color_order": mode.lower(),
        "preprocess": REC_PRE[pre],
        "postprocess": REC_POST[post],
    }
    return dump_flat(out)


def make_keys(yml: pathlib.Path) -> str:
    chars = yaml.safe_load(yml.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
    return "\n".join(list(chars) + [" "]) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--formula-yml", type=pathlib.Path,
                   default=ROOT / "models/formula-rec/PP-FormulaNet_plus-M/inference.yml")
    p.add_argument("--rec-yml", type=pathlib.Path,
                   default=ROOT / "models/text-rec/PP-OCRv6_small_rec/inference.yml")
    p.add_argument("--det-yml", type=pathlib.Path,
                   default=ROOT / "models/text-det/PP-OCRv6_small_det/inference.yml")
    p.add_argument("--vocab-out", type=pathlib.Path,
                   default=ROOT / "models/formula-rec/plus-M-ov/vocab.tsv")
    p.add_argument("--model-out", type=pathlib.Path,
                   default=ROOT / "models/formula-rec/plus-M-ov/model.json")
    p.add_argument("--keys-out", type=pathlib.Path,
                   default=ROOT / "models/text-rec/PP-OCRv6_small_rec/ppocr_keys.txt")
    p.add_argument("--det-out", type=pathlib.Path,
                   default=ROOT / "models/text-det/PP-OCRv6_small_det/model.json")
    p.add_argument("--rec-out", type=pathlib.Path,
                   default=ROOT / "models/text-rec/PP-OCRv6_small_rec/model.json")
    p.add_argument("--check", action="store_true",
                   help="compare with the existing outputs instead of writing them")
    a = p.parse_args()
    bad = 0
    for text, out in ((make_vocab(a.formula_yml), a.vocab_out),
                      (make_model_json(a.formula_yml), a.model_out),
                      (make_keys(a.rec_yml), a.keys_out),
                      (make_det_json(a.det_yml), a.det_out),
                      (make_rec_json(a.rec_yml), a.rec_out)):
        data = text.encode("utf-8")
        if a.check:
            same = out.is_file() and out.read_bytes() == data
            print(f"{'same' if same else 'DIFFERENT'}: {out}")
            bad += not same
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            print(f"wrote {out} ({len(data)} bytes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

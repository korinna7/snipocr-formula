// Structure and token ids of the plus-M family formula recogniser (PP-FormulaNet plus-M and
// siblings): model.json loader and the IR cross-check. Also the formula detector (YOLO,
// mfd.onnx) config and the PP-OCR text det / rec configs at the end of this file.
//
// Precedence everywhere: built-in default < model facts < tuning file < env var (tuning.h). Each
// loader has its defaults table next to it (equal to what make_assets.py writes for the shipped
// models and to src/config/*.tuning.json). A missing or invalid file or value is a warning and the
// default is used; only a setting that cannot run correctly is fatal.
//
// Where each plus-M value comes from:
//   - model.json (next to vocab.tsv, written by src/tools/make_assets.py from inference.yml):
//     input_size, bos_id, eos_id, pad_id, special_max_id, max_new, preprocess, postprocess,
//     model. A missing file or key is a warning and the built-in default (FormulaModelDefaults).
//     Optional contract (version of the model-file contract, fast-pp-formulanet MODEL_FILES.md; missing = 1);
//     a newer version than kFormulaContract is fatal.
//   - the IR (read after compile, AdoptDim): n_layers, n_heads, head_dim, enc_dim, vocab_size.
//     A model.json value that differs from the IR is a warning and the IR value is used.
//   - the tuning values (decode and runtime policy) are in FormulaTuning (tuning.h).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>
#include "flat_json.h"
#include "util.h"

struct FormulaModelConfig {
  // Preprocess input size (inference.yml UniMERNetImgDecode.input_size, [h, w]).
  int input_h{};
  int input_w{};
  // Token ids.
  int bos_id{};             // decoder start token (<s>)
  int eos_id{};             // stop token (</s>)
  int pad_id{};             // <pad>
  int special_max_id{};     // ids 0..special_max_id are added (special) tokens, dropped from the text
  int max_new{};            // max_seq_len: generated tokens per row, upper bound
  // Structure: read from the IR, model.json may only repeat it.
  int vocab_size{};         // logits last dim
  int n_layers{};           // decoder layers (KV dim 1)
  int n_heads{};            // attention heads (KV dim 3)
  int head_dim{};           // per-head width (KV dim 5)
  int enc_dim{};            // encoder output width (backbone out / head input last dim)
  // Implementation names: only one exists for each; the hook for future model types.
  std::string preprocess;   // "unimernet"
  std::string postprocess;  // "unimer_latex"
  std::string model;        // informational (inference.yml Global.model_name)
  int contract = 1;         // model-file contract version (fast-pp-formulanet MODEL_FILES.md)

  // Structure keys set in model.json (not yet confirmed by an IR tensor), and keys already read
  // from an IR tensor.
  std::vector<std::string> fixed;
  std::vector<std::string> ir_fixed;
  std::string log;  // the resolved model.json values with their sources
};

// Highest model-file contract version this build reads (fast-pp-formulanet MODEL_FILES.md).
constexpr int kFormulaContract = 1;

// Built-in defaults of the plus-M model facts (what make_assets.py writes for plus-M).
const FlatJson& FormulaModelDefaults();

// Reads the flat JSON object `path`. A missing or malformed file, a missing key or a value of the
// wrong type is a warning and the built-in default is used; an unsupported preprocess /
// postprocess (or an input size the preprocess cannot handle) is fatal (Die names the file).
FormulaModelConfig LoadModelConfig(const std::string& path);

// Takes the structure value `key` (n_layers, n_heads, head_dim, enc_dim or vocab_size) from
// dim `idx` (negative: counted from the end) of an IR tensor shape. Die when the dim is
// dynamic, or when an earlier IR tensor gave another value; a model.json value that differs is
// a warning and the IR value is used.
// `file` is the IR .xml, `tensor` a label for the message.
void AdoptDim(FormulaModelConfig& c, const char* key, const ov::PartialShape& ps, int idx,
              const std::string& file, const std::string& tensor);

// A KV tensor [B, n_layers, 2, n_heads, N, head_dim]: adopts n_layers, n_heads, head_dim.
void AdoptKvDims(FormulaModelConfig& c, const ov::PartialShape& ps, const std::string& file,
                 const std::string& tensor);

// Range checks once the structure is known (an id outside the vocabulary is a warning and the
// built-in default id is used) plus the one-line log of the resolved structure. `src` names the
// model.json path.
void FinishModelConfig(FormulaModelConfig& c, const std::string& src);

// ---- Formula detector (mfd.onnx, Ultralytics YOLO export) -------------------------------------
//
// Where each value comes from (the tuning file wins over the metadata):
//   - the ONNX metadata (Ultralytics writes it; OpenVINO exposes it as rt_info["framework"]):
//     imgsz, stride, names, end2end, task. An export without a key gets the Ultralytics default
//     (imgsz 1280, stride 32, names {0: inline_formula, 1: isolated_formula}, end2end False,
//     task detect), logged as "default".
//   - models/mfd.tuning.json (MfdTuningDefaults when missing): conf, nms, max_boxes, min_box_px,
//     grey_from, grey_full, and the optional imgsz override (null = use the metadata; an override that is not square,
//     not a multiple of the stride or not the model's input size is a warning and the metadata
//     value is used).
// The decode implemented is the raw (non end-to-end) detect head, input [1,3,H,W], output
// [1, 4 + classes, anchors]; anything else is fatal (Die).
struct DetectorConfig {
  int imgsz_h = 1280;  // letterbox canvas; the letterbox is square, so h == w is enforced
  int imgsz_w = 1280;
  int stride = 32;
  // Detector output class index -> our Box::cls (0 text_line, 1 inline_formula, 2 isolated_formula),
  // matched by class name; -1 = unknown name, boxes of that class are dropped.
  std::vector<std::string> names = {"inline_formula", "isolated_formula"};
  std::vector<int> cls_map = {1, 2};
  float conf{};        // score threshold (tuning)
  float nms{};         // per-class NMS IoU (tuning)
  int max_boxes{};     // NMS keeps at most this many boxes per image (tuning)
  float min_box_px{};  // decoded boxes with a side shorter than this are dropped (tuning)
  float grey_from = 96.f;   // coloured pixels are blended toward their luminance above this chroma
  float grey_full = 160.f;  // ... fully from this chroma (tuning)
  bool end2end = false;
  std::string task = "detect";
  std::string log;     // the resolved values with their sources (also logged)
};

// Resolves the detector config: ONNX metadata of `model` (file `onnx`), then the tuning file.
// Validates stride / imgsz / task / end2end and the input and output shapes of `model`; Die
// names the file, what was expected and what was found. Logs one line.
const FlatJson& MfdTuningDefaults();
DetectorConfig LoadDetectorConfig(const ov::Model& model, const std::string& onnx,
                                  const std::string& tuning_path);

// ---- PP-OCR text models (det.onnx, rec.onnx) ---------------------------------------------------
//
// Where each value comes from (a missing file or key is a warning and the built-in default, see
// DetModelDefaults / DetTuningDefaults / RecModelDefaults / RecTuningDefaults):
//   - models/ppocr/det.json and rec.json (flat JSON written by src/tools/make_assets.py from the
//     inference.yml): the model facts. det: mean, std, scale, thresh, unclip_ratio, preprocess,
//     postprocess; rec: input_h, color_order, preprocess, postprocess.
//   - models/ppocr/det.tuning.json and rec.tuning.json: our tuning values. For det the tuning file
//     also overrides the model's value where ours deliberately differs from inference.yml:
//     box_thresh, max_candidates, color_order (det.json normally has none of them).
//   - the IR (input / output shapes of the ONNX): checked against the config, never overridden.
// Unknown preprocess / postprocess names are fatal (Die); a malformed file is ignored (warning).
struct TextDetConfig {
  // Preprocess "ppocr_det": long side scaled to `limit`, each side snapped to a multiple of `snap`,
  // then (x * scale - mean) / std per channel, channels fed in `color_order`.
  int limit{};                  // long side in px (tuning: not in inference.yml)
  int snap{};                   // each side is rounded to a multiple of this
  int min_side{};               // smallest side of the resized image
  std::array<float, 3> mean{};  // indexed in model channel order
  std::array<float, 3> stdv{};
  double scale{};               // NormalizeImage.scale
  bool bgr{};                   // color_order: false = rgb, true = bgr
  // Postprocess "db": threshold bitmap, connected components, mean score gate, unclip.
  float thresh{};               // bitmap threshold (DBPostProcess.thresh)
  float box_thresh{};           // drop components whose mean score is below this
  float unclip_ratio{};         // DBPostProcess.unclip_ratio
  int max_candidates{};         // keep at most this many components before filtering; 0 = no cap
  int min_component_px{};       // components with fewer bitmap pixels are dropped
  float min_box_w{};            // boxes narrower / lower than this (image px, before unclip) are dropped
  float min_box_h{};
  float line_aspect{};          // a box counts as a text line (for the text height) when w > aspect * h ...
  float line_min_w{};           //   ... or w > this
  std::string preprocess;       // "ppocr_det"
  std::string postprocess;      // "db"
  std::string model;            // informational (inference.yml Global.model_name)
  std::string log;              // resolved values with sources (also logged)
};

struct TextRecConfig {
  // Preprocess "ppocr_rec": height `input_h`, width proportional (at least `min_width`, at most
  // `max_width`), bilinear, (x / 255 - 0.5) / 0.5, channels fed in `color_order`.
  int input_h{};          // RecResizeImg.image_shape[1]
  int max_width{};        // width cap (tuning: yml image_shape[2] is 320, the Hpi dynamic shapes go to 3200)
  int min_width{};
  bool bgr{};             // color_order
  // Text crop and per-character ranges (CharRanges).
  int crop_pad_px{};          // text crops are the box widened by this on every side
  int char_ink_contrast{};    // grey levels from the background that count as ink
  float char_search_frac{};   // boundary search window: this fraction of the centre distance around the midpoint
  float char_snap_cap_frac{}; // gap-middle snap moves a boundary at most this fraction of the centre distance
  // Postprocess "ctc": CTC greedy decode; id 0 = blank (only 0 is implemented), id k >= 1 = entry
  // k - 1 of ppocr_keys.txt (the file already ends with the space entry make_assets.py adds,
  // PaddleOCR use_space_char).
  std::string preprocess;  // "ppocr_rec"
  std::string postprocess; // "ctc"
  std::string model;
  std::string log;
};

const FlatJson& DetModelDefaults();
const FlatJson& DetTuningDefaults();
const FlatJson& RecModelDefaults();
const FlatJson& RecTuningDefaults();

// Load the model file `json_path` and the tuning file `tuning_path` and check the ONNX `model`
// (file `onnx`): det input [batch, 3, h, w], output [batch, >=1, h, w]; rec input [batch, 3,
// input_h, w] (a static height must equal input_h) and output [batch, T, keys + 1] (a static
// last dim must equal `n_keys` + 1, the CTC blank). Die names the file, what was expected and
// what was found. Each logs one line.
TextDetConfig LoadTextDetConfig(const ov::Model& model, const std::string& onnx,
                                const std::string& json_path, const std::string& tuning_path);
TextRecConfig LoadTextRecConfig(const ov::Model& model, const std::string& onnx,
                                const std::string& json_path, const std::string& tuning_path,
                                const std::string& keys_path, size_t n_keys);

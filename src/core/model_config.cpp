// Model configs: plus-M family model.json + IR cross-check, formula detector (ONNX metadata + tuning), PP-OCR det / rec (det.json, rec.json + tuning).

#include "model_config.h"

#include "flat_json.h"
#include "tuning.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace {

struct IntKey {
  const char* name;
  int FormulaModelConfig::* field;
  int min;  // smallest accepted value
};
const IntKey kIntKeys[] = {
    {"bos_id", &FormulaModelConfig::bos_id, 0},
    {"eos_id", &FormulaModelConfig::eos_id, 0},
    {"pad_id", &FormulaModelConfig::pad_id, 0},
    {"special_max_id", &FormulaModelConfig::special_max_id, 0},
    {"max_new", &FormulaModelConfig::max_new, 1},
    {"vocab_size", &FormulaModelConfig::vocab_size, 1},
    {"n_layers", &FormulaModelConfig::n_layers, 1},
    {"n_heads", &FormulaModelConfig::n_heads, 1},
    {"head_dim", &FormulaModelConfig::head_dim, 1},
    {"enc_dim", &FormulaModelConfig::enc_dim, 1},
};

bool Has(const std::vector<std::string>& v, const std::string& key) {
  return std::find(v.begin(), v.end(), key) != v.end();
}

// The only implementations that exist. A new model type adds its name here and its code where
// the name is used (preprocess: Preprocess in formula_pre, postprocess: DecodeTokens in latex).
void CheckKnownTypes(const FormulaModelConfig& c, const std::string& path) {
  if (c.preprocess != "unimernet")
    Die("unsupported preprocess '" + c.preprocess + "' in " + path + " (known: unimernet)");
  if (c.postprocess != "unimer_latex")
    Die("unsupported postprocess '" + c.postprocess + "' in " + path + " (known: unimer_latex)");
  // LatexImageFormat pads to a multiple of 16; that padding is not implemented.
  if (c.input_h % 16 != 0 || c.input_w % 16 != 0)
    Die("unsupported input_size " + std::to_string(c.input_h) + "x" + std::to_string(c.input_w) +
        " in " + path + " (the unimernet preprocess needs multiples of 16)");
}

}  // namespace

const FlatJson& FormulaModelDefaults() {
  static const FlatJson d = {
      {"model", Value::String("PP-FormulaNet_plus-M")},
      {"input_size", Value::Numbers({384, 384})},
      {"bos_id", Value::Number(0)},
      {"eos_id", Value::Number(2)},
      {"pad_id", Value::Number(1)},
      {"special_max_id", Value::Number(22)},
      {"max_new", Value::Number(2560)},
      {"preprocess", Value::String("unimernet")},
      {"postprocess", Value::String("unimer_latex")},
  };
  return d;
}

FormulaModelConfig LoadModelConfig(const std::string& path) {
  FormulaModelConfig c;
  const ConfigFile f = LoadConfigFile(path, "model", "plus-M model facts");
  Resolver r(FormulaModelDefaults(), {&f});
  const auto size = r.Nums("input_size", 2, 1, 1e6, false, true);
  c.input_h = (int)size[0];
  c.input_w = (int)size[1];
  c.bos_id = (int)r.Int("bos_id", 0, 1000000000);
  c.eos_id = (int)r.Int("eos_id", 0, 1000000000);
  c.pad_id = (int)r.Int("pad_id", 0, 1000000000);
  c.special_max_id = (int)r.Int("special_max_id", 0, 1000000000);
  c.max_new = (int)r.Int("max_new", 1, 1000000000);
  c.preprocess = r.Str("preprocess");
  c.postprocess = r.Str("postprocess");
  c.model = r.Str("model");
  // Optional: model.json files written before the contract was versioned have no key (= 1).
  if (const auto v = r.OptInt("contract", 1, 1000000000)) c.contract = (int)*v;
  if (c.contract > kFormulaContract)
    Die("model contract " + std::to_string(c.contract) + " in " + path +
        " is newer than this snipocr reads (" + std::to_string(kFormulaContract) +
        "): use a matching model release or a newer snipocr");
  // The structure comes from the IR; model.json may only repeat it (a different value is
  // reported by AdoptDim). No built-in default: the IR always has these dims.
  for (const IntKey& k : kIntKeys) {
    const std::string name = k.name;
    if (name != "vocab_size" && name != "n_layers" && name != "n_heads" && name != "head_dim" &&
        name != "enc_dim")
      continue;
    if (const auto v = r.OptInt(k.name, k.min, 1000000000)) {
      c.*(k.field) = (int)*v;
      c.fixed.push_back(name);
    }
  }
  CheckKnownTypes(c, path);
  r.WarnUnknown();
  c.log = r.Report();
  return c;
}

void AdoptDim(FormulaModelConfig& c, const char* key, const ov::PartialShape& ps, int idx,
              const std::string& file, const std::string& tensor) {
  const int64_t rank = ps.rank().is_static() ? (int64_t)ps.rank().get_length() : -1;
  const int64_t pos = idx < 0 ? rank + idx : idx;
  if (rank < 0 || pos < 0 || pos >= rank)
    Die(file + ": " + tensor + " has shape " + ps.to_string() + ", no dim " + std::to_string(idx) +
        " to read " + key + " from");
  const ov::Dimension d = ps[(size_t)pos];
  if (d.is_dynamic())
    Die(file + ": " + tensor + " dim " + std::to_string(pos) + " is dynamic (shape " +
        ps.to_string() + "); cannot read " + key + " from the IR");
  const int found = (int)d.get_length();
  for (const IntKey& k : kIntKeys) {
    if (std::string(key) != k.name) continue;
    int& field = c.*(k.field);
    if (Has(c.ir_fixed, key)) {
      if (field != found)
        Die(file + ": " + tensor + " " + ps.to_string() + " gives " + key + " = " +
            std::to_string(found) + ", expected " + std::to_string(field) + " (from an earlier IR tensor)");
    } else {
      if (Has(c.fixed, key) && field != found)
        Warn("model.json says " + std::string(key) + " = " + std::to_string(field) + " but " + file + ": " +
             tensor + " " + ps.to_string() + " gives " + std::to_string(found) + "; using the IR value");
      field = found;
      c.ir_fixed.push_back(key);
    }
    return;
  }
  Die(std::string("internal: AdoptDim: unknown key ") + key);
}

void AdoptKvDims(FormulaModelConfig& c, const ov::PartialShape& ps, const std::string& file,
                 const std::string& tensor) {
  if (ps.rank().is_dynamic() || ps.rank().get_length() != 6 || ps[2].is_dynamic() ||
      ps[2].get_length() != 2)
    Die(file + ": " + tensor + " has shape " + ps.to_string() +
        ", expected a KV tensor [batch, layers, 2, heads, length, head_dim]");
  AdoptDim(c, "n_layers", ps, 1, file, tensor);
  AdoptDim(c, "n_heads", ps, 3, file, tensor);
  AdoptDim(c, "head_dim", ps, 5, file, tensor);
}

void FinishModelConfig(FormulaModelConfig& c, const std::string& src) {
  // An id outside the vocabulary cannot be right: the built-in default id replaces it.
  auto in_vocab = [&](int& id, const char* what) {
    if (id < c.vocab_size) return;
    const int def = (int)DefaultNumber(FormulaModelDefaults(), what);
    if (def >= c.vocab_size)
      Die(src + ": " + what + " " + std::to_string(id) + " is outside the vocabulary (" +
          std::to_string(c.vocab_size) + " logits)");
    Warn(src + ": " + what + " " + std::to_string(id) + " is outside the vocabulary (" +
         std::to_string(c.vocab_size) + " logits); using the built-in default " + std::to_string(def));
    id = def;
  };
  in_vocab(c.bos_id, "bos_id");
  in_vocab(c.eos_id, "eos_id");
  in_vocab(c.pad_id, "pad_id");
  in_vocab(c.special_max_id, "special_max_id");
  Log("formula model " + (c.model.empty() ? std::string("(unnamed)") : c.model) + ": layers " +
      std::to_string(c.n_layers) + ", heads " + std::to_string(c.n_heads) + ", head_dim " +
      std::to_string(c.head_dim) + ", enc_dim " + std::to_string(c.enc_dim) + ", vocab " +
      std::to_string(c.vocab_size) + " (model: the IR); " + c.log + " (" + src + ")");
}

// ---- Formula detector ----------------------------------------------------------------------------

namespace {

// Integers in a Python-literal string such as "[1280, 1280]", "(640, 640)" or "32".
std::vector<long> IntsIn(const std::string& s) {
  std::vector<long> v;
  for (size_t i = 0; i < s.size();) {
    if (std::isdigit((unsigned char)s[i]) || (s[i] == '-' && i + 1 < s.size() && std::isdigit((unsigned char)s[i + 1]))) {
      char* end = nullptr;
      v.push_back(std::strtol(s.c_str() + i, &end, 10));
      i = (size_t)(end - s.c_str());
    } else {
      ++i;
    }
  }
  return v;
}

// "{0: 'inline_formula', 1: 'isolated_formula'}" -> index -> name. Empty on a malformed string.
std::vector<std::string> ParseNames(const std::string& s) {
  std::vector<std::pair<long, std::string>> kv;
  size_t i = s.find('{');
  if (i == std::string::npos) return {};
  ++i;
  for (;;) {
    while (i < s.size() && (s[i] == ' ' || s[i] == ',' || s[i] == '\n')) ++i;
    if (i >= s.size() || s[i] == '}') break;
    char* end = nullptr;
    const long k = std::strtol(s.c_str() + i, &end, 10);
    if (end == s.c_str() + i) return {};
    i = (size_t)(end - s.c_str());
    while (i < s.size() && s[i] == ' ') ++i;
    if (i >= s.size() || s[i] != ':') return {};
    ++i;
    while (i < s.size() && s[i] == ' ') ++i;
    if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) return {};
    const char q = s[i++];
    const size_t e = s.find(q, i);
    if (e == std::string::npos) return {};
    kv.emplace_back(k, s.substr(i, e - i));
    i = e + 1;
  }
  std::sort(kv.begin(), kv.end());
  std::vector<std::string> names;
  for (size_t j = 0; j < kv.size(); ++j) {
    if (kv[j].first != (long)j) return {};
    names.push_back(kv[j].second);
  }
  return names;
}

std::string Trimmed(std::string s) {
  const char* ws = " \t\r\n'\"";
  const size_t b = s.find_first_not_of(ws);
  if (b == std::string::npos) return "";
  return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

std::string FloatStr(float f) {
  std::ostringstream os;
  os << f;
  return os.str();
}

}  // namespace

const FlatJson& MfdTuningDefaults() {
  static const FlatJson d = {
      {"conf", Value::Number(0.25)},
      {"nms", Value::Number(0.45)},
      {"max_boxes", Value::Number(300)},
      {"min_box_px", Value::Number(2)},
      {"grey_from", Value::Number(96)},
      {"grey_full", Value::Number(160)},
      {"imgsz", Value::Null()},
  };
  return d;
}

DetectorConfig LoadDetectorConfig(const ov::Model& model, const std::string& onnx,
                                  const std::string& tuning_path) {
  DetectorConfig c;
  std::vector<std::string> meta_keys;
  auto imgsz_of = [&](const std::vector<long>& n, const std::string& what) {
    if (n.empty() || n.size() > 2 || n[0] < 1 || n.back() < 1 || n[0] > 1e5 || n.back() > 1e5)
      Die(what + ": imgsz must be one integer or [height, width], found " +
          std::to_string(n.size()) + " values");
    c.imgsz_h = (int)n[0];
    c.imgsz_w = (int)n.back();
  };

  // 1. ONNX metadata (Ultralytics: rt_info["framework"][key], a Python-literal string).
  auto meta = [&](const char* key, std::string& out) {
    if (!model.has_rt_info({"framework", key})) return false;
    try {
      out = model.get_rt_info<std::string>("framework", key);
    } catch (const std::exception&) {
      Die(onnx + ": metadata '" + key + "' is not a string");
    }
    meta_keys.push_back(key);
    return true;
  };
  std::string v;
  if (meta("imgsz", v)) imgsz_of(IntsIn(v), onnx + " metadata");
  if (meta("stride", v)) {
    const auto n = IntsIn(v);
    if (n.size() != 1 || n[0] < 1 || n[0] > 1024)
      Die(onnx + ": metadata stride '" + v + "' is not a positive integer");
    c.stride = (int)n[0];
  }
  if (meta("names", v)) {
    c.names = ParseNames(v);
    if (c.names.empty())
      Die(onnx + ": metadata names '" + v + "' is not a class map {0: 'a', 1: 'b', ...}");
  }
  if (meta("end2end", v)) {
    const std::string t = Trimmed(v);
    if (t != "True" && t != "False" && t != "true" && t != "false")
      Die(onnx + ": metadata end2end '" + v + "' is not True or False");
    c.end2end = t == "True" || t == "true";
  }
  if (meta("task", v)) c.task = Trimmed(v);
  auto src = [&](const char* key) {  // source of a fact: the metadata, else the fallback below
    return std::find(meta_keys.begin(), meta_keys.end(), key) != meta_keys.end() ? "model" : "default";
  };

  // 2. Checks on what the decode and the letterbox implement (about the model itself: fatal).
  if (c.task != "detect")
    Die("unsupported detector task '" + c.task + "' in " + onnx + " (only 'detect' is implemented)");
  if (c.end2end)
    Die("unsupported end2end detector in " + onnx +
        " (metadata end2end = True; only the raw non end-to-end head is implemented)");
  if (model.inputs().size() != 1) Die(onnx + ": expected 1 input, found " + std::to_string(model.inputs().size()));
  const ov::PartialShape ins = model.input(0).get_partial_shape();
  if (ins.rank().is_dynamic() || ins.rank().get_length() != 4 || (ins[1].is_static() && ins[1].get_length() != 3))
    Die(onnx + ": input has shape " + ins.to_string() + ", expected [batch, 3, height, width]");

  // 3. mfd.tuning.json: conf, nms, max_boxes, min_box_px, grey_from / grey_full, and the optional imgsz override. An
  // override that cannot work (not square, not a multiple of the stride, not the input size of the
  // model) is a warning and the metadata value stays.
  const ConfigFile tf = LoadConfigFile(tuning_path, "tuning", "formula detector tuning");
  Resolver r(MfdTuningDefaults(), {&tf});
  c.conf = (float)r.Num("conf", 0.0, 1.0, true);
  c.nms = (float)r.Num("nms", 0.0, 1.0, true);
  c.max_boxes = (int)r.Int("max_boxes", 1, 1000000);
  c.min_box_px = (float)r.Num("min_box_px", 0.0, 1e4);
  c.grey_from = (float)r.Num("grey_from", 0.0, 255.0);
  c.grey_full = (float)r.Num("grey_full", 0.0, 255.0);
  auto imgsz_list = [](const Value& v) {
    std::vector<long> n;
    if (v.kind == Value::kNum) n = {(long)v.num};
    else if (v.kind == Value::kNumArr) for (double d : v.arr) n.push_back((long)d);
    return n;
  };
  const Value& imgsz_val = r.Custom("imgsz", [&](const Value& v) -> std::string {
    if (v.kind == Value::kNull) return "";
    const bool whole = (v.kind == Value::kNum && v.num == std::floor(v.num)) ||
                       (v.kind == Value::kNumArr && !v.arr.empty() && v.arr.size() <= 2 &&
                        std::all_of(v.arr.begin(), v.arr.end(), [](double d) { return d == std::floor(d); }));
    if (!whole) return "must be null, an integer or [height, width]";
    const std::vector<long> n = imgsz_list(v);
    if (n[0] < 1 || n.back() < 1 || n[0] > 100000 || n.back() > 100000) return "must be in [1, 100000]";
    if (n[0] != n.back()) return "is not square (the letterbox is square)";
    if (n[0] % c.stride != 0)
      return "is not a multiple of stride " + std::to_string(c.stride) + " (stride from " + onnx + ")";
    for (size_t d = 2; d < 4; ++d)
      if (ins[d].is_static() && ins[d].get_length() != n[0])
        return "does not match the input shape " + ins.to_string() + " of " + onnx;
    return "";
  });
  const bool imgsz_tuned = imgsz_val.kind != Value::kNull;
  if (imgsz_tuned) imgsz_of(imgsz_list(imgsz_val), tuning_path);
  r.WarnUnknown();

  // 4. The imgsz in force (from the metadata unless tuned; a tuned one was checked above).
  const std::string imgsz_src = imgsz_tuned ? tuning_path : onnx;
  if (c.imgsz_h != c.imgsz_w)
    Die(imgsz_src + ": imgsz " + std::to_string(c.imgsz_h) + "x" + std::to_string(c.imgsz_w) +
        " is not square (the letterbox is square)");
  if (c.imgsz_h % c.stride != 0)
    Die(imgsz_src + ": imgsz " + std::to_string(c.imgsz_h) + " is not a multiple of stride " +
        std::to_string(c.stride) + " (stride from " + onnx + ")");
  for (size_t d = 2; d < 4; ++d)
    if (ins[d].is_static() && ins[d].get_length() != c.imgsz_h)
      Die(onnx + ": input has shape " + ins.to_string() + ", expected " + std::to_string(c.imgsz_h) +
          " (imgsz from " + imgsz_src + ")");
  const ov::PartialShape outs = model.output(0).get_partial_shape();
  if (outs.rank().is_dynamic() || outs.rank().get_length() != 3)
    Die(onnx + ": output has shape " + outs.to_string() + ", expected [batch, 4 + classes, anchors]");
  if (outs[1].is_static() && outs[1].get_length() != 4 + (int64_t)c.names.size())
    Die(onnx + ": output has shape " + outs.to_string() + ", expected dim 1 = " +
        std::to_string(4 + c.names.size()) + " (4 + " + std::to_string(c.names.size()) +
        " classes from " + (std::find(meta_keys.begin(), meta_keys.end(), "names") != meta_keys.end()
                                ? "the metadata" : "the built-in default names") + ")");

  // 4. Class map by name.
  c.cls_map.assign(c.names.size(), -1);
  std::string dropped;
  for (size_t i = 0; i < c.names.size(); ++i) {
    if (c.names[i] == "inline_formula") c.cls_map[i] = 1;
    else if (c.names[i] == "isolated_formula") c.cls_map[i] = 2;
    else dropped += (dropped.empty() ? "" : ", ") + std::to_string(i) + " " + c.names[i];
  }
  if (!dropped.empty()) Log("formula detector: unknown classes ignored (boxes dropped): " + dropped);

  std::string map;
  for (size_t i = 0; i < c.names.size(); ++i)
    map += (i ? ", " : "") + std::to_string(i) + " " + c.names[i] + (c.cls_map[i] < 0 ? " (ignored)" : "");
  c.log = "imgsz " + std::to_string(c.imgsz_h) + "x" + std::to_string(c.imgsz_w) + " (" +
          (imgsz_tuned ? "tuning" : src("imgsz")) + "), stride " + std::to_string(c.stride) + " (" +
          src("stride") + "), classes {" + map + "} (" + src("names") + "), end2end " +
          (c.end2end ? "true" : "false") + " (" + src("end2end") + "), task " + c.task + " (" +
          src("task") + "), " + r.Report();
  Log("formula detector config (" + onnx + ", " + tuning_path + "): " + c.log +
      "; \"default\" = no such ONNX metadata, the Ultralytics default is used");
  return c;
}

// ---- PP-OCR text models ----------------------------------------------------------------------------

const FlatJson& DetModelDefaults() {
  static const FlatJson d = {
      {"model", Value::String("PP-OCRv6_small_det")},
      {"mean", Value::Numbers({0.485, 0.456, 0.406})},
      {"std", Value::Numbers({0.229, 0.224, 0.225})},
      {"scale", Value::Number(0.00392156862745098)},
      {"thresh", Value::Number(0.2)},
      {"unclip_ratio", Value::Number(1.4)},
      {"preprocess", Value::String("ppocr_det")},
      {"postprocess", Value::String("db")},
  };
  return d;
}

const FlatJson& DetTuningDefaults() {
  static const FlatJson d = {
      {"limit", Value::Number(1280)},
      {"snap", Value::Number(32)},
      {"min_side", Value::Number(32)},
      {"color_order", Value::String("rgb")},
      {"box_thresh", Value::Number(0.35)},
      {"max_candidates", Value::Number(0)},
      {"min_component_px", Value::Number(16)},
      {"min_box_w", Value::Number(10)},
      {"min_box_h", Value::Number(6)},
      {"line_aspect", Value::Number(4)},
      {"line_min_w", Value::Number(80)},
  };
  return d;
}

const FlatJson& RecModelDefaults() {
  static const FlatJson d = {
      {"model", Value::String("PP-OCRv6_small_rec")},
      {"input_h", Value::Number(48)},
      {"color_order", Value::String("bgr")},
      {"preprocess", Value::String("ppocr_rec")},
      {"postprocess", Value::String("ctc")},
  };
  return d;
}

const FlatJson& RecTuningDefaults() {
  static const FlatJson d = {
      {"max_width", Value::Number(3200)},
      {"min_width", Value::Number(8)},
      {"crop_pad_px", Value::Number(2)},
      {"char_ink_contrast", Value::Number(16)},
      {"char_search_frac", Value::Number(0.3)},
      {"char_snap_cap_frac", Value::Number(0.15)},
  };
  return d;
}

TextDetConfig LoadTextDetConfig(const ov::Model& model, const std::string& onnx,
                                const std::string& json_path, const std::string& tuning_path) {
  TextDetConfig c;
  const ConfigFile mf = LoadConfigFile(json_path, "model", "text detector model facts");
  const ConfigFile tf = LoadConfigFile(tuning_path, "tuning", "text detector tuning");
  // Facts: det.json only. Tuned: det.tuning.json wins over det.json (the keys that ours
  // deliberately differ from inference.yml are box_thresh, max_candidates, color_order).
  ConfigFile overlay = mf;
  overlay.overlay = true;
  Resolver facts(DetModelDefaults(), {&mf});
  Resolver tuned(DetTuningDefaults(), {&overlay, &tf});
  const auto mean = facts.Nums("mean", 3, -10.0, 10.0);
  const auto stdv = facts.Nums("std", 3, 0.0, 1e3, true);
  for (size_t i = 0; i < 3; ++i) {
    c.mean[i] = (float)mean[i];
    c.stdv[i] = (float)stdv[i];
  }
  c.scale = facts.Num("scale", 0.0, 1.0, true);
  c.thresh = (float)facts.Num("thresh", 0.0, 1.0, true);
  c.unclip_ratio = (float)facts.Num("unclip_ratio", 0.0, 10.0, true);
  c.preprocess = facts.Str("preprocess");
  c.postprocess = facts.Str("postprocess");
  c.model = facts.Str("model");
  if (c.preprocess != "ppocr_det")
    Die("unsupported preprocess '" + c.preprocess + "' in " + json_path + " (known: ppocr_det)");
  if (c.postprocess != "db")
    Die("unsupported postprocess '" + c.postprocess + "' in " + json_path + " (known: db)");
  c.limit = (int)tuned.Int("limit", 32, 16384);
  c.bgr = tuned.Str("color_order", {"bgr", "rgb"}) == "bgr";
  c.box_thresh = (float)tuned.Num("box_thresh", 0.0, 1.0, true);
  c.max_candidates = (int)tuned.Int("max_candidates", 0, 10000000);
  c.snap = (int)tuned.Int("snap", 1, 1024);
  c.min_side = (int)tuned.Int("min_side", 1, 16384);
  c.min_component_px = (int)tuned.Int("min_component_px", 1, 1000000);
  c.min_box_w = (float)tuned.Num("min_box_w", 0.0, 1e4);
  c.min_box_h = (float)tuned.Num("min_box_h", 0.0, 1e4);
  c.line_aspect = (float)tuned.Num("line_aspect", 0.0, 1e3);
  c.line_min_w = (float)tuned.Num("line_min_w", 0.0, 1e5);
  tuned.WarnUnknown();

  // IR: one input [batch, 3, h, w]; output a probability map [batch, >= 1, h', w'].
  if (model.inputs().size() != 1) Die(onnx + ": expected 1 input, found " + std::to_string(model.inputs().size()));
  const ov::PartialShape ins = model.input(0).get_partial_shape();
  if (ins.rank().is_dynamic() || ins.rank().get_length() != 4 || (ins[1].is_static() && ins[1].get_length() != 3))
    Die(onnx + ": input has shape " + ins.to_string() + ", expected [batch, 3, height, width]");
  const ov::PartialShape outs = model.output(0).get_partial_shape();
  if (outs.rank().is_dynamic() || outs.rank().get_length() != 4 || (outs[1].is_static() && outs[1].get_length() < 1))
    Die(onnx + ": output has shape " + outs.to_string() + ", expected a probability map [batch, >=1, height, width]");

  c.log = facts.Report() + ", " + tuned.Report();
  Log("text det config (" + json_path + ", " + tuning_path + "): " + c.log);
  return c;
}

TextRecConfig LoadTextRecConfig(const ov::Model& model, const std::string& onnx,
                                const std::string& json_path, const std::string& tuning_path,
                                const std::string& keys_path, size_t n_keys) {
  TextRecConfig c;
  const ConfigFile mf = LoadConfigFile(json_path, "model", "text recogniser model facts");
  const ConfigFile tf = LoadConfigFile(tuning_path, "tuning", "text recogniser tuning");
  Resolver facts(RecModelDefaults(), {&mf});
  Resolver tuned(RecTuningDefaults(), {&tf});
  c.input_h = (int)facts.Int("input_h", 8, 1024);
  c.bgr = facts.Str("color_order", {"bgr", "rgb"}) == "bgr";
  c.preprocess = facts.Str("preprocess");
  c.postprocess = facts.Str("postprocess");
  c.model = facts.Str("model");
  if (c.preprocess != "ppocr_rec")
    Die("unsupported preprocess '" + c.preprocess + "' in " + json_path + " (known: ppocr_rec)");
  if (c.postprocess != "ctc")
    Die("unsupported postprocess '" + c.postprocess + "' in " + json_path + " (known: ctc)");
  c.max_width = (int)tuned.Int("max_width", 8, 100000);
  c.min_width = (int)tuned.Int("min_width", 1, 100000);
  std::string width_note;
  if (c.min_width > c.max_width) {
    const int dmin = (int)DefaultNumber(RecTuningDefaults(), "min_width");
    const int dmax = (int)DefaultNumber(RecTuningDefaults(), "max_width");
    Warn(tuning_path + ": 'min_width' = " + std::to_string(c.min_width) + " is larger than 'max_width' = " +
         std::to_string(c.max_width) + "; using the built-in defaults " + std::to_string(dmin) + " and " +
         std::to_string(dmax));
    c.min_width = dmin;
    c.max_width = dmax;
    width_note = " [min_width / max_width: default]";
  }
  c.crop_pad_px = (int)tuned.Int("crop_pad_px", 0, 1000);
  c.char_ink_contrast = (int)tuned.Int("char_ink_contrast", 0, 255);
  c.char_search_frac = (float)tuned.Num("char_search_frac", 0.0, 1.0);
  c.char_snap_cap_frac = (float)tuned.Num("char_snap_cap_frac", 0.0, 1.0);
  tuned.WarnUnknown();

  // IR: input [batch, 3, input_h, width]; output [batch, frames, keys + 1 (CTC blank)].
  if (model.inputs().size() != 1) Die(onnx + ": expected 1 input, found " + std::to_string(model.inputs().size()));
  const ov::PartialShape ins = model.input(0).get_partial_shape();
  if (ins.rank().is_dynamic() || ins.rank().get_length() != 4 || (ins[1].is_static() && ins[1].get_length() != 3))
    Die(onnx + ": input has shape " + ins.to_string() + ", expected [batch, 3, height, width]");
  if (ins[2].is_static() && ins[2].get_length() != c.input_h) {
    Warn(json_path + ": input_h " + std::to_string(c.input_h) + " but " + onnx + " has input shape " +
         ins.to_string() + "; using the model's height " + std::to_string(ins[2].get_length()));
    c.input_h = (int)ins[2].get_length();
  }
  const ov::PartialShape outs = model.output(0).get_partial_shape();
  if (outs.rank().is_dynamic() || outs.rank().get_length() != 3)
    Die(onnx + ": output has shape " + outs.to_string() + ", expected [batch, frames, classes]");
  if (outs[2].is_static() && (size_t)outs[2].get_length() != n_keys + 1)
    Die(onnx + ": output has shape " + outs.to_string() + ", expected last dim " +
        std::to_string(n_keys + 1) + " (" + std::to_string(n_keys) + " entries in " + keys_path +
        " + 1 CTC blank), found " + std::to_string(outs[2].get_length()));

  c.log = facts.Report() + ", " + tuned.Report() + width_note;
  Log("text rec config (" + json_path + ", " + tuning_path + "): " + c.log + ", keys " +
      std::to_string(n_keys) + " (" + keys_path + "), CTC blank 0");
  return c;
}

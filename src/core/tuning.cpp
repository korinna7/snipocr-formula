// Tuning values: the *.tuning.json reader, the precedence resolver and the formula / pipeline loaders.

#include "tuning.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "util.h"

namespace {

std::string NumStr(double v) {
  std::ostringstream os;
  os << v;
  return os.str();
}

std::string RangeStr(double lo, double hi, bool lo_open, bool integer) {
  return std::string(lo_open ? "(" : "[") + NumStr(lo) + ", " + NumStr(hi) + "]" +
         (integer ? " (integer)" : "");
}

std::string Raw(const Value& v) {
  switch (v.kind) {
    case Value::kNum: return NumStr(v.num);
    case Value::kStr: return "\"" + v.str + "\"";
    case Value::kBool: return v.b ? "true" : "false";
    case Value::kNull: return "null";
    case Value::kNumArr: {
      std::string s = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) s += (i ? ", " : "") + NumStr(v.arr[i]);
      return s + "]";
    }
    default: return "(not a plain value)";
  }
}

const char* EnvValue(const char* env) {
  const char* e = env ? std::getenv(env) : nullptr;
  return (e && *e) ? e : nullptr;
}

}  // namespace

bool ParseLong(const std::string& s, long* out) {
  char* end = nullptr;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0') return false;
  *out = v;
  return true;
}

bool ParseDouble(const std::string& s, double* out) {
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

ConfigFile LoadConfigFile(const std::string& path, const char* source, const char* what) {
  ConfigFile f;
  f.path = path;
  f.source = source;
  std::string err;
  switch (ReadFlatJson(path, f.kv, &err)) {
    case ReadResult::kOk:
      f.valid = true;
      break;
    case ReadResult::kMissing:
      Warn(path + " not found; using built-in defaults for " + what);
      break;
    case ReadResult::kMalformed:
      f.kv.clear();
      Warn(err + "; the whole file is ignored, using built-in defaults for " + what);
      break;
  }
  return f;
}

const Value* Resolver::FindInFiles(const char* key) {
  used_.insert(key);
  for (size_t i = files_.size(); i-- > 0;) {
    if (!files_[i]->valid) continue;
    for (const auto& [k, v] : files_[i]->kv)
      if (k == key) return &v;
  }
  return nullptr;
}

void Resolver::Note(const std::string& key, const std::string& value, const char* source) {
  report_ += (report_.empty() ? "" : ", ") + key + " " + value + " (" + source + ")";
}

// The value of `key` from the highest-priority valid file whose value passes `problem`, else the
// built-in default. Problems found on the way are added to `pending` (a bad value in a file, or the
// key missing in every loaded file); Finish warns about them once the final value is known.
const Value& Resolver::Settle(const char* key, const std::function<std::string(const Value&)>& problem,
                              std::vector<std::string>& pending, const char** source) {
  used_.insert(key);
  bool present = false;
  for (size_t i = files_.size(); i-- > 0;) {
    const ConfigFile* f = files_[i];
    if (!f->valid) continue;
    for (const auto& [k, v] : f->kv) {
      if (k != key) continue;
      present = true;
      const std::string why = problem(v);
      if (why.empty()) {
        *source = f->source;
        return v;
      }
      pending.push_back(f->path + ": '" + key + "' = " + Raw(v) + " " + why);
      break;
    }
  }
  if (!present) {
    std::string where;
    for (size_t i = files_.size(); i-- > 0;)
      if (files_[i]->valid && !files_[i]->overlay) where += (where.empty() ? "" : " and ") + files_[i]->path;
    if (!where.empty()) pending.push_back(where + ": key '" + key + "' is missing");
  }
  for (const auto& [k, v] : defaults_) {
    if (k != key) continue;
    const std::string why = problem(v);
    if (!why.empty()) Die("internal: built-in default of '" + std::string(key) + "' = " + Raw(v) + " " + why);
    *source = "default";
    return v;
  }
  Die("internal: no built-in default for '" + std::string(key) + "'");
}

void Resolver::Finish(const char* /*key*/, const std::vector<std::string>& pending, const Value& v,
                      const char* source) {
  for (const std::string& m : pending)
    Warn(m + "; using " + (v.kind == Value::kNull ? std::string("the model's own value") : Raw(v)) + " (" +
         source + ")");
}

namespace {

std::string EnvWhat(const char* env, const char* val, const char* key) {
  return std::string(env) + "='" + val + "' (overrides '" + key + "')";
}

}  // namespace

long Resolver::Int(const char* key, long lo, long hi, const char* env, bool clamp) {
  used_.insert(key);
  std::vector<std::string> pending;
  if (const char* e = EnvValue(env)) {
    long v = 0;
    const std::string range = RangeStr((double)lo, (double)hi, false, true);
    if (!ParseLong(e, &v)) {
      pending.push_back(EnvWhat(env, e, key) + " is not an integer");
    } else if (v < lo || v > hi) {
      if (clamp) {
        const long c = std::min(std::max(v, lo), hi);
        Warn(EnvWhat(env, e, key) + " is outside " + range + "; clamped to " + std::to_string(c));
        Note(key, std::to_string(c), "env");
        return c;
      }
      pending.push_back(EnvWhat(env, e, key) + " is outside " + range);
    } else {
      Note(key, std::to_string(v), "env");
      return v;
    }
  }
  const char* src = nullptr;
  const Value& v = Settle(key, [&](const Value& x) -> std::string {
    if (x.kind != Value::kNum || x.num != std::floor(x.num) || x.num < (double)lo || x.num > (double)hi)
      return "must be an integer in " + RangeStr((double)lo, (double)hi, false, false);
    return "";
  }, pending, &src);
  Finish(key, pending, v, src);
  Note(key, std::to_string((long)v.num), src);
  return (long)v.num;
}

double Resolver::Num(const char* key, double lo, double hi, bool lo_open, const char* env, bool clamp) {
  used_.insert(key);
  auto ok = [&](double x) { return (lo_open ? x > lo : x >= lo) && x <= hi; };
  std::vector<std::string> pending;
  if (const char* e = EnvValue(env)) {
    double v = 0;
    const std::string range = RangeStr(lo, hi, lo_open, false);
    if (!ParseDouble(e, &v)) {
      pending.push_back(EnvWhat(env, e, key) + " is not a number");
    } else if (!ok(v)) {
      if (clamp && !lo_open) {
        const double c = std::min(std::max(v, lo), hi);
        Warn(EnvWhat(env, e, key) + " is outside " + range + "; clamped to " + NumStr(c));
        Note(key, NumStr(c), "env");
        return c;
      }
      pending.push_back(EnvWhat(env, e, key) + " is outside " + range);
    } else {
      Note(key, NumStr(v), "env");
      return v;
    }
  }
  const char* src = nullptr;
  const Value& v = Settle(key, [&](const Value& x) -> std::string {
    if (x.kind != Value::kNum || !ok(x.num)) return "must be a number in " + RangeStr(lo, hi, lo_open, false);
    return "";
  }, pending, &src);
  Finish(key, pending, v, src);
  Note(key, NumStr(v.num), src);
  return v.num;
}

bool Resolver::Flag(const char* key, const char* env) {
  used_.insert(key);
  std::vector<std::string> pending;
  if (const char* e = EnvValue(env)) {
    long v = 0;
    if (!ParseLong(e, &v) || (v != 0 && v != 1)) {
      pending.push_back(EnvWhat(env, e, key) + " must be 0 or 1");
    } else {
      Note(key, v ? "true" : "false", "env");
      return v == 1;
    }
  }
  const char* src = nullptr;
  const Value& v = Settle(key, [](const Value& x) -> std::string {
    if (x.kind == Value::kBool || (x.kind == Value::kNum && (x.num == 0.0 || x.num == 1.0))) return "";
    return "must be true or false";
  }, pending, &src);
  Finish(key, pending, v, src);
  const bool b = v.kind == Value::kBool ? v.b : v.num == 1.0;
  Note(key, b ? "true" : "false", src);
  return b;
}

std::string Resolver::Str(const char* key, const std::vector<std::string>& allowed) {
  std::vector<std::string> pending;
  const char* src = nullptr;
  const Value& v = Settle(key, [&](const Value& x) -> std::string {
    bool ok = x.kind == Value::kStr;
    if (ok && !allowed.empty()) {
      ok = false;
      for (const std::string& a : allowed) ok = ok || a == x.str;
    }
    if (ok) return "";
    std::string want = "a string";
    if (!allowed.empty()) {
      want = "one of";
      for (const std::string& a : allowed) want += " \"" + a + "\"";
    }
    return "must be " + want;
  }, pending, &src);
  Finish(key, pending, v, src);
  Note(key, v.str, src);
  return v.str;
}

std::vector<double> Resolver::Nums(const char* key, size_t n, double lo, double hi, bool lo_open, bool integer) {
  std::vector<std::string> pending;
  const char* src = nullptr;
  const Value& v = Settle(key, [&](const Value& x) -> std::string {
    bool ok = x.kind == Value::kNumArr && x.arr.size() == n;
    if (ok)
      for (double d : x.arr) ok = ok && (lo_open ? d > lo : d >= lo) && d <= hi && (!integer || d == std::floor(d));
    if (ok) return "";
    return "must be an array of " + std::to_string(n) + (integer ? " integers in " : " numbers in ") +
           RangeStr(lo, hi, lo_open, false);
  }, pending, &src);
  Finish(key, pending, v, src);
  Note(key, Raw(v), src);
  return v.arr;
}

std::optional<long> Resolver::OptInt(const char* key, long lo, long hi) {
  const Value* v = FindInFiles(key);
  if (!v) return std::nullopt;
  if (v->kind != Value::kNum || v->num != std::floor(v->num) || v->num < (double)lo || v->num > (double)hi) {
    Warn("'" + std::string(key) + "' = " + Raw(*v) + " must be an integer in " +
         RangeStr((double)lo, (double)hi, false, false) + "; ignored");
    return std::nullopt;
  }
  return (long)v->num;
}

const Value& Resolver::Custom(const char* key, const std::function<std::string(const Value&)>& problem) {
  std::vector<std::string> pending;
  const char* src = nullptr;
  const Value& v = Settle(key, problem, pending, &src);
  Finish(key, pending, v, src);
  Note(key, v.kind == Value::kNull ? "null" : Raw(v), src);
  return v;
}

void Resolver::WarnUnknown() {
  std::string known;
  for (const auto& [k, v] : defaults_) known += (known.empty() ? "" : ", ") + k;
  for (const ConfigFile* f : files_) {
    if (!f->valid || std::string(f->source) != "tuning") continue;
    for (const auto& [k, v] : f->kv) {
      if (k.rfind("//", 0) == 0 || used_.count(k)) continue;
      Warn(f->path + ": unknown key '" + k + "' is ignored (typo? known keys: " + known + ")");
    }
  }
}

double DefaultNumber(const FlatJson& table, const char* key) {
  for (const auto& [k, v] : table)
    if (k == key && v.kind == Value::kNum) return v.num;
  Die("internal: no numeric built-in default for '" + std::string(key) + "'");
}

namespace {

bool SameValue(const Value& a, const Value& b) {
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case Value::kNum: return a.num == b.num;
    case Value::kStr: return a.str == b.str;
    case Value::kBool: return a.b == b.b;
    case Value::kNumArr: return a.arr == b.arr;
    default: return true;
  }
}

}  // namespace

std::vector<std::string> DiffAgainstDefaults(const std::string& path, const FlatJson& defaults) {
  std::vector<std::string> out;
  FlatJson kv;
  std::string err;
  const ReadResult r = ReadFlatJson(path, kv, &err);
  if (r == ReadResult::kMissing) return {path + ": not found"};
  if (r == ReadResult::kMalformed) return {err};
  for (const auto& [k, v] : kv) {
    if (k.rfind("//", 0) == 0) continue;
    const Value* d = nullptr;
    for (const auto& [dk, dv] : defaults)
      if (dk == k) d = &dv;
    if (!d) out.push_back("unknown key '" + k + "' (not in the built-in defaults)");
    else if (!SameValue(v, *d))
      out.push_back("'" + k + "' = " + Raw(v) + " differs from the built-in default " + Raw(*d));
  }
  for (const auto& [dk, dv] : defaults) {
    bool found = false;
    for (const auto& [k, v] : kv) found = found || k == dk;
    if (!found) out.push_back("key '" + dk + "' is missing in the file (built-in default " + Raw(dv) + ")");
  }
  return out;
}

// ---- pipeline -----------------------------------------------------------------------------------

const FlatJson& PipelineTuningDefaults() {
  static const FlatJson d = {
      {"threads", Value::Number(4)},
      {"pcore_only", Value::Bool(true)},
      {"cpu_pin", Value::Bool(false)},
      {"auto_whole", Value::Number(0)},
      {"fp_gate", Value::Bool(false)},
      {"fp_gate_thr", Value::Number(0.95)},
      {"tile_trigger_px", Value::Number(8)},
      {"tile_max_lb_short", Value::Number(400)},
      {"tile_target_px", Value::Number(16)},
      {"tile_step_ratio", Value::Number(0.5)},
      {"edge_margin_text_px", Value::Number(2)},
      {"edge_margin_formula_px", Value::Number(2)},
      {"mfd_border_pad", Value::Number(1.0)},
      {"mfd_border_pad_px", Value::Number(16)},
      {"mfd_border_check_below", Value::Number(0.7)},
      {"merge_max_boxes", Value::Number(300)},
      {"merge_contain_frac", Value::Number(0.70)},
      {"seam_gap_px", Value::Number(4)},
      {"seam_vert_iou", Value::Number(0.5)},
      {"text_merge_nms_iou", Value::Number(0.5)},
      {"formula_dedupe_iou", Value::Number(0.45)},
      {"slice_formula_pad_px", Value::Number(2)},
      {"slice_min_overlap", Value::Number(0.35)},
      {"slice_min_span_px", Value::Number(14)},
      {"line_overlap", Value::Number(0.5)},
      {"column_split", Value::Bool(true)},
      {"column_gutter_ratio", Value::Number(1.5)},
      {"column_min_lines", Value::Number(3)},
      {"column_max_cols", Value::Number(2)},
      {"column_min_width_ratio", Value::Number(5.0)},
      {"column_table_align", Value::Number(0.8)},
      {"column_max_depth", Value::Number(3)},
      {"bracket_reconcile", Value::Bool(true)},
  };
  return d;
}

void LoadPipelineTuning(const std::string& path, PipelineTuning& t) {
  const ConfigFile f = LoadConfigFile(path, "tuning", "pipeline tuning");
  Resolver r(PipelineTuningDefaults(), {&f});
  t.threads = (int)r.Int("threads", 1, 256);
  t.pcore_only = r.Flag("pcore_only", "SNIPOCR_PCORE_ONLY");
  t.cpu_pin = r.Flag("cpu_pin", "SNIPOCR_CPU_PIN");
  t.auto_whole = (float)r.Num("auto_whole", 0.0, 1.0, false, "SNIPOCR_AUTO_WHOLE", true);
  t.fp_gate = r.Flag("fp_gate", "SNIPOCR_FP_GATE");
  t.fp_gate_thr = (float)r.Num("fp_gate_thr", 0.0, 1.0, false, "SNIPOCR_FP_GATE_THR");
  t.tile_trigger_px = (float)r.Num("tile_trigger_px", 0.0, 1e4, true);
  t.tile_target_px = (float)r.Num("tile_target_px", 1.0, 1e4);
  t.tile_max_lb_short = (float)r.Num("tile_max_lb_short", 0.0, 1e5);
  t.tile_step_ratio = r.Num("tile_step_ratio", 0.0, 1.0, true);
  t.edge_margin_text_px = (float)r.Num("edge_margin_text_px", 0.0, 1e3);
  t.edge_margin_formula_px = (float)r.Num("edge_margin_formula_px", 0.0, 1e3);
  t.mfd_border_pad = (float)r.Num("mfd_border_pad", 0.0, 10.0, false, "SNIPOCR_MFD_BORDER_PAD");
  t.mfd_border_pad_px = (float)r.Num("mfd_border_pad_px", 0.0, 1e3);
  t.mfd_border_check_below = (float)r.Num("mfd_border_check_below", 0.0, 1.01);
  t.merge_max_boxes = (int)r.Int("merge_max_boxes", 1, 1000000);
  t.merge_contain_frac = (float)r.Num("merge_contain_frac", 0.0, 1.0);
  t.seam_gap_px = (float)r.Num("seam_gap_px", 0.0, 1e4);
  t.seam_vert_iou = (float)r.Num("seam_vert_iou", 0.0, 1.0);
  t.text_merge_nms_iou = (float)r.Num("text_merge_nms_iou", 0.0, 1.0);
  t.formula_dedupe_iou = (float)r.Num("formula_dedupe_iou", 0.0, 1.0);
  t.slice_formula_pad_px = (float)r.Num("slice_formula_pad_px", 0.0, 1e3);
  t.slice_min_overlap = (float)r.Num("slice_min_overlap", 0.0, 1.0);
  t.slice_min_span_px = (float)r.Num("slice_min_span_px", 0.0, 1e4);
  t.line_overlap = (float)r.Num("line_overlap", 0.0, 1.0);
  t.column_split = r.Flag("column_split", "SNIPOCR_COLUMN_SPLIT");
  t.column_gutter_ratio = (float)r.Num("column_gutter_ratio", 0.1, 100.0);
  t.column_min_lines = (int)r.Int("column_min_lines", 2, 1000);
  t.column_max_cols = (int)r.Int("column_max_cols", 2, 20);
  t.column_min_width_ratio = (float)r.Num("column_min_width_ratio", 0.0, 100.0);
  t.column_table_align = (float)r.Num("column_table_align", 0.0, 1.01);
  t.column_max_depth = (int)r.Int("column_max_depth", 1, 10);
  t.bracket_reconcile = r.Flag("bracket_reconcile");
  r.WarnUnknown();
  t.report = r.Report();
  Log("pipeline config (" + path + "): " + t.report);
}

// ---- plus-M -------------------------------------------------------------------------------------

const FlatJson& FormulaTuningDefaults() {
  static const FlatJson d = {
      {"batch", Value::Number(64)},
      {"threads", Value::Number(8)},
      {"min_jobs", Value::Number(3)},
      {"tail_threads", Value::Number(4)},
      {"tail_rows", Value::Number(8)},
      {"legacy_streams", Value::Number(8)},
      {"cap_ratio", Value::Number(1.5)},
      {"cap_min", Value::Number(256)},
      {"repeat", Value::Number(16)},
      {"repeat_max_period", Value::Number(8)},
      {"lowdiv_w", Value::Number(256)},
      {"lowdiv_d", Value::Number(5)},
      {"pre_max_mb", Value::Number(32)},
      {"crop_pad_frac", Value::Number(0.08)},
      {"crop_stop_at_words", Value::Bool(true)},
      {"crop_stop_at_lines", Value::Bool(true)},
  };
  return d;
}

void LoadFormulaTuning(const std::string& path, FormulaTuning& t) {
  const ConfigFile f = LoadConfigFile(path, "tuning", "formula tuning");
  Resolver r(FormulaTuningDefaults(), {&f});
  t.batch = (int)r.Int("batch", 1, 64, "SNIPOCR_PLUSM_BATCH", true);
  t.threads = (int)r.Int("threads", 1, 256, "SNIPOCR_PLUSM_THREADS");
  t.min_jobs = (int)r.Int("min_jobs", 2, 100000, "SNIPOCR_PLUSM_MIN_JOBS", true);
  t.tail_threads = (int)r.Int("tail_threads", 0, 256, "SNIPOCR_PLUSM_TAIL_THREADS", true);
  t.tail_rows = (int)r.Int("tail_rows", 1, 64, "SNIPOCR_PLUSM_TAIL_ROWS", true);
  t.cap_ratio = (float)r.Num("cap_ratio", 0.0, 1e4, false, "SNIPOCR_PLUSM_CAP_RATIO", true);
  t.cap_min = (int)r.Int("cap_min", 1, 1000000, "SNIPOCR_PLUSM_CAP_MIN", true);
  t.repeat = (int)r.Int("repeat", 0, 1000000, "SNIPOCR_PLUSM_REPEAT", true);
  t.repeat_max_period = (int)r.Int("repeat_max_period", 1, 64);
  // lowdiv: two keys in the file, one "W,D" variable ("0" = off) in the environment.
  t.lowdiv_w = (int)r.Int("lowdiv_w", 0, 4096);
  t.lowdiv_d = (int)r.Int("lowdiv_d", 0, 16);
  if (const char* e = EnvValue("SNIPOCR_PLUSM_LOWDIV")) {
    const std::string s = e;
    const size_t comma = s.find(',');
    long w = 0, d = 0;
    const bool off = s == "0";
    const bool ok = off || (comma != std::string::npos && ParseLong(s.substr(0, comma), &w) &&
                            ParseLong(s.substr(comma + 1), &d) && w >= 1 && w <= 4096 && d >= 1 && d <= 16);
    if (!ok) {
      Warn("SNIPOCR_PLUSM_LOWDIV='" + s + "' (overrides 'lowdiv_w' and 'lowdiv_d') must be \"W,D\" "
           "(W in [1, 4096], D in [1, 16]) or \"0\" (off); ignored, using lowdiv_w " + std::to_string(t.lowdiv_w) +
           ", lowdiv_d " + std::to_string(t.lowdiv_d));
    } else {
      t.lowdiv_w = off ? 0 : (int)w;
      t.lowdiv_d = off ? 0 : (int)d;
      r.Note("lowdiv_w", std::to_string(t.lowdiv_w), "env");
      r.Note("lowdiv_d", std::to_string(t.lowdiv_d), "env");
    }
  }
  t.pre_max_mb = r.Num("pre_max_mb", 1.0, 1e5, false, "SNIPOCR_PLUSM_PRE_MAX_MB");
  t.legacy_streams = (int)r.Int("legacy_streams", 1, 64);
  t.crop_pad_frac = (float)r.Num("crop_pad_frac", 0.0, 1.0);
  t.crop_stop_at_words = r.Flag("crop_stop_at_words");
  t.crop_stop_at_lines = r.Flag("crop_stop_at_lines");
  r.WarnUnknown();
  t.report = r.Report();
  Log("formula tuning (" + path + "): " + t.report);
}

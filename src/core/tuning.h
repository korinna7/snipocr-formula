// Tuning values: our own policy numbers (not model facts), read from the *.tuning.json files in
// src/config/ (copied beside the models by the build) and the Resolver that applies the
// precedence  built-in default < model facts (IR / metadata / model.json / det.json / rec.json)
//             < tuning file < environment variable.
// The files are the primary source and the reference values; every component also has a built-in
// defaults table next to its loader (equal to the shipped file). Missing or invalid configuration
// never stops a run: it logs a "warning:" line and the default is used. Only a setting that cannot
// run correctly (unsupported pre/postprocess, wrong model shapes) is fatal.
#pragma once

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "flat_json.h"

// One config file of a component. A missing or malformed file is warned about once by
// LoadConfigFile and comes back with valid == false (and no keys).
struct ConfigFile {
  std::string path;
  const char* source = "tuning";  // "model" or "tuning": names the layer in the log line
  FlatJson kv;
  bool valid = false;
  // True for a model-facts file that is only searched for keys it normally does not hold (det.json
  // next to det.tuning.json): a key missing there is not worth a warning.
  bool overlay = false;
};
// `what` names the component in the warning, e.g. "pipeline tuning".
ConfigFile LoadConfigFile(const std::string& path, const char* source, const char* what);

// Typed, range-checked access to the layers, searched from the highest priority down: environment
// variable (per call), then the valid files last-added first, then the built-in `defaults` table.
// A value that is not valid in a file or the environment is warned about (file / variable, key,
// value) and the next layer is used. A key that is missing in a loaded file is warned about too.
// Each resolved value is recorded with its source for the one-line log of the component (Report).
// Keys of a "tuning" file that no getter asked for are reported by WarnUnknown (typo detection).
class Resolver {
 public:
  // `files` in ascending priority (model facts first, the tuning file last); they must outlive it.
  Resolver(const FlatJson& defaults, std::vector<const ConfigFile*> files)
      : defaults_(defaults), files_(std::move(files)) {}

  // Raw value of `key` in the highest-priority valid file that has it (nullptr: none).
  const Value* FindInFiles(const char* key);

  // `clamp`: an out-of-range number in the environment variable is clamped to [lo, hi] with a
  // warning (variables that were clamped before); otherwise it is ignored with a warning.
  long Int(const char* key, long lo, long hi, const char* env = nullptr, bool clamp = false);
  double Num(const char* key, double lo, double hi, bool lo_open = false, const char* env = nullptr,
             bool clamp = false);
  bool Flag(const char* key, const char* env = nullptr);  // true/false or 0/1 (env: 0 / 1)
  std::string Str(const char* key, const std::vector<std::string>& allowed = {});
  std::vector<double> Nums(const char* key, size_t n, double lo, double hi, bool lo_open = false,
                           bool integer = false);
  // The default table holds no such key: only a valid value in a file counts (a bad one is warned
  // about and ignored).
  std::optional<long> OptInt(const char* key, long lo, long hi);
  // Any value accepted by `problem` ("" = fine, else the reason); a null in the defaults means
  // "the model's own value". Used for mfd imgsz.
  const Value& Custom(const char* key, const std::function<std::string(const Value&)>& problem);

  // Records a value that the caller resolved itself (for example SNIPOCR_PLUSM_LOWDIV).
  void Note(const std::string& key, const std::string& value, const char* source);
  // Warns about a key of a "tuning" file that no getter asked for and that is not a "//" comment.
  void WarnUnknown();
  // "key value (source), ..." in the order the values were resolved.
  const std::string& Report() const { return report_; }

 private:
  const Value& Settle(const char* key, const std::function<std::string(const Value&)>& problem,
                      std::vector<std::string>& pending, const char** source);
  void Finish(const char* key, const std::vector<std::string>& pending, const Value& v, const char* source);
  const FlatJson& defaults_;
  std::vector<const ConfigFile*> files_;
  std::set<std::string> used_;
  std::string report_;
};

// The built-in default of `key` in `table` (a number; Die when the table has no such number: a bug).
double DefaultNumber(const FlatJson& table, const char* key);

// Strict number parsing of an environment variable (whole string, no trailing text).
bool ParseLong(const std::string& s, long* out);
bool ParseDouble(const std::string& s, double* out);

// Compares the tuning file `path` with its built-in `defaults` table: one line per key that differs
// from the default or that the table does not know (typo); empty when they agree. A file that
// cannot be read gives one line. Used by --self-test-merge on the shipped src/config/*.tuning.json.
std::vector<std::string> DiffAgainstDefaults(const std::string& path, const FlatJson& defaults);

// ---- models/pipeline.tuning.json ---------------------------------------------------------------
struct PipelineTuning {
  // Runtime.
  int threads;          // inference threads of the mfd / det / rec models, and of plus-M for few crops
  bool pcore_only;      // SNIPOCR_PCORE_ONLY: keep inference on the performance cores (hybrid CPUs)
  bool cpu_pin;         // SNIPOCR_CPU_PIN: pin OpenVINO CPU threads to cores (ENABLE_CPU_PINNING)
  float auto_whole;     // SNIPOCR_AUTO_WHOLE: whole-snip shortcut coverage, 0 = off
  bool fp_gate;         // SNIPOCR_FP_GATE: text-recognise inline formula boxes, demote plain text
  float fp_gate_thr;    // SNIPOCR_FP_GATE_THR: recogniser score from which a box is demoted
  // Tiling windows.
  float tile_trigger_px;      // tile when the shrunk text height is below this
  float tile_target_px;       // window size makes the text this high in the letterbox
  float tile_max_lb_short;    // no tiling when the letterboxed short side is at least this
  double tile_step_ratio;     // window step = size * ratio (overlap = 1 - ratio)
  float edge_margin_text_px;      // text det: a box this close to an inner window edge is a seam fragment
  float edge_margin_formula_px;   // formula det: the same, in letterbox px (divided by the scale)
  // Background border around the snip before formula detection.
  float mfd_border_pad;       // SNIPOCR_MFD_BORDER_PAD: border width as a multiple of the text height, 0 = off
  float mfd_border_pad_px;    // minimum border width in px (also used when no text height is known)
  float mfd_border_check_below;  // only formula boxes scoring below this are checked
  // Merge of boxes from neighbouring windows.
  int merge_max_boxes;        // per-class NMS keeps at most this many boxes
  float merge_contain_frac;   // a box this much inside a larger one of its class is dropped
  float seam_gap_px;          // fragments of one class at most this far apart are joined
  float seam_vert_iou;        // ... when their vertical IoU is above this
  float text_merge_nms_iou;   // NMS IoU of the merged text boxes (formula boxes use the mfd nms)
  float formula_dedupe_iou;   // cross-class formula dedupe IoU threshold
  // Cutting formulas out of text lines.
  float slice_formula_pad_px;  // formula box widened by this on both sides
  float slice_min_overlap;     // a formula cuts a line when it covers this fraction of its height
  float slice_min_span_px;     // pieces of a text line narrower than this are dropped
  // Reading order.
  float line_overlap;         // a piece joins the open line with the largest overlap >= this fraction of the smaller height
  bool column_split;          // SNIPOCR_COLUMN_SPLIT: split side-by-side column bands into column blocks
  float column_gutter_ratio;  // minimum horizontal gutter width (multiple of median line height)
  int column_min_lines;       // minimum consecutive lines a vertical gutter must span
  int column_max_cols;        // table guard: bands with more than this many columns stay in row order
  float column_min_width_ratio;  // table guard: reject split when a column's median line width is below this * median line height
  float column_table_align;   // table guard: a sub-table blocks the split only when this fraction of pieces lines up across the gutter
  int column_max_depth;       // levels of column splitting (1 = split once, no recursion into columns)
  bool bracket_reconcile;     // one owner per bracket next to a formula (LaTeX bracket balance decides)
  std::string report;
};

// Built-in defaults of models/pipeline.tuning.json (the same values as src/config/pipeline.tuning.json).
const FlatJson& PipelineTuningDefaults();
// Loads `path` (missing or invalid: warning, built-in defaults), logs one line.
void LoadPipelineTuning(const std::string& path, PipelineTuning& t);

// ---- models/plus-M/tuning.json -------------------------------------------------------------------
struct FormulaTuning {
  int batch;              // SNIPOCR_PLUSM_BATCH: max rows decoded together
  int threads;            // SNIPOCR_PLUSM_THREADS: total threads for min_jobs or more crops
  int min_jobs;           // SNIPOCR_PLUSM_MIN_JOBS: fewer crops than this use the pipeline threads
  int tail_threads;       // SNIPOCR_PLUSM_TAIL_THREADS: head threads once few rows remain (0 = off)
  int tail_rows;          // SNIPOCR_PLUSM_TAIL_ROWS: "few" = at most this many running rows
  float cap_ratio;        // SNIPOCR_PLUSM_CAP_RATIO: max tokens per pixel of crop width (0 = off)
  int cap_min;            // SNIPOCR_PLUSM_CAP_MIN: floor of the step cap
  int repeat;             // SNIPOCR_PLUSM_REPEAT: repeats of one n-gram that end a row (0 = off)
  int repeat_max_period;  // longest n-gram the repeat rule looks for
  int lowdiv_w;           // SNIPOCR_PLUSM_LOWDIV "W,D": a row ends when its last W tokens ...
  int lowdiv_d;           //   ... use at most D distinct ids (0 = off)
  double pre_max_mb;      // SNIPOCR_PLUSM_PRE_MAX_MB: largest intermediate image of the PaddleX preprocess
  int legacy_streams;     // concurrent head streams of the legacy head_kv fallback
  float crop_pad_frac;    // formula crop = detector box widened by this fraction on every side
  bool crop_stop_at_words;  // horizontal padding stops at same-line letters / digits and formula boxes
  bool crop_stop_at_lines;  // vertical padding stops at text spans / formula boxes above and below
  std::string report;
};

// Built-in defaults of models/plus-M/tuning.json (src/config/formula.tuning.json).
const FlatJson& FormulaTuningDefaults();
void LoadFormulaTuning(const std::string& path, FormulaTuning& t);

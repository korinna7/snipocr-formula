// Command-line and environment settings (Args) and their parser.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tuning.h"

struct Args {
  std::vector<std::string> flags;  // flags as given (no positionals), forwarded to a live worker
  std::string live_pin;            // --live-pin <hex>: run as the live worker for this pin
  long live_parent = 0;            // --live-parent <pid>: the snipocr that started this worker
  std::string input;
  std::string output;
  std::string mfd;
  std::string det;
  std::string rec;
  std::string keys;
  std::string backbone;
  std::string head;       // legacy head (head_kv.xml), fallback only: cross-attention recomputed every step
  std::string cross_kv;   // cross-KV head, part 1: encoder_outputs -> cross K/V, once per crop
  std::string head_step;  // cross-KV head, part 2: masked single step with per-row positions
  std::string vocab;
  std::string model_json;  // model.json beside vocab.tsv: formula model config (see model_config.h)
  std::string det_json;    // models/ppocr/det.json, rec.json: text model configs made by make_assets.py
  std::string rec_json;
  std::string tuning_formula;   // models/plus-M/tuning.json (see tuning.h)
  std::string tuning_mfd;       // models/mfd.tuning.json
  std::string tuning_det;       // models/ppocr/det.tuning.json
  std::string tuning_rec;       // models/ppocr/rec.tuning.json
  std::string tuning_pipeline;  // models/pipeline.tuning.json
  std::string plusm_fp16_dir;  // models/plus-M
  std::string plusm_int8_dir;  // models/plus-M-int8
  std::string cache_dir;
  std::string log_path;
  std::string overlay;
  std::string formula_list;  // --formula-list <txt> <out>: plus-M on listed images, no detection
  bool json = false;
  bool det_only = false;
  bool no_tile = false;
  bool tile = false;       // force tiling (tests)
  int columns = -1;        // --columns 1 / --no-columns 0 (wins); -1 = column_split of pipeline.tuning.json
  bool text_only = false;  // formula det + text det + text rec, no plus-M
  bool formula_only = false;  // --formula: no detectors, whole snip to plus-M
  bool no_mfd = false;        // text mode without models/mfd.onnx (set by ResolveModels): no formula boxes
  std::vector<std::string> fallbacks;  // "fallback: ..." lines from ResolveModels, logged by main
  bool plusm_int8 = false;    // SNIPOCR_PLUSM_INT8: INT8 weight-only IR from models/plus-M-int8/
  bool plusm_legacy = false;  // legacy head_kv decoder (set by ResolveModels when cross_kv/head_step are missing)
  bool fast = false;          // --fast: INT8 files when installed (SNIPOCR_PLUSM_INT8 overrides)
  // Tuning values, filled by LoadTuning (called by main after ResolveModels). No defaults live in
  // code: the values come from the *.tuning.json files (src/config/), see tuning.h.
  PipelineTuning pt{};        // models/pipeline.tuning.json: always loaded
  FormulaTuning ft{};         // models/plus-M/tuning.json: loaded when plus-M is used
};

// Precision and mode fallback over the installed models (called at the end of Parse).
void ResolveModels(Args& a);

// Loads the tuning files the resolved mode needs into a.pt / a.ft (Die when one is missing or
// invalid) and logs one line per file. The mfd / det / rec tuning files are read with their
// models (snipocr.cpp).
void LoadTuning(Args& a);

Args Parse(int argc, char** argv);

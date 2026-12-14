// Command-line and environment settings (Args) and their parser.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "args.h"
#include "tuning.h"
#include "util.h"

static void Usage() {
  std::cerr << "Usage: snipocr <input|stdin> <output|stdout> [--json] "
               "[--auto|--text|--formula] [--fast] [--columns|--no-columns] [--no-tile|--tile]\n"
               "Developer options: --det-only, --formula-list <list.txt> <out>, --overlay PATH, "
               "--self-test-merge\n";
}

namespace {

bool HaveIr(const std::string& xml) {
  return fs::exists(xml) && fs::exists(fs::path(xml).replace_extension(".bin"));
}

// The missing path to name for an IR: the .xml, or the .bin when only the weights are gone.
std::string MissingIr(const std::string& xml) {
  return fs::exists(xml) ? fs::path(xml).replace_extension(".bin").string() : xml;
}

std::string Join(const std::vector<std::string>& v) {
  std::string s;
  for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
  return s;
}

}  // namespace

// Settles which installed models this run uses and which fallbacks apply.
// 1. Precision (per plus-M IR file: backbone, cross_kv, head_step, head_kv): the preferred
//    precision (INT8 for --fast or SNIPOCR_PLUSM_INT8=1, else FP16; SNIPOCR_PLUSM_INT8=0 forces
//    FP16) if installed, else the other one. Sets plusm_int8 from the files finally chosen.
// 1b. Head: the cross-KV head (cross_kv + head_step, any precision mix) if both resolve; else the
//    older single-graph head_kv decoder ("legacy", plusm_legacy; slower, no switch selects it) if head_kv resolves.
//    A set that lacks the backbone, the head files of the head in use (in both precisions) or the
//    vocab is "no plus-M set".
//    The plus-M set also needs models/plus-M/vocab.tsv. The generated model.json / det.json /
//    rec.json (make_assets.py) and the tuning files are not needed here: a missing one is a
//    warning when it is read and the built-in defaults are used.
// 2. Mode: --auto / --text / --formula fall back to whichever of text and formula the installed
//    models allow; --text without mfd.onnx runs without the formula detector (no_mfd).
//    Nothing usable is an error that lists the missing files.
// Every fallback adds one "fallback: ..." line to a.fallbacks (main logs them).
void ResolveModels(Args& a) {
  bool want_int8 = a.fast;
  if (const char* e = std::getenv("SNIPOCR_PLUSM_INT8"); e && *e) {
    long v = 0;
    if (ParseLong(e, &v) && (v == 0 || v == 1)) want_int8 = v == 1;
    else Warn(std::string("SNIPOCR_PLUSM_INT8='") + e + "' must be 0 or 1; ignored, using " +
              (a.fast ? "INT8 (--fast)" : "FP16"));
  }

  // Index: 0 backbone, 1 cross_kv, 2 head_step, 3 head (legacy head_kv, fallback only).
  std::string* const files[4] = {&a.backbone, &a.cross_kv, &a.head_step, &a.head};
  bool is_int8[4] = {false, false, false, false};
  bool alt[4] = {false, false, false, false};  // preferred precision missing, other one used
  std::string preferred[4];
  for (int i = 0; i < 4; ++i) {
    const std::string name = fs::path(*files[i]).filename().string();
    const std::string fp = (fs::path(a.plusm_fp16_dir) / name).string();
    const std::string i8 = (fs::path(a.plusm_int8_dir) / name).string();
    const std::string& pref = want_int8 ? i8 : fp;
    const std::string& other = want_int8 ? fp : i8;
    preferred[i] = pref;
    if (HaveIr(pref)) {
      *files[i] = pref;
      is_int8[i] = want_int8;
    } else if (HaveIr(other)) {
      *files[i] = other;
      is_int8[i] = !want_int8;
      alt[i] = true;
    } else {
      *files[i] = fp;  // missing in both precisions: name the FP16 path in messages
    }
  }
  // Head choice: the cross-KV pair if complete, else head_kv if installed, else (neither) the
  // cross-KV pair is reported as missing.
  const bool cross_ok = HaveIr(a.cross_kv) && HaveIr(a.head_step);
  a.plusm_legacy = !cross_ok && HaveIr(a.head);
  std::string legacy_note;
  if (a.plusm_legacy) {
    std::vector<std::string> no_cross;
    for (const std::string* f : {&a.cross_kv, &a.head_step})
      if (!HaveIr(*f)) no_cross.push_back(MissingIr(*f));
    legacy_note = "fallback: " + Join(no_cross) +
                  " missing; using the legacy head_kv decoder (slower)";
  }
  const std::vector<int> in_use = a.plusm_legacy ? std::vector<int>{0, 3} : std::vector<int>{0, 1, 2};
  std::vector<std::string> missing_plusm, alt_files;
  a.plusm_int8 = false;
  for (int i : in_use) {
    if (!HaveIr(*files[i])) missing_plusm.push_back(MissingIr(*files[i]));
    if (is_int8[i]) a.plusm_int8 = true;
    // cross_kv has no INT8 copy by design (only head_step and the backbone are), so FP16 there is normal.
    if (alt[i] && !(want_int8 && i == 1)) alt_files.push_back(preferred[i]);
  }
  if (!fs::exists(a.vocab)) missing_plusm.push_back(a.vocab);
  const bool plusm_ok = missing_plusm.empty();

  std::string precision_note;
  if (!alt_files.empty() && plusm_ok)
    precision_note = std::string("fallback: ") + (want_int8 ? "INT8" : "FP16") +
                     " plus-M file(s) missing: " + Join(alt_files) + "; using " +
                     (want_int8 ? "FP16" : "INT8") + " for them";

  if (a.det_only) return;  // detectors only: no plus-M, no mode fallback
  if (!a.formula_list.empty()) {  // --formula-list is plus-M only (RunFormulaList checks the files)
    if (plusm_ok && !legacy_note.empty()) a.fallbacks.push_back(legacy_note);
    if (!precision_note.empty()) a.fallbacks.push_back(precision_note);
    return;
  }

  std::vector<std::string> missing_text;
  for (const std::string* f : {&a.det, &a.rec, &a.keys})
    if (!fs::exists(*f)) missing_text.push_back(*f);
  const bool text_ok = missing_text.empty();
  const bool mfd_ok = fs::exists(a.mfd);

  const std::string requested = a.text_only ? "--text" : a.formula_only ? "--formula" : "--auto";
  bool use_text = a.text_only;
  bool use_formula = a.formula_only;
  bool no_mfd_noted = false;
  if (a.formula_only) {
    if (!plusm_ok) {
      if (!text_ok) use_formula = false;  // nothing usable: reported below
      else {
        use_formula = false;
        use_text = true;
        a.fallbacks.push_back("fallback: plus-M not installed (missing " + Join(missing_plusm) +
                              "); running --text instead of --formula");
      }
    }
  } else if (a.text_only) {
    if (!text_ok) {
      if (plusm_ok) {
        use_text = false;
        use_formula = true;
        a.fallbacks.push_back("fallback: text models missing (" + Join(missing_text) +
                              "); running --formula instead of --text");
      }
    }
  } else {  // --auto
    if (!text_ok && plusm_ok) {
      use_formula = true;
      a.fallbacks.push_back("fallback: text models missing (" + Join(missing_text) +
                            "); running --formula instead of --auto");
    } else if (text_ok && !plusm_ok) {
      use_text = true;
      a.fallbacks.push_back("fallback: plus-M not installed (missing " + Join(missing_plusm) +
                            "); running --text instead of --auto");
    } else if (text_ok && !mfd_ok) {
      use_text = true;
      no_mfd_noted = true;
      a.fallbacks.push_back("fallback: " + a.mfd +
                            " missing; running --text without the formula detector instead of --auto");
    }
  }
  const bool final_text = use_text && text_ok;
  const bool final_formula = use_formula && plusm_ok;
  const bool final_auto = !use_text && !use_formula && text_ok && plusm_ok && mfd_ok;
  if (!final_text && !final_formula && !final_auto) {
    std::vector<std::string> miss = missing_text;
    miss.insert(miss.end(), missing_plusm.begin(), missing_plusm.end());
    if (requested == "--auto" && !mfd_ok) miss.push_back(a.mfd);
    Die("no usable models for " + requested + ", missing: " + Join(miss) +
        ". Add the text files (models/ppocr/{det.onnx,rec.onnx,ppocr_keys.txt}) for text OCR "
        "and/or a plus-M set (models/plus-M/ FP16 or models/plus-M-int8/, plus models/plus-M/vocab.tsv) "
        "for formulas; the full or fast package has everything.");
  }
  a.text_only = final_text;
  a.formula_only = final_formula;
  if (final_text && !mfd_ok) {
    a.no_mfd = true;
    if (!no_mfd_noted)
      a.fallbacks.push_back("fallback: " + a.mfd + " missing; --text runs without the formula detector");
  }
  if (!final_text && plusm_ok && !legacy_note.empty()) a.fallbacks.push_back(legacy_note);
  if (!final_text && !precision_note.empty()) a.fallbacks.push_back(precision_note);
}

Args Parse(int argc, char** argv) {
  Args a;
  std::vector<std::string> pos;
  int n_modes = 0;  // --text / --formula / --auto: at most one
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "--live-pin" || s == "--live-parent") {  // internal: worker started by another snipocr for a pin (Live Text)
      if (i + 1 >= argc) Die(s + " needs a value");
      if (s == "--live-pin") a.live_pin = argv[++i];
      else a.live_parent = std::atol(argv[++i]);
      continue;
    }
    if (s.size() >= 2 && s[0] == '-' && s != "--overlay" && s != "--formula-list") a.flags.push_back(s);
    if (s == "--help" || s == "-h") {
      Usage();
      std::exit(0);
    }
    if (s == "--json") {
      a.json = true;
      continue;
    }
    if (s == "--det-only") {
      a.det_only = true;
      a.json = true;
      continue;
    }
    if (s == "--no-tile") {
      a.no_tile = true;
      continue;
    }
    if (s == "--columns" || s == "--no-columns") {
      if (s == "--no-columns" || a.columns < 0) a.columns = s == "--columns" ? 1 : 0;
      continue;
    }
    if (s == "--tile") {
      a.tile = true;
      continue;
    }
    if (s == "--text") {
      a.text_only = true;
      ++n_modes;
      continue;
    }
    if (s == "--formula") {
      a.formula_only = true;
      ++n_modes;
      continue;
    }
    if (s == "--auto") {
      ++n_modes;
      continue;
    }
    if (s == "--fast") {
      a.fast = true;
      continue;
    }
    if (s == "--formula-list") {
      if (i + 2 >= argc) Die("--formula-list needs a list file and an output path");
      a.formula_list = argv[++i];
      pos.push_back("-");  // no input image
      pos.push_back(argv[++i]);
      continue;
    }
    if (s == "--overlay") {
      if (i + 1 >= argc) Die("--overlay needs a path");
      a.overlay = argv[++i];
      continue;
    }
    if (s.size() >= 2 && s[0] == '-') continue;  // Tesseract flags
    pos.push_back(s);
  }
  if (n_modes > 1) {
    Usage();
    std::cerr << "error: --text, --formula and --auto are mutually exclusive\n";
    Die("--text, --formula and --auto are mutually exclusive");
  }
  if (a.formula_only && a.det_only) {
    Usage();
    std::cerr << "error: --formula and --det-only are mutually exclusive\n";
    Die("--formula and --det-only are mutually exclusive");
  }
  if (pos.size() < 2) {
    Usage();
    Die("insufficient arguments. expected 2 (Snipaste sends stdin stdout).");
  }
  a.input = pos[0];
  a.output = pos[1];
  const fs::path exe = ExeDir();
  a.mfd = (exe / "models" / "mfd.onnx").string();
  a.det = (exe / "models" / "ppocr" / "det.onnx").string();
  a.rec = (exe / "models" / "ppocr" / "rec.onnx").string();
  a.keys = (exe / "models" / "ppocr" / "ppocr_keys.txt").string();
  a.plusm_fp16_dir = (exe / "models" / "plus-M").string();
  a.plusm_int8_dir = (exe / "models" / "plus-M-int8").string();
  a.backbone = (exe / "models" / "plus-M" / "backbone.xml").string();
  a.head = (exe / "models" / "plus-M" / "head_kv.xml").string();  // legacy fallback head
  a.cross_kv = (exe / "models" / "plus-M" / "cross_kv.xml").string();
  a.head_step = (exe / "models" / "plus-M" / "head_step.xml").string();
  a.vocab = (exe / "models" / "plus-M" / "vocab.tsv").string();
  a.model_json = (exe / "models" / "plus-M" / "model.json").string();  // INT8 reads the same file
  a.det_json = (exe / "models" / "ppocr" / "det.json").string();
  a.rec_json = (exe / "models" / "ppocr" / "rec.json").string();
  a.tuning_formula = (exe / "models" / "plus-M" / "tuning.json").string();
  a.tuning_mfd = (exe / "models" / "mfd.tuning.json").string();
  a.tuning_det = (exe / "models" / "ppocr" / "det.tuning.json").string();
  a.tuning_rec = (exe / "models" / "ppocr" / "rec.tuning.json").string();
  a.tuning_pipeline = (exe / "models" / "pipeline.tuning.json").string();
  a.cache_dir = (exe / "cache" / "ov").string();
  ResolveModels(a);
  return a;
}

void LoadTuning(Args& a) {
  LoadPipelineTuning(a.tuning_pipeline, a.pt);
  if (a.columns >= 0) {
    a.pt.column_split = a.columns == 1;
    Log(std::string("column_split ") + (a.pt.column_split ? "true (--columns)" : "false (--no-columns)"));
  }
  // plus-M runs in every mode but --det-only / --text (a --formula-list run is plus-M only).
  if (!a.det_only && !a.text_only) LoadFormulaTuning(a.tuning_formula, a.ft);
}

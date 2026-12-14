// Tesseract-compatible CLI for Snipaste PRO. Same argv as sp-oneocr:
//   snipocr <input|stdin> <output|stdout> [--json] [--det-only] [--no-tile]
// Snipaste prepends `stdin stdout` and pipes an image, then closes stdin.
// Extra Tesseract flags after those two args are ignored.
//
// Two detectors, then recognition. The yolo26s formula detector (mfd.onnx) finds
// inline and isolated formulas at a 1280 letterbox. Wide snips with small
// text are tiled. PP-OCRv6-small det (det.onnx) finds text lines; formula
// boxes are cut out of those lines. Text crops go to PP-OCRv6-small rec.
// Formula crops go to plus-M. Reading order is written to stdout.
//
// Next to the exe: models/mfd.onnx, models/ppocr/{det.onnx,rec.onnx,ppocr_keys.txt},
// models/plus-M/{backbone,cross_kv,head_step}.{xml,bin} (+ head_kv, fallback head only), models/plus-M/vocab.tsv, cache/ov/.
// Debug log: %TEMP%\snipocr.log on Windows, ${TMPDIR:-/tmp}/snipocr.log on Linux.

#include "core/platform.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>
#include <openvino/runtime/properties.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

#include "core/args.h"
#include "core/devtools.h"
#include "core/formula_pre.h"
#include "core/formula_rec.h"
#include "core/image.h"
#include "core/live_handoff.h"
#include "core/output.h"
#include "core/pipeline.h"
#include "core/text_rec.h"
#include "core/util.h"

int main(int argc, char** argv) {
#ifdef _WIN32
  _putenv_s("OV_LOG_LEVEL", "0");
#else
  setenv("OV_LOG_LEVEL", "0", 0);
#endif
  if (argc > 1 && std::string(argv[1]) == "--self-test-merge") return SelfTestMerge();
  OpenLog("");
#ifdef _WIN32
  // Before anything else, while the pin that asked for OCR is still the foreground window.
  SetPerMonitorDpiAware();
  const PinCandidate pin_fg = LiveEnabled() ? ForegroundPin() : PinCandidate{};
#endif
  Args a = Parse(argc, argv);
  Log("---- snipocr start ----");
  {
    std::ostringstream os;
    os << "argv:";
    for (int i = 0; i < argc; ++i) os << " [" << argv[i] << "]";
    Log(os.str());
  }
  Log("cwd " + fs::current_path().string());
  Log("exe " + ExeDir().string());
  for (const std::string& f : a.fallbacks) Log(f);
  LoadTuning(a);  // pipeline.tuning.json and, with plus-M, models/plus-M/tuning.json (Die when missing)
  Log("plus-M crop preprocess: PaddleX/PIL parity");
  if (!a.formula_list.empty()) {
    try {
      if (a.plusm_int8) Log("plus-M INT8 weight-only (--fast or SNIPOCR_PLUSM_INT8=1)");
      return RunFormulaList(a);
    } catch (const std::exception& e) {
      Die(std::string("exception: ") + e.what());
    }
  }

  // ResolveModels (Parse) already picked a mode the installed models can run; these checks
  // cover what that mode needs (--det-only is not resolved).
  const bool need_det = !a.formula_only;  // --formula loads neither detector nor text rec
  const bool need_mfd = need_det && !a.no_mfd;
  if (need_mfd && !fs::exists(a.mfd)) Die("models/mfd.onnx not found next to exe: " + a.mfd);
  if (need_det && !fs::exists(a.det)) Die("models/ppocr/det.onnx not found next to exe: " + a.det);
  const bool need_rec = !a.det_only && !a.formula_only;
  const bool need_plusm = !a.det_only && !a.text_only;
  if (need_rec) {
    if (!fs::exists(a.rec)) Die("models/ppocr/rec.onnx not found next to exe: " + a.rec);
    if (!fs::exists(a.keys)) Die("models/ppocr/ppocr_keys.txt not found next to exe: " + a.keys);
  }
  if (need_plusm) {
    for (const std::string* x : PlusMXml(a)) {
      if (!fs::exists(*x))
        Die("plus-M file not found next to exe: " + *x);
      if (*x == a.vocab) continue;
      const fs::path bin = fs::path(*x).replace_extension(".bin");
      if (!fs::exists(bin))
        Die("plus-M weights missing: " + bin.string() +
            " (use --det-only to run detectors without plus-M)");
    }
  }
  Log("input=" + a.input + " output=" + a.output);
  Log(std::string("mode ") + (a.text_only ? "text" : a.formula_only ? "formula" : "auto"));
  if (!a.formula_only && !a.text_only && a.pt.auto_whole > 0.f)
    Log("auto_whole " + std::to_string(a.pt.auto_whole));
  Log(std::string("pipeline=mfd + v6-det") +
      (a.det_only ? " --det-only" : "") + (a.text_only ? " --text" : "") +
      (a.formula_only ? " --formula" : "") + (a.json ? " --json" : "") + (a.no_tile ? " --no-tile" : "") + (a.tile ? " --tile" : ""));
  if (need_det) {
    if (need_mfd) Log("mfd=" + a.mfd);
    Log("det=" + a.det);
  }
  if (need_rec) {
    Log("rec=" + a.rec);
    Log("keys=" + a.keys);
  }
  if (need_plusm) {
    Log("backbone=" + a.backbone);
    if (a.plusm_legacy) {
      Log("head=" + a.head + " (legacy head_kv fallback)");
    } else {
      Log("cross_kv=" + a.cross_kv);
      Log("head_step=" + a.head_step);
    }
    if (a.plusm_int8) Log("plus-M INT8 weight-only (--fast or SNIPOCR_PLUSM_INT8=1)");
    Log("vocab=" + a.vocab);
  }
  Log("cache_dir=" + a.cache_dir);

  // Read the image BEFORE compile. Snipaste writes a pipe; if we compile first
  // the 64KB pipe buffer fills and Snipaste blocks. Also matches sp-oneocr.
  auto t0 = std::chrono::steady_clock::now();
  auto bytes = ReadAll(a.input);
  Log("read " + std::to_string(bytes.size()) + " bytes magic " + Magic(bytes));
  DumpLastInput(bytes);
  if (bytes.empty()) Die("no input data");
  auto rgb = DecodeImage(bytes);
#ifdef _WIN32
  const bool worker = !a.live_pin.empty();  // started by another snipocr for a pin (Live Text)
  HANDLE parent = nullptr;
  PinCandidate pin;
  if (worker) {
    std::error_code ec;
    fs::remove(a.input, ec);  // one-shot image file written by the parent
    if (a.live_parent > 0) parent = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)a.live_parent);
    pin.hwnd = reinterpret_cast<HWND>((uintptr_t)std::strtoull(a.live_pin.c_str(), nullptr, 16));
    RECT rc{};
    if (pin.hwnd && IsWindow(pin.hwnd) && GetClientRect(pin.hwnd, &rc)) {
      pin.cw = rc.right;
      pin.ch = rc.bottom;
    } else {
      pin = {};
    }
    Log("live: worker for parent " + std::to_string(a.live_parent) + (pin.hwnd ? "" : ", pin gone"));
  } else {
    if (pin_fg.hwnd)
      Log("live: foreground pin client " + std::to_string(pin_fg.cw) + "x" +
          std::to_string(pin_fg.ch) + " image " + std::to_string(rgb.w) + "x" +
          std::to_string(rgb.h) +
          (PinMatchesImage(pin_fg, rgb.w, rgb.h) ? " -> overlay" : " -> size mismatch"));
    const bool live_wanted = LiveEnabled() && a.formula_list.empty() &&
                             (a.output == "stdout" || a.output == "-") && !a.det_only;
    if (live_wanted) pin = FindPin(pin_fg, rgb);
  }
  const bool live = pin.hwnd != nullptr;
  if (live && !worker && a.overlay.empty() && LiveWorkerEnabled()) {
    int code = 1;
    if (RunLiveWorker(a, bytes, rgb, pin, &code)) return code;
  }
  if (worker && live)
    g_on_text = [pin](const PipelineResult& r) {
      LaunchLive(pin, FormatJson(r), "update", GetCurrentProcessId());
    };
#endif

  Log("decode done " + std::to_string(SecondsSince(t0)) + " s since start");
  std::vector<std::string> keys;
  if (need_rec) {
    keys = LoadKeys(a.keys);
    Log("ppocr keys " + std::to_string(keys.size()));
  }

  try {
    ov::Core core;
#ifdef _WIN32
    try {
      core.set_property(ov::log::level(ov::log::Level::ERR));
    } catch (...) {
    }
#endif
    fs::create_directories(a.cache_dir);
    core.set_property(ov::cache_dir(a.cache_dir));
    ov::AnyMap props;
    props[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::LATENCY;
    props[ov::inference_num_threads.name()] = a.pt.threads;
    props[ov::num_streams.name()] = 1;
    AddCpuProps(props, a.pt.pcore_only, a.pt.cpu_pin);

    // Formula detector: the ONNX is read first for its metadata, then compiled from the model.
    DetectorConfig mfd_cfg;
    std::shared_ptr<ov::Model> mfd_model;
    if (need_mfd) {
      mfd_model = core.read_model(a.mfd);
      mfd_cfg = LoadDetectorConfig(*mfd_model, a.mfd, a.tuning_mfd);
    }

    // Text models: the ONNX is read first for the shape checks, then compiled from the model.
    TextDetConfig det_cfg;
    TextRecConfig rec_cfg;
    std::shared_ptr<ov::Model> det_model, rec_model;
    if (need_det) {
      det_model = core.read_model(a.det);
      det_cfg = LoadTextDetConfig(*det_model, a.det, a.det_json, a.tuning_det);
    }
    if (need_rec) {
      rec_model = core.read_model(a.rec);
      rec_cfg = LoadTextRecConfig(*rec_model, a.rec, a.rec_json, a.tuning_rec, a.keys, keys.size());
    }

    auto compile = [&](const char* name, const std::shared_ptr<ov::Model>& model) {
      const auto c0 = std::chrono::steady_clock::now();
      auto m = core.compile_model(model, "CPU", props);
      Log(std::string("compile ") + name + " " + std::to_string(SecondsSince(c0)) + " s");
      LogCompiled(name, m);
      return m;
    };
    const auto tc0 = std::chrono::steady_clock::now();
    ov::CompiledModel compiled_mfd, compiled_det, compiled_rec;
    if (need_det) {
      if (need_mfd) {
        const auto c0 = std::chrono::steady_clock::now();
        compiled_mfd = core.compile_model(mfd_model, "CPU", props);
        Log("compile mfd " + std::to_string(SecondsSince(c0)) + " s");
        LogCompiled("mfd", compiled_mfd);
      }
      compiled_det = compile("det", det_model);
    }
    if (need_rec) compiled_rec = compile("rec", rec_model);
    Log("compile mfd+det+rec " + std::to_string(SecondsSince(tc0)) + " s (plus-M is lazy)");

    ov::InferRequest req_mfd, req_det, req_rec;
    if (need_det) {
      if (need_mfd) req_mfd = compiled_mfd.create_infer_request();
      req_det = compiled_det.create_infer_request();
    }
    if (need_rec) req_rec = compiled_rec.create_infer_request();
    const auto tp0 = std::chrono::steady_clock::now();
    PlusM plusm;
    plusm.core = &core;
    plusm.a = &a;
    PipelineResult result;
    if (a.formula_only) {
      result.width = rgb.w;
      result.height = rgb.h;
      Log("--formula: whole snip to plus-M");
      RunWholeSnip(plusm, rgb, result);
    } else {
      result = RunTwoStage(req_mfd, req_det, need_rec ? &req_rec : nullptr,
                           need_plusm ? &plusm : nullptr, rgb, a,
                           need_rec ? &keys : nullptr, mfd_cfg, det_cfg, rec_cfg);
    }
    Log("pipeline " + std::to_string(SecondsSince(tp0)) + " s");
    const auto to0 = std::chrono::steady_clock::now();

    if (!a.overlay.empty()) {
      WriteOverlayPng(a.overlay, rgb, result);
      Log("overlay " + a.overlay);
    }

    std::string out;
    if (a.json) {
      out = FormatJson(result);
    } else {
      out = result.markdown;
#ifdef _WIN32
      if (out.empty() || out.back() != '\n')
        out += "\r\n";
      else if (out.size() < 2 || out[out.size() - 2] != '\r') {
        out.pop_back();
        out += "\r\n";
      }
#else
      if (out.empty() || out.back() != '\n') out += "\n";
#endif
    }
    WriteText(a.output, out, a.json);
    Log("output chars " + std::to_string(out.size()) + " written in " +
        std::to_string(SecondsSince(to0)) + " s");
#ifdef _WIN32
    if (live)
      LaunchLive(pin, a.json ? out : FormatJson(result), "final", worker ? GetCurrentProcessId() : 0);
    if (parent && WaitForSingleObject(parent, 0) == WAIT_OBJECT_0) {
      // Snipaste cancelled the OCR (killed the parent): nobody reads the output file.
      std::error_code ec;
      fs::remove(a.output, ec);
      Log("live: parent gone (OCR cancelled by Snipaste); the text is only in the overlay");
    }
    if (parent) CloseHandle(parent);
#endif
    const double t_all =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Log("done " + std::to_string(t_all) + " s");
  } catch (const std::exception& e) {
    Die(std::string("exception: ") + e.what());
  }
  return 0;
}

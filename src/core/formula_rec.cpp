// Formula job drivers: cross-KV head with continuous batching, the legacy head_kv fallback, and the whole-snip entry.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>

#include "formula_rec.h"
#include "args.h"
#include "formula_decode.h"
#include "formula_pre.h"
#include "image.h"
#include "latex.h"
#include "output.h"
#include "pipeline.h"
#include "util.h"

static std::string TrimRight(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

// FP gate: an inline formula box whose text recognition is confident and has
// no math symbol is plain text (the detector fired on ordinary words/numbers).
// Allowed: ASCII letters, digits, space, . , ; : ! ? ' " ( ) - and CJK text.
// A letter touching a digit ("x2", "r2") may be a sub/superscript the recogniser
// flattened, so it is never text.
bool GateTextOnly(const std::string& s) {
  if (s.empty()) return false;
  const std::u32string u = Utf8ToU32(s);
  for (size_t i = 0; i + 1 < u.size(); ++i) {
    const bool la = (u[i] < 128 && std::isalpha((int)u[i])), da = (u[i] < 128 && std::isdigit((int)u[i]));
    const bool lb = (u[i + 1] < 128 && std::isalpha((int)u[i + 1])),
               db = (u[i + 1] < 128 && std::isdigit((int)u[i + 1]));
    if ((la && db) || (da && lb)) return false;
  }
  for (char32_t c : u) {
    const bool ascii_ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == ' ' || c == '.' || c == ',' ||
                          c == ';' || c == ':' || c == '!' || c == '?' || c == '\'' ||
                          c == '"' || c == '(' || c == ')' || c == '-';
    const bool cjk_ok = (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3000 && c <= 0x303F) ||
                        (c >= 0xFF01 && c <= 0xFF0F && c != 0xFF0B) || c == 0xFF1A ||
                        c == 0xFF1B || c == 0xFF1F;
    if (!ascii_ok && !cjk_ok) return false;
  }
  return true;
}

// Cross-KV head. Phase 1: encoder threads (backbone + cross_kv, E streams) hand each finished
// crop to a ReadyQueue, largest crop first. Phase 2: one decode loop over all crops
// (DecodeCrossBatch) runs while later crops are still being encoded; a finished slot is
// refilled by a waiting crop. Results land in the jobs.
static void RunFormulaCross(PlusM& pm, std::vector<FormulaJob>& jobs,
                            const std::vector<size_t>& order, int topk_k) {
  const Args& a = *pm.a;
  const size_t n = order.size();
  const size_t cap = std::max<size_t>(1, (size_t)a.ft.batch);
  const int T = n < (size_t)a.ft.min_jobs ? a.pt.threads : a.ft.threads;
  const size_t E = std::min<size_t>((size_t)T, n);
  const int Te = (int)E * std::max(1, T / (int)E);
  pm.LoadCross((int)E, Te, T);
  if (topk_k > 0 && pm.out_ids) {
    Warn("SNIPOCR_PLUSM_TOPK requires a logits head_step IR, but " + a.head_step +
         " outputs token ids; ignored");
    topk_k = 0;
  }
  const FormulaModelConfig& cfg = pm.cfg;
  const size_t L = (size_t)cfg.n_layers, H = (size_t)cfg.n_heads, D = (size_t)cfg.head_dim;

  std::vector<CrossRow> xkv(n);
  std::vector<double> enc_s(n, 0.0);
  ReadyQueue rq;
  rq.total = n;
  std::atomic<size_t> next{0};
  std::mutex err_mu;
  std::exception_ptr err;
  const auto te0 = std::chrono::steady_clock::now();
  auto encode = [&](int wi) {
    try {
      for (;;) {
        const size_t k = next.fetch_add(1);
        if (k >= n) break;
        FormulaJob& j = jobs[order[k]];
        const auto t0 = std::chrono::steady_clock::now();
        auto nchw = Preprocess(j.crop, cfg.input_h, cfg.input_w, a.ft.pre_max_mb);
        ov::Tensor im(ov::element::f32, ov::Shape{1, 3, (size_t)cfg.input_h, (size_t)cfg.input_w},
                      nchw.data());
        ov::InferRequest& rb = pm.enc_req[(size_t)wi];
        rb.set_input_tensor(im);
        rb.infer();
        ov::Tensor enc = rb.get_output_tensor();
        const size_t N = enc.get_shape()[1];
        xkv[k].kv.assign(L * 2 * H * N * D, 0.f);
        xkv[k].n = N;
        ov::InferRequest& rx = pm.xkv_req[(size_t)wi];
        rx.set_input_tensor(enc);
        rx.set_output_tensor(ov::Tensor(ov::element::f32, ov::Shape{1, L, 2, H, N, D},
                                        xkv[k].kv.data()));
        rx.infer();
        enc_s[k] = SecondsSince(t0);
        rq.Push(k);
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = std::current_exception();
      }
      next.store(n);
      rq.Abort();
    }
  };
  std::vector<std::thread> th;
  auto join_all = [&] {
    for (auto& t : th)
      if (t.joinable()) t.join();
    th.clear();
  };
  auto start_encoders = [&] {
    for (size_t i = 0; i < E; ++i) th.emplace_back(encode, (int)i);
  };

  std::vector<int> caps(n);
  std::vector<std::vector<int64_t>> tokens(n, std::vector<int64_t>{cfg.bos_id});
  std::vector<DecodeStats> stats(n);
  std::vector<std::vector<int64_t>> topk_ids_vec;
  for (size_t k = 0; k < n; ++k) {
    caps[k] = StepCap(a, cfg, jobs[order[k]].crop.w);
    stats[k].stop = kStopMax;  // until EOS, the cap or a repeat ends the row
  }
  try {
    start_encoders();
    DecodeCrossBatch(pm.step_req, pm.tail_req.get(), pm.split_kv, pm.out_ids,
                     xkv, rq, caps, cap, te0, a, cfg, tokens, stats, topk_k,
                     topk_k > 0 ? &topk_ids_vec : nullptr);
  } catch (...) {
    next.store(n);
    rq.Abort();
    join_all();
    throw;
  }
  join_all();
  if (err) std::rethrow_exception(err);
  Log("encoders " + std::to_string(n) + " crops in " + std::to_string(SecondsSince(te0)) +
      " s wall (" + std::to_string(E) + " streams, pipelined with the decode)");

  for (size_t k = 0; k < n; ++k) {
    FormulaJob& j = jobs[order[k]];
    j.st = stats[k];
    j.st.enc_s = enc_s[k];
    j.tokens = tokens[k];
    if (topk_k > 0 && k < topk_ids_vec.size()) j.topk_ids = std::move(topk_ids_vec[k]);
    j.latex = TrimRight(DecodeTokens(pm.vocab, tokens[k], cfg));
    Log("formula " + std::to_string(order[k] + 1) + "/" + std::to_string(jobs.size()) + " crop " +
        std::to_string(j.crop.w) + "x" + std::to_string(j.crop.h) + " batch 1 worker 0: enc " +
        std::to_string(j.st.enc_s) + " s, " + std::to_string(j.st.steps) + " steps " +
        std::to_string(j.st.dec_s) + " s (" +
        std::to_string(j.st.steps ? 1000.0 * j.st.dec_s / j.st.steps : 0.0) + " ms/step share)");
  }
}

// Legacy head_kv fallback (slower than the cross-KV head), two phases. (1) Encoders: up to T
// single-thread streams, one crop each, largest first (fewer than ft.min_jobs crops: one stream on pt.threads
// threads). (2) Decode: crops sorted by area are cut into balanced batches of at most
// a.ft.batch rows (similar crops finish at similar steps); up to ft.legacy_streams batches
// run at once, one per head stream, sharing the T threads.
static void RunFormulaLegacy(PlusM& pm, std::vector<FormulaJob>& jobs,
                              const std::vector<size_t>& order) {
  const Args& a = *pm.a;
  const size_t n = order.size();
  const size_t maxb = (size_t)a.ft.batch;
  const size_t nb = (n + maxb - 1) / maxb;
  const bool few = n < (size_t)a.ft.min_jobs;
  const int T = few ? a.pt.threads : a.ft.threads;
  const size_t E = few ? 1 : std::min<size_t>((size_t)T, n);
  const size_t S = std::min<size_t>((size_t)a.ft.legacy_streams, nb);
  pm.LoadLegacy((int)E, few ? T : (int)E, (int)S, T);
  const FormulaModelConfig& cfg = pm.cfg;

  auto run_threads = [&](size_t count, const std::function<void(int)>& fn,
                         std::atomic<size_t>& next, size_t items) {
    std::mutex err_mu;
    std::exception_ptr err;
    auto guarded = [&](int wi) {
      try {
        fn(wi);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = std::current_exception();
        next.store(items);
      }
    };
    if (count <= 1) {
      guarded(0);
    } else {
      std::vector<std::thread> th;
      for (size_t i = 0; i < count; ++i) th.emplace_back(guarded, (int)i);
      for (auto& t : th) t.join();
    }
    if (err) std::rethrow_exception(err);
  };

  // Phase 1: encoder outputs [N * E] floats per crop.
  std::vector<std::vector<float>> enc(n);  // indexed by position in `order`
  size_t enc_n = 0, enc_e = 0;
  std::mutex shape_mu;
  std::atomic<size_t> next_enc{0};
  const auto te0 = std::chrono::steady_clock::now();
  run_threads(E, [&](int wi) {
    for (;;) {
      const size_t k = next_enc.fetch_add(1);
      if (k >= n) break;
      FormulaJob& j = jobs[order[k]];
      const auto t0 = std::chrono::steady_clock::now();
      auto nchw = Preprocess(j.crop, cfg.input_h, cfg.input_w, a.ft.pre_max_mb);
      ov::Tensor im(ov::element::f32, ov::Shape{1, 3, (size_t)cfg.input_h, (size_t)cfg.input_w},
                    nchw.data());
      ov::InferRequest& rq = pm.enc_req[(size_t)wi];
      rq.set_input_tensor(im);
      rq.infer();
      auto out = rq.get_output_tensor();
      const float* p = out.data<const float>();
      enc[k].assign(p, p + out.get_size());
      {
        std::lock_guard<std::mutex> lk(shape_mu);
        enc_n = out.get_shape()[1];
        enc_e = out.get_shape()[2];
      }
      j.st.enc_s = SecondsSince(t0);
    }
  }, next_enc, n);
  Log("encoders " + std::to_string(n) + " crops in " + std::to_string(SecondsSince(te0)) +
      " s wall (" + std::to_string(E) + " streams)");

  // Phase 2: balanced contiguous chunks of `order`, decoded as batches.
  std::vector<std::pair<size_t, size_t>> chunks;  // [begin, end)
  for (size_t b = 0, pos = 0; b < nb; ++b) {
    const size_t len = n / nb + (b < n % nb ? 1 : 0);
    chunks.emplace_back(pos, pos + len);
    pos += len;
  }
  std::atomic<size_t> next{0};
  run_threads(S, [&](int wi) {
    for (;;) {
      const size_t c = next.fetch_add(1);
      if (c >= chunks.size()) break;
      const auto [c0, c1] = chunks[c];
      std::vector<const float*> rows;
      std::vector<int> caps;
      for (size_t k = c0; k < c1; ++k) {
        rows.push_back(enc[k].data());
        caps.push_back(StepCap(a, cfg, jobs[order[k]].crop.w));
      }
      std::vector<std::vector<int64_t>> toks;
      std::vector<DecodeStats> sts;
      const auto t0 = std::chrono::steady_clock::now();
      DecodeKvBatch(pm.dec_req[(size_t)wi], rows, caps, enc_n, enc_e, a, cfg, toks, sts);
      Log("batch " + std::to_string(c + 1) + "/" + std::to_string(chunks.size()) + " rows " +
          std::to_string(c1 - c0) + " worker " + std::to_string(wi) + ": " +
          std::to_string(SecondsSince(t0)) + " s");
      for (size_t k = c0; k < c1; ++k) {
        FormulaJob& j = jobs[order[k]];
        const double enc_s = j.st.enc_s;
        j.st = sts[k - c0];
        j.st.enc_s = enc_s;
        j.tokens = toks[k - c0];
        j.latex = TrimRight(DecodeTokens(pm.vocab, toks[k - c0], cfg));
        Log("formula " + std::to_string(order[k] + 1) + "/" + std::to_string(jobs.size()) +
            " crop " + std::to_string(j.crop.w) + "x" + std::to_string(j.crop.h) + " batch " +
            std::to_string(c + 1) + " worker " + std::to_string(wi) + ": enc " +
            std::to_string(j.st.enc_s) + " s, " + std::to_string(j.st.steps) + " steps " +
            std::to_string(j.st.dec_s) + " s (" +
            std::to_string(j.st.steps ? 1000.0 * j.st.dec_s / j.st.steps : 0.0) +
            " ms/step share)");
      }
    }
  }, next, chunks.size());
}

// Runs all jobs; results land in the jobs. Cross-KV head unless ResolveModels chose the legacy
// head_kv fallback.
void RunFormulaJobs(PlusM& pm, std::vector<FormulaJob>& jobs, int topk_k) {
  if (jobs.empty()) return;
  // Largest crops first: better balance when workers pull from a shared counter.
  std::vector<size_t> order(jobs.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
    return (size_t)jobs[x].crop.w * jobs[x].crop.h > (size_t)jobs[y].crop.w * jobs[y].crop.h;
  });
  if (pm.a->plusm_legacy) return RunFormulaLegacy(pm, jobs, order);
  RunFormulaCross(pm, jobs, order, topk_k);
}

// Whole snip to plus-M as one formula (no-boxes fallback of auto, and --formula).
// Output: one formula span with the full-image box; markdown is the raw LaTeX.
void RunWholeSnip(PlusM& pm, const RgbImage& rgb, PipelineResult& r) {
  std::vector<FormulaJob> jobs(1);
  jobs[0].crop = rgb;
  RunFormulaJobs(pm, jobs);
  Span s;
  s.box.x0 = 0;
  s.box.y0 = 0;
  s.box.x1 = (float)rgb.w;
  s.box.y1 = (float)rgb.h;
  s.box.score = 1.f;
  s.box.cls = 2;
  s.kind = "formula";
  s.cls = ClsLabel(2);
  s.latex = jobs[0].latex;
  if (!s.latex.empty()) {
    s.block = 0;
    s.line = 0;
    s.order = 0;
    s.rendered = s.latex;
  }
  r.spans.push_back(std::move(s));
  r.markdown = jobs[0].latex;
}

// IR files and the vocab of the plus-M head in use (model.json is optional: built-in defaults).
std::vector<const std::string*> PlusMXml(const Args& a) {
  if (a.plusm_legacy) return {&a.backbone, &a.head, &a.vocab};
  return {&a.backbone, &a.cross_kv, &a.head_step, &a.vocab};
}

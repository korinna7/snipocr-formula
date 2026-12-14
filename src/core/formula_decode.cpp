// plus-M decode loops: argmax, stop rules, the cross-KV batch decode and the legacy head_kv batch decode (fallback).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>

#include "formula_decode.h"
#include "args.h"
#include "util.h"

int64_t Argmax(const float* p, size_t n) {
  return static_cast<int64_t>(std::max_element(p, p + n) - p);
}

const char* StopName(int s) {
  return s == kStopEos ? "eos" : s == kStopMax ? "max" : s == kStopCap ? "cap"
         : s == kStopRepeat ? "repeat" : "lowdiv";
}

// Step cap of one crop: tokens grow with the width of a formula, so a row that is still
// going after max(cap_min, ratio * width) tokens is a runaway (cap_min, cap_ratio of the formula tuning). 0 ratio = only cfg.max_new.
int StepCap(const Args& a, const FormulaModelConfig& cfg, int crop_w) {
  if (a.ft.cap_ratio <= 0.f) return cfg.max_new;
  const int c = std::max(a.ft.cap_min, (int)std::ceil(a.ft.cap_ratio * (float)crop_w));
  return std::min(cfg.max_new, c);
}

// Length p (1..max_period, formula tuning repeat_max_period) of the n-gram that the tail of `t` repeats `reps` times
// in a row (the last p * reps tokens have period p), or 0. t[0] is the BOS token.
static int RepeatPeriod(const std::vector<int64_t>& t, int reps, int max_period) {
  if (reps <= 1) return 0;
  for (int p = 1; p <= max_period; ++p) {
    const size_t span = (size_t)p * (size_t)reps;
    if (t.size() < span + 1) break;
    const size_t n = t.size();
    size_t i = 0;
    for (; i + (size_t)p < span; ++i)
      if (t[n - 1 - i] != t[n - 1 - i - (size_t)p]) break;
    if (i + (size_t)p == span) return p;
  }
  return 0;
}

// Low-diversity runaway (near-periodic garbage that is not one exact n-gram, e.g.
// `{}^{}{}^{}^{}{}^{}...`): the last `w` generated tokens use at most `d` distinct ids. Returns
// the length to cut `t` back to (t[0] is BOS, kept; the run is dropped from its start: the
// earliest position from which every token is one of the window's ids), or 0 when the rule
// does not apply. Cost: O(w * d) at worst, usually a few comparisons (a legitimate tail
// leaves the loop at its (d+1)-th distinct id).
static size_t LowDiversityCut(const std::vector<int64_t>& t, int w, int d) {
  if (w <= 0 || d <= 0 || t.size() < (size_t)w + 1) return 0;
  int64_t ids[16];
  int n = 0;
  for (size_t i = t.size(); i-- > t.size() - (size_t)w;) {
    bool known = false;
    for (int j = 0; j < n && !known; ++j) known = ids[j] == t[i];
    if (known) continue;
    if (n == d) return 0;  // d + 1 distinct ids: diverse enough
    ids[n++] = t[i];
  }
  size_t start = t.size() - (size_t)w;
  while (start > 1) {
    bool known = false;
    for (int j = 0; j < n && !known; ++j) known = ids[j] == t[start - 1];
    if (!known) break;
    --start;
  }
  return start;
}

// Batched greedy decode of B crops that start together (so every row has the same
// past length at every step and needs no mask). `enc_rows[i]` is the backbone output
// of crop i ([N, E] floats, N * E = row_enc). One head call per step for all rows
// still running: the FP16 head is read once per step instead of once per crop. A row
// that emits EOS (or the step cap) is dropped by compacting `past` and
// `encoder_outputs` along dim 0.
// Per-row stats: dec_s is the row's share (step time / active rows) of the batch time.
void DecodeKvBatch(ov::InferRequest& req_hd, const std::vector<const float*>& enc_rows,
                          const std::vector<int>& caps, size_t enc_n, size_t enc_e, const Args& a,
                          const FormulaModelConfig& cfg,
                          std::vector<std::vector<int64_t>>& tokens,
                          std::vector<DecodeStats>& stats) {
  const size_t B = enc_rows.size();
  const size_t row_enc = enc_n * enc_e;
  tokens.assign(B, std::vector<int64_t>{cfg.bos_id});
  stats.assign(B, DecodeStats{});
  for (auto& st : stats) st.stop = kStopMax;  // until EOS, the cap or a repeat ends the row
  // encoder_outputs [B, N, E]; rows are dropped in place when they finish.
  std::vector<float> enc(B * row_enc);
  for (size_t i = 0; i < B; ++i)
    std::memcpy(enc.data() + i * row_enc, enc_rows[i], row_enc * sizeof(float));

  const int64_t eos = cfg.eos_id;
  const size_t L = (size_t)cfg.n_layers, H = (size_t)cfg.n_heads, D = (size_t)cfg.head_dim;
  std::vector<size_t> act(B);  // active row -> index into tokens/stats
  for (size_t i = 0; i < B; ++i) act[i] = i;
  std::vector<int64_t> ids(B, cfg.bos_id);
  // KV cache: two buffers swap roles every step (this step's `present` is the next
  // step's `past`), so the cache is never copied. The head writes `present` straight
  // into the output buffer; if the plugin ignores that tensor, copy as a fallback.
  struct Buf {
    std::unique_ptr<float[]> p;
    size_t cap = 0;
    void Reserve(size_t n) {  // contents are discarded; only used for the output buffer
      if (cap >= n) return;
      cap = std::max(n, cap + cap / 4);
      p.reset(new float[cap]);
    }
  };
  Buf bufs[2];
  int cur = 0;  // bufs[cur] holds the current past
  size_t past_s = 0;
  double t_infer = 0;
  const int n_loop = std::max(1, cfg.max_new);
  for (int step = 0; step < n_loop && !act.empty(); ++step) {
    const size_t R = act.size();
    const auto t0 = std::chrono::steady_clock::now();
    const size_t new_s = past_s + 1;
    const size_t row_past = L * 2 * H * new_s * D;
    Buf& out = bufs[1 - cur];
    out.Reserve(R * row_past);
    ov::Tensor ids_t(ov::element::i64, ov::Shape{R, 1}, ids.data());
    ov::Tensor past_t = past_s ? ov::Tensor(ov::element::f32, ov::Shape{R, L, 2, H, past_s, D},
                                            bufs[cur].p.get())
                               : ov::Tensor(ov::element::f32, ov::Shape{R, L, 2, H, 0, D});
    ov::Tensor enc_t(ov::element::f32, ov::Shape{R, enc_n, enc_e}, enc.data());
    ov::Tensor pres_t(ov::element::f32, ov::Shape{R, L, 2, H, new_s, D}, out.p.get());
    // Legacy head_kv: inputs by name, outputs by order (0 = logits, 1 = present KV).
    req_hd.set_tensor("decoder_input_ids", ids_t);
    req_hd.set_tensor("encoder_outputs", enc_t);
    req_hd.set_tensor("past_kv", past_t);
    req_hd.set_output_tensor(1, pres_t);
    const auto t_inf = std::chrono::steady_clock::now();
    req_hd.infer();
    t_infer += SecondsSince(t_inf);
    auto logits_t = req_hd.get_output_tensor(0);
    auto present_t = req_hd.get_output_tensor(1);
    if (present_t.data<const float>() != out.p.get())
      std::memcpy(out.p.get(), present_t.data<const float>(), R * row_past * sizeof(float));
    const float* logits = logits_t.data<const float>();
    const size_t V = logits_t.get_shape().back();
    const double dt = SecondsSince(t0) / (double)R;
    std::vector<size_t> keep;  // rows (positions in act) that continue
    for (size_t r = 0; r < R; ++r) {
      const size_t bi = act[r];
      const int64_t tok = Argmax(logits + r * V, V);
      tokens[bi].push_back(tok);
      stats[bi].dec_s += dt;
      std::vector<int64_t>& tk = tokens[bi];
      if (tok == eos) {
        stats[bi].stop = kStopEos;
        continue;
      }
      // Runaway stops: row cap, or the tail repeats one n-gram (keep a single copy).
      int stop = -1;
      if ((int)tk.size() - 1 >= caps[bi]) {  // tk = BOS + the tokens generated so far, incl. tok
        stop = kStopCap;
      } else if (const int rp = a.ft.repeat > 0 ? RepeatPeriod(tk, a.ft.repeat, a.ft.repeat_max_period) : 0) {
        tk.resize(tk.size() - (size_t)rp * (size_t)(a.ft.repeat - 1));
        stop = kStopRepeat;
        Log("repeat stop: row " + std::to_string(bi) + ", " + std::to_string(rp) +
            "-token n-gram x" + std::to_string(a.ft.repeat) + " after " +
            std::to_string(step + 1) + " steps");
      } else if (const size_t cut = LowDiversityCut(tk, a.ft.lowdiv_w, a.ft.lowdiv_d)) {
        Log("lowdiv stop: row " + std::to_string(bi) + ", last " + std::to_string(a.ft.lowdiv_w) +
            " tokens use <= " + std::to_string(a.ft.lowdiv_d) + " distinct ids, after " +
            std::to_string(step + 1) + " steps, cut " + std::to_string(tk.size() - cut) + " tokens");
        tk.resize(cut);
        stop = kStopLowDiv;
      }
      if (stop >= 0) {
        stats[bi].stop = stop;
        if (stop == kStopCap)
          Log("step cap: row " + std::to_string(bi) + " stopped at " +
              std::to_string(caps[bi]) + " tokens");
        continue;
      }
      keep.push_back(r);
      ids[keep.size() - 1] = tok;
    }
    past_s = new_s;
    cur = 1 - cur;
    if (keep.size() != R) {
      // Drop finished rows: compact the new past and the encoder outputs in place
      // along dim 0 (rows only move towards the front).
      float* pp = bufs[cur].p.get();
      for (size_t k = 0; k < keep.size(); ++k) {
        if (keep[k] == k) continue;
        std::memmove(pp + k * row_past, pp + keep[k] * row_past, row_past * sizeof(float));
        std::memmove(enc.data() + k * row_enc, enc.data() + keep[k] * row_enc,
                     row_enc * sizeof(float));
      }
      std::vector<size_t> nact;
      for (size_t k : keep) nact.push_back(act[k]);
      act.swap(nact);
    }
    if ((step + 1) % 64 == 0)
      Log("decode step " + std::to_string(step + 1) + "/" + std::to_string(n_loop) +
          " rows=" + std::to_string(act.size()));
  }
  if (!act.empty())
    Log("no EOS after " + std::to_string(n_loop) + " steps, rows=" + std::to_string(act.size()));
  for (size_t i = 0; i < B; ++i) stats[i].steps = (int)tokens[i].size() - 1;
  Log("batch of " + std::to_string(B) + ": head infer " + std::to_string(t_infer) + " s");
}

struct CallocDeleter {
  void operator()(float* p) const { std::free(p); }
};
using FloatBuf = std::unique_ptr<float[], CallocDeleter>;
// Zeroed (lazily, by the OS for big blocks): padding in a past buffer is masked out by the
// graph, but it must never hold a NaN (0 * NaN = NaN).
static FloatBuf NewZeroed(size_t n) {
  float* p = static_cast<float*>(std::calloc(n ? n : 1, sizeof(float)));
  if (!p) throw std::bad_alloc();
  return FloatBuf(p);
}

// Mark the top `k` indices of `logits[0..v)` (tie-break by smaller index) in `seen`.
static void RecordTopK(const float* logits, size_t v, size_t k,
                       std::vector<std::pair<float, int64_t>>& buf, uint8_t* seen) {
  const size_t n = std::min(k, v);
  if (n == 0) return;
  auto worse = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
    return a.first != b.first ? a.first < b.first : a.second > b.second;
  };
  for (size_t i = 0; i < n; ++i) buf[i] = {logits[i], (int64_t)i};
  size_t min_pos = 0;
  for (size_t i = 1; i < n; ++i)
    if (worse(buf[i], buf[min_pos])) min_pos = i;
  for (size_t i = n; i < v; ++i) {
    const float val = logits[i];
    if (val > buf[min_pos].first) {
      buf[min_pos] = {val, (int64_t)i};
      min_pos = 0;
      for (size_t j = 1; j < n; ++j)
        if (worse(buf[j], buf[min_pos])) min_pos = j;
    }
  }
  for (size_t i = 0; i < n; ++i) seen[buf[i].second] = 1;
}

// Greedy decode of every crop that comes out of `rq`, at most `cap_rows` at a time.
// `xkv[k]` is crop k's cross K/V (freed once copied into its slot);
// `caps[k]` its step cap. tokens[k] must start as {BOS} and stats[k].stop as kStopMax.
// Results: tokens[k], stats[k] (dec_s = the row's share of the step times).
void DecodeCrossBatch(ov::InferRequest& req_full, ov::InferRequest* req_tail,
                      bool split_kv, bool out_ids,
                      std::vector<CrossRow>& xkv, ReadyQueue& rq,
                      const std::vector<int>& caps, size_t cap_rows,
                      std::chrono::steady_clock::time_point enc_t0,
                      const Args& a, const FormulaModelConfig& cfg,
                      std::vector<std::vector<int64_t>>& tokens, std::vector<DecodeStats>& stats,
                      int topk_k, std::vector<std::vector<int64_t>>* topk_out) {
  const size_t L = (size_t)cfg.n_layers, H = (size_t)cfg.n_heads, D = (size_t)cfg.head_dim;
  const size_t P = L * 2;
  const size_t kv_rows = P * H;  // (layer, k/v, head) blocks per row
  const int64_t eos = cfg.eos_id;
  const float kHidden = -1e9f;
  const bool step_log = std::getenv("SNIPOCR_PLUSM_STEPLOG") != nullptr;  // debug: one line per step
  const size_t rows_alloc = std::max<size_t>(1, std::min(cap_rows, rq.total));

  std::vector<std::string> cross_names, past_names;
  if (split_kv) {
    cross_names.reserve(P);
    past_names.reserve(P);
    for (size_t l = 0; l < L; ++l) {
      for (const char* tag : {"k", "v"}) {
        cross_names.push_back(std::string("cross_") + tag + "_" + std::to_string(l));
        past_names.push_back(std::string("past_") + tag + "_" + std::to_string(l));
      }
    }
  }

  FloatBuf cross, past;
  FloatBuf newkv = NewZeroed(rows_alloc * kv_rows * D);
  size_t cross_n = 0, cross_row = 0;  // N and floats per row of `cross`
  size_t Sb = 0;                      // padded past length of `past`
  size_t R = 0;                       // active rows = slots 0..R-1
  std::vector<size_t> act(rows_alloc);      // slot -> crop
  std::vector<size_t> own(rows_alloc, 0);   // slot -> tokens in its own cache
  std::vector<int64_t> ids(rows_alloc, cfg.bos_id);  // slot -> token to feed next
  std::vector<int64_t> pos;
  std::vector<float> mask;
  const size_t V_cfg = (size_t)std::max(1, cfg.vocab_size);
  const size_t topk_n = (!out_ids && topk_k > 0 && topk_out) ? std::min<size_t>((size_t)topk_k, V_cfg) : 0;
  std::vector<uint8_t> slot_seen;
  std::vector<std::pair<float, int64_t>> topk_buf;
  if (topk_n > 0) {
    topk_out->assign(rq.total, {});
    slot_seen.assign(rows_alloc * V_cfg, 0);
    topk_buf.resize(topk_n);
  }
  size_t consumed = 0, step = 0;
  double t_infer = 0;
  double first_step_s = 0.0;
  size_t first_step_ready = 0;
  size_t steps_enc = 0, steps_after = 0;
  double t_infer_enc = 0.0, t_infer_after = 0.0;

  auto row_past = [&](size_t s) { return kv_rows * s * D; };
  auto load_row = [&](size_t slot, size_t k) {  // crop k's cross K/V -> slot, fresh state
    CrossRow& cr = xkv[k];
    if (!cross) {
      cross_n = cr.n;
      cross_row = kv_rows * cross_n * D;
      cross = NewZeroed(rows_alloc * cross_row);
    }
    if (cr.n != cross_n || cr.kv.size() != cross_row)
      throw std::runtime_error("cross_kv rows of different length");
    if (!split_kv) {
      std::memcpy(cross.get() + slot * cross_row, cr.kv.data(), cross_row * sizeof(float));
    } else {
      const size_t plane_row = H * cross_n * D;
      const size_t plane_stride = rows_alloc * plane_row;
      for (size_t p = 0; p < P; ++p)
        std::memcpy(cross.get() + p * plane_stride + slot * plane_row,
                    cr.kv.data() + p * plane_row, plane_row * sizeof(float));
    }
    std::vector<float>().swap(cr.kv);
    act[slot] = k;
    own[slot] = 0;
    ids[slot] = cfg.bos_id;
    if (topk_n > 0) std::fill_n(slot_seen.data() + slot * V_cfg, V_cfg, uint8_t{0});
  };
  auto grow_past = [&](size_t need) {  // room for index need-1 in every row
    if (need <= Sb) return;
    const size_t nS = std::max<size_t>(32, (need + 31) / 32 * 32);
    FloatBuf np = NewZeroed(rows_alloc * row_past(nS));
    if (past) {
      if (!split_kv) {
        for (size_t r = 0; r < R; ++r)
          for (size_t j = 0; j < kv_rows; ++j)
            std::memcpy(np.get() + r * row_past(nS) + j * nS * D,
                        past.get() + r * row_past(Sb) + j * Sb * D, own[r] * D * sizeof(float));
      } else {
        const size_t old_row = H * Sb * D, new_row = H * nS * D;
        const size_t old_plane = rows_alloc * old_row, new_plane = rows_alloc * new_row;
        for (size_t p = 0; p < P; ++p)
          for (size_t r = 0; r < R; ++r)
            for (size_t h = 0; h < H; ++h)
              std::memcpy(np.get() + p * new_plane + r * new_row + h * nS * D,
                          past.get() + p * old_plane + r * old_row + h * Sb * D,
                          own[r] * D * sizeof(float));
      }
    }
    past = std::move(np);
    Sb = nS;
  };

  for (;;) {
    // Admit waiting crops into free slots; block only when nothing is running.
    for (size_t k; R < rows_alloc && rq.Pop(&k, R == 0);) {
      load_row(R, k);
      ++R;
    }
    if (R == 0) break;  // queue drained (or aborted)

    const size_t pushed_now = rq.Pushed();
    const bool encoding = pushed_now < rq.total;
    if (step == 0) {
      first_step_s = SecondsSince(enc_t0);
      first_step_ready = pushed_now;
    }

    size_t need = 1;
    for (size_t r = 0; r < R; ++r) need = std::max(need, own[r] + 1);
    grow_past(need);

    const auto t0 = std::chrono::steady_clock::now();
    pos.assign(R, 0);
    mask.assign(R * (Sb + 1), 0.f);
    for (size_t r = 0; r < R; ++r) {
      pos[r] = (int64_t)own[r];
      for (size_t i = own[r]; i < Sb; ++i) mask[r * (Sb + 1) + i] = kHidden;
    }
    // Few rows left: the second head, compiled with fewer threads, does the same work with
    // less spinning (SNIPOCR_PLUSM_TAIL_THREADS, 0 = off).
    ov::InferRequest& req = (req_tail && R <= (size_t)a.ft.tail_rows) ? *req_tail : req_full;
    ov::Tensor ids_t(ov::element::i64, ov::Shape{R, 1}, ids.data());
    ov::Tensor pos_t(ov::element::i64, ov::Shape{R, 1}, pos.data());
    ov::Tensor mask_t(ov::element::f32, ov::Shape{R, Sb + 1}, mask.data());
    ov::Tensor new_t(ov::element::f32, ov::Shape{R, L, 2, H, 1, D}, newkv.get());
    // Inputs and outputs are set by name where the IR names them (decoder_input_ids, position_ids,
    // stacked cross_kv/past_kv or per-layer cross_{k,v}_{l}/past_{k,v}_{l}, self_mask); outputs
    // by order: 0 = logits or token ids, 1 = new_kv.
    req.set_tensor("decoder_input_ids", ids_t);
    req.set_tensor("position_ids", pos_t);
    if (!split_kv) {
      ov::Tensor cross_t(ov::element::f32, ov::Shape{R, L, 2, H, cross_n, D}, cross.get());
      ov::Tensor past_t(ov::element::f32, ov::Shape{R, L, 2, H, Sb, D}, past.get());
      req.set_tensor("cross_kv", cross_t);
      req.set_tensor("past_kv", past_t);
    } else {
      const size_t c_plane = rows_alloc * H * cross_n * D;
      const size_t p_plane = rows_alloc * H * Sb * D;
      for (size_t p = 0; p < P; ++p) {
        req.set_tensor(cross_names[p],
                       ov::Tensor(ov::element::f32, ov::Shape{R, H, cross_n, D}, cross.get() + p * c_plane));
        req.set_tensor(past_names[p],
                       ov::Tensor(ov::element::f32, ov::Shape{R, H, Sb, D}, past.get() + p * p_plane));
      }
    }
    req.set_tensor("self_mask", mask_t);
    req.set_output_tensor(1, new_t);
    const auto t_inf = std::chrono::steady_clock::now();
    req.infer();
    const double dt_inf = SecondsSince(t_inf);
    t_infer += dt_inf;
    if (encoding) {
      ++steps_enc;
      t_infer_enc += dt_inf;
    } else {
      ++steps_after;
      t_infer_after += dt_inf;
    }
    if (step_log)
      Log("step " + std::to_string(step) + " rows=" + std::to_string(R) + " Sb=" +
          std::to_string(Sb) + " infer " + std::to_string(1000.0 * dt_inf) + " ms, prep " +
          std::to_string(1000.0 * SecondsSince(t0) - 1000.0 * dt_inf) + " ms");
    auto out0 = req.get_output_tensor(0);
    auto new_out = req.get_output_tensor(1);
    if (new_out.data<const float>() != newkv.get())  // plugin ignored the output buffer
      std::memcpy(newkv.get(), new_out.data<const float>(), R * kv_rows * D * sizeof(float));
    const float* logits = nullptr;
    const int64_t* out_i64 = nullptr;
    const int32_t* out_i32 = nullptr;
    size_t V = 0;
    if (out_ids) {
      if (out0.get_size() < R)
        throw std::runtime_error("head_step output 0 (token ids) has fewer elements than batch size");
      if (out0.get_element_type() == ov::element::i64)
        out_i64 = out0.data<const int64_t>();
      else if (out0.get_element_type() == ov::element::i32)
        out_i32 = out0.data<const int32_t>();
      else
        throw std::runtime_error("head_step output 0 unexpected element type");
    } else {
      logits = out0.data<const float>();
      V = out0.get_shape().back();
    }
    // Each row's new K/V goes to its own index of its own cache.
    if (!split_kv) {
      for (size_t r = 0; r < R; ++r)
        for (size_t j = 0; j < kv_rows; ++j)
          std::memcpy(past.get() + r * row_past(Sb) + (j * Sb + own[r]) * D,
                      newkv.get() + (r * kv_rows + j) * D, D * sizeof(float));
    } else {
      const size_t p_row = H * Sb * D;
      const size_t p_plane = rows_alloc * p_row;
      for (size_t r = 0; r < R; ++r)
        for (size_t p = 0; p < P; ++p)
          for (size_t h = 0; h < H; ++h)
            std::memcpy(past.get() + p * p_plane + r * p_row + (h * Sb + own[r]) * D,
                        newkv.get() + ((r * P + p) * H + h) * D, D * sizeof(float));
    }
    const double dt = SecondsSince(t0) / (double)R;

    std::vector<size_t> finished;  // slots whose row ends this step
    for (size_t r = 0; r < R; ++r) {
      const size_t k = act[r];
      int64_t tok = 0;
      if (out_ids) {
        tok = out_i64 ? out_i64[r] : static_cast<int64_t>(out_i32[r]);
        if (tok < 0 || tok >= (int64_t)V_cfg)  // fed back as decoder_input_ids next step
          throw std::runtime_error("head_step returned token id " + std::to_string(tok) +
                                   " outside the vocabulary [0, " + std::to_string(V_cfg) + ")");
      } else {
        const float* row_logits = logits + r * V;
        tok = Argmax(row_logits, V);
        if (topk_n > 0)
          RecordTopK(row_logits, std::min(V, V_cfg), topk_n, topk_buf, slot_seen.data() + r * V_cfg);
      }
      std::vector<int64_t>& tk = tokens[k];
      tk.push_back(tok);
      stats[k].dec_s += dt;
      ++own[r];
      ids[r] = tok;
      int stop = -1;
      if (tok == eos) {
        stop = kStopEos;
      } else if ((int)tk.size() - 1 >= caps[k]) {  // tk = BOS + generated tokens incl. tok
        stop = caps[k] >= cfg.max_new ? kStopMax : kStopCap;
        if (stop == kStopCap)
          Log("step cap: row " + std::to_string(k) + " stopped at " + std::to_string(caps[k]) +
              " tokens");
      } else if (const int rp = a.ft.repeat > 0 ? RepeatPeriod(tk, a.ft.repeat, a.ft.repeat_max_period) : 0) {
        tk.resize(tk.size() - (size_t)rp * (size_t)(a.ft.repeat - 1));
        stop = kStopRepeat;
        Log("repeat stop: row " + std::to_string(k) + ", " + std::to_string(rp) +
            "-token n-gram x" + std::to_string(a.ft.repeat) + " after " +
            std::to_string(own[r]) + " steps");
      } else if (const size_t cut = LowDiversityCut(tk, a.ft.lowdiv_w, a.ft.lowdiv_d)) {
        Log("lowdiv stop: row " + std::to_string(k) + ", last " + std::to_string(a.ft.lowdiv_w) +
            " tokens use <= " + std::to_string(a.ft.lowdiv_d) + " distinct ids, after " +
            std::to_string(own[r]) + " steps, cut " + std::to_string(tk.size() - cut) + " tokens");
        tk.resize(cut);
        stop = kStopLowDiv;
      }
      if (stop >= 0) {
        stats[k].stop = stop;
        if (topk_n > 0) {
          std::vector<int64_t>& row_topk = (*topk_out)[k];
          const uint8_t* seen = slot_seen.data() + r * V_cfg;
          for (size_t tid = 0; tid < V_cfg; ++tid)
            if (seen[tid]) row_topk.push_back((int64_t)tid);
        }
        finished.push_back(r);
      }
    }
    // Finished slots: a waiting crop takes the slot, else the last row moves into it.
    // Highest slot first, so the last row is never one that is itself about to leave.
    for (size_t i = finished.size(); i-- > 0;) {
      const size_t j = finished[i];
      ++consumed;
      size_t k;
      if (rq.Pop(&k, false)) {
        load_row(j, k);
        continue;
      }
      const size_t last = R - 1;
      if (j != last) {
        if (!split_kv) {
          std::memcpy(cross.get() + j * cross_row, cross.get() + last * cross_row,
                      cross_row * sizeof(float));
          for (size_t b = 0; b < kv_rows; ++b)
            std::memcpy(past.get() + j * row_past(Sb) + b * Sb * D,
                        past.get() + last * row_past(Sb) + b * Sb * D,
                        own[last] * D * sizeof(float));
        } else {
          const size_t c_row = H * cross_n * D, c_plane = rows_alloc * c_row;
          const size_t p_row = H * Sb * D, p_plane = rows_alloc * p_row;
          for (size_t p = 0; p < P; ++p) {
            std::memcpy(cross.get() + p * c_plane + j * c_row,
                        cross.get() + p * c_plane + last * c_row, c_row * sizeof(float));
            for (size_t h = 0; h < H; ++h)
              std::memcpy(past.get() + p * p_plane + j * p_row + h * Sb * D,
                          past.get() + p * p_plane + last * p_row + h * Sb * D,
                          own[last] * D * sizeof(float));
          }
        }
        act[j] = act[last];
        own[j] = own[last];
        ids[j] = ids[last];
        if (topk_n > 0)
          std::memcpy(slot_seen.data() + j * V_cfg, slot_seen.data() + last * V_cfg, V_cfg);
      }
      --R;
    }
    ++step;
    if (step % 64 == 0)
      Log("decode step " + std::to_string(step) + " rows=" + std::to_string(R));
  }
  if (R > 0) Log("cross decode aborted with " + std::to_string(R) + " rows");
  for (size_t k = 0; k < tokens.size(); ++k)
    if (!tokens[k].empty()) stats[k].steps = (int)tokens[k].size() - 1;
  Log("cross decode: " + std::to_string(consumed) + " rows, " + std::to_string(step) +
      " steps, head infer " + std::to_string(t_infer) + " s");
  Log("decode overlap: first step at " + std::to_string(first_step_s) + " s (after " +
      std::to_string(first_step_ready) + " crops ready), " + std::to_string(steps_enc) +
      " steps / " + std::to_string(t_infer_enc) + " s head infer while encoding, " +
      std::to_string(steps_after) + " steps / " + std::to_string(t_infer_after) + " s after");
}

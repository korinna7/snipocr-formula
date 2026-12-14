// plus-M model holder (lazy compile) and the formula job driver (cross-KV head; legacy head_kv fallback).
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>
#include "args.h"
#include "formula_decode.h"
#include "image.h"
#include "latex.h"
#include "model_config.h"
#include "util.h"

struct PipelineResult;

// plus-M (backbone + cross_kv + head_step, or backbone + head_kv for the legacy fallback) is
// compiled lazily, on the first formula crop or the whole-snip fallback, so snips without
// formulas never pay for it.
struct PlusM {
  ov::Core* core = nullptr;
  const Args* a = nullptr;
  // Formula model structure and token ids: model.json (or defaults) plus what the loaded IR
  // says (see model_config.h). Valid once LoadCross / LoadLegacy has returned.
  FormulaModelConfig cfg;
  bool cfg_loaded = false;
  std::vector<std::string> vocab;
  // Backbone + cross_kv on E encoder streams, one head_step request.
  ov::CompiledModel bb, xkv, stp;
  std::vector<ov::InferRequest> enc_req, xkv_req;
  ov::InferRequest step_req;
  ov::CompiledModel stp_tail;  // same head with fewer threads (SNIPOCR_PLUSM_TAIL_THREADS)
  std::unique_ptr<ov::InferRequest> tail_req;
  bool cross_loaded = false;
  bool split_kv = false;  // true when head_step uses per-layer cross_{k,v}_{l} / past_{k,v}_{l} inputs
  bool out_ids = false;   // true when head_step output 0 is integer token ids [B] instead of float logits [B, V]
  // Legacy head_kv fallback: backbone on E encoder streams (enc_req), head on S decoder streams.
  ov::CompiledModel hd;
  std::vector<ov::InferRequest> dec_req;
  bool legacy_loaded = false;

  void EnsureConfig() {
    if (cfg_loaded) return;
    cfg = LoadModelConfig(a->model_json);
    cfg_loaded = true;
  }

  // After the IRs are compiled: the structure dims come from them (see AdoptDim).
  void EnsureVocab() {
    if (!vocab.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    vocab = LoadVocab(a->vocab);
    if (vocab.empty()) Die(a->vocab + ": empty vocabulary");
    if (cfg.vocab_size > 0 && (int)vocab.size() < cfg.vocab_size)
      Die(a->vocab + ": " + std::to_string(vocab.size()) + " entries, but " +
          (out_ids ? "model.json has vocab_size " : "the IR has ") +
          std::to_string(cfg.vocab_size) + (out_ids ? "" : " logits"));
    Log("vocab entries " + std::to_string(vocab.size()) + " in " +
        std::to_string(SecondsSince(t0)) + " s");
  }

  // Cross-KV head: backbone and cross_kv on `E` streams (`Te` threads in total), head_step
  // on one stream with `T` threads.
  void LoadCross(int E, int Te, int T) {
    if (cross_loaded) return;
    const auto t0 = std::chrono::steady_clock::now();
    EnsureConfig();
    auto compile = [&](const std::string& path, int nstreams, int nthreads) {
      ov::AnyMap props;
      props[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::LATENCY;
      props[ov::inference_num_threads.name()] = nthreads;
      props[ov::num_streams.name()] = nstreams;
      AddCpuProps(props, a->pt.pcore_only, a->pt.cpu_pin);
      return core->compile_model(path, "CPU", props);
    };
    bb = compile(a->backbone, E, Te);
    xkv = compile(a->cross_kv, E, Te);
    stp = compile(a->head_step, 1, T);
    LogCompiled("plus-M backbone", bb);
    LogCompiled("plus-M cross_kv", xkv);
    LogCompiled("plus-M head_step", stp);
    // Structure from the IR. Stacked IRs name cross_kv and past_kv; split-KV IRs name
    // cross_{k,v}_{l} and past_{k,v}_{l}. Outputs are read by order (the converted graphs name
    // them p2o.*): backbone out 0 = encoder_outputs, cross_kv out 0 = cross K/V, head_step
    // out 0 = logits [B, V] or integer token ids [B] and out 1 = new_kv.
    bool has_stacked = false, has_split = false;
    for (const auto& inp : stp.inputs()) {
      const auto& names = inp.get_names();
      if (names.count("cross_kv") || names.count("past_kv")) has_stacked = true;
      if (names.count("cross_k_0") || names.count("past_k_0")) has_split = true;
    }
    if (has_stacked && has_split)
      Die(a->head_step + ": has both stacked (cross_kv / past_kv) and split (cross_k_0 / past_k_0) KV inputs");
    if (!has_stacked && !has_split)
      Die(a->head_step + ": expected stacked (cross_kv) or split (cross_k_0) KV inputs");
    split_kv = has_split;

    AdoptDim(cfg, "enc_dim", bb.output(0).get_partial_shape(), -1, a->backbone, "backbone output 0");
    AdoptDim(cfg, "enc_dim", xkv.input(0).get_partial_shape(), -1, a->cross_kv, "cross_kv input 0");
    AdoptKvDims(cfg, xkv.output(0).get_partial_shape(), a->cross_kv, "cross_kv output 0");
    AdoptKvDims(cfg, stp.output(1).get_partial_shape(), a->head_step, "head_step output 1 (new_kv)");
    if (!split_kv) {
      AdoptKvDims(cfg, stp.input("cross_kv").get_partial_shape(), a->head_step, "head_step input cross_kv");
      AdoptKvDims(cfg, stp.input("past_kv").get_partial_shape(), a->head_step, "head_step input past_kv");
    } else {
      auto adopt_split = [&](const std::string& name) {
        const ov::PartialShape ps = stp.input(name).get_partial_shape();
        if (ps.rank().is_dynamic() || ps.rank().get_length() != 4)
          Die(a->head_step + ": " + name + " has shape " + ps.to_string() +
              ", expected rank-4 [batch, heads, length, head_dim]");
        AdoptDim(cfg, "n_heads", ps, 1, a->head_step, "head_step input " + name);
        AdoptDim(cfg, "head_dim", ps, 3, a->head_step, "head_step input " + name);
      };
      for (int l = 0; l < cfg.n_layers; ++l) {
        for (const char* tag : {"k", "v"}) {
          adopt_split(std::string("cross_") + tag + "_" + std::to_string(l));
          adopt_split(std::string("past_") + tag + "_" + std::to_string(l));
        }
      }
    }
    // decoder_input_ids, position_ids, self_mask + the KV inputs (stacked: cross_kv, past_kv;
    // split: cross_{k,v}_l and past_{k,v}_l per layer). Leftover or extra inputs would stay unbound.
    const size_t n_inputs_expected = 3 + (split_kv ? 4 * (size_t)cfg.n_layers : 2);
    if (stp.inputs().size() != n_inputs_expected)
      Die(a->head_step + ": " + std::to_string(stp.inputs().size()) + " inputs, expected " +
          std::to_string(n_inputs_expected) + (split_kv ? " (split KV, " : " (stacked KV, ") +
          std::to_string(cfg.n_layers) + " layers)");
    const auto out0_et = stp.output(0).get_element_type();
    const auto out0_ps = stp.output(0).get_partial_shape();
    if (out0_et == ov::element::i64 || out0_et == ov::element::i32) {
      if (out0_ps.rank().is_dynamic() || out0_ps.rank().get_length() != 1)
        Die(a->head_step + ": head_step output 0 (token ids) has shape " + out0_ps.to_string() +
            ", expected rank-1 [batch]");
      out_ids = true;
      EnsureVocab();
      if (cfg.vocab_size <= 0) cfg.vocab_size = (int)vocab.size();
    } else if (out0_et == ov::element::f32) {
      if (out0_ps.rank().is_dynamic() || out0_ps.rank().get_length() != 2)
        Die(a->head_step + ": head_step output 0 (logits) has shape " + out0_ps.to_string() +
            ", expected rank-2 [batch, vocab]");
      out_ids = false;
      AdoptDim(cfg, "vocab_size", out0_ps, -1, a->head_step, "head_step output 0 (logits)");
    } else {
      Die(a->head_step + ": head_step output 0 has unsupported element type " +
          out0_et.get_type_name() + ", expected f32 logits or i64/i32 token ids");
    }
    FinishModelConfig(cfg, a->model_json);
    EnsureVocab();
    // Logits are indexed by token id, so their width must be the full vocabulary. A narrower
    // head (e.g. LM-head pruning without the in-graph id mapping) would decode pruned indices as
    // the wrong tokens. EnsureVocab only rejects a vocabulary that is too short.
    if (!out_ids && (int)vocab.size() != cfg.vocab_size)
      Die(a->head_step + ": head_step output 0 has " + std::to_string(cfg.vocab_size) +
          " logits, but " + a->vocab + " has " + std::to_string(vocab.size()) +
          " entries (a pruned head must output token ids)");
    for (int i = 0; i < E; ++i) {
      enc_req.push_back(bb.create_infer_request());
      xkv_req.push_back(xkv.create_infer_request());
    }
    step_req = stp.create_infer_request();
    if (a->ft.tail_threads > 0 && a->ft.tail_threads < T) {
      const auto t1 = std::chrono::steady_clock::now();
      stp_tail = compile(a->head_step, 1, a->ft.tail_threads);
      LogCompiled("plus-M head_step (tail)", stp_tail);
      tail_req.reset(new ov::InferRequest(stp_tail.create_infer_request()));
      Log("compile tail head " + std::to_string(SecondsSince(t1)) + " s");
    }
    cross_loaded = true;
    Log("plus-M cross-KV head: " + std::to_string(E) + " encoder stream(s) on " +
        std::to_string(Te) + " threads, head " + std::to_string(T) + " threads, loaded in " +
        std::to_string(SecondsSince(t0)) + " s, " + (split_kv ? "split-KV" : "stacked-KV") +
        ", " + (out_ids ? "ids" : "logits"));
  }

  // Legacy head_kv fallback: `E` backbone streams on `Te` threads in total; `S` head streams
  // sharing `T` threads in total.
  void LoadLegacy(int E, int Te, int S, int T) {
    if (legacy_loaded) return;
    const auto t0 = std::chrono::steady_clock::now();
    EnsureConfig();
    auto compile = [&](const std::string& path, int nstreams, int nthreads) {
      ov::AnyMap props;
      props[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::LATENCY;
      props[ov::inference_num_threads.name()] = nthreads;
      props[ov::num_streams.name()] = nstreams;
      AddCpuProps(props, a->pt.pcore_only, a->pt.cpu_pin);
      return core->compile_model(path, "CPU", props);
    };
    bb = compile(a->backbone, E, Te);
    hd = compile(a->head, S, T);
    LogCompiled("plus-M backbone", bb);
    LogCompiled("plus-M head_kv (legacy)", hd);
    // Structure from the IR: backbone out 0 = encoder_outputs; head_kv inputs by name
    // (encoder_outputs, past_kv), outputs by order (0 = logits, 1 = present KV).
    AdoptDim(cfg, "enc_dim", bb.output(0).get_partial_shape(), -1, a->backbone, "backbone output 0");
    AdoptDim(cfg, "enc_dim", hd.input("encoder_outputs").get_partial_shape(), -1, a->head, "head_kv input encoder_outputs");
    AdoptKvDims(cfg, hd.input("past_kv").get_partial_shape(), a->head, "head_kv input past_kv");
    AdoptKvDims(cfg, hd.output(1).get_partial_shape(), a->head, "head_kv output 1 (present KV)");
    AdoptDim(cfg, "vocab_size", hd.output(0).get_partial_shape(), -1, a->head, "head_kv output 0 (logits)");
    FinishModelConfig(cfg, a->model_json);
    EnsureVocab();
    for (int i = 0; i < E; ++i) enc_req.push_back(bb.create_infer_request());
    for (int i = 0; i < S; ++i) dec_req.push_back(hd.create_infer_request());
    legacy_loaded = true;
    Log("plus-M legacy head_kv: " + std::to_string(E) + " encoder stream(s) on " +
        std::to_string(Te) + " threads, " + std::to_string(S) + " decoder stream(s), " +
        std::to_string(T) + " head threads, loaded in " + std::to_string(SecondsSince(t0)) + " s");
  }
};

bool GateTextOnly(const std::string& s);

struct FormulaJob {
  size_t box = 0;      // index into the box list
  RgbImage crop;
  std::string latex;
  std::vector<int64_t> tokens;    // kept for --formula-list (raw text)
  std::vector<int64_t> topk_ids;  // kept for --formula-list when SNIPOCR_PLUSM_TOPK > 0
  DecodeStats st;
};

void RunFormulaJobs(PlusM& pm, std::vector<FormulaJob>& jobs, int topk_k = 0);
void RunWholeSnip(PlusM& pm, const RgbImage& rgb, PipelineResult& r);
std::vector<const std::string*> PlusMXml(const Args& a);

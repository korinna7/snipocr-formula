// plus-M decode loops: argmax, stop rules, the cross-KV batch decode and the legacy head_kv batch decode (fallback).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>
#include <openvino/openvino.hpp>
#include "args.h"
#include "model_config.h"

int64_t Argmax(const float* p, size_t n);

// Why a decode row ended. Anything but kStopEos means the LaTeX is probably cut off or garbage.
enum { kStopEos = 0, kStopMax = 1, kStopCap = 2, kStopRepeat = 3, kStopLowDiv = 4 };

const char* StopName(int s);

struct DecodeStats {
  double enc_s = 0;  // backbone (encoder) infer
  double dec_s = 0;  // all head decode steps
  int steps = 0;
  int stop = kStopEos;  // why the row ended
};

int StepCap(const Args& a, const FormulaModelConfig& cfg, int crop_w);

// Older single-graph head_kv decoder ("legacy"; fallback when cross_kv/head_step are missing): batched decode of B
// crops that start together, one head call per step.
void DecodeKvBatch(ov::InferRequest& req_hd, const std::vector<const float*>& enc_rows,
                   const std::vector<int>& caps, size_t enc_n, size_t enc_e, const Args& a,
                   const FormulaModelConfig& cfg,
                   std::vector<std::vector<int64_t>>& tokens,
                   std::vector<DecodeStats>& stats);

// ---------------------------------------------------------------------------------------
// Cross-KV head: continuous batching.
//
// `cross_kv` (once per crop) and `head_step` (one decode step for all running rows) are two
// IRs, see fast-pp-formulanet export/kv_cross_head.py. head_step takes per-row position ids and a
// self-attention mask, so rows of different lengths share one padded past and a finished
// row's slot can be given to a waiting crop at once.
//
// Rows live in slots 0..R-1 of flat buffers: either stacked (`[R,L,2,H,N,D]` / `[R,L,2,H,Sb,D]`)
// or split per-layer (`[L][2][rows_alloc][H][N|Sb][D]`, zero-copy `[R,H,N|Sb,D]` slices into
// `head_step`). Each row's past is left-aligned with its own length `own` (the rest is padding
// hidden by `self_mask`), and `new_kv` is `[R,L,2,H,1,D]`. Sb only grows, in steps of 32.
// A finished row's slot goes to the next waiting crop; with none waiting, the last row moves
// into it so the batch stays dense.
// ---------------------------------------------------------------------------------------

// One crop's cross K/V ([L,2,H,N,D] floats), produced by an encoder thread.
struct CrossRow {
  std::vector<float> kv;
  size_t n = 0;  // encoder sequence length N
};

// Crops whose encoder + cross_kv are done and not yet in a decode slot (thread-safe).
struct ReadyQueue {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<size_t> q;
  size_t pushed = 0;
  size_t total = 0;  // crops that will ever be pushed
  bool aborted = false;
  void Push(size_t k) {
    {
      std::lock_guard<std::mutex> lk(mu);
      q.push_back(k);
      ++pushed;
    }
    cv.notify_all();
  }
  void Abort() {
    {
      std::lock_guard<std::mutex> lk(mu);
      aborted = true;
    }
    cv.notify_all();
  }
  // Takes a ready crop if there is one; with `block`, waits while none is ready but more will
  // come. false = nothing available (or aborted).
  bool Pop(size_t* k, bool block) {
    std::unique_lock<std::mutex> lk(mu);
    if (block) cv.wait(lk, [&] { return !q.empty() || pushed >= total || aborted; });
    if (aborted || q.empty()) return false;
    *k = q.front();
    q.pop_front();
    return true;
  }
  size_t Pushed() {
    std::lock_guard<std::mutex> lk(mu);
    return pushed;
  }
};

void DecodeCrossBatch(ov::InferRequest& req_full, ov::InferRequest* req_tail,
                      bool split_kv, bool out_ids,
                      std::vector<CrossRow>& xkv, ReadyQueue& rq,
                      const std::vector<int>& caps, size_t cap_rows,
                      std::chrono::steady_clock::time_point enc_t0,
                      const Args& a, const FormulaModelConfig& cfg,
                      std::vector<std::vector<int64_t>>& tokens, std::vector<DecodeStats>& stats,
                      int topk_k = 0, std::vector<std::vector<int64_t>>* topk_out = nullptr);

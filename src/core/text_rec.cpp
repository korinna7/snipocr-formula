// PP-OCR text recognition: keys, CTC decode and per-character x ranges.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>

#include "text_rec.h"
#include "formula_decode.h"
#include "formula_pre.h"
#include "image.h"
#include "latex.h"
#include "util.h"

std::vector<std::string> LoadKeys(const fs::path& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open ppocr keys " + path.string());
  std::vector<std::string> keys;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    keys.push_back(line);
  }
  return keys;
}

// PP-OCRv6 rec (all values in `cfg`): H = input_h, width proportional (between min_width and
// max_width), color_order, (x/255-0.5)/0.5. CTC blank = 0.
// `score` (optional) = mean max-probability of the emitted characters, like PaddleOCR.
// `centers` (optional) = crop x of each emitted code point: the middle of its CTC frame run
// (the crop is not padded, so frame t covers crop x [t, t+1) * crop.w / T). A key with several
// code points spreads them evenly over its run.
std::string RecText(ov::InferRequest& req, const RgbImage& crop, const TextRecConfig& cfg,
                    const std::vector<std::string>& keys, float* score,
                    std::vector<float>* centers) {
  if (score) *score = 0.f;
  if (centers) centers->clear();
  if (crop.w < 2 || crop.h < 2) return {};
  const int H = cfg.input_h;
  int rw = std::max(cfg.min_width, (int)std::round((float)H * crop.w / crop.h));
  rw = std::min(rw, cfg.max_width);
  std::vector<uint8_t> resized((size_t)rw * H * 3);
  ResizeBilinear(crop.rgb.data(), crop.w, crop.h, resized.data(), rw, H);
  std::vector<float> nchw((size_t)3 * H * rw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < rw; ++x) {
      const uint8_t* p = &resized[((size_t)y * rw + x) * 3];
      const size_t hw = (size_t)y * rw + x;
      for (int c = 0; c < 3; ++c)
        nchw[(size_t)c * H * rw + hw] = (p[cfg.bgr ? 2 - c : c] / 255.f - 0.5f) / 0.5f;
    }
  }
  ov::Tensor in(ov::element::f32, ov::Shape{1, 3, (size_t)H, (size_t)rw}, nchw.data());
  req.set_input_tensor(in);
  req.infer();
  auto logits = req.get_output_tensor();
  const float* p = logits.data<const float>();
  const auto sh = logits.get_shape();
  if (sh.size() != 3) return {};
  const size_t T = sh[1];
  const size_t C = sh[2];
  std::string text;
  int prev = -1;
  double psum = 0;
  int pn = 0;
  struct Run {
    size_t t0, t1;
    size_t ncp;
  };
  std::vector<Run> runs;
  bool open = false;  // the current frame run belongs to the last emitted key
  for (size_t t = 0; t < T; ++t) {
    const int id = (int)Argmax(p + t * C, C);
    if (id != 0 && id != prev) {
      open = false;
      const int k = id - 1;
      if (k >= 0 && (size_t)k < keys.size()) {
        text += keys[(size_t)k];
        psum += p[t * C + (size_t)id];
        ++pn;
        runs.push_back({t, t, Utf8ToU32(keys[(size_t)k]).size()});
        open = true;
      }
    } else if (id != 0 && open) {
      runs.back().t1 = t;
    } else {
      open = false;
    }
    prev = id;
  }
  if (score) *score = pn ? (float)(psum / pn) : 0.f;
  if (centers && T) {
    const float fw = (float)crop.w / (float)T;  // crop pixels per frame
    for (const Run& r : runs) {
      const float x0 = r.t0 * fw, x1 = (r.t1 + 1) * fw;
      for (size_t i = 0; i < r.ncp; ++i)
        centers->push_back(x0 + (x1 - x0) * (i + 0.5f) / (float)r.ncp);
    }
  }
  return text;
}

// Per-code-point [x0, x1] in image coordinates from rec centers (crop x) for a text box.
// CTC peaks are spaced almost evenly, so on proportional fonts the midpoint between two
// centers often cuts a glyph. Each inner boundary therefore snaps to the column with the least
// ink in the middle 2 * char_search_frac (60 % in the shipped tuning) between the two centers (ties: nearest to the midpoint), so two
// boundaries never collapse into one gap and every character keeps >= ~40 % of the pitch. Ink = contrast to the
// crop's background gray (histogram mode). The outer edges are the box edges.
std::vector<std::array<float, 2>> CharRanges(const std::vector<float>& centers,
                                                     const RgbImage& crop, float crop_x0,
                                                     float box_x0, float box_x1,
                                                     const TextRecConfig& cfg) {
  const size_t n = centers.size();
  std::vector<std::array<float, 2>> out(n);
  if (!n) return out;
  std::vector<float> ink;
  if (crop.w >= 2 && crop.h >= 2) {
    std::vector<uint8_t> g((size_t)crop.w * crop.h);
    int hist[32] = {0};
    for (size_t i = 0; i < g.size(); ++i) {
      const uint8_t* q = &crop.rgb[i * 3];
      g[i] = (uint8_t)((q[0] * 77 + q[1] * 150 + q[2] * 29) >> 8);
      ++hist[g[i] >> 3];
    }
    const int mode = (int)(std::max_element(hist, hist + 32) - hist);
    const int bg = mode * 8 + 4;
    const int y0 = crop.h > 6 ? 2 : 0, y1 = crop.h > 6 ? crop.h - 2 : crop.h;  // skip the pad rows
    ink.assign((size_t)crop.w, 0.f);
    for (int y = y0; y < y1; ++y)
      for (int x = 0; x < crop.w; ++x)
        ink[(size_t)x] += (float)std::max(0, std::abs((int)g[(size_t)y * crop.w + x] - bg) - cfg.char_ink_contrast);
  }
  std::vector<float> cut(n + 1);  // crop x of the boundaries; cut[0] / cut[n] are unused
  for (size_t i = 1; i < n; ++i) {
    const float a = centers[i - 1], b = centers[i];
    float best = 0.5f * (a + b);
    const float half = cfg.char_search_frac * (b - a);
    const int lo = (int)std::ceil(best - half), hi = (int)std::floor(best + half);
    if (!ink.empty() && lo < hi) {
      float bi = 0, bd = 0;
      bool have = false;
      for (int x = std::max(lo, 0); x <= std::min(hi, crop.w - 1); ++x) {
        const float v = ink[(size_t)x], d = std::abs(x + 0.5f - best);
        if (!have || v < bi - 1e-3f || (v <= bi + 1e-3f && d < bd)) {
          bi = v;
          bd = d;
          have = true;
          best = (float)x + 0.5f;
        }
      }
      if (!have) {
        best = 0.5f * (a + b);
      } else {
        // Move the boundary towards the middle of the run of equally light columns it landed
        // in (the gap), staying between the two centres.
        int l = (int)best, r = (int)best;
        const int lmin = std::max((int)std::ceil(a), 0), rmax = std::min((int)std::floor(b), crop.w - 1);
        while (l - 1 >= lmin && ink[(size_t)(l - 1)] <= bi + 1e-3f) --l;
        while (r + 1 <= rmax && ink[(size_t)(r + 1)] <= bi + 1e-3f) ++r;
        // Capped at char_snap_cap_frac of the centre distance, so a wide gap (space,
        // punctuation) does not pull two boundaries together.
        const float cap = cfg.char_snap_cap_frac * (b - a);
        best = std::clamp(0.5f * (l + r + 1), best - cap, best + cap);
      }
    }
    cut[i] = best;
  }
  for (size_t i = 0; i < n; ++i) {
    const float l = i ? crop_x0 + cut[i] : box_x0;
    const float r = i + 1 < n ? crop_x0 + cut[i + 1] : box_x1;
    out[i] = {std::clamp(l, box_x0, box_x1), std::clamp(r, box_x0, box_x1)};
  }
  return out;
}

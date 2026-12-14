// Box type, YOLO formula detector and PP-OCR text detector (single image and tiled), NMS and letterbox.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>

#include "detect.h"
#include "formula_pre.h"
#include "image.h"
#include "tiling.h"
#include "util.h"

std::vector<Box> NmsPerClass(std::vector<Box> raw, float iou_thr, size_t max_keep);

float BoxIou(const Box& a, const Box& b) {
  const float x0 = std::max(a.x0, b.x0);
  const float y0 = std::max(a.y0, b.y0);
  const float x1 = std::min(a.x1, b.x1);
  const float y1 = std::min(a.y1, b.y1);
  const float iw = std::max(0.f, x1 - x0);
  const float ih = std::max(0.f, y1 - y0);
  const float inter = iw * ih;
  const float ua = std::max(0.f, a.x1 - a.x0) * std::max(0.f, a.y1 - a.y0);
  const float ub = std::max(0.f, b.x1 - b.x0) * std::max(0.f, b.y1 - b.y0);
  const float u = ua + ub - inter;
  return u > 0.f ? inter / u : 0.f;
}

// Bilinear resize that reproduces OpenCV cv::resize(INTER_LINEAR) on 8-bit data:
// 11-bit fixed-point weights, horizontal pass to int, vertical pass with the SIMD
// rounding ((S >> 4) * b >> 16 summed, +2, >> 2). Ultralytics letterboxes with
// cv2.resize; the detector is sensitive enough that +-1 grey level moves borderline
// boxes across conf 0.25, so the mfd letterbox uses this instead of ResizeBilinear.
static void ResizeBilinearCv(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
  struct Tap {
    int s0, s1;
    int a0, a1;
  };
  auto taps = [](int ssz, int dsz) {
    std::vector<Tap> t((size_t)dsz);
    const double scale = (double)ssz / dsz;
    for (int d = 0; d < dsz; ++d) {
      float f = (float)((d + 0.5) * scale - 0.5);
      int s = (int)std::floor(f);
      f -= (float)s;
      if (s < 0) {
        f = 0.f;
        s = 0;
      }
      if (s >= ssz - 1) {
        f = 0.f;
        s = ssz - 1;
      }
      const int a1 = (int)std::lrintf(f * 2048.f);
      const int a0 = (int)std::lrintf((1.f - f) * 2048.f);
      t[(size_t)d] = {s, std::min(s + 1, ssz - 1), a0, a1};
    }
    return t;
  };
  const auto tx = taps(sw, dw);
  const auto ty = taps(sh, dh);
  std::vector<int> r0((size_t)dw * 3), r1((size_t)dw * 3);
  auto hrow = [&](int sy, std::vector<int>& out) {
    const uint8_t* row = src + (size_t)sy * sw * 3;
    for (int x = 0; x < dw; ++x)
      for (int c = 0; c < 3; ++c)
        out[(size_t)x * 3 + c] = row[tx[(size_t)x].s0 * 3 + c] * tx[(size_t)x].a0 +
                                 row[tx[(size_t)x].s1 * 3 + c] * tx[(size_t)x].a1;
  };
  for (int y = 0; y < dh; ++y) {
    const Tap& t = ty[(size_t)y];
    hrow(t.s0, r0);
    hrow(t.s1, r1);
    for (size_t i = 0; i < (size_t)dw * 3; ++i) {
      int v = ((r0[i] >> 4) * t.a0 >> 16) + ((r1[i] >> 4) * t.a1 >> 16);
      v = (v + 2) >> 2;
      dst[(size_t)y * dw * 3 + i] = (uint8_t)std::clamp(v, 0, 255);
    }
  }
}

// Ultralytics letterbox: keep aspect, centre, pad value 114, RGB / 255, NCHW. Coloured pixels are
// blended toward their BT.601 luminance: not up to chroma (max - min channel) `grey_from`, fully
// from `grey_full` (grey_from >= 255 = off). The detector misses formulas in blue ink (the training
// pages are almost all black ink); grey and tinted pixels stay as they are, because any change to a
// snip's background moves borderline boxes.
// New size uses std::round (half away from zero). Pad uses round(d - 0.1) /
// round(d + 0.1) so odd remainders match ultralytics.data.augment.LetterBox.
static std::vector<float> Letterbox(const RgbImage& im, int dst, float grey_from, float grey_full,
                                    float* scale, float* pad_x, float* pad_y) {
  const float s = std::min((float)dst / im.w, (float)dst / im.h);
  int nw = std::max(1, (int)std::round(im.w * s));
  int nh = std::max(1, (int)std::round(im.h * s));
  nw = std::min(nw, dst);
  nh = std::min(nh, dst);
  *scale = s;
  const float dw = (dst - nw) / 2.f;
  const float dh = (dst - nh) / 2.f;
  const int left = (int)std::round(dw - 0.1f);
  const int top = (int)std::round(dh - 0.1f);
  *pad_x = (float)left;
  *pad_y = (float)top;
  std::vector<uint8_t> resized((size_t)nw * nh * 3);
  ResizeBilinearCv(im.rgb.data(), im.w, im.h, resized.data(), nw, nh);
  std::vector<float> nchw((size_t)3 * dst * dst, 114.f / 255.f);
  for (int y = 0; y < nh; ++y) {
    for (int x = 0; x < nw; ++x) {
      const uint8_t* p = &resized[(y * nw + x) * 3];
      const size_t hw = (size_t)(top + y) * dst + (left + x);
      const int chroma = std::max({p[0], p[1], p[2]}) - std::min({p[0], p[1], p[2]});
      if (grey_from < 255.f && (float)chroma > grey_from) {
        const float w = grey_full <= grey_from
                            ? 1.f
                            : std::min(1.f, ((float)chroma - grey_from) / (grey_full - grey_from));
        const float l = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
        for (int c = 0; c < 3; ++c)
          nchw[(size_t)c * dst * dst + hw] = ((1.f - w) * p[c] + w * l) / 255.f;
        continue;
      }
      nchw[0 * dst * dst + hw] = p[0] / 255.f;
      nchw[1 * dst * dst + hw] = p[1] / 255.f;
      nchw[2 * dst * dst + hw] = p[2] / 255.f;
    }
  }
  return nchw;
}

// Raw YOLO head, not end-to-end. Rows are xywh in the letterbox canvas plus
// one score per class. The yolo26s formula detector (mfd.onnx) at 1280 is [1, 6, 33600]. The detector class index
// is mapped to Box::cls through `cls_map` (-1: class dropped).
static std::vector<Box> DecodeYolo(const float* pred, int rows, int anchors, float scale,
                                   float pad_x, float pad_y, int img_w, int img_h,
                                   const DetectorConfig& cfg) {
  const float conf_thr = cfg.conf;
  const std::vector<int>& cls_map = cfg.cls_map;
  std::vector<Box> raw;
  raw.reserve(64);
  for (int i = 0; i < anchors; ++i) {
    int best = 0;
    float score = pred[(4 + 0) * anchors + i];
    for (int c = 1; c < rows - 4; ++c) {
      const float s = pred[(4 + c) * anchors + i];
      if (s > score) {
        score = s;
        best = c;
      }
    }
    if (score < conf_thr) continue;
    if (cls_map[(size_t)best] < 0) continue;
    const float cx = pred[0 * anchors + i];
    const float cy = pred[1 * anchors + i];
    const float bw = pred[2 * anchors + i];
    const float bh = pred[3 * anchors + i];
    Box b;
    b.x0 = (cx - bw * 0.5f - pad_x) / scale;
    b.y0 = (cy - bh * 0.5f - pad_y) / scale;
    b.x1 = (cx + bw * 0.5f - pad_x) / scale;
    b.y1 = (cy + bh * 0.5f - pad_y) / scale;
    b.x0 = std::clamp(b.x0, 0.f, (float)img_w - 1.f);
    b.y0 = std::clamp(b.y0, 0.f, (float)img_h - 1.f);
    b.x1 = std::clamp(b.x1, 0.f, (float)img_w);
    b.y1 = std::clamp(b.y1, 0.f, (float)img_h);
    if (b.x1 - b.x0 < cfg.min_box_px || b.y1 - b.y0 < cfg.min_box_px) continue;
    b.score = score;
    b.cls = cls_map[(size_t)best];
    raw.push_back(b);
  }
  return NmsPerClass(std::move(raw), cfg.nms, (size_t)cfg.max_boxes);
}

std::vector<Box> NmsPerClass(std::vector<Box> raw, float iou_thr, size_t max_keep) {
  std::sort(raw.begin(), raw.end(),
            [](const Box& a, const Box& b) { return a.score > b.score; });
  std::vector<Box> kept;
  for (const Box& b : raw) {
    bool drop = false;
    for (const Box& k : kept) {
      if (k.cls == b.cls && BoxIou(k, b) > iou_thr) {
        drop = true;
        break;
      }
    }
    if (!drop) kept.push_back(b);
    if (kept.size() >= max_keep) break;
  }
  return kept;
}

namespace {

float RectArea(const Box& b) {
  return std::max(0.f, b.x1 - b.x0) * std::max(0.f, b.y1 - b.y0);
}

float InterArea(const Box& a, const Box& b) {
  const float x0 = std::max(a.x0, b.x0);
  const float y0 = std::max(a.y0, b.y0);
  const float x1 = std::min(a.x1, b.x1);
  const float y1 = std::min(a.y1, b.y1);
  return std::max(0.f, x1 - x0) * std::max(0.f, y1 - y0);
}

}  // namespace

std::vector<Box> DedupeFormulas(std::vector<Box> boxes, float iou_thr, float contain_frac) {
  boxes.erase(std::remove_if(boxes.begin(), boxes.end(),
                             [](const Box& b) { return RectArea(b) <= 0.f; }),
              boxes.end());
  // Stage 1: strict containment (class-agnostic). Keep the larger containing box when it
  // strictly contains a smaller box (even if the smaller box has higher confidence).
  std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
    const float aa = RectArea(a), ab = RectArea(b);
    if (aa != ab) return aa > ab;
    return a.score > b.score;
  });
  std::vector<Box> stage1;
  stage1.reserve(boxes.size());
  for (const Box& b : boxes) {
    const float ab = RectArea(b);
    bool drop = false;
    if (contain_frac > 0.f) {
      for (const Box& k : stage1) {
        const float inter = InterArea(k, b);
        if (inter <= 0.f) continue;
        const float ak = RectArea(k);
        if (inter / ab >= contain_frac && inter / ak < contain_frac) {
          drop = true;
          break;
        }
      }
    }
    if (!drop) stage1.push_back(b);
  }
  // Stage 2: score-ordered NMS across classes (IoU or mutual containment).
  std::sort(stage1.begin(), stage1.end(), [](const Box& a, const Box& b) {
    if (a.score != b.score) return a.score > b.score;
    return RectArea(a) > RectArea(b);
  });
  std::vector<Box> kept;
  kept.reserve(stage1.size());
  for (const Box& b : stage1) {
    const float ab = RectArea(b);
    bool drop = false;
    for (const Box& k : kept) {
      const float inter = InterArea(k, b);
      if (inter <= 0.f) continue;
      const float ak = RectArea(k);
      const bool iou_hit = iou_thr > 0.f && BoxIou(k, b) >= iou_thr;
      const bool contain_hit = contain_frac > 0.f && inter / std::min(ak, ab) >= contain_frac;
      if (iou_hit || contain_hit) {
        drop = true;
        break;
      }
    }
    if (!drop) kept.push_back(b);
  }
  return kept;
}

static int UfFind(std::vector<int>& parent, int x) {
  int root = x;
  while (parent[root] != root) root = parent[root];
  while (parent[x] != x) {
    const int next = parent[x];
    parent[x] = root;
    x = next;
  }
  return root;
}

// PP-OCRv6 det (all values in `cfg`): long side `limit`, sides snapped to `snap`, mean / std
// normalisation, bitmap `thresh`. Components with fewer than `min_component_px` pixels or a mean
// score below `box_thresh` are dropped. Boxes are expanded with the DB `unclip_ratio` so
// ascenders are not shaved off.
std::vector<Box> DetectText(ov::InferRequest& req, const RgbImage& rgb, const TextDetConfig& cfg,
                            double* seconds, float* median_raw_h) {
  const auto t0 = std::chrono::steady_clock::now();
  const int limit = cfg.limit;
  const float ratio = (float)limit / (float)std::max(rgb.w, rgb.h);
  const float snap = (float)cfg.snap;
  const int rw = std::max(cfg.min_side, (int)std::round(rgb.w * ratio / snap) * cfg.snap);
  const int rh = std::max(cfg.min_side, (int)std::round(rgb.h * ratio / snap) * cfg.snap);
  std::vector<uint8_t> resized((size_t)rw * rh * 3);
  ResizeBilinear(rgb.rgb.data(), rgb.w, rgb.h, resized.data(), rw, rh);
  // x / 255 exactly (a multiplication by the float 1/255 would round differently).
  const float div = (float)(1.0 / cfg.scale);
  std::vector<float> nchw((size_t)3 * rh * rw);
  for (int y = 0; y < rh; ++y) {
    for (int x = 0; x < rw; ++x) {
      const uint8_t* p = &resized[((size_t)y * rw + x) * 3];
      const size_t hw = (size_t)y * rw + x;
      for (int c = 0; c < 3; ++c)
        nchw[(size_t)c * rh * rw + hw] = (p[cfg.bgr ? 2 - c : c] / div - cfg.mean[c]) / cfg.stdv[c];
    }
  }
  ov::Tensor in(ov::element::f32, ov::Shape{1, 3, (size_t)rh, (size_t)rw}, nchw.data());
  req.set_input_tensor(in);
  req.infer();
  auto out = req.get_output_tensor();
  const auto sh = out.get_shape();
  if (sh.size() != 4 || sh[1] < 1) Die("unexpected det output rank");
  const int oh = (int)sh[2];
  const int ow = (int)sh[3];
  const float* prob = out.data<const float>();

  std::vector<int> label((size_t)oh * ow, 0);
  std::vector<int> parent(1, 0);
  const int dx[4] = {-1, -1, 0, 1};
  const int dy[4] = {0, -1, -1, -1};
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      if (prob[(size_t)y * ow + x] <= cfg.thresh) continue;
      int neigh[4];
      int nn = 0;
      for (int k = 0; k < 4; ++k) {
        const int nx = x + dx[k];
        const int ny = y + dy[k];
        if (nx < 0 || ny < 0 || nx >= ow) continue;
        const int lab = label[(size_t)ny * ow + nx];
        if (lab) neigh[nn++] = lab;
      }
      int id;
      if (nn == 0) {
        id = (int)parent.size();
        parent.push_back(id);
      } else {
        id = neigh[0];
        for (int k = 1; k < nn; ++k) {
          const int a = UfFind(parent, id);
          const int b = UfFind(parent, neigh[k]);
          if (a != b) parent[b] = a;
          id = a;
        }
      }
      label[(size_t)y * ow + x] = id;
    }
  }

  struct Acc {
    int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
    double sum = 0;
    int n = 0;
  };
  std::vector<Acc> acc(parent.size());
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      const int lab = label[(size_t)y * ow + x];
      if (!lab) continue;
      const int root = UfFind(parent, lab);
      Acc& a = acc[root];
      if (a.n == 0) {
        a.x0 = a.x1 = x;
        a.y0 = a.y1 = y;
      } else {
        a.x0 = std::min(a.x0, x);
        a.y0 = std::min(a.y0, y);
        a.x1 = std::max(a.x1, x);
        a.y1 = std::max(a.y1, y);
      }
      a.sum += prob[(size_t)y * ow + x];
      a.n += 1;
    }
  }

  const float sx = (float)rgb.w / (float)ow;
  const float sy = (float)rgb.h / (float)oh;
  std::vector<Box> boxes;
  std::vector<float> raw_hs;
  std::vector<float> line_hs;
  int candidates = 0;
  for (const Acc& a : acc) {
    if (a.n == 0) continue;
    if (cfg.max_candidates > 0 && ++candidates > cfg.max_candidates) break;
    if (a.n < cfg.min_component_px) continue;
    if (a.sum / a.n < (double)cfg.box_thresh) continue;
    Box b;
    b.x0 = a.x0 * sx;
    b.y0 = a.y0 * sy;
    b.x1 = (a.x1 + 1) * sx;
    b.y1 = (a.y1 + 1) * sy;
    if (b.x1 - b.x0 < cfg.min_box_w || b.y1 - b.y0 < cfg.min_box_h) continue;
    const float bw = b.x1 - b.x0;
    const float bh = b.y1 - b.y0;
    raw_hs.push_back(bh);
    if (bw > cfg.line_aspect * bh || bw > cfg.line_min_w) line_hs.push_back(bh);
    const float grow = cfg.unclip_ratio * bw * bh / (2.f * (bw + bh));
    b.x0 = std::clamp(b.x0 - grow, 0.f, (float)rgb.w - 1.f);
    b.y0 = std::clamp(b.y0 - grow, 0.f, (float)rgb.h - 1.f);
    b.x1 = std::clamp(b.x1 + grow, 0.f, (float)rgb.w);
    b.y1 = std::clamp(b.y1 + grow, 0.f, (float)rgb.h);
    b.score = (float)(a.sum / a.n);
    b.cls = 0;
    boxes.push_back(b);
  }
  if (median_raw_h) {
    auto med = [](std::vector<float> v) -> float {
      if (v.empty()) return 0.f;
      std::sort(v.begin(), v.end());
      const size_t n = v.size();
      return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
    };
    const float med_all = med(raw_hs);
    const float med_line = med(line_hs);
    *median_raw_h = med_line > 0.f ? med_line : med_all;
    if (!raw_hs.empty()) {
      std::sort(raw_hs.begin(), raw_hs.end());
      const size_t n = raw_hs.size();
      const float p90 = raw_hs[(size_t)std::min(n - 1, (size_t)(0.9 * (n - 1)))];
      Log("text raw-h n=" + std::to_string(n) + " line_n=" + std::to_string(line_hs.size()) +
          " med=" + std::to_string(med_all) + " line_med=" + std::to_string(med_line) +
          " p90=" + std::to_string(p90) + " max=" + std::to_string(raw_hs.back()));
    }
  }
  *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return boxes;
}

// Cut formula spans out of text lines that share the same row.
std::vector<Box> SliceText(const std::vector<Box>& text, const std::vector<Box>& formula,
                           const PipelineTuning& pt) {
  std::vector<Box> out;
  for (const Box& tb : text) {
    const float th = std::max(1.f, tb.y1 - tb.y0);
    std::vector<std::pair<float, float>> intervals{{tb.x0, tb.x1}};
    for (const Box& raw : formula) {
      const float fx0 = raw.x0 - pt.slice_formula_pad_px;
      const float fx1 = raw.x1 + pt.slice_formula_pad_px;
      const float overlap = std::max(0.f, std::min(tb.y1, raw.y1) - std::max(tb.y0, raw.y0));
      if (overlap / th < pt.slice_min_overlap) continue;
      std::vector<std::pair<float, float>> next;
      for (const auto& span : intervals) {
        if (fx1 <= span.first || fx0 >= span.second) {
          next.push_back(span);
        } else {
          if (span.first < fx0) next.push_back({span.first, fx0});
          if (fx1 < span.second) next.push_back({fx1, span.second});
        }
      }
      intervals.swap(next);
    }
    for (const auto& span : intervals) {
      if (span.second - span.first < pt.slice_min_span_px) continue;
      Box b = tb;
      b.x0 = span.first;
      b.x1 = span.second;
      b.cls = 0;
      out.push_back(b);
    }
  }
  return out;
}

// Per-channel median of row `idx` (column = false) or column `idx` (column = true).
static void EdgeMedian(const RgbImage& im, bool column, int idx, uint8_t out[3]) {
  const int n = column ? im.h : im.w;
  std::vector<uint8_t> v((size_t)n);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < n; ++i) {
      const int x = column ? idx : i, y = column ? i : idx;
      v[(size_t)i] = im.rgb[((size_t)y * im.w + x) * 3 + c];
    }
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    out[c] = v[(size_t)n / 2];
  }
}

// Pads each side with its background colour; the corners take the top / bottom colour.
static RgbImage PadBorder(const RgbImage& im, const BorderPad& p) {
  uint8_t cl[3], cr[3], ct[3], cb[3];
  EdgeMedian(im, true, 0, cl);
  EdgeMedian(im, true, im.w - 1, cr);
  EdgeMedian(im, false, 0, ct);
  EdgeMedian(im, false, im.h - 1, cb);
  RgbImage out;
  out.w = im.w + p.l + p.r;
  out.h = im.h + p.t + p.b;
  out.rgb.resize((size_t)out.w * out.h * 3);
  auto fill = [](uint8_t* dst, int n, const uint8_t* c) {
    for (int i = 0; i < n; ++i) std::copy(c, c + 3, dst + (size_t)i * 3);
  };
  for (int y = 0; y < out.h; ++y) {
    uint8_t* row = &out.rgb[(size_t)y * out.w * 3];
    const int sy = y - p.t;
    if (sy < 0 || sy >= im.h) {
      fill(row, out.w, sy < 0 ? ct : cb);
      continue;
    }
    fill(row, p.l, cl);
    std::copy_n(&im.rgb[(size_t)sy * im.w * 3], (size_t)im.w * 3, row + (size_t)p.l * 3);
    fill(row + (size_t)(p.l + im.w) * 3, p.r, cr);
  }
  return out;
}

static bool NearPaddedSide(const Box& b, const BorderPad& p, int w, int h) {
  if (b.score >= p.check_below) return false;
  return (p.l > 0 && b.x0 < p.l) || (p.t > 0 && b.y0 < p.t) || (p.r > 0 && b.x1 > w - p.r) ||
         (p.b > 0 && b.y1 > h - p.b);
}

FormulaDet DetectFormulas(ov::InferRequest& req, const RgbImage& rgb, const DetectorConfig& cfg,
                          const BorderPad& pad) {
  if (pad.any() && rgb.w > 0 && rgb.h > 0) {
    FormulaDet out = DetectFormulas(req, rgb, cfg);
    for (const Box& b : out.boxes) out.edge_checked += NearPaddedSide(b, pad, rgb.w, rgb.h);
    if (out.edge_checked == 0) return out;
    FormulaDet bordered = DetectFormulas(req, PadBorder(rgb, pad), cfg);
    out.seconds += bordered.seconds;
    for (Box& q : bordered.boxes) {
      q.x0 -= pad.l;
      q.x1 -= pad.l;
      q.y0 -= pad.t;
      q.y1 -= pad.t;
    }
    std::vector<Box> kept;
    kept.reserve(out.boxes.size());
    for (const Box& b : out.boxes) {
      bool keep = !NearPaddedSide(b, pad, rgb.w, rgb.h);
      for (size_t i = 0; !keep && i < bordered.boxes.size(); ++i) {
        const Box& q = bordered.boxes[i];
        keep = InterArea(b, q) >= 0.5f * std::min(RectArea(b), RectArea(q));
      }
      if (keep)
        kept.push_back(b);
      else
        ++out.edge_dropped;
    }
    out.boxes = std::move(kept);
    return out;
  }
  FormulaDet out;
  const auto t0 = std::chrono::steady_clock::now();
  float scale = 1.f, pad_x = 0.f, pad_y = 0.f;
  const int sz = cfg.imgsz_h;  // square, checked by LoadDetectorConfig
  auto nchw = Letterbox(rgb, sz, cfg.grey_from, cfg.grey_full, &scale, &pad_x, &pad_y);
  ov::Tensor in(ov::element::f32, ov::Shape{1, 3, (size_t)sz, (size_t)sz}, nchw.data());
  req.set_input_tensor(in);
  req.infer();
  auto yout = req.get_output_tensor();
  const auto ysh = yout.get_shape();
  if (ysh.size() != 3 || ysh[1] != 4 + cfg.cls_map.size())
    Die("unexpected mfd output shape: expected [1, " + std::to_string(4 + cfg.cls_map.size()) +
        ", anchors], found rank " + std::to_string(ysh.size()) +
        (ysh.size() > 1 ? ", dim 1 = " + std::to_string(ysh[1]) : std::string()));
  out.boxes = DecodeYolo(yout.data<const float>(), (int)ysh[1], (int)ysh[2], scale, pad_x, pad_y,
                         rgb.w, rgb.h, cfg);
  out.scale = scale;
  out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::vector<Box> DetectFormulasTiled(ov::InferRequest& req, const RgbImage& rgb,
                                            const std::vector<Window>& windows, const DetectorConfig& cfg,
                                            const PipelineTuning& pt, double* seconds,
                                            BorderPad border, int* edge_checked, int* edge_dropped) {
  std::vector<Box> interior, edge;
  double t = 0;
  for (const Window& w : windows) {
    auto crop = CropExact(rgb, w);
    if (crop.w < 2 || crop.h < 2) continue;
    BorderPad pad;
    pad.check_below = border.check_below;
    if (border.l > 0) {
      pad.l = w.x0 <= 0 ? border.l : 0;
      pad.t = w.y0 <= 0 ? border.l : 0;
      pad.r = w.x1 >= rgb.w ? border.l : 0;
      pad.b = w.y1 >= rgb.h ? border.l : 0;
    }
    auto det = DetectFormulas(req, crop, cfg, pad);
    t += det.seconds;
    if (edge_checked) *edge_checked += det.edge_checked;
    if (edge_dropped) *edge_dropped += det.edge_dropped;
    OffsetBoxes(det.boxes, w.x0, w.y0);
    const float thr = pt.edge_margin_formula_px / std::max(det.scale, 1e-6f);
    for (const Box& b : det.boxes) {
      if (NearInnerEdge(b, w, rgb.w, rgb.h, thr))
        edge.push_back(b);
      else
        interior.push_back(b);
    }
  }
  if (seconds) *seconds = t;
  return MergeTiled(std::move(interior), std::move(edge), cfg.nms, pt);
}

std::vector<Box> DetectTextTiled(ov::InferRequest& req, const RgbImage& rgb,
                                 const std::vector<Window>& windows, const TextDetConfig& cfg,
                                 const PipelineTuning& pt, double* seconds) {
  std::vector<Box> interior, edge;
  double t = 0;
  for (const Window& w : windows) {
    auto crop = CropExact(rgb, w);
    if (crop.w < 2 || crop.h < 2) continue;
    double dt = 0;
    auto boxes = DetectText(req, crop, cfg, &dt);
    t += dt;
    OffsetBoxes(boxes, w.x0, w.y0);
    const float thr = pt.edge_margin_text_px;
    for (const Box& b : boxes) {
      if (NearInnerEdge(b, w, rgb.w, rgb.h, thr))
        edge.push_back(b);
      else
        interior.push_back(b);
    }
  }
  if (seconds) *seconds = t;
  return MergeTiled(std::move(interior), std::move(edge), pt.text_merge_nms_iou, pt);
}

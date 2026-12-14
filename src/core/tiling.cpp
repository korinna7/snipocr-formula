// Tile windows over wide snips and merging of boxes found in neighbouring tiles.

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include "tiling.h"
#include "detect.h"
#include "image.h"

static float BoxArea(const Box& b) {
  return std::max(0.f, b.x1 - b.x0) * std::max(0.f, b.y1 - b.y0);
}

static float VertIou(const Box& a, const Box& b) {
  const float y0 = std::max(a.y0, b.y0);
  const float y1 = std::min(a.y1, b.y1);
  const float inter = std::max(0.f, y1 - y0);
  const float ua = std::max(0.f, a.y1 - a.y0);
  const float ub = std::max(0.f, b.y1 - b.y0);
  const float u = ua + ub - inter;
  return u > 0.f ? inter / u : 0.f;
}

static Box UnionBox(const Box& a, const Box& b) {
  Box u;
  u.x0 = std::min(a.x0, b.x0);
  u.y0 = std::min(a.y0, b.y0);
  u.x1 = std::max(a.x1, b.x1);
  u.y1 = std::max(a.y1, b.y1);
  u.score = std::max(a.score, b.score);
  u.cls = a.cls;
  return u;
}

float MedianHeight(const std::vector<Box>& boxes) {
  if (boxes.empty()) return 0.f;
  std::vector<float> hs;
  hs.reserve(boxes.size());
  for (const Box& b : boxes) hs.push_back(std::max(0.f, b.y1 - b.y0));
  std::sort(hs.begin(), hs.end());
  const size_t n = hs.size();
  if (n % 2) return hs[n / 2];
  return 0.5f * (hs[n / 2 - 1] + hs[n / 2]);
}

static std::vector<int> AxisStarts(int length, int W, double step_ratio) {
  if (length <= W) return {0};
  const int step = std::max(1, (int)(W * step_ratio));
  std::vector<int> s;
  for (int x = 0; x + W < length; x += step) s.push_back(x);
  const int last = length - W;
  if (s.empty() || s.back() != last) s.push_back(last);
  return s;
}

std::vector<Window> MakeWindows(int img_w, int img_h, int W, double step_ratio) {
  const auto xs = AxisStarts(img_w, W, step_ratio);
  const auto ys = AxisStarts(img_h, W, step_ratio);
  std::vector<Window> out;
  out.reserve(xs.size() * ys.size());
  for (int y : ys) {
    for (int x : xs) {
      Window w;
      w.x0 = x;
      w.y0 = y;
      w.x1 = std::min(x + W, img_w);
      w.y1 = std::min(y + W, img_h);
      out.push_back(w);
    }
  }
  return out;
}

RgbImage CropExact(const RgbImage& im, const Window& w) {
  const int x0 = std::clamp(w.x0, 0, im.w);
  const int y0 = std::clamp(w.y0, 0, im.h);
  const int x1 = std::clamp(w.x1, x0, im.w);
  const int y1 = std::clamp(w.y1, y0, im.h);
  RgbImage out;
  out.w = x1 - x0;
  out.h = y1 - y0;
  if (out.w <= 0 || out.h <= 0) return out;
  out.rgb.resize((size_t)out.w * out.h * 3);
  for (int y = 0; y < out.h; ++y)
    std::memcpy(&out.rgb[(size_t)y * out.w * 3],
                &im.rgb[((size_t)(y0 + y) * im.w + x0) * 3], (size_t)out.w * 3);
  return out;
}

void OffsetBoxes(std::vector<Box>& boxes, int dx, int dy) {
  for (Box& b : boxes) {
    b.x0 += (float)dx;
    b.y0 += (float)dy;
    b.x1 += (float)dx;
    b.y1 += (float)dy;
  }
}

bool NearInnerEdge(const Box& b, const Window& w, int img_w, int img_h, float thr) {
  if (w.x0 > 0 && (b.x0 - (float)w.x0) <= thr) return true;
  if (w.x1 < img_w && ((float)w.x1 - b.x1) <= thr) return true;
  if (w.y0 > 0 && (b.y0 - (float)w.y0) <= thr) return true;
  if (w.y1 < img_h && ((float)w.y1 - b.y1) <= thr) return true;
  return false;
}

static std::vector<Box> DropContained(std::vector<Box> boxes, float frac) {
  std::sort(boxes.begin(), boxes.end(),
            [](const Box& a, const Box& b) { return BoxArea(a) > BoxArea(b); });
  std::vector<Box> kept;
  for (const Box& b : boxes) {
    const float area = BoxArea(b);
    if (area <= 0.f) continue;
    bool drop = false;
    for (const Box& k : kept) {
      if (k.cls != b.cls) continue;
      const float x0 = std::max(k.x0, b.x0);
      const float y0 = std::max(k.y0, b.y0);
      const float x1 = std::min(k.x1, b.x1);
      const float y1 = std::min(k.y1, b.y1);
      const float inter = std::max(0.f, x1 - x0) * std::max(0.f, y1 - y0);
      if (inter / area > frac) {
        drop = true;
        break;
      }
    }
    if (!drop) kept.push_back(b);
  }
  return kept;
}

static bool SeamJoinable(const Box& a, const Box& b, float max_gap, float min_vert_iou) {
  if (a.cls != b.cls) return false;
  if (VertIou(a, b) <= min_vert_iou) return false;
  const float gap = std::max(a.x0, b.x0) - std::min(a.x1, b.x1);
  return gap <= max_gap;
}

// Interior boxes: per-class NMS + containment. Edge fragments (within the edge margin of an
// inner window edge) are clustered by class + vertical IoU and unioned so a
// formula cut by a seam — including one wider than the overlap — is rejoined.
// A joined box that overlaps a kept box expands that kept box instead of being
// dropped, which is what recovers a display equation wider than one window.
std::vector<Box> MergeTiled(std::vector<Box> interior, std::vector<Box> edge,
                                   float nms_iou, const PipelineTuning& pt) {
  const size_t max_keep = (size_t)pt.merge_max_boxes;
  interior = NmsPerClass(std::move(interior), nms_iou, max_keep);
  interior = DropContained(std::move(interior), pt.merge_contain_frac);

  const int n = (int)edge.size();
  std::vector<int> parent(n);
  for (int i = 0; i < n; ++i) parent[i] = i;
  auto find = [&](int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (!SeamJoinable(edge[i], edge[j], pt.seam_gap_px, pt.seam_vert_iou)) continue;
      const int ra = find(i), rb = find(j);
      if (ra != rb) parent[rb] = ra;
    }
  }
  std::vector<Box> joined;
  std::vector<char> seen(n, 0);
  for (int i = 0; i < n; ++i) {
    if (seen[i]) continue;
    const int root = find(i);
    Box u = edge[i];
    for (int j = 0; j < n; ++j) {
      if (find(j) != root) continue;
      seen[j] = 1;
      u = UnionBox(u, edge[j]);
    }
    joined.push_back(u);
  }

  for (const Box& u : joined) {
    // Join the kept box with the largest IoU. The gap test is only for the
    // set-aside fragments among themselves, so two neighbouring formulas a few px
    // apart stay separate.
    int hit = -1;
    float best_iou = 0.f;
    for (int i = 0; i < (int)interior.size(); ++i) {
      if (interior[i].cls != u.cls) continue;
      const float v = BoxIou(interior[i], u);
      if (v > best_iou) {
        best_iou = v;
        hit = i;
      }
    }
    if (hit >= 0) {
      interior[hit] = UnionBox(interior[hit], u);
    } else {
      bool overlap = false;
      for (const Box& k : interior) {
        if (k.cls == u.cls && BoxIou(k, u) > 0.f) {
          overlap = true;
          break;
        }
      }
      if (!overlap) interior.push_back(u);
    }
  }
  interior = NmsPerClass(std::move(interior), nms_iou, max_keep);
  interior = DropContained(std::move(interior), pt.merge_contain_frac);
  return interior;
}

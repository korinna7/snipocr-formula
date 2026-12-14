// Box type, YOLO formula detector and PP-OCR text detector (single image and tiled), NMS and letterbox.
#pragma once

#include <vector>
#include <openvino/openvino.hpp>
#include "image.h"
#include "model_config.h"
#include "tuning.h"

struct Box {
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  float score = 0;
  int cls = 0;  // 0 text_line, 1 inline_formula, 2 isolated_formula
};

float BoxIou(const Box& a, const Box& b);
std::vector<Box> NmsPerClass(std::vector<Box> raw, float iou_thr, size_t max_keep);
// Class-agnostic formula dedupe: drops boxes strictly contained in a larger formula box, then
// runs score-ordered NMS on remaining overlapping boxes across classes.
std::vector<Box> DedupeFormulas(std::vector<Box> boxes, float iou_thr, float contain_frac);
// PP-OCR text detector: resize, normalisation and DB postprocess settings come from `cfg`.
std::vector<Box> DetectText(ov::InferRequest& req, const RgbImage& rgb, const TextDetConfig& cfg,
                            double* seconds, float* median_raw_h = nullptr);
// Cuts the formula boxes out of the text lines on the same row (slice_* values of `pt`).
std::vector<Box> SliceText(const std::vector<Box>& text, const std::vector<Box>& formula,
                           const PipelineTuning& pt);

struct Window {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

struct FormulaDet {
  std::vector<Box> boxes;
  float scale = 1.f;
  double seconds = 0;
  int edge_checked = 0;  // boxes near a padded side that the bordered run had to confirm
  int edge_dropped = 0;  // ... of which it found no overlapping box
};

// Background border (px per side) for the edge check of the formula detector: a glyph that
// touches the snip edge is often read as a formula.
struct BorderPad {
  int l = 0, t = 0, r = 0, b = 0;
  float check_below = 1.f;  // only boxes scoring below this are checked
  bool any() const { return l > 0 || t > 0 || r > 0 || b > 0; }
};

// Formula detector: letterbox size, thresholds and class map come from `cfg` (LoadDetectorConfig).
// Edge check with `pad`: when a box scoring below `pad.check_below` lies within the pad width of a
// padded side, the detector runs a second time on the image padded with each side's background
// colour (median of its outermost row / column), and such a box is kept only if that run finds an
// overlapping box. Other boxes come from the first run unchanged (the border shrinks the letterbox
// scale, which flips borderline boxes).
FormulaDet DetectFormulas(ov::InferRequest& req, const RgbImage& rgb, const DetectorConfig& cfg,
                          const BorderPad& pad = {});
// Tiled detection: per-window detection, then MergeTiled (tiling / merge values of `pt`).
// The edge check uses `border.l` px (and `border.check_below`) on the window sides that lie on the
// snip border, not on inner edges.
std::vector<Box> DetectFormulasTiled(ov::InferRequest& req, const RgbImage& rgb,
                                     const std::vector<Window>& windows, const DetectorConfig& cfg,
                                     const PipelineTuning& pt, double* seconds, BorderPad border = {},
                                     int* edge_checked = nullptr, int* edge_dropped = nullptr);
std::vector<Box> DetectTextTiled(ov::InferRequest& req, const RgbImage& rgb,
                                 const std::vector<Window>& windows, const TextDetConfig& cfg,
                                 const PipelineTuning& pt, double* seconds);

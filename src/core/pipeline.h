// Span and PipelineResult plus the two-stage detect-then-recognise pipeline and reading-order assembly.
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>
#include "args.h"
#include "detect.h"
#include "image.h"

struct PlusM;

struct Span {
  Box box;
  std::string kind;  // "text" | "formula"
  std::string cls;   // "inline" | "isolated" | empty (JSON null)
  std::string text;
  std::vector<std::array<float, 2>> chars;  // text: [x0, x1] per code point of `text`
  std::string latex;
  bool has_probe = false;  // inline formula box that went through the text recogniser
  std::string rec_text;
  float rec_score = 0.f;
  bool demoted = false;    // FP gate turned this inline formula box into a text span
  int block = -1;
  int line = -1;
  int order = -1;
  std::string rendered;
  bool attach_prev = false;
};

struct PipelineResult {
  int width = 0, height = 0;
  bool tiled = false;
  float text_height = 0;
  float letterbox_scale = 1;
  float window_size = 0;
  std::vector<Window> windows;
  std::vector<Box> formulas;
  std::vector<Box> text;
  std::vector<Span> spans;
  std::string markdown;
};

extern std::function<void(const PipelineResult&)> g_on_text;
struct Piece {
  Box box;
  std::string text;
  int span = -1;
};
struct LayoutSpan {
  int span = -1;
  int block = 0;
  int line = 0;
  int order = 0;
  std::string rendered;
  bool attach_prev = false;
};
// Groups pieces into reading-order lines, splits side-by-side column bands, cleans inline edge
// punctuation and wraps LaTeX.
std::string Assemble(std::vector<Piece> pieces, const PipelineTuning& pt,
                     std::vector<LayoutSpan>* layout_out = nullptr);
// Drop text characters whose CharRanges x-centre falls inside an active formula box on the same
// line (vertical overlap >= 50 % of the text span height).
void DropCharsUnderFormulas(Span& span, const std::vector<Box>& formulas);
PipelineResult RunTwoStage(ov::InferRequest& req_mfd, ov::InferRequest& req_det,
                           ov::InferRequest* req_rec, PlusM* pm, const RgbImage& rgb,
                           const Args& a, const std::vector<std::string>* keys,
                           const DetectorConfig& mfd, const TextDetConfig& det_cfg,
                           const TextRecConfig& rec_cfg);

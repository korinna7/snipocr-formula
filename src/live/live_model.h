// Live Text selection model. Platform-neutral so it can be tested on
// Linux (src/tests/live_model_test.cpp); snipocr-live.exe draws and handles input on top of it.
//
// All coordinates are image pixels of the snipocr --json result.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace live {

struct Span {
  bool formula = false;
  bool isolated = false;  // formula class "isolated"
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  std::string text;   // text spans
  std::string latex;  // formula spans
  std::vector<std::array<float, 2>> chars;  // text: [x0, x1] per code point
  int block = -1;
  int line = -1;
  int order = -1;
  std::string rendered;
  bool attach_prev = false;
};

struct Result {
  int w = 0, h = 0;
  std::vector<Span> spans;  // only spans with content (text or LaTeX)
};

// Parse snipocr --json output. Spans without text / LaTeX are dropped (as in the markdown).
bool ParseResult(const std::string& json, Result& r);

// One selectable unit: a code point of a text span, or a whole formula.
struct Unit {
  int span = 0;
  int line = 0;
  size_t b0 = 0, b1 = 0;  // byte range in the span text (text units)
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  bool formula = false;
};

struct Line {
  std::vector<int> spans;  // span indices, left to right
  int block = 0;
  int u0 = 0, u1 = 0;      // unit range [u0, u1)
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  bool alone_display = false;  // the line is one isolated formula (markdown $$ block)
};

// Reading order = the copy-all order of snipocr's markdown (Assemble): uses the CLI's block,
// line, order, rendered and attach fields when present in --json (legacy fallback clusters lines
// when absent).
struct Layout {
  std::vector<Unit> units;
  std::vector<Line> lines;
};

Layout BuildLayout(const Result& r);

// Caret position (0..units.size()) for a point. `formula` (optional) gets the formula unit under
// the point, or -1: formulas are atomic, a selection touching one includes all of it.
int CaretAt(const Layout& l, float x, float y, int* formula = nullptr);

// Selected unit range [u0, u1) for a drag from `a` to `b`.
struct Range {
  int u0 = 0, u1 = 0;
  bool empty() const { return u1 <= u0; }
};
Range SelectionFor(const Layout& l, float ax, float ay, float bx, float by);

// Text for units [u0, u1), formatted like snipocr's markdown: uses each formula's CLI `rendered`
// chunk and text spans' `attach` flag when present, otherwise WrapLatex / space join.
std::string CopyText(const Result& r, const Layout& l, Range sel);
inline std::string CopyAll(const Result& r, const Layout& l) {
  return CopyText(r, l, Range{0, (int)l.units.size()});
}

// Highlight rectangles (one per line) for a selection.
struct Rect {
  float x0, y0, x1, y1;
};
std::vector<Rect> HighlightRects(const Layout& l, Range sel);

}  // namespace live

// Span and PipelineResult plus the two-stage detect-then-recognise pipeline and reading-order assembly.

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>

#include "pipeline.h"
#include "args.h"
#include "detect.h"
#include "formula_rec.h"
#include "image.h"
#include "latex.h"
#include "output.h"
#include "text_rec.h"
#include "tiling.h"
#include "util.h"

static std::string WrapLatex(const std::string& latex, bool isolated, bool alone) {
  std::string s = latex;
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  if (s.empty()) return s;
  if (alone && isolated) return "$$\n" + s + "\n$$";
  if (s.size() >= 2 && s.front() == '$') return s;
  return "$" + s + "$";
}

static bool IsSentencePunct(char c) {
  return c == ',' || c == '.' || c == ';' || c == ':' || c == '!' || c == '?';
}

static bool StartsWithSentencePunct(const std::string& s) {
  size_t start = 0;
  while (start < s.size() && s[start] == ' ') ++start;
  return start < s.size() && IsSentencePunct(s[start]);
}

namespace {

struct Line {
  std::vector<Piece> pieces;
  float y0 = 0.f;
  float y1 = 0.f;
};

std::vector<Line> ClusterLines(std::vector<Piece> pieces, float line_overlap) {
  auto piece_key = [](const Piece& p) {
    const float yc = (p.box.y0 + p.box.y1) * 0.5f;
    return std::make_tuple(yc, p.box.x0, p.box.y0, p.box.x1);
  };
  std::sort(pieces.begin(), pieces.end(), [&](const Piece& a, const Piece& b) {
    return piece_key(a) < piece_key(b);
  });
  std::vector<Line> lines;
  for (const Piece& p : pieces) {
    const float py0 = p.box.y0, py1 = p.box.y1;
    const float ph = std::max(1.f, py1 - py0);
    const float pyc = 0.5f * (py0 + py1);
    int best_li = -1;
    float best_inter = -1.f;
    float best_ratio = -1.f;
    float best_dist = 0.f;
    for (int li = 0; li < (int)lines.size(); ++li) {
      const Line& ln = lines[(size_t)li];
      const float inter = std::max(0.f, std::min(py1, ln.y1) - std::max(py0, ln.y0));
      const float minh = std::max(1.f, std::min(ph, ln.y1 - ln.y0));
      if (inter < line_overlap * minh) continue;
      const float ratio = inter / minh;
      const float dist = std::fabs(pyc - 0.5f * (ln.y0 + ln.y1));
      const bool better =
          best_li < 0 || inter > best_inter ||
          (inter == best_inter &&
           (ratio > best_ratio || (ratio == best_ratio && dist < best_dist)));
      if (better) {
        best_li = li;
        best_inter = inter;
        best_ratio = ratio;
        best_dist = dist;
      }
    }
    if (best_li >= 0) {
      Line& ln = lines[(size_t)best_li];
      ln.pieces.push_back(p);
      ln.y0 = std::min(ln.y0, py0);
      ln.y1 = std::max(ln.y1, py1);
    } else {
      lines.push_back({{p}, py0, py1});
    }
  }
  for (Line& ln : lines) {
    std::sort(ln.pieces.begin(), ln.pieces.end(), [](const Piece& a, const Piece& b) {
      return std::make_tuple(a.box.x0, a.box.y0, a.box.x1) <
             std::make_tuple(b.box.x0, b.box.y0, b.box.x1);
    });
  }
  std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) {
    const float ayc = 0.5f * (a.y0 + a.y1);
    const float byc = 0.5f * (b.y0 + b.y1);
    return std::make_tuple(ayc, a.y0, a.pieces.front().box.x0) <
           std::make_tuple(byc, b.y0, b.pieces.front().box.x0);
  });
  return lines;
}

float MedianFloat(std::vector<float> v) {
  if (v.empty()) return 0.f;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n % 2 == 0) ? 0.5f * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
}

// Horizontal intervals [g0, g1] of width >= min_gutter uncovered by any piece in lines[a..b).
std::vector<std::pair<float, float>> FindGutters(const std::vector<Line>& lines, size_t a, size_t b,
                                                 float min_gutter) {
  std::vector<std::pair<float, float>> ivs;
  for (size_t k = a; k < b; ++k)
    for (const Piece& p : lines[k].pieces) ivs.emplace_back(p.box.x0, p.box.x1);
  if (ivs.empty()) return {};
  std::sort(ivs.begin(), ivs.end());
  std::vector<std::pair<float, float>> merged;
  merged.push_back(ivs[0]);
  for (size_t k = 1; k < ivs.size(); ++k) {
    if (ivs[k].first <= merged.back().second)
      merged.back().second = std::max(merged.back().second, ivs[k].second);
    else
      merged.push_back(ivs[k]);
  }
  std::vector<std::pair<float, float>> gutters;
  for (size_t k = 0; k + 1 < merged.size(); ++k) {
    const float gap = merged[k + 1].first - merged[k].second;
    if (gap >= min_gutter) gutters.emplace_back(merged[k].second, merged[k + 1].first);
  }
  return gutters;
}

int ColOf(float x0, float x1, const std::vector<float>& cuts) {
  const float xc = 0.5f * (x0 + x1);
  int c = 0;
  for (float cut : cuts)
    if (xc >= cut) ++c;
  return c;
}

struct Block {
  std::vector<Line> lines;
};

// Fraction of the pieces in `a` that have a piece in `b` at the same height (centres within a quarter
// of the smaller height).
float RowAlignedFrac(const std::vector<Line>& a, const std::vector<Line>& b) {
  size_t n = 0, hit = 0;
  for (const Line& la : a)
    for (const Piece& p : la.pieces) {
      ++n;
      const float pyc = 0.5f * (p.box.y0 + p.box.y1);
      const float ph = p.box.y1 - p.box.y0;
      bool found = false;
      for (size_t k = 0; !found && k < b.size(); ++k)
        for (const Piece& q : b[k].pieces) {
          const float tol = 0.25f * std::min(ph, q.box.y1 - q.box.y0);
          if (std::fabs(pyc - 0.5f * (q.box.y0 + q.box.y1)) <= tol) {
            found = true;
            break;
          }
        }
      hit += found;
    }
  return n ? (float)hit / (float)n : 0.f;
}

// Table guard: accept only when <= max_cols columns, each active on >= 2 lines with median width
// >= min_col_w, and no column hides a multi-line sub-table (sub-gutter across min_lines rows) while
// the rows line up across the gutters (a table's rows run across all its columns; side-by-side
// panels have their own line pitch: column_table_align). Inside an already split block
// (`nested`), only such independent panels are split: aligned rows there were a toolbar or a table.
bool SplitColumnBand(const std::vector<Line>& lines, size_t a, size_t b,
                     const std::vector<std::pair<float, float>>& gutters, const PipelineTuning& pt,
                     float min_gutter, float min_col_w, bool nested, std::vector<Block>& out_cols) {
  const int ncols = (int)gutters.size() + 1;
  if (ncols < 2 || ncols > pt.column_max_cols) return false;
  std::vector<float> cuts;
  cuts.reserve(gutters.size());
  for (const auto& g : gutters) cuts.push_back(0.5f * (g.first + g.second));

  std::vector<std::vector<Line>> col_lines((size_t)ncols);
  std::vector<std::vector<float>> col_widths((size_t)ncols);
  for (size_t k = a; k < b; ++k) {
    std::vector<std::vector<Piece>> by_c((size_t)ncols);
    for (const Piece& p : lines[k].pieces)
      by_c[(size_t)ColOf(p.box.x0, p.box.x1, cuts)].push_back(p);
    for (int c = 0; c < ncols; ++c) {
      if (by_c[(size_t)c].empty()) continue;
      float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
      for (const Piece& p : by_c[(size_t)c]) {
        x0 = std::min(x0, p.box.x0);
        y0 = std::min(y0, p.box.y0);
        x1 = std::max(x1, p.box.x1);
        y1 = std::max(y1, p.box.y1);
      }
      col_widths[(size_t)c].push_back(x1 - x0);
      col_lines[(size_t)c].push_back(Line{std::move(by_c[(size_t)c]), y0, y1});
    }
  }

  for (int c = 0; c < ncols; ++c) {
    if ((int)col_lines[(size_t)c].size() < 2) return false;
    if (MedianFloat(col_widths[(size_t)c]) < min_col_w) return false;
  }

  bool rows_aligned = false;
  for (int c = 0; c + 1 < ncols && !rows_aligned; ++c) {
    const float f = std::max(RowAlignedFrac(col_lines[(size_t)c], col_lines[(size_t)c + 1]),
                             RowAlignedFrac(col_lines[(size_t)c + 1], col_lines[(size_t)c]));
    rows_aligned = f >= pt.column_table_align;
  }
  if (nested && rows_aligned) return false;
  const size_t min_ln = (size_t)std::max(2, pt.column_min_lines);
  for (int c = 0; c < ncols && rows_aligned; ++c) {
    const auto& cl = col_lines[(size_t)c];
    if (cl.size() < min_ln) continue;
    for (size_t k = 0; k + min_ln <= cl.size(); ++k) {
      const auto sg = FindGutters(cl, k, k + min_ln, min_gutter);
      if (sg.empty()) continue;
      std::vector<float> scuts;
      scuts.reserve(sg.size());
      for (const auto& g : sg) scuts.push_back(0.5f * (g.first + g.second));
      std::vector<int> cnts(scuts.size() + 1, 0);
      for (size_t m = k; m < k + min_ln; ++m) {
        std::vector<bool> seen(scuts.size() + 1, false);
        for (const Piece& p : cl[m].pieces)
          seen[(size_t)ColOf(p.box.x0, p.box.x1, scuts)] = true;
        for (size_t sc = 0; sc < seen.size(); ++sc)
          if (seen[sc]) ++cnts[sc];
      }
      int active_sub = 0;
      for (int cnt : cnts)
        if (cnt >= (int)min_ln) ++active_sub;
      if (active_sub >= 2) return false;
    }
  }

  out_cols.clear();
  for (int c = 0; c < ncols; ++c) {
    std::vector<Piece> col_pieces;
    for (Line& ln : col_lines[(size_t)c])
      for (Piece& p : ln.pieces) col_pieces.push_back(std::move(p));
    // Re-cluster inside each column so a tall display formula on one side cannot keep stacked
    // prose lines on the other side merged together.
    auto reclustered = ClusterLines(std::move(col_pieces), pt.line_overlap);
    if (!reclustered.empty()) out_cols.push_back(Block{std::move(reclustered)});
  }
  return !out_cols.empty();
}

void ApplyLayout(PipelineResult& r, const std::vector<LayoutSpan>& layout) {
  for (Span& s : r.spans) {
    s.block = -1;
    s.line = -1;
    s.order = -1;
    s.rendered.clear();
    s.attach_prev = false;
  }
  for (const LayoutSpan& ls : layout) {
    if (ls.span < 0 || (size_t)ls.span >= r.spans.size()) continue;
    Span& s = r.spans[(size_t)ls.span];
    s.block = ls.block;
    s.line = ls.line;
    s.order = ls.order;
    s.rendered = ls.rendered;
    s.attach_prev = ls.attach_prev;
  }
}

// Splits `lines` into column blocks (light XY-cut, see SplitColumnBand) and appends them to `blocks`
// in reading order. Each accepted column is laid out again (up to column_max_depth levels): a column
// can hold its own columns (a panel with a list and a note beside it), while a table inside it
// stays in row order.
void LayoutBlocks(std::vector<Line> lines, const PipelineTuning& pt, int depth,
                  std::vector<Block>& blocks) {
  if (!pt.column_split || (int)lines.size() < pt.column_min_lines || depth >= pt.column_max_depth) {
    if (!lines.empty()) blocks.push_back(Block{std::move(lines)});
    return;
  }
  std::vector<float> hs;
  hs.reserve(lines.size());
  for (const Line& ln : lines) hs.push_back(std::max(1.f, ln.y1 - ln.y0));
  const float med_h = MedianFloat(std::move(hs));
  const float min_gutter = pt.column_gutter_ratio * med_h;
  const float min_col_w = pt.column_min_width_ratio * med_h;

  bool last_was_unsplit = false;
  auto push_unsplit = [&](Line&& ln) {
    if (!last_was_unsplit || blocks.empty()) {
      blocks.emplace_back();
      last_was_unsplit = true;
    }
    blocks.back().lines.push_back(std::move(ln));
  };

  size_t i = 0;
  while (i < lines.size()) {
    if (FindGutters(lines, i, i + 1, min_gutter).empty()) {
      push_unsplit(std::move(lines[i++]));
      continue;
    }
    size_t j = i + 1;
    while (j < lines.size() && !FindGutters(lines, i, j + 1, min_gutter).empty()) ++j;
    if ((int)(j - i) < pt.column_min_lines) {
      push_unsplit(std::move(lines[i++]));
      continue;
    }
    const auto gutters = FindGutters(lines, i, j, min_gutter);
    std::vector<Block> cols;
    if (!SplitColumnBand(lines, i, j, gutters, pt, min_gutter, min_col_w, depth > 0, cols)) {
      push_unsplit(std::move(lines[i++]));
      continue;
    }
    for (Block& b : cols) LayoutBlocks(std::move(b.lines), pt, depth + 1, blocks);
    last_was_unsplit = false;
    i = j;
  }
}

}  // namespace

std::string Assemble(std::vector<Piece> pieces, const PipelineTuning& pt,
                     std::vector<LayoutSpan>* layout_out) {
  if (layout_out) layout_out->clear();
  std::vector<Block> blocks;
  LayoutBlocks(ClusterLines(std::move(pieces), pt.line_overlap), pt, 0, blocks);

  std::string out;
  int global_line = 0;
  for (size_t bi = 0; bi < blocks.size(); ++bi) {
    for (const Line& ln : blocks[bi].lines) {
      const auto& line = ln.pieces;
      const bool alone = line.size() == 1 && line[0].box.cls == 2;
      std::string line_out;
      std::vector<LayoutSpan> line_spans;
      for (size_t i = 0; i < line.size(); ++i) {
        std::string core, trail;
        if (line[i].box.cls == 1) {
          const InlinePunct sp = SplitInlineEdgePunct(line[i].text);
          core = WrapLatex(sp.body, false, false);
          trail = sp.trailing;
        } else if (line[i].box.cls == 2) {
          core = WrapLatex(line[i].text, true, alone);
        } else {
          core = line[i].text;
        }
        if (core.empty()) continue;
        std::string chunk = core;
        if (!trail.empty()) {
          // Text recognition reads punctuation better than plus-M: when the next text piece starts
          // with any sentence punctuation, it wins (`$Z,$` + `. Just` -> `$Z$. Just`).
          const bool dup_next = i + 1 < line.size() && line[i + 1].box.cls == 0 &&
                                StartsWithSentencePunct(line[i + 1].text);
          if (!dup_next) chunk += trail;
        }
        // Leading punctuation inside an inline box is dropped: on the real snips it was a misread
        // part of the previous word (`are $:E=mc^2$`); real punctuation stays in the text piece.
        bool attach_prev = false;
        if (!line_out.empty() && !alone) {
          attach_prev =
              line_out.back() == '$' && line[i].box.cls == 0 && IsSentencePunct(core[0]);
          if (!attach_prev) line_out += " ";
        }
        line_out += chunk;
        line_spans.push_back(
            {line[i].span, (int)bi, global_line, (int)line_spans.size(), chunk, attach_prev});
      }
      if (line_out.empty()) continue;
      if (!out.empty()) out += "\n";
      out += line_out;
      if (layout_out) {
        for (LayoutSpan& ls : line_spans) layout_out->push_back(std::move(ls));
      }
      ++global_line;
    }
  }
  return out;
}

// Live worker: called once the text pass is done (text spans complete, formula spans still
// without LaTeX), before plus-M runs, so the overlay can make the text selectable early.
std::function<void(const PipelineResult&)> g_on_text;

static std::vector<std::pair<size_t, size_t>> Utf8ByteRanges(const std::string& s) {
  std::vector<std::pair<size_t, size_t>> cps;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    size_t n = 1;
    if (c < 0x80) n = 1;
    else if ((c >> 5) == 0x6) n = 2;
    else if ((c >> 4) == 0xE) n = 3;
    else if ((c >> 3) == 0x1E) n = 4;
    n = std::min(n, s.size() - i);
    cps.push_back({i, i + n});
    i += n;
  }
  return cps;
}

void DropCharsUnderFormulas(Span& span, const std::vector<Box>& formulas) {
  if (span.kind != "text" || span.text.empty() || formulas.empty()) return;
  const auto cps = Utf8ByteRanges(span.text);
  if (span.chars.size() != cps.size()) return;
  const float th = std::max(1.f, span.box.y1 - span.box.y0);
  std::vector<const Box*> line_formulas;
  for (const Box& fb : formulas) {
    if (fb.x1 < span.box.x0 || fb.x0 > span.box.x1) continue;
    const float vov = std::max(0.f, std::min(span.box.y1, fb.y1) - std::max(span.box.y0, fb.y0));
    if (vov >= 0.5f * th) line_formulas.push_back(&fb);
  }
  if (line_formulas.empty()) return;

  std::vector<size_t> keep;
  keep.reserve(cps.size());
  for (size_t k = 0; k < cps.size(); ++k) {
    const float cx = 0.5f * (span.chars[k][0] + span.chars[k][1]);
    bool covered = false;
    for (const Box* fb : line_formulas) {
      if (cx >= fb->x0 && cx <= fb->x1) {
        covered = true;
        break;
      }
    }
    if (!covered) keep.push_back(k);
  }
  if (keep.size() == cps.size()) return;

  // Trim leading/trailing ASCII spaces stranded after dropping edge characters.
  size_t lo = 0, hi = keep.size();
  auto is_space = [&](size_t idx) {
    const auto [b0, b1] = cps[keep[idx]];
    return b1 - b0 == 1 && span.text[b0] == ' ';
  };
  while (lo < hi && is_space(lo)) ++lo;
  while (hi > lo && is_space(hi - 1)) --hi;

  std::string new_text;
  std::vector<std::array<float, 2>> new_chars;
  new_chars.reserve(hi - lo);
  for (size_t i = lo; i < hi; ++i) {
    const size_t k = keep[i];
    const auto [b0, b1] = cps[k];
    new_text.append(span.text, b0, b1 - b0);
    new_chars.push_back(span.chars[k]);
  }
  span.text = std::move(new_text);
  span.chars = std::move(new_chars);
  if (!span.chars.empty()) {
    span.box.x0 = span.chars.front()[0];
    span.box.x1 = span.chars.back()[1];
  }
}

// --- Formula crop clipping and bracket reconciliation (inline quality R3) -------------------
// The plus-M crop is the box widened by crop_pad_frac of its width per side; on wide boxes that
// reached into the neighbouring words of the line, and plus-M read them into the LaTeX
// (")is provable ... hc"). The crop now stops at the nearest letter or digit of a text span on
// the same line (and at neighbouring formula boxes); brackets and punctuation stay visible, and
// brackets are then reconciled with the text by the LaTeX's bracket balance.

// True for a code point that should bound a formula crop: not a space, bracket, quote or
// sentence / dash punctuation (those stay visible to plus-M and are reconciled afterwards).
static bool IsWordCodePoint(const std::string& s, size_t b0, size_t b1) {
  if (b1 - b0 != 1) return true;  // non-ASCII: CJK, accented letters, symbols
  const unsigned char c = (unsigned char)s[b0];
  if (c <= ' ') return false;
  static const std::string kNonWord = "()[]{}<>,.;:!?'\"`-";
  return kNonWord.find((char)c) == std::string::npos;
}

static bool SameLine(const Box& a, const Box& b) {
  const float ha = std::max(1.f, a.y1 - a.y0), hb = std::max(1.f, b.y1 - b.y0);
  const float vov = std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
  return vov >= 0.5f * std::min(ha, hb);
}

// Horizontal crop range [x0, x1] of formula box `b`: padded like CropRgb, clipped at the nearest
// word character of a same-line text span and at same-line formula boxes outside `b`.
static std::array<float, 2> FormulaCropX(const Box& b, float pad_frac, const std::vector<Span>& spans,
                                         size_t self) {
  const float bw = std::max(1.f, b.x1 - b.x0);
  float lo = b.x0 - bw * pad_frac, hi = b.x1 + bw * pad_frac;
  for (size_t i = 0; i < spans.size(); ++i) {
    const Span& sp = spans[i];
    if (i == self || !SameLine(sp.box, b)) continue;
    if (sp.kind == "formula") {
      if (sp.box.x1 <= b.x0) lo = std::max(lo, sp.box.x1);
      if (sp.box.x0 >= b.x1) hi = std::min(hi, sp.box.x0);
      continue;
    }
    const auto cps = Utf8ByteRanges(sp.text);
    if (sp.chars.size() != cps.size()) continue;
    for (size_t k = 0; k < cps.size(); ++k) {
      if (!IsWordCodePoint(sp.text, cps[k].first, cps[k].second)) continue;
      const float cx = 0.5f * (sp.chars[k][0] + sp.chars[k][1]);
      if (cx < b.x0) lo = std::max(lo, std::min(sp.chars[k][1], b.x0));
      if (cx > b.x1) hi = std::min(hi, std::max(sp.chars[k][0], b.x1));
    }
  }
  return {std::min(lo, b.x0), std::max(hi, b.x1)};
}

// Vertical crop range [y0, y1] of formula box `b` with horizontal range `cx`: padded like CropRgb,
// clipped at the nearest text span or formula box above / below that overlaps `cx` and lies clear of
// `b` (its box ends above b.y0 / starts below b.y1). The padding otherwise took in the top of the
// next line (`... dy \\ \arctan y parts on` after a display formula).
static std::array<float, 2> FormulaCropY(const Box& b, float pad_frac, const std::array<float, 2>& cx,
                                         const std::vector<Span>& spans, size_t self) {
  const float bh = std::max(1.f, b.y1 - b.y0);
  float lo = b.y0 - bh * pad_frac, hi = b.y1 + bh * pad_frac;
  for (size_t i = 0; i < spans.size(); ++i) {
    const Box& s = spans[i].box;
    if (i == self || s.x1 <= cx[0] || s.x0 >= cx[1]) continue;
    if (spans[i].kind == "text" && spans[i].text.empty()) continue;
    if (s.y0 >= b.y1) hi = std::min(hi, s.y0);
    if (s.y1 <= b.y0) lo = std::max(lo, s.y1);
  }
  return {std::min(lo, b.y0), std::max(hi, b.y1)};
}

// Remove code point k of a text span (and spaces left at its edges); keeps chars and box in step.
static void RemoveCodePoint(Span& sp, size_t k) {
  auto cps = Utf8ByteRanges(sp.text);
  if (k >= cps.size() || sp.chars.size() != cps.size()) return;
  std::string t;
  std::vector<std::array<float, 2>> ch;
  for (size_t i = 0; i < cps.size(); ++i) {
    if (i == k) continue;
    t.append(sp.text, cps[i].first, cps[i].second - cps[i].first);
    ch.push_back(sp.chars[i]);
  }
  size_t lo = 0, hi = ch.size();
  auto cps2 = Utf8ByteRanges(t);
  auto space = [&](size_t i) { return cps2[i].second - cps2[i].first == 1 && t[cps2[i].first] == ' '; };
  while (lo < hi && space(lo)) ++lo;
  while (hi > lo && space(hi - 1)) --hi;
  sp.text = (lo < hi) ? t.substr(cps2[lo].first, cps2[hi - 1].second - cps2[lo].first) : std::string();
  sp.chars.assign(ch.begin() + (long)lo, ch.begin() + (long)hi);
  if (!sp.chars.empty()) {
    sp.box.x0 = sp.chars.front()[0];
    sp.box.x1 = sp.chars.back()[1];
  }
}

// Unescaped ( [ minus ) ] in a LaTeX string (\{ \} are grouping-free braces and are ignored).
static int BracketDepth(const std::string& l) {
  int d = 0;
  for (size_t i = 0; i < l.size(); ++i) {
    if (l[i] == '\\') {
      ++i;  // skip the escaped character (\( \) \[ \] \{ \})
      continue;
    }
    if (l[i] == '(' || l[i] == '[') ++d;
    if (l[i] == ')' || l[i] == ']') --d;
  }
  return d;
}

static std::string TrimSpaces(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && s[a] == ' ') ++a;
  while (b > a && s[b - 1] == ' ') --b;
  return s.substr(a, b - a);
}

// Reconcile a bracket next to formula `fb` (LaTeX `latex`, crop x range `cx`) with the nearest
// text character on each side of the same line. Right side, text char c in ) ]:
//   - LaTeX balanced and ends with c, c inside the crop: plus-M read c; drop the text copy.
//   - LaTeX has an unmatched c at its end (more closers), c inside the crop: the prose owns c
//     ("(see $f(x)$)"); strip it from the LaTeX.
//   - LaTeX misses a closer and c touches the box: move c into the LaTeX.
// Left side the same for ( [. Returns the number of changes.
static int ReconcileBrackets(const Box& fb, const std::array<float, 2>& cx, std::string& latex,
                             std::vector<Span>& spans, const std::vector<size_t>& text_spans) {
  int changes = 0;
  const float bh = std::max(1.f, fb.y1 - fb.y0);
  for (int side = 0; side < 2; ++side) {  // 0 = right of the box, 1 = left
    // Nearest text code point on this side of the same line.
    size_t best_s = (size_t)-1, best_k = 0;
    float best_d = 1e30f;
    for (size_t si : text_spans) {
      const Span& sp = spans[si];
      if (sp.text.empty() || !SameLine(sp.box, fb)) continue;
      const auto cps = Utf8ByteRanges(sp.text);
      if (sp.chars.size() != cps.size()) continue;
      for (size_t k = 0; k < cps.size(); ++k) {
        const float c = 0.5f * (sp.chars[k][0] + sp.chars[k][1]);
        const float d = side == 0 ? c - fb.x1 : fb.x0 - c;
        if (d > 0.f && d < best_d) {
          best_d = d;
          best_s = si;
          best_k = k;
        }
      }
    }
    if (best_s == (size_t)-1) continue;
    Span& sp = spans[best_s];
    const auto cps = Utf8ByteRanges(sp.text);
    if (cps[best_k].second - cps[best_k].first != 1) continue;
    const char c = sp.text[cps[best_k].first];
    const bool closer = side == 0 && (c == ')' || c == ']');
    const bool opener = side == 1 && (c == '(' || c == '[');
    if (!closer && !opener) continue;
    const float edge_in = side == 0 ? sp.chars[best_k][0] : sp.chars[best_k][1];   // inner edge
    const float edge_out = side == 0 ? sp.chars[best_k][1] : sp.chars[best_k][0];  // outer edge
    const bool part_in = side == 0 ? edge_in < cx[1] : edge_in > cx[0];
    const bool full_in = side == 0 ? edge_out <= cx[1] + 1.f : edge_out >= cx[0] - 1.f;
    const bool touching = (side == 0 ? edge_in - fb.x1 : fb.x0 - edge_in) <= 0.5f * bh;
    std::string l = TrimSpaces(latex);
    if (l.empty()) continue;
    const int depth = BracketDepth(l);
    const bool at_edge = side == 0 ? l.back() == c : l.front() == c;
    // A closer right after a control word (\right, \big, \Bigr ...) is half of a sized pair.
    bool sized = false;
    if (side == 0) {
      const std::string head = TrimSpaces(l.substr(0, l.size() - 1));
      const size_t bs = head.rfind('\\');
      sized = bs != std::string::npos && bs + 1 < head.size() &&
              std::all_of(head.begin() + (long)bs + 1, head.end(), [](char ch) { return std::isalpha((unsigned char)ch) != 0; });
    }
    const char* what = nullptr;
    if (full_in && at_edge && depth == 0) {
      RemoveCodePoint(sp, best_k);
      what = "dropped duplicate text";
    } else if (part_in && at_edge && !sized && (side == 0 ? depth < 0 : depth > 0)) {
      latex = side == 0 ? TrimSpaces(l.substr(0, l.size() - 1)) : TrimSpaces(l.substr(1));
      what = "stripped prose bracket from LaTeX";
    } else if (touching && !at_edge && (side == 0 ? depth > 0 : depth < 0)) {
      latex = side == 0 ? l + c : std::string(1, c) + l;
      RemoveCodePoint(sp, best_k);
      what = "moved text bracket into LaTeX";
    }
    if (what) {
      ++changes;
      Log(std::string("bracket '") + c + "' " + (side == 0 ? "right" : "left") + " of formula at x " +
          std::to_string((int)fb.x0) + "-" + std::to_string((int)fb.x1) + ": " + what);
    }
  }
  return changes;
}

PipelineResult RunTwoStage(ov::InferRequest& req_mfd, ov::InferRequest& req_det,
                                  ov::InferRequest* req_rec, PlusM* pm, const RgbImage& rgb,
                                  const Args& a, const std::vector<std::string>* keys,
                                  const DetectorConfig& mfd, const TextDetConfig& det_cfg,
                                  const TextRecConfig& rec_cfg) {
  const PipelineTuning& pt = a.pt;
  PipelineResult r;
  r.width = rgb.w;
  r.height = rgb.h;
  const int long_side = std::max(rgb.w, rgb.h);
  const int letterbox = mfd.imgsz_h;
  r.letterbox_scale = (float)letterbox / (float)std::max(1, long_side);

  double t_db0 = 0;
  float raw_h = 0.f;
  auto text_probe = DetectText(req_det, rgb, det_cfg, &t_db0, &raw_h);
  // Unclip inflates wide-line height by ~0.7×; trigger uses the bitmap height.
  r.text_height = raw_h > 0.f ? raw_h : MedianHeight(text_probe);
  const float shrunk = r.text_height * r.letterbox_scale;
  // Letterboxed short side stays large on the high-DPI captures (≳ 440 px);
  // tiling those 1280 windows lost formulas. Strips shrink to ≲ 220 px.
  const float lb_short = r.letterbox_scale * (float)std::min(rgb.w, rgb.h);
  // --tile forces tiling (tests); --no-tile wins over it.
  const bool trigger = a.tile || (r.text_height > 0.f && shrunk < pt.tile_trigger_px &&
                                  long_side > letterbox && lb_short < pt.tile_max_lb_short);
  int W = letterbox;
  if (!a.no_tile && trigger) {
    const float h_ref = r.text_height > 0.f ? r.text_height : pt.tile_target_px;
    W = std::max(letterbox, (int)std::round((float)letterbox * h_ref / pt.tile_target_px));
    // One window as large as the image is no tiling at all.
    if (W < long_side) {
      r.tiled = true;
      r.window_size = (float)W;
      r.windows = MakeWindows(rgb.w, rgb.h, W, pt.tile_step_ratio);
    }
  }
  Log("text height " + std::to_string(r.text_height) + " px, letterbox scale " +
      std::to_string(r.letterbox_scale) + ", shrunk " + std::to_string(shrunk) +
      (r.tiled ? " TILE W=" + std::to_string(W) + " windows " + std::to_string(r.windows.size())
               : " no tile"));

  // Edge check of the formula detector (glyphs touching the snip edge read as formulas).
  int mfd_pad = 0, edge_checked = 0, edge_dropped = 0;
  if (pt.mfd_border_pad > 0.f)
    mfd_pad = (int)std::lround(std::max(pt.mfd_border_pad_px, pt.mfd_border_pad * r.text_height));
  const BorderPad border{mfd_pad, mfd_pad, mfd_pad, mfd_pad, pt.mfd_border_check_below};
  double t_mfd = 0, t_db = t_db0;
  if (r.tiled) {
    if (!a.no_mfd)
      r.formulas = DetectFormulasTiled(req_mfd, rgb, r.windows, mfd, pt, &t_mfd, border,
                                       &edge_checked, &edge_dropped);
    r.text = DetectTextTiled(req_det, rgb, r.windows, det_cfg, pt, &t_db);
  } else {
    if (!a.no_mfd) {  // no models/mfd.onnx: text mode without formula boxes
      auto fd = DetectFormulas(req_mfd, rgb, mfd, border);
      r.formulas = std::move(fd.boxes);
      t_mfd = fd.seconds;
      edge_checked = fd.edge_checked;
      edge_dropped = fd.edge_dropped;
    }
    r.text = std::move(text_probe);
  }
  if (!r.formulas.empty())
    r.formulas = DedupeFormulas(std::move(r.formulas), pt.formula_dedupe_iou, pt.merge_contain_frac);
  auto sliced = SliceText(r.text, r.formulas, pt);
  Log("mfd boxes " + std::to_string(r.formulas.size()) + " (edge check " + std::to_string(mfd_pad) +
      " px: " + std::to_string(edge_checked) + " near the border, " +
      std::to_string(edge_dropped) + " dropped) in " + std::to_string(t_mfd) +
      " s; text boxes " + std::to_string(sliced.size()) + " in " + std::to_string(t_db) + " s");

  auto push_span = [&](const Box& b, const std::string& text, const std::string& latex) {
    Span s;
    s.box = b;
    if (b.cls == 0) {
      s.kind = "text";
      s.text = text;
    } else {
      s.kind = "formula";
      s.cls = ClsLabel(b.cls);
      s.latex = latex;
    }
    r.spans.push_back(std::move(s));
  };

  std::vector<Box> boxes = sliced;
  boxes.insert(boxes.end(), r.formulas.begin(), r.formulas.end());
  if (a.det_only) {
    for (const Box& b : boxes) push_span(b, "", "");
    return r;
  }
  const bool plusm = !a.text_only;
  if (!req_rec || !keys || (plusm && !pm)) Die("recognition engines not loaded");

  if (boxes.empty() && !plusm) return r;
  if (boxes.empty()) {
    Log("no boxes; whole snip to plus-M");
    RunWholeSnip(*pm, rgb, r);
    return r;
  }

  // auto shortcut (SNIPOCR_AUTO_WHOLE): exactly one formula box, no text box left after the
  // overlap filter, and the box covers at least that fraction of the snip -> plus-M reads the
  // whole snip instead of the padded crop. Output is the normal single-formula auto output.
  bool whole_shortcut = false;
  if (plusm && pt.auto_whole > 0.f && r.formulas.size() == 1 && sliced.empty()) {
    const Box& fb = r.formulas[0];
    const float bw = std::min(fb.x1, (float)rgb.w) - std::max(fb.x0, 0.f);
    const float bh = std::min(fb.y1, (float)rgb.h) - std::max(fb.y0, 0.f);
    const double cov = (bw > 0.f && bh > 0.f)
                           ? (double)bw * (double)bh / ((double)rgb.w * (double)rgb.h)
                           : 0.0;
    if (cov >= (double)pt.auto_whole) {
      whole_shortcut = true;
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.3f", cov);
      Log(std::string("whole-snip shortcut: coverage ") + buf);
    }
  }

  // Pass 1: text rec in order, FP-gate probe for inline boxes, collect formula jobs.
  std::vector<Piece> pieces;
  std::vector<FormulaJob> jobs;
  std::vector<size_t> job_of(boxes.size(), (size_t)-1);
  std::vector<size_t> span_of(boxes.size(), 0);
  std::vector<std::string> text_of(boxes.size());
  double t_rec = 0, t_gate = 0;
  int n_rec = 0, n_gate = 0, n_demoted = 0;
  for (size_t bi = 0; bi < boxes.size(); ++bi) {
    const Box& b = boxes[bi];
    span_of[bi] = r.spans.size();
    if (b.cls == 0) {
      auto c0 = std::chrono::steady_clock::now();
      auto crop = CropRgb(rgb, b.x0, b.y0, b.x1, b.y1, 0.f, rec_cfg.crop_pad_px, 255);
      std::vector<float> centers;
      text_of[bi] = RecText(*req_rec, crop, rec_cfg, *keys, nullptr, &centers);
      t_rec += SecondsSince(c0);
      ++n_rec;
      push_span(b, text_of[bi], "");
      r.spans.back().chars = CharRanges(centers, crop, CropX0(rgb, b.x0, rec_cfg.crop_pad_px), b.x0, b.x1, rec_cfg);
      continue;
    }
    bool demote = false;
    bool probe = false;
    std::string rec_text;
    float rec_score = 0.f;
    std::vector<float> gate_centers;
    std::vector<std::array<float, 2>> gate_chars;
    if (b.cls == 1 && (pt.fp_gate || !plusm)) {
      auto c0 = std::chrono::steady_clock::now();
      auto crop = CropRgb(rgb, b.x0, b.y0, b.x1, b.y1, 0.f, rec_cfg.crop_pad_px, 255);
      rec_text = RecText(*req_rec, crop, rec_cfg, *keys, &rec_score, &gate_centers);
      gate_chars = CharRanges(gate_centers, crop, CropX0(rgb, b.x0, rec_cfg.crop_pad_px), b.x0, b.x1, rec_cfg);
      t_gate += SecondsSince(c0);
      ++n_gate;
      probe = true;
      demote = pt.fp_gate && plusm && rec_score >= pt.fp_gate_thr && GateTextOnly(rec_text);
      Log("gate inline box " + std::to_string(bi) + " score " + std::to_string(rec_score) +
          " text \"" + rec_text + "\"" + (demote ? " -> text" : ""));
    }
    if (demote) {
      ++n_demoted;
      Box tb = b;
      tb.cls = 0;
      text_of[bi] = rec_text;
      push_span(tb, rec_text, "");
      r.spans.back().chars = std::move(gate_chars);
      r.spans.back().has_probe = true;
      r.spans.back().rec_text = rec_text;
      r.spans.back().rec_score = rec_score;
      r.spans.back().demoted = true;
      continue;
    }
    push_span(b, "", "");  // --text: formula region with empty latex until plus-M fills it
    if (probe) {
      r.spans.back().has_probe = true;
      r.spans.back().rec_text = rec_text;
      r.spans.back().rec_score = rec_score;
    }
    if (plusm) {
      job_of[bi] = jobs.size();
      jobs.emplace_back();
      jobs.back().box = bi;
      if (whole_shortcut) jobs.back().crop = rgb;  // other crops: after the text pass (below)
    }
  }
  Log("rec " + std::to_string(n_rec) + " in " + std::to_string(t_rec) + " s" +
      (n_gate ? "; inline probe " + std::to_string(n_gate) + " in " + std::to_string(t_gate) +
                    " s, demoted " + std::to_string(n_demoted)
              : std::string()));

  // Drop text characters whose CharRanges centre is already inside an active formula box on the
  // same line (excludes inline boxes demoted to text).
  std::vector<Box> active_formulas;
  for (const Span& s : r.spans)
    if (s.kind == "formula") active_formulas.push_back(s.box);
  if (!active_formulas.empty()) {
    for (size_t bi = 0; bi < boxes.size(); ++bi) {
      Span& sp = r.spans[span_of[bi]];
      if (sp.kind != "text") continue;
      DropCharsUnderFormulas(sp, active_formulas);
      text_of[bi] = sp.text;
    }
  }

  // Formula crops, now that the text characters are final: padded, but clipped at neighbouring words
  // (horizontally) and at the lines above and below (vertically).
  std::vector<std::array<float, 2>> job_cx(jobs.size());
  for (size_t j = 0; j < jobs.size(); ++j) {
    const size_t bi = jobs[j].box;
    const Box& b = boxes[bi];
    if (whole_shortcut) {
      job_cx[j] = {0.f, (float)rgb.w};
      continue;
    }
    const float pw = (b.x1 - b.x0) * a.ft.crop_pad_frac, ph = (b.y1 - b.y0) * a.ft.crop_pad_frac;
    job_cx[j] = a.ft.crop_stop_at_words ? FormulaCropX(b, a.ft.crop_pad_frac, r.spans, span_of[bi])
                                        : std::array<float, 2>{b.x0 - pw, b.x1 + pw};
    const auto cy = a.ft.crop_stop_at_lines
                        ? FormulaCropY(b, a.ft.crop_pad_frac, job_cx[j], r.spans, span_of[bi])
                        : std::array<float, 2>{b.y0 - ph, b.y1 + ph};
    jobs[j].crop = CropRgb(rgb, job_cx[j][0], cy[0], job_cx[j][1], cy[1], 0.f, 0, 255);
  }

  if (g_on_text && !jobs.empty()) {
    std::vector<Piece> partial_pieces;
    for (size_t bi = 0; bi < boxes.size(); ++bi) {
      if (job_of[bi] == (size_t)-1 && !text_of[bi].empty()) {
        Box tb = boxes[bi];
        tb.cls = 0;
        partial_pieces.push_back({tb, text_of[bi], (int)span_of[bi]});
      }
    }
    std::vector<LayoutSpan> partial_layout;
    Assemble(std::move(partial_pieces), pt, &partial_layout);
    ApplyLayout(r, partial_layout);
    g_on_text(r);
  }

  // Pass 2: plus-M (lazy compile inside) on the formula crops.
  double t_fm = 0;
  if (!jobs.empty()) {
    const auto f0 = std::chrono::steady_clock::now();
    RunFormulaJobs(*pm, jobs);
    t_fm = SecondsSince(f0);
    double enc = 0, dec = 0;
    int steps = 0;
    for (const FormulaJob& j : jobs) {
      enc += j.st.enc_s;
      dec += j.st.dec_s;
      steps += j.st.steps;
    }
    // K = concurrent decode streams, nb = batches (both are logged below).
    // Cross-KV head: one decode loop (K=1, one batch). Legacy head_kv: balanced batches.
    size_t K = 1, nb = 1;
    if (a.plusm_legacy) {
      nb = (jobs.size() + (size_t)a.ft.batch - 1) / (size_t)a.ft.batch;
      K = std::min<size_t>((size_t)a.ft.legacy_streams, nb);
    }
    Log("formula " + std::to_string(jobs.size()) + " in " + std::to_string(t_fm) +
        " s wall (K=" + std::to_string(K) + "); batched " + std::to_string(nb) +
        " batch(es) of <=" + std::to_string(a.ft.batch) +
        " rows; summed enc " + std::to_string(enc) + " s, dec " + std::to_string(dec) + " s, " +
        std::to_string(steps) + " steps");
  } else if (plusm) {
    Log("no formula crops: plus-M not loaded");
  }

  // Brackets next to formulas: one owner each (plus-M read them through the crop padding).
  if (!jobs.empty() && !whole_shortcut) {
    std::vector<size_t> text_spans;
    for (size_t bi = 0; bi < boxes.size(); ++bi)
      if (job_of[bi] == (size_t)-1 && r.spans[span_of[bi]].kind == "text") text_spans.push_back(span_of[bi]);
    for (size_t j = 0; j < jobs.size(); ++j) {
      if (jobs[j].latex.empty()) continue;
      if (a.pt.bracket_reconcile &&
          ReconcileBrackets(boxes[jobs[j].box], job_cx[j], jobs[j].latex, r.spans, text_spans) > 0) {
        for (size_t bi = 0; bi < boxes.size(); ++bi)
          if (job_of[bi] == (size_t)-1 && r.spans[span_of[bi]].kind == "text") text_of[bi] = r.spans[span_of[bi]].text;
      }
    }
  }

  // Pass 3: spans and reading-order pieces in box order.
  for (size_t bi = 0; bi < boxes.size(); ++bi) {
    if (job_of[bi] != (size_t)-1) {
      const std::string& latex = jobs[job_of[bi]].latex;
      r.spans[span_of[bi]].latex = latex;
      if (!latex.empty()) pieces.push_back({boxes[bi], latex, (int)span_of[bi]});
    } else if (!text_of[bi].empty()) {
      Box tb = boxes[bi];
      tb.cls = 0;
      pieces.push_back({tb, text_of[bi], (int)span_of[bi]});
    }
  }
  std::vector<LayoutSpan> layout;
  r.markdown = Assemble(std::move(pieces), pt, &layout);
  ApplyLayout(r, layout);
  return r;
}

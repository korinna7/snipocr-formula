// Hidden developer entry points: --self-test-merge, SNIPOCR_DUMP_PRE and --formula-list.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <openvino/openvino.hpp>
#include <openvino/runtime/properties.hpp>

#include "devtools.h"
#include "args.h"
#include "detect.h"
#include "formula_decode.h"
#include "formula_pre.h"
#include "formula_rec.h"
#include "image.h"
#include "latex.h"
#include "model_config.h"
#include "output.h"
#include "pipeline.h"
#include "tiling.h"
#include "tuning.h"
#include "util.h"

// Hidden self-test: `snipocr --self-test-merge` checks MergeTiled, JsonEscape
// and UniMER post-process without models or images. Exit 0 on success.
// Local test constants (the shipped values are in src/config/*.tuning.json): the NMS IoU of the
// formula detector and the merge settings of pipeline.tuning.json.
static const float kTestNms = 0.45f;

static PipelineTuning TestMergeTuning() {
  PipelineTuning t{};
  t.merge_max_boxes = 300;
  t.merge_contain_frac = 0.70f;
  t.seam_gap_px = 4.f;
  t.seam_vert_iou = 0.5f;
  t.formula_dedupe_iou = 0.45f;
  t.line_overlap = 0.5f;
  t.column_split = true;
  t.column_gutter_ratio = 1.5f;
  t.column_min_lines = 3;
  t.column_max_cols = 2;
  t.column_min_width_ratio = 5.0f;
  t.column_table_align = 0.8f;
  t.column_max_depth = 3;
  t.bracket_reconcile = true;
  return t;
}

int SelfTestMerge() {
  const PipelineTuning pt = TestMergeTuning();
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    std::cerr << (ok ? "ok   " : "FAIL ") << what << "\n";
    if (!ok) ++fails;
  };
  auto mk = [](float x0, float y0, float x1, float y1, int cls) {
    Box b;
    b.x0 = x0;
    b.y0 = y0;
    b.x1 = x1;
    b.y1 = y1;
    b.score = 0.9f;
    b.cls = cls;
    return b;
  };
  {
    // A and B are inline formulas 4 px apart. The fragment F overlaps B (largest
    // IoU) and is only 2 px from A. It must extend B, and A must stay alone.
    std::vector<Box> in = {mk(100, 10, 150, 40, 1), mk(154, 10, 200, 40, 1)};
    std::vector<Box> edge = {mk(152, 10, 170, 40, 1)};
    auto out = MergeTiled(in, edge, kTestNms, pt);
    std::sort(out.begin(), out.end(), [](const Box& a, const Box& b) { return a.x0 < b.x0; });
    check(out.size() == 2, "neighbouring inline formulas stay two boxes");
    if (out.size() == 2)
      check(out[0].x0 == 100 && out[0].x1 == 150 && out[1].x0 == 152 && out[1].x1 == 200,
            "fragment joined the largest-IoU box");
  }
  {
    // Two neighbouring kept boxes without any fragment stay separate.
    std::vector<Box> in = {mk(100, 10, 150, 40, 1), mk(153, 10, 200, 40, 1)};
    auto out = MergeTiled(in, {}, kTestNms, pt);
    check(out.size() == 2, "kept boxes 3 px apart are not merged");
  }
  {
    // A formula cut at a seam: two overlapping fragments rejoin into one box.
    std::vector<Box> edge = {mk(300, 10, 420, 40, 2), mk(410, 10, 560, 40, 2)};
    auto out = MergeTiled({}, edge, kTestNms, pt);
    check(out.size() == 1 && out[0].x0 == 300 && out[0].x1 == 560, "seam fragments rejoin");
  }
  {
    // A fragment overlapping a kept box of another class is not absorbed by it.
    std::vector<Box> in = {mk(100, 10, 200, 40, 2)};
    std::vector<Box> edge = {mk(150, 10, 250, 40, 1)};
    auto out = MergeTiled(in, edge, kTestNms, pt);
    check(out.size() == 2, "classes are kept apart");
  }
  {
    // Cross-class near-identical overlap: higher score wins.
    Box a = mk(100, 10, 300, 60, 1);
    a.score = 0.85f;
    Box b = mk(98, 9, 302, 60, 2);
    b.score = 0.70f;
    auto out = DedupeFormulas({a, b}, pt.formula_dedupe_iou, pt.merge_contain_frac);
    check(out.size() == 1 && out[0].cls == 1, "cross-class IoU dedupe keeps higher score");
  }
  {
    // Cross-class strict containment: larger containing box wins even with lower score.
    Box big = mk(100, 10, 400, 60, 2);
    big.score = 0.60f;
    Box small = mk(102, 12, 200, 58, 1);
    small.score = 0.90f;
    auto out = DedupeFormulas({small, big}, pt.formula_dedupe_iou, pt.merge_contain_frac);
    check(out.size() == 1 && out[0].cls == 2 && out[0].x1 == 400,
          "cross-class containment keeps containing box");
  }
  {
    // Same-class strict containment (untiled path): larger box wins even with low IoU.
    Box big = mk(100, 10, 300, 60, 1);
    big.score = 0.32f;
    Box small = mk(240, 12, 295, 58, 1);
    small.score = 0.56f;
    auto out = DedupeFormulas({small, big}, pt.formula_dedupe_iou, pt.merge_contain_frac);
    check(out.size() == 1 && out[0].x0 == 100 && out[0].x1 == 300,
          "same-class containment keeps containing box");
  }
  {
    // Barely touching boxes of different classes stay separate.
    Box a = mk(100, 10, 200, 50, 1);
    Box b = mk(198, 10, 300, 50, 2);
    auto out = DedupeFormulas({a, b}, pt.formula_dedupe_iou, pt.merge_contain_frac);
    check(out.size() == 2, "barely touching cross-class boxes stay separate");
  }
  {
    // Leading comma whose CharRanges centre sits inside a same-line formula box is dropped
    // along with the stranded space.
    Span s;
    s.kind = "text";
    s.box = mk(95, 10, 150, 30, 0);
    s.text = ", ab";
    s.chars = {{95, 105}, {105, 115}, {115, 132}, {132, 150}};
    DropCharsUnderFormulas(s, {mk(50, 10, 104, 30, 1)});
    check(s.text == "ab" && s.chars.size() == 2 && s.box.x0 == 115 && s.box.x1 == 150,
          "DropCharsUnderFormulas drops comma under formula and trims space");
  }
  {
    // Formula on a different line (< 50% vertical overlap) does not drop text chars.
    Span s;
    s.kind = "text";
    s.box = mk(95, 40, 150, 60, 0);
    s.text = ", ab";
    s.chars = {{95, 105}, {105, 115}, {115, 132}, {132, 150}};
    DropCharsUnderFormulas(s, {mk(50, 10, 104, 48, 1)});
    check(s.text == ", ab" && s.chars.size() == 4,
          "DropCharsUnderFormulas ignores formula on another line");
  }
  {
    // Multi-byte UTF-8 text keeps code points and chars aligned.
    Span s;
    s.kind = "text";
    s.box = mk(90, 10, 150, 30, 0);
    s.text = ",\xE4\xB8\xAD" "a";
    s.chars = {{90, 102}, {102, 128}, {128, 150}};
    DropCharsUnderFormulas(s, {mk(50, 10, 100, 30, 1)});
    check(s.text == "\xE4\xB8\xAD" "a" && s.chars.size() == 2,
          "DropCharsUnderFormulas keeps multi-byte UTF-8 aligned");
  }
  {
    // All chars covered -> empty text and chars.
    Span s;
    s.kind = "text";
    s.box = mk(90, 10, 110, 30, 0);
    s.text = ",";
    s.chars = {{90, 110}};
    DropCharsUnderFormulas(s, {mk(85, 10, 115, 30, 1)});
    check(s.text.empty() && s.chars.empty(), "DropCharsUnderFormulas clears fully covered span");
  }
  {
    // Inline edge punctuation extraction (examples as in the checks below, spaces/~/empty groups, all 6 marks).
    auto sp_eq = [](const std::string& in, const char* l, const char* b, const char* t) {
      const InlinePunct p = SplitInlineEdgePunct(in);
      return p.leading == l && p.body == b && p.trailing == t;
    };
    check(sp_eq("Q,", "", "Q", ","), "SplitInlineEdgePunct: Q,");
    check(sp_eq("\\varphi^{2}=\\varphi+1.", "", "\\varphi^{2}=\\varphi+1", "."),
          "SplitInlineEdgePunct: phi^2=phi+1.");
    check(sp_eq(":E=m c^{2}", ":", "E=m c^{2}", ""), "SplitInlineEdgePunct: :E=mc^2");
    check(sp_eq("Q , ~ {}", "", "Q", ","), "SplitInlineEdgePunct trims spaces, ~ and {}");
    check(sp_eq("{} ~ : E=m c^{2}", ":", "E=m c^{2}", ""),
          "SplitInlineEdgePunct trims leading spaces, ~ and {}");
    check(sp_eq("x\\mathrm{},", "", "x\\mathrm{}", ","),
          "SplitInlineEdgePunct preserves \\mathrm{}");
    check(sp_eq("x;", "", "x", ";"), "SplitInlineEdgePunct: ;");
    check(sp_eq("x!", "", "x", "!"), "SplitInlineEdgePunct: !");
    check(sp_eq("x?", "", "x", "?"), "SplitInlineEdgePunct: ?");
    check(sp_eq("a\\,,", "", "a\\,", ","), "SplitInlineEdgePunct keeps escaped comma, strips outer");
    check(sp_eq("a\\\\,", "", "a\\\\", ","), "SplitInlineEdgePunct keeps \\\\, strips outer comma");

    // Never-touch cases.
    for (const char* keep : {"x\\,", "x\\;", "x\\:", "x\\!", "x\\.", "\\:x",
                             "a, b, \\ldots", "a + \\cdots", "a, \\dots", "a, b, ...",
                             "Z'", "Z^{\\prime}", "Q''", "{x,}", "\\underline{{r.}}",
                             "\\begin{array}{r}{\\mathrm{~s~}\\varphi^{2}=\\varphi+1.}\\end{array}",
                             ".5", "x^.", "a:=b", ","}) {
      check(sp_eq(keep, "", keep, ""),
            (std::string("SplitInlineEdgePunct never touches: ") + keep).c_str());
    }

    // Assemble integration: deduplication with neighbouring text / formulas and display untouched.
    check(Assemble({{mk(0, 10, 40, 30, 1), "Q,"}}, pt) == "$Q$,",
          "Assemble moves trailing comma outside $Q,$");
    check(Assemble({{mk(0, 10, 80, 30, 1), "\\varphi^{2}=\\varphi+1."}}, pt) ==
              "$\\varphi^{2}=\\varphi+1$.",
          "Assemble moves trailing period outside");
    check(Assemble({{mk(0, 10, 60, 30, 1), ":E=m c^{2}"}}, pt) == "$E=m c^{2}$",
          "Assemble drops a leading colon (misread neighbour glyph)");
    check(Assemble({{mk(0, 10, 40, 30, 0), "are"}, {mk(42, 10, 90, 30, 1), ":E=m c^{2}"}}, pt) ==
              "are $E=m c^{2}$",
          "Assemble invents no punctuation from a leading colon");
    check(Assemble({{mk(0, 10, 40, 30, 1), "Z,"}, {mk(42, 10, 90, 30, 0), ". Just"}}, pt) ==
              "$Z$. Just",
          "Assemble prefers the next text's punctuation over a different trailing one");
    check(Assemble({{mk(0, 10, 50, 30, 0), "relation"},
                    {mk(52, 10, 80, 30, 1), "Q,"},
                    {mk(82, 10, 130, 30, 0), ", the"}},
                   pt) == "relation $Q$, the",
          "Assemble dedupes trailing punct against next text");
    check(Assemble({{mk(0, 10, 40, 30, 0), "are:"}, {mk(42, 10, 90, 30, 1), ":E=m c^{2}"}}, pt) ==
              "are: $E=m c^{2}$",
          "Assemble dedupes leading punct against prev text");
    check(Assemble({{mk(0, 10, 50, 30, 1), "F_{0}=0,"}, {mk(52, 10, 100, 30, 1), ",F_{1}=1,"}},
                   pt) == "$F_{0}=0$, $F_{1}=1$,",
          "Assemble dedupes adjacent formula punctuation");
    check(Assemble({{mk(0, 10, 100, 40, 2), "x=1."}}, pt) == "$$\nx=1.\n$$",
          "Assemble leaves display formula alone unchanged");
    check(Assemble({{mk(0, 10, 40, 30, 0), "See"}, {mk(45, 10, 100, 30, 2), "x=1."}}, pt) ==
              "See $x=1.$",
          "Assemble leaves cls=2 non-alone formula punctuation untouched");
  }
  {
    // Line clustering: tall inline formula stays on the same line as surrounding text, while
    // adjacent lines above and below stay separate.
    std::vector<Piece> ps = {
        {mk(0, 0, 100, 22, 0), "top"},
        {mk(0, 40, 100, 80, 0), "The ratio"},
        {mk(105, 20, 180, 100, 1), "\\frac{1}{2}"},
        {mk(185, 40, 260, 80, 0), "satisfies"},
        {mk(0, 108, 100, 138, 0), "bottom"},
    };
    check(Assemble(ps, pt) == "top\nThe ratio $\\frac{1}{2}$ satisfies\nbottom",
          "Assemble keeps tall inline formula on its text line");
  }
  {
    // Strict weak ordering: tolerance-cycle coordinates (yc = 10, 13, 16) sort cleanly.
    std::vector<Piece> ps = {
        {mk(100, 0, 140, 20, 0), "three"},
        {mk(50, 3, 90, 23, 0), "two"},
        {mk(0, 6, 40, 26, 0), "one"},
    };
    check(Assemble(ps, pt) == "one two three", "Assemble clusters shifted boxes into one line");
  }
  {
    // Non-last open line match: A=[0,40] (yc=20) and B=[33,49] (yc=41) do not merge
    // (overlap 7 < 0.5*16); tall piece A2=[2,82] (yc=42) sorts after B and must join A
    // (overlap 38 > 16) rather than only checking the last line B.
    std::vector<Piece> ps = {
        {mk(0, 0, 60, 40, 0), "A1"},
        {mk(0, 33, 60, 49, 0), "B1"},
        {mk(70, 2, 130, 82, 1), "A2"},
    };
    check(Assemble(ps, pt) == "A1 $A2$\nB1",
          "Assemble assigns piece to best-overlapping open line, not just last");
  }
  {
    // Two wide columns split column by column.
    std::vector<Piece> ps = {
        {mk(0, 0, 200, 20, 0), "L1"},   {mk(280, 0, 480, 20, 0), "R1"},
        {mk(0, 30, 200, 50, 0), "L2"},  {mk(280, 30, 480, 50, 0), "R2"},
        {mk(0, 60, 200, 80, 0), "L3"},  {mk(280, 60, 480, 80, 0), "R3"},
        {mk(0, 90, 200, 110, 0), "L4"}, {mk(280, 90, 480, 110, 0), "R4"},
    };
    check(Assemble(ps, pt) == "L1\nL2\nL3\nL4\nR1\nR2\nR3\nR4",
          "Assemble splits two wide columns column by column");

    PipelineTuning no_split = pt;
    no_split.column_split = false;
    check(Assemble(ps, no_split) == "L1 R1\nL2 R2\nL3 R3\nL4 R4",
          "Assemble with column_split=false reads across");
  }
  {
    // Full-width heading above two columns stays its own band before the columns.
    std::vector<Piece> ps = {
        {mk(0, 0, 480, 20, 0), "Heading"},
        {mk(0, 35, 200, 55, 0), "L1"}, {mk(280, 35, 480, 55, 0), "R1"},
        {mk(0, 65, 200, 85, 0), "L2"}, {mk(280, 65, 480, 85, 0), "R2"},
        {mk(0, 95, 200, 115, 0), "L3"}, {mk(280, 95, 480, 115, 0), "R3"},
    };
    check(Assemble(ps, pt) == "Heading\nL1\nL2\nL3\nR1\nR2\nR3",
          "Assemble keeps full-width heading before two columns");
  }
  {
    // Tall display formula in left column must not leave right-column prose lines merged.
    std::vector<Piece> ps = {
        {mk(0, 0, 200, 20, 0), "L1"},    {mk(280, 0, 480, 20, 0), "R1"},
        {mk(0, 30, 200, 90, 2), "F"},    {mk(280, 30, 480, 50, 0), "R2a"},
        {mk(280, 60, 480, 80, 0), "R2b"},
        {mk(0, 100, 200, 120, 0), "L3"}, {mk(280, 100, 480, 120, 0), "R3"},
    };
    check(Assemble(ps, pt) == "L1\n$$\nF\n$$\nL3\nR1\nR2a\nR2b\nR3",
          "Assemble re-clusters inside each column after splitting");
  }
  {
    // 3-column grid is rejected by column_max_cols=2 and keeps row order.
    std::vector<Piece> ps = {
        {mk(0, 0, 200, 20, 0), "A1"},   {mk(260, 0, 460, 20, 0), "B1"},   {mk(520, 0, 720, 20, 0), "C1"},
        {mk(0, 30, 200, 50, 0), "A2"},  {mk(260, 30, 460, 50, 0), "B2"},  {mk(520, 30, 720, 50, 0), "C2"},
        {mk(0, 60, 200, 80, 0), "A3"},  {mk(260, 60, 460, 80, 0), "B3"},  {mk(520, 60, 720, 80, 0), "C3"},
        {mk(0, 90, 200, 110, 0), "A4"}, {mk(260, 90, 460, 110, 0), "B4"}, {mk(520, 90, 720, 110, 0), "C4"},
    };
    check(Assemble(ps, pt) == "A1 B1 C1\nA2 B2 C2\nA3 B3 C3\nA4 B4 C4",
          "Assemble does not split 3-column grid");
  }
  {
    // 2-column table of short cells (width 40 = 2h < 5h) is rejected and keeps row order.
    std::vector<Piece> ps = {
        {mk(0, 0, 40, 20, 0), "A1"},  {mk(140, 0, 180, 20, 0), "B1"},
        {mk(0, 30, 40, 50, 0), "A2"}, {mk(140, 30, 180, 50, 0), "B2"},
        {mk(0, 60, 40, 80, 0), "A3"}, {mk(140, 60, 180, 80, 0), "B3"},
        {mk(0, 90, 40, 110, 0), "A4"}, {mk(140, 90, 180, 110, 0), "B4"},
    };
    check(Assemble(ps, pt) == "A1 B1\nA2 B2\nA3 B3\nA4 B4",
          "Assemble does not split 2-column table of short cells");
  }
  {
    // LayoutSpan records block, line, order, rendered chunk and attach_prev.
    std::vector<Piece> ps = {
        {mk(0, 0, 480, 20, 0), "Head", 0},
        {mk(0, 35, 80, 55, 0), "See", 1},      {mk(82, 35, 200, 55, 1), "Q,", 2},
        {mk(0, 65, 80, 85, 1), "Z,", 3},       {mk(82, 65, 200, 85, 0), ". Just", 4},
        {mk(0, 95, 200, 115, 0), "L3", 5},
        {mk(280, 35, 480, 55, 0), "R1", 6},
        {mk(280, 65, 480, 85, 0), "R2", 7},
        {mk(280, 95, 480, 115, 0), "R3", 8},
    };
    std::vector<LayoutSpan> layout;
    const std::string md = Assemble(ps, pt, &layout);
    check(md == "Head\nSee $Q$,\n$Z$. Just\nL3\nR1\nR2\nR3" && layout.size() == 9,
          "Assemble layout_out matches rendered markdown");
    if (layout.size() == 9) {
      check(layout[0].block == 0 && layout[0].line == 0 && layout[0].order == 0 &&
                layout[0].rendered == "Head",
            "layout_out heading block/line/order");
      check(layout[1].block == 1 && layout[1].line == 1 && layout[1].order == 0 &&
                layout[2].block == 1 && layout[2].line == 1 && layout[2].order == 1 &&
                layout[2].rendered == "$Q$,",
            "layout_out inline moved comma");
      check(layout[3].block == 1 && layout[3].line == 2 && layout[3].rendered == "$Z$" &&
                layout[4].block == 1 && layout[4].line == 2 && layout[4].attach_prev &&
                layout[4].rendered == ". Just",
            "layout_out deduped punct and attach_prev");
      check(layout[6].block == 2 && layout[6].line == 4 && layout[8].block == 2 &&
                layout[8].line == 6,
            "layout_out right column block/line");
    }
  }
  check(JsonEscape("a\xE2\x88\x91" "b") == "a\xE2\x88\x91" "b", "valid UTF-8 passes through");
  check(JsonEscape("a\xE2\x88") == "a\xEF\xBF\xBD\xEF\xBF\xBD", "truncated sequence replaced");
  check(JsonEscape("\xC0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD", "overlong replaced");
  check(JsonEscape("\xED\xA0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
        "surrogate replaced");
  check(JsonEscape("x\xFF\"\\\n") == "x\xEF\xBF\xBD\\\"\\\\\\n", "stray byte and escapes");
  check(UnimerPostProcess("\\mathrm {T N F} \\alpha") == "\\mathrm{TNF}\\alpha",
        "UniMER strips spaces inside mathrm");
  check(UnimerPostProcess("E = m c ^ { 2 }") == "E=m c^{2}", "UniMER keeps letter-letter spaces");
  check(UnimerPostProcess("hello\\\\ world") == "hello\\\\ world", "UniMER keeps escaped spaces");
  check(UnimerPostProcess("\\text {\xE4\xB8\xAD\xE6\x96\x87}") == "\xE4\xB8\xAD\xE6\x96\x87",
        "UniMER unwraps CJK \\text");
  check(UnimerPostProcess("a + b = c") == "a+b=c", "UniMER drops spaces around operators");
  {
    // The tuning files shipped in src/config/ (copied beside the models) must agree with the
    // built-in defaults tables, and must not hold keys the code does not know (typos).
    struct Shipped {
      const char* rel;
      const FlatJson& defaults;
    };
    const Shipped shipped[] = {
        {"pipeline.tuning.json", PipelineTuningDefaults()},
        {"mfd.tuning.json", MfdTuningDefaults()},
        {"plus-M/tuning.json", FormulaTuningDefaults()},
        {"ppocr/det.tuning.json", DetTuningDefaults()},
        {"ppocr/rec.tuning.json", RecTuningDefaults()},
    };
    for (const Shipped& f : shipped) {
      const fs::path p = ExeDir() / "models" / f.rel;
      if (!fs::exists(p)) {
        std::cerr << "skip tuning file " << f.rel << " (not found beside the exe)\n";
        continue;
      }
      const std::vector<std::string> diffs = DiffAgainstDefaults(p.string(), f.defaults);
      check(diffs.empty(), (std::string("tuning file equals the built-in defaults: ") + f.rel).c_str());
      for (const std::string& d : diffs) std::cerr << "       " << d << "\n";
    }
  }
  return fails ? 1 : 0;
}

// SNIPOCR_DUMP_PRE=<dir> with --formula-list: write each image's plus-M input and exit (no
// models loaded). `<stem>.f32` = float32 [3, h, w] tensor, `<stem>.u8` = the padded uint8 RGB
// canvas [h, w, 3] it was made from, for comparison with the PaddleX preprocessing. The log gets
// the total Preprocess time (decode excluded).
static void DumpPreprocess(const Args& a, const std::string& dir, const std::vector<FormulaJob>& jobs,
                           const std::vector<fs::path>& paths) {
  fs::create_directories(dir);
  const FormulaModelConfig cfg = LoadModelConfig(a.model_json);  // only the input size is used
  double secs = 0;
  for (size_t i = 0; i < jobs.size(); ++i) {
    std::vector<uint8_t> canvas;
    const auto t0 = std::chrono::steady_clock::now();
    const auto t = Preprocess(jobs[i].crop, cfg.input_h, cfg.input_w, a.ft.pre_max_mb, &canvas);
    secs += SecondsSince(t0);
    const fs::path stem = fs::path(dir) / paths[i].stem();
    std::ofstream(stem.string() + ".f32", std::ios::binary)
        .write((const char*)t.data(), (std::streamsize)(t.size() * sizeof(float)));
    std::ofstream(stem.string() + ".u8", std::ios::binary)
        .write((const char*)canvas.data(), (std::streamsize)canvas.size());
  }
  Log("dump-pre " + std::to_string(jobs.size()) + " images (paddlex preprocess) in " + std::to_string(secs) + " s, " +
      std::to_string(secs * 1000 / jobs.size()) + " ms per image, written to " + dir);
}

// Test flag `--formula-list <txt> <out>`: plus-M on the listed images, no detection. Each
// line of <txt> is an image path (relative paths resolve against the list file's
// directory); the whole image is the formula crop and goes through the same Preprocess and
// the same RunFormulaJobs driver (cross-KV head, models/plus-M/tuning.json and the SNIPOCR_PLUSM_* variables apply) as
// real crops, all images together. <out> gets one LaTeX line per image (a newline inside
// a prediction becomes a space); <out>.stats.tsv gets `index steps eos stop` per image and <out>.raw.txt the
// decoded text before UniMER post-process (printed lines already have it).
int RunFormulaList(const Args& a) {
  const fs::path list = a.formula_list;
  std::ifstream in(list);
  if (!in) Die("cannot open " + list.string());
  std::vector<FormulaJob> jobs;
  std::vector<fs::path> paths;
  for (std::string line; std::getline(in, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty()) continue;
    fs::path p = line;
    if (p.is_relative()) p = list.parent_path() / p;
    FormulaJob j;
    j.box = jobs.size();
    j.crop = DecodeImage(ReadAll(p.string()));
    jobs.push_back(std::move(j));
    paths.push_back(p);
  }
  if (jobs.empty()) Die("empty list: " + list.string());
  if (const char* dump = std::getenv("SNIPOCR_DUMP_PRE"); dump && *dump) {
    DumpPreprocess(a, dump, jobs, paths);
    return 0;
  }
  for (const std::string* f : PlusMXml(a))
    if (!fs::exists(*f)) Die("plus-M file not found: " + *f);
  ov::Core core;
  fs::create_directories(a.cache_dir);
  core.set_property(ov::cache_dir(a.cache_dir));
  PlusM pm;
  pm.core = &core;
  pm.a = &a;
  int topk_k = 0;
  if (const char* tk = std::getenv("SNIPOCR_PLUSM_TOPK"); tk && *tk) {
    long v = 0;
    if (ParseLong(tk, &v) && v > 0) topk_k = (int)std::min<long>(v, 1000000L);
    else Warn(std::string("SNIPOCR_PLUSM_TOPK='") + tk + "' must be a positive integer; ignored");
  }
  const auto t0 = std::chrono::steady_clock::now();
  RunFormulaJobs(pm, jobs, topk_k);
  const double t_fm = SecondsSince(t0);
  std::string out, raw, tokens_txt, topk_txt, stats = "index\tsteps\teos\tstop\n";
  int no_eos = 0;
  for (size_t i = 0; i < jobs.size(); ++i) {
    std::string l = jobs[i].latex;
    for (char& c : l)
      if (c == '\n' || c == '\r') c = ' ';
    out += l + "\n";
    std::string r = DecodeRaw(pm.vocab, jobs[i].tokens, pm.cfg.special_max_id);
    for (char& c : r)
      if (c == '\n' || c == '\r') c = ' ';
    raw += r + "\n";
    for (size_t t = 1; t < jobs[i].tokens.size(); ++t)  // generated ids (BOS dropped), for tests
      tokens_txt += (t > 1 ? " " : "") + std::to_string(jobs[i].tokens[t]);
    tokens_txt += "\n";
    if (topk_k > 0 && !pm.out_ids) {
      for (size_t t = 0; t < jobs[i].topk_ids.size(); ++t)
        topk_txt += (t > 0 ? " " : "") + std::to_string(jobs[i].topk_ids[t]);
      topk_txt += "\n";
    }
    stats += std::to_string(i) + "\t" + std::to_string(jobs[i].st.steps) + "\t" +
             (jobs[i].st.stop == kStopEos ? "1" : "0") + "\t" + StopName(jobs[i].st.stop) + "\n";
    no_eos += jobs[i].st.stop == kStopEos ? 0 : 1;
  }
  Log("formula-list " + std::to_string(jobs.size()) + " images in " + std::to_string(t_fm) +
      " s, no EOS " + std::to_string(no_eos));
  WriteText(a.output, out, false);
  if (a.output != "stdout" && a.output != "-") {
    fs::path sp = a.output;
    if (sp.extension().empty()) sp += ".txt";
    sp += ".stats.tsv";
    std::ofstream f(sp, std::ios::binary);
    f << stats;
    fs::path rp = a.output;
    if (rp.extension().empty()) rp += ".txt";
    rp += ".raw.txt";
    std::ofstream fr(rp, std::ios::binary);
    fr << raw;
    fs::path tp = a.output;
    if (tp.extension().empty()) tp += ".txt";
    tp += ".tokens.txt";
    std::ofstream ft(tp, std::ios::binary);
    ft << tokens_txt;
    if (topk_k > 0 && !pm.out_ids) {
      fs::path kp = a.output;
      if (kp.extension().empty()) kp += ".txt";
      kp += ".topk.txt";
      std::ofstream fk(kp, std::ios::binary);
      fk << topk_txt;
    }
  }
  return 0;
}

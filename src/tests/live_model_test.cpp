// Tests for src/live/live_model (Live Text selection model).
//
//   live_model_test                 synthetic checks only
//   live_model_test <dir>           also: for every <dir>/X.json with <dir>/X.txt (snipocr markdown
//                                   of the same snip), CopyAll must equal the markdown.
#include "../live/live_model.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

static int g_fail = 0;

static void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
  }
}

static std::string ReadFile(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

static void Synthetic() {
  // Two lines: "ab" + inline formula on line 1, "cd" on line 2, then a display formula alone.
  const std::string json = R"({"width": 200, "height": 120, "spans": [
    {"kind": "text", "cls": null, "box": [0,0,20,10], "text": "ab", "chars": [[0,10],[10,20]], "latex": ""},
    {"kind": "formula", "cls": "inline", "box": [30,0,50,10], "text": "", "latex": "x^2"},
    {"kind": "text", "cls": null, "box": [0,20,20,30], "text": "cé", "chars": [[0,10],[10,20]], "latex": ""},
    {"kind": "formula", "cls": "isolated", "box": [0,40,100,60], "text": "", "latex": "E=mc^2"},
    {"kind": "formula", "cls": "inline", "box": [150,100,160,110], "text": "", "latex": ""}
  ]})";
  live::Result r;
  Check(live::ParseResult(json, r), "parse synthetic");
  Check(r.spans.size() == 4, "empty-latex formula dropped");
  const live::Layout l = live::BuildLayout(r);
  Check(l.lines.size() == 3, "3 lines");
  Check(l.units.size() == 6, "6 units (a b x^2 c e-acute E=mc^2)");
  Check(live::CopyAll(r, l) == "ab $x^2$\nc\xC3\xA9\n$$\nE=mc^2\n$$", "copy all = markdown rules");
  // Drag inside "ab" from the middle of a to the end of b -> "b"... caret after a.
  live::Range s = live::SelectionFor(l, 6, 5, 19, 5);
  Check(live::CopyText(r, l, s) == "b", "drag selects one char: " + live::CopyText(r, l, s));
  // Click on the formula selects it whole.
  s = live::SelectionFor(l, 40, 5, 40, 5);
  Check(live::CopyText(r, l, s) == "$x^2$", "click selects formula");
  // Drag from the left half of b into the formula: b + formula.
  s = live::SelectionFor(l, 12, 5, 32, 5);
  Check(live::CopyText(r, l, s) == "b $x^2$", "drag into formula includes it: " + live::CopyText(r, l, s));
  // Drag across lines: from a's right half to the middle of e-acute.
  s = live::SelectionFor(l, 6, 5, 9, 25);
  Check(live::CopyText(r, l, s) == "b $x^2$\nc", "cross-line drag: " + live::CopyText(r, l, s));
  // Backwards drag gives the same range.
  live::Range s2 = live::SelectionFor(l, 9, 25, 6, 5);
  Check(s2.u0 == s.u0 && s2.u1 == s.u1, "backwards drag");
  // Click on text selects nothing.
  Check(live::SelectionFor(l, 4, 5, 4, 5).empty(), "click on text is empty");
  Check(live::HighlightRects(l, s).size() == 2, "one highlight rect per line");
}

static void CliLayoutParity() {
  // Heading (block 0) + two side-by-side columns (blocks 1 and 2) with CLI layout fields,
  // including moved trailing comma, dropped leading colon and attached punctuation.
  const std::string json = R"({"width": 500, "height": 140, "spans": [
    {"kind": "text", "cls": null, "box": [0,0,480,20], "text": "Heading", "latex": "", "block": 0, "line": 0, "order": 0, "rendered": "Heading"},
    {"kind": "text", "cls": null, "box": [0,30,30,50], "text": "See", "latex": "", "block": 1, "line": 1, "order": 0, "rendered": "See"},
    {"kind": "formula", "cls": "inline", "box": [35,30,80,50], "text": "", "latex": "Q,", "block": 1, "line": 1, "order": 1, "rendered": "$Q$,"},
    {"kind": "text", "cls": null, "box": [280,30,480,50], "text": "Right one", "latex": "", "block": 2, "line": 4, "order": 0, "rendered": "Right one"},
    {"kind": "text", "cls": null, "box": [0,60,30,80], "text": "are", "latex": "", "block": 1, "line": 2, "order": 0, "rendered": "are"},
    {"kind": "formula", "cls": "inline", "box": [35,60,140,80], "text": "", "latex": ":E=mc^2", "block": 1, "line": 2, "order": 1, "rendered": "$E=mc^2$"},
    {"kind": "text", "cls": null, "box": [280,60,480,80], "text": "Right two", "latex": "", "block": 2, "line": 5, "order": 0, "rendered": "Right two"},
    {"kind": "formula", "cls": "inline", "box": [0,90,40,110], "text": "", "latex": "Z,", "block": 1, "line": 3, "order": 0, "rendered": "$Z$"},
    {"kind": "text", "cls": null, "box": [42,90,120,110], "text": ". Just", "latex": "", "block": 1, "line": 3, "order": 1, "rendered": ". Just", "attach": true},
    {"kind": "text", "cls": null, "box": [280,90,480,110], "text": "Right three", "latex": "", "block": 2, "line": 6, "order": 0, "rendered": "Right three"}
  ]})";
  live::Result r;
  Check(live::ParseResult(json, r), "parse cli layout");
  const live::Layout l = live::BuildLayout(r);
  const std::string want = "Heading\nSee $Q$,\nare $E=mc^2$\n$Z$. Just\nRight one\nRight two\nRight three";
  Check(live::CopyAll(r, l) == want, "copy all == cli markdown with moved punct and columns: " + live::CopyAll(r, l));

  // Partial drag in left column across moved-comma formula includes "$Q$,".
  live::Range left_sel = live::SelectionFor(l, 2, 40, 60, 40);
  Check(live::CopyText(r, l, left_sel) == "See $Q$,",
        "partial selection with moved comma: " + live::CopyText(r, l, left_sel));

  // Dragging in the right column stays inside block 2 and never spills into block 1.
  live::Range right_sel = live::SelectionFor(l, 282, 40, 478, 100);
  Check(live::CopyText(r, l, right_sel) == "Right one\nRight two\nRight three",
        "right column drag stays in right column: " + live::CopyText(r, l, right_sel));
  const auto rects = live::HighlightRects(l, right_sel);
  Check(rects.size() == 3, "right column highlight has 3 lines");
  for (const live::Rect& rc : rects)
    Check(rc.x0 >= 280.f, "right column highlight x0 >= 280");
}

int main(int argc, char** argv) {
  Synthetic();
  CliLayoutParity();
  if (argc > 1) {
    int n = 0, same = 0;
    for (const auto& e : fs::directory_iterator(argv[1])) {
      if (e.path().extension() != ".json") continue;
      fs::path md = e.path();
      md.replace_extension(".txt");
      if (!fs::exists(md)) continue;
      live::Result r;
      if (!live::ParseResult(ReadFile(e.path()), r)) {
        Check(false, "parse " + e.path().string());
        continue;
      }
      std::string want = ReadFile(md);
      while (!want.empty() && (want.back() == '\n' || want.back() == '\r')) want.pop_back();
      const std::string got = live::CopyAll(r, live::BuildLayout(r));
      ++n;
      if (got == want) {
        ++same;
      } else {
        size_t i = 0;
        while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
        Check(false, "copy all != markdown: " + e.path().filename().string() + " at byte " +
                         std::to_string(i));
      }
    }
    std::printf("copy all == markdown on %d / %d snips\n", same, n);
  }
  std::printf(g_fail ? "%d check(s) failed\n" : "all checks passed\n", g_fail);
  return g_fail ? 1 : 0;
}

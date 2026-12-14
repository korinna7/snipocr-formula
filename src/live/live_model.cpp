// Live Text selection model, see live_model.h.

#include "live_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>

namespace live {
namespace {

// ---------------------------------------------------------------- minimal JSON (snipocr --json)

struct JVal {
  enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<JVal> items;      // Arr values, Obj values
  std::vector<std::string> keys;  // Obj keys (same index as items)
  const JVal* Get(const char* k) const {
    if (t != Obj) return nullptr;
    for (size_t i = 0; i < keys.size(); ++i)
      if (keys[i] == k) return &items[i];
    return nullptr;
  }
};

class JParser {
 public:
  JParser(const char* p, const char* e) : p_(p), e_(e) {}
  bool Parse(JVal& v) {
    Value(v);
    Ws();
    return ok_ && p_ == e_;
  }

 private:
  const char* p_;
  const char* e_;
  bool ok_ = true;
  int depth_ = 0;

  void Ws() {
    while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
  }
  bool Lit(const char* w) {
    const size_t n = std::strlen(w);
    if ((size_t)(e_ - p_) < n || std::memcmp(p_, w, n) != 0) return false;
    p_ += n;
    return true;
  }
  static void PutUtf8(std::string& s, uint32_t c) {
    if (c < 0x80) {
      s += (char)c;
    } else if (c < 0x800) {
      s += (char)(0xC0 | (c >> 6));
      s += (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      s += (char)(0xE0 | (c >> 12));
      s += (char)(0x80 | ((c >> 6) & 0x3F));
      s += (char)(0x80 | (c & 0x3F));
    } else {
      s += (char)(0xF0 | (c >> 18));
      s += (char)(0x80 | ((c >> 12) & 0x3F));
      s += (char)(0x80 | ((c >> 6) & 0x3F));
      s += (char)(0x80 | (c & 0x3F));
    }
  }
  bool Hex4(uint32_t& out) {
    if (e_ - p_ < 4) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = *p_++;
      out <<= 4;
      if (c >= '0' && c <= '9') out |= (uint32_t)(c - '0');
      else if (c >= 'a' && c <= 'f') out |= (uint32_t)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') out |= (uint32_t)(c - 'A' + 10);
      else return false;
    }
    return true;
  }
  void String(std::string& s) {
    ++p_;  // opening quote
    while (p_ < e_ && *p_ != '"') {
      if (*p_ != '\\') {
        s += *p_++;
        continue;
      }
      if (++p_ >= e_) break;
      const char c = *p_++;
      switch (c) {
        case 'n': s += '\n'; break;
        case 't': s += '\t'; break;
        case 'r': s += '\r'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'u': {
          uint32_t u = 0;
          if (!Hex4(u)) { ok_ = false; return; }
          if (u >= 0xD800 && u < 0xDC00 && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
            p_ += 2;
            uint32_t lo = 0;
            if (!Hex4(lo)) { ok_ = false; return; }
            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
          }
          PutUtf8(s, u);
          break;
        }
        default: s += c; break;  // \" \\ \/
      }
    }
    if (p_ >= e_) { ok_ = false; return; }
    ++p_;  // closing quote
  }
  void Value(JVal& v) {
    Ws();
    if (!ok_ || p_ >= e_ || ++depth_ > 64) { ok_ = false; return; }
    const char c = *p_;
    if (c == '{') {
      v.t = JVal::Obj;
      ++p_;
      Ws();
      if (p_ < e_ && *p_ == '}') { ++p_; --depth_; return; }
      for (;;) {
        Ws();
        if (p_ >= e_ || *p_ != '"') { ok_ = false; return; }
        v.keys.emplace_back();
        String(v.keys.back());
        Ws();
        if (p_ >= e_ || *p_ != ':') { ok_ = false; return; }
        ++p_;
        v.items.emplace_back();
        Value(v.items.back());
        if (!ok_) return;
        Ws();
        if (p_ < e_ && *p_ == ',') { ++p_; continue; }
        if (p_ < e_ && *p_ == '}') { ++p_; break; }
        ok_ = false;
        return;
      }
    } else if (c == '[') {
      v.t = JVal::Arr;
      ++p_;
      Ws();
      if (p_ < e_ && *p_ == ']') { ++p_; --depth_; return; }
      for (;;) {
        v.items.emplace_back();
        Value(v.items.back());
        if (!ok_) return;
        Ws();
        if (p_ < e_ && *p_ == ',') { ++p_; continue; }
        if (p_ < e_ && *p_ == ']') { ++p_; break; }
        ok_ = false;
        return;
      }
    } else if (c == '"') {
      v.t = JVal::Str;
      String(v.s);
    } else if (Lit("true")) {
      v.t = JVal::Bool;
      v.b = true;
    } else if (Lit("false")) {
      v.t = JVal::Bool;
    } else if (Lit("null")) {
      v.t = JVal::Null;
    } else {
      char buf[64];
      size_t n = 0;
      while (p_ < e_ && n < sizeof(buf) - 1 &&
             (std::strchr("+-.eE", *p_) || (*p_ >= '0' && *p_ <= '9')))
        buf[n++] = *p_++;
      buf[n] = '\0';
      char* end = nullptr;
      v.t = JVal::Num;
      v.n = std::strtod(buf, &end);
      if (!n || end != buf + n) ok_ = false;
    }
    --depth_;
  }
};

}  // namespace

bool ParseResult(const std::string& json, Result& r) {
  JVal root;
  JParser jp(json.data(), json.data() + json.size());
  if (!jp.Parse(root) || root.t != JVal::Obj) return false;
  const JVal* w = root.Get("width");
  const JVal* h = root.Get("height");
  const JVal* spans = root.Get("spans");
  if (!w || !h || !spans || spans->t != JVal::Arr) return false;
  r.w = (int)w->n;
  r.h = (int)h->n;
  r.spans.clear();
  bool has_layout = false;
  for (const JVal& sv : spans->items) {
    if (const JVal* ln = sv.Get("line"); ln && ln->t == JVal::Num && (int)ln->n >= 0) {
      has_layout = true;
      break;
    }
  }
  for (const JVal& sv : spans->items) {
    Span s;
    const JVal* kind = sv.Get("kind");
    const JVal* box = sv.Get("box");
    if (!kind || !box || box->t != JVal::Arr || box->items.size() != 4) continue;
    s.formula = kind->s == "formula";
    if (const JVal* c = sv.Get("cls")) s.isolated = c->s == "isolated";
    s.x0 = (float)box->items[0].n;
    s.y0 = (float)box->items[1].n;
    s.x1 = (float)box->items[2].n;
    s.y1 = (float)box->items[3].n;
    if (const JVal* t = sv.Get("text")) s.text = t->s;
    if (const JVal* l = sv.Get("latex")) s.latex = l->s;
    if (const JVal* ch = sv.Get("chars"); ch && ch->t == JVal::Arr)
      for (const JVal& c : ch->items)
        if (c.t == JVal::Arr && c.items.size() == 2)
          s.chars.push_back({(float)c.items[0].n, (float)c.items[1].n});
    if (const JVal* bl = sv.Get("block"); bl && bl->t == JVal::Num) s.block = (int)bl->n;
    if (const JVal* ln = sv.Get("line"); ln && ln->t == JVal::Num) s.line = (int)ln->n;
    if (const JVal* ord = sv.Get("order"); ord && ord->t == JVal::Num) s.order = (int)ord->n;
    if (const JVal* rnd = sv.Get("rendered"); rnd && rnd->t == JVal::Str) s.rendered = rnd->s;
    if (const JVal* att = sv.Get("attach"); att && att->t == JVal::Bool) s.attach_prev = att->b;
    if (has_layout) {
      if (s.line < 0 || s.rendered.empty()) continue;
      if (!s.formula && s.text.empty()) continue;
    } else {
      if (s.formula ? s.latex.empty() : s.text.empty()) continue;  // not in the markdown either
    }
    r.spans.push_back(std::move(s));
  }
  return r.w > 0 && r.h > 0;
}

namespace {

size_t Utf8Len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  if ((c >> 3) == 0x1E) return 4;
  return 1;
}

// snipocr WrapLatex.
std::string WrapLatex(const std::string& latex, bool isolated, bool alone) {
  std::string s = latex;
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  if (s.empty()) return s;
  if (alone && isolated) return "$$\n" + s + "\n$$";
  if (s.size() >= 2 && s.front() == '$') return s;
  return "$" + s + "$";
}

}  // namespace

Layout BuildLayout(const Result& r) {
  Layout L;
  bool use_cli = !r.spans.empty();
  for (const Span& s : r.spans) {
    if (s.line < 0) {
      use_cli = false;
      break;
    }
  }
  if (use_cli) {
    std::vector<int> order(r.spans.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::sort(order.begin(), order.end(), [&](int ia, int ib) {
      const Span& a = r.spans[(size_t)ia];
      const Span& b = r.spans[(size_t)ib];
      return std::make_tuple(a.line, a.order, a.x0, ia) < std::make_tuple(b.line, b.order, b.x0, ib);
    });
    int cur_line = -1;
    for (int si : order) {
      const Span& s = r.spans[(size_t)si];
      if (L.lines.empty() || s.line != cur_line) {
        Line line;
        line.block = std::max(0, s.block);
        L.lines.push_back(std::move(line));
        cur_line = s.line;
      }
      L.lines.back().spans.push_back(si);
    }
  } else {
    // Legacy fallback when JSON has no CLI layout fields.
    std::vector<int> order(r.spans.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    auto span_key = [&](int idx) {
      const Span& s = r.spans[(size_t)idx];
      return std::make_tuple(0.5f * (s.y0 + s.y1), s.x0, s.y0, s.x1, idx);
    };
    std::sort(order.begin(), order.end(), [&](int ia, int ib) { return span_key(ia) < span_key(ib); });
    for (int si : order) {
      const Span& p = r.spans[(size_t)si];
      const float ph = std::max(1.f, p.y1 - p.y0);
      const float pyc = 0.5f * (p.y0 + p.y1);
      int best_li = -1;
      float best_inter = -1.f, best_ratio = -1.f, best_dist = 0.f;
      for (int li = 0; li < (int)L.lines.size(); ++li) {
        const Line& ln = L.lines[(size_t)li];
        const float inter = std::max(0.f, std::min(p.y1, ln.y1) - std::max(p.y0, ln.y0));
        const float minh = std::max(1.f, std::min(ph, ln.y1 - ln.y0));
        if (inter < 0.5f * minh) continue;
        const float ratio = inter / minh;
        const float dist = std::fabs(pyc - 0.5f * (ln.y0 + ln.y1));
        const bool better = best_li < 0 || inter > best_inter ||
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
        Line& ln = L.lines[(size_t)best_li];
        ln.spans.push_back(si);
        ln.y0 = std::min(ln.y0, p.y0);
        ln.y1 = std::max(ln.y1, p.y1);
      } else {
        Line line;
        line.spans.push_back(si);
        line.y0 = p.y0;
        line.y1 = p.y1;
        L.lines.push_back(std::move(line));
      }
    }
    for (Line& line : L.lines) {
      std::sort(line.spans.begin(), line.spans.end(), [&](int a, int b) {
        const Span& sa = r.spans[(size_t)a];
        const Span& sb = r.spans[(size_t)b];
        return std::make_tuple(sa.x0, sa.y0, sa.x1) < std::make_tuple(sb.x0, sb.y0, sb.x1);
      });
    }
    std::sort(L.lines.begin(), L.lines.end(), [&](const Line& a, const Line& b) {
      return std::make_tuple(0.5f * (a.y0 + a.y1), a.y0, r.spans[(size_t)a.spans[0]].x0) <
             std::make_tuple(0.5f * (b.y0 + b.y1), b.y0, r.spans[(size_t)b.spans[0]].x0);
    });
  }

  for (size_t li = 0; li < L.lines.size(); ++li) {
    Line& line = L.lines[li];
    line.alone_display = line.spans.size() == 1 && r.spans[(size_t)line.spans[0]].formula &&
                         r.spans[(size_t)line.spans[0]].isolated;
    line.u0 = (int)L.units.size();
    line.x0 = 1e30f;
    line.y0 = 1e30f;
    line.x1 = -1e30f;
    line.y1 = -1e30f;
    for (int si : line.spans) {
      const Span& s = r.spans[(size_t)si];
      line.x0 = std::min(line.x0, s.x0);
      line.y0 = std::min(line.y0, s.y0);
      line.x1 = std::max(line.x1, s.x1);
      line.y1 = std::max(line.y1, s.y1);
      if (s.formula) {
        Unit u;
        u.span = si;
        u.line = (int)li;
        u.formula = true;
        u.x0 = s.x0;
        u.y0 = s.y0;
        u.x1 = s.x1;
        u.y1 = s.y1;
        L.units.push_back(u);
        continue;
      }
      std::vector<std::pair<size_t, size_t>> cps;
      for (size_t i = 0; i < s.text.size();) {
        const size_t n = std::min(Utf8Len((unsigned char)s.text[i]), s.text.size() - i);
        cps.push_back({i, i + n});
        i += n;
      }
      const bool have = s.chars.size() == cps.size();
      for (size_t k = 0; k < cps.size(); ++k) {
        Unit u;
        u.span = si;
        u.line = (int)li;
        u.b0 = cps[k].first;
        u.b1 = cps[k].second;
        if (have) {
          u.x0 = s.chars[k][0];
          u.x1 = s.chars[k][1];
        } else {  // no character ranges: spread the code points evenly over the box
          const float w = (s.x1 - s.x0) / (float)cps.size();
          u.x0 = s.x0 + w * (float)k;
          u.x1 = u.x0 + w;
        }
        u.y0 = s.y0;
        u.y1 = s.y1;
        L.units.push_back(u);
      }
    }
    line.u1 = (int)L.units.size();
  }
  return L;
}

int CaretAt(const Layout& l, float x, float y, int* formula) {
  if (formula) *formula = -1;
  if (l.lines.empty()) return 0;
  auto dist1 = [](float v, float lo, float hi) {
    return v < lo ? lo - v : (v > hi ? v - hi : 0.f);
  };
  struct BlockBox {
    int id = 0;
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
  };
  std::vector<BlockBox> bbs;
  for (const Line& ln : l.lines) {
    BlockBox* bb = nullptr;
    for (BlockBox& b : bbs)
      if (b.id == ln.block) {
        bb = &b;
        break;
      }
    if (!bb) {
      bbs.push_back({ln.block, ln.x0, ln.y0, ln.x1, ln.y1});
    } else {
      bb->x0 = std::min(bb->x0, ln.x0);
      bb->y0 = std::min(bb->y0, ln.y0);
      bb->x1 = std::max(bb->x1, ln.x1);
      bb->y1 = std::max(bb->y1, ln.y1);
    }
  }
  int best_block = bbs[0].id;
  float best_bdist = 1e30f;
  for (const BlockBox& bb : bbs) {
    const float dx = dist1(x, bb.x0, bb.x1);
    const float dy = dist1(y, bb.y0, bb.y1);
    const float d2 = dx * dx + dy * dy;
    if (d2 < best_bdist) {
      best_bdist = d2;
      best_block = bb.id;
    }
  }
  // Line in the winning block containing y (then nearest horizontally).
  int best = 0;
  float bd_y = 1e30f, bd_x = 1e30f;
  for (size_t i = 0; i < l.lines.size(); ++i) {
    const Line& ln = l.lines[i];
    if (ln.block != best_block) continue;
    const float dy = dist1(y, ln.y0, ln.y1);
    const float dx = dist1(x, ln.x0, ln.x1);
    if (dy < bd_y || (dy == bd_y && dx < bd_x)) {
      bd_y = dy;
      bd_x = dx;
      best = (int)i;
    }
  }
  const Line& ln = l.lines[(size_t)best];
  if (ln.u1 <= ln.u0) return ln.u0;
  for (int u = ln.u0; u < ln.u1; ++u) {
    const Unit& un = l.units[(size_t)u];
    if (x < un.x0) return u;  // in the gap before this unit (or left of the line)
    if (x < un.x1) {
      if (un.formula) {
        if (formula) *formula = u;
        return u;
      }
      return x < 0.5f * (un.x0 + un.x1) ? u : u + 1;
    }
  }
  return ln.u1;
}

Range SelectionFor(const Layout& l, float ax, float ay, float bx, float by) {
  int fa = -1, fb = -1;
  const int a = CaretAt(l, ax, ay, &fa);
  const int b = CaretAt(l, bx, by, &fb);
  Range r{std::min(a, b), std::max(a, b)};
  for (int f : {fa, fb}) {
    if (f < 0) continue;
    r.u0 = std::min(r.u0, f);
    r.u1 = std::max(r.u1, f + 1);
  }
  return r;
}

std::string CopyText(const Result& r, const Layout& l, Range sel) {
  std::string out;
  bool first_line = true;
  for (const Line& ln : l.lines) {
    const int u0 = std::max(sel.u0, ln.u0), u1 = std::min(sel.u1, ln.u1);
    if (u1 <= u0) continue;
    if (!first_line) out += "\n";
    first_line = false;
    bool first_chunk = true;
    int u = u0;
    while (u < u1) {
      const int si = l.units[(size_t)u].span;
      const Span& s = r.spans[(size_t)si];
      int v = u;
      while (v < u1 && l.units[(size_t)v].span == si) ++v;
      std::string chunk;
      if (s.formula) {
        chunk = !s.rendered.empty() ? s.rendered : WrapLatex(s.latex, s.isolated, ln.alone_display);
      } else {
        const size_t b0 = l.units[(size_t)u].b0, b1 = l.units[(size_t)(v - 1)].b1;
        chunk = s.text.substr(b0, b1 - b0);
      }
      if (!first_chunk && !ln.alone_display && !s.attach_prev) out += " ";
      first_chunk = false;
      out += chunk;
      u = v;
    }
  }
  return out;
}

std::vector<Rect> HighlightRects(const Layout& l, Range sel) {
  std::vector<Rect> out;
  for (const Line& ln : l.lines) {
    const int u0 = std::max(sel.u0, ln.u0), u1 = std::min(sel.u1, ln.u1);
    if (u1 <= u0) continue;
    Rect rc{1e30f, 1e30f, -1e30f, -1e30f};
    for (int u = u0; u < u1; ++u) {
      const Unit& un = l.units[(size_t)u];
      rc.x0 = std::min(rc.x0, un.x0);
      rc.y0 = std::min(rc.y0, un.y0);
      rc.x1 = std::max(rc.x1, un.x1);
      rc.y1 = std::max(rc.y1, un.y1);
    }
    out.push_back(rc);
  }
  return out;
}

}  // namespace live

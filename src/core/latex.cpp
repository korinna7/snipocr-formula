// plus-M vocabulary, token decoding and UniMER LaTeX post-processing.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "latex.h"
#include "util.h"

static std::string Unescape(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) {
      const char c = s[++i];
      if (c == 'n')
        o.push_back('\n');
      else if (c == 't')
        o.push_back('\t');
      else
        o.push_back(c);
    } else {
      o.push_back(s[i]);
    }
  }
  return o;
}

std::vector<std::string> LoadVocab(const fs::path& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open vocab " + path.string());
  std::vector<std::string> v;  // sized by the largest id; the caller checks it against the logits
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const int id = std::stoi(line.substr(0, tab));
    if (id < 0) continue;
    if ((size_t)id >= v.size()) v.resize(id + 1);
    v[id] = Unescape(line.substr(tab + 1));
  }
  return v;
}

// GPT-2 / HuggingFace ByteLevel: unicode codepoint -> raw byte.
static uint8_t UnicodeToByte(uint32_t cp) {
  static uint8_t table[512];
  static bool once = false;
  if (!once) {
    std::fill(std::begin(table), std::end(table), 0);
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == std::end(bs)) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
      if (cs[i] >= 0 && cs[i] < 512) table[cs[i]] = (uint8_t)bs[i];
    }
    once = true;
  }
  if (cp < 512) return table[cp];
  return (uint8_t)cp;
}

static std::string Utf8FromCodepoints(const std::u32string& cps) {
  std::string bytes;
  bytes.reserve(cps.size());
  for (char32_t c : cps) bytes.push_back((char)UnicodeToByte((uint32_t)c));
  return bytes;
}

std::u32string Utf8ToU32(const std::string& s) {
  std::u32string o;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    uint32_t cp = 0;
    size_t n = 1;
    if (c < 0x80) {
      cp = c;
    } else if ((c >> 5) == 0x6 && i + 1 < s.size()) {
      cp = ((c & 0x1f) << 6) | ((unsigned char)s[i + 1] & 0x3f);
      n = 2;
    } else if ((c >> 4) == 0xe && i + 2 < s.size()) {
      cp = ((c & 0x0f) << 12) | (((unsigned char)s[i + 1] & 0x3f) << 6) |
           ((unsigned char)s[i + 2] & 0x3f);
      n = 3;
    } else if ((c >> 3) == 0x1e && i + 3 < s.size()) {
      cp = ((c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3f) << 12) |
           (((unsigned char)s[i + 2] & 0x3f) << 6) | ((unsigned char)s[i + 3] & 0x3f);
      n = 4;
    } else {
      cp = c;
    }
    o.push_back((char32_t)cp);
    i += n;
  }
  return o;
}

// Token ids -> text as the tokenizer decodes it (no space clean-up).
std::string DecodeRaw(const std::vector<std::string>& vocab,
                             const std::vector<int64_t>& tokens, int64_t special_max_id) {
  std::string cat;
  for (int64_t id : tokens) {
    if (id >= 0 && id <= special_max_id) continue;
    if (id < 0 || (size_t)id >= vocab.size()) continue;
    cat += vocab[(size_t)id];
  }
  return Utf8FromCodepoints(Utf8ToU32(cat));
}

// Real UTF-8 encoder. Utf8FromCodepoints is the GPT-2 byte-level map, not this.
static std::string EncodeUtf8(const std::u32string& cps) {
  std::string o;
  o.reserve(cps.size());
  for (char32_t cp : cps) {
    const uint32_t c = (uint32_t)cp;
    if (c < 0x80u) {
      o.push_back((char)c);
    } else if (c < 0x800u) {
      o.push_back((char)(0xC0u | (c >> 6)));
      o.push_back((char)(0x80u | (c & 0x3Fu)));
    } else if (c < 0x10000u) {
      o.push_back((char)(0xE0u | (c >> 12)));
      o.push_back((char)(0x80u | ((c >> 6) & 0x3Fu)));
      o.push_back((char)(0x80u | (c & 0x3Fu)));
    } else {
      o.push_back((char)(0xF0u | ((c >> 18) & 0x07u)));
      o.push_back((char)(0x80u | ((c >> 12) & 0x3Fu)));
      o.push_back((char)(0x80u | ((c >> 6) & 0x3Fu)));
      o.push_back((char)(0x80u | (c & 0x3Fu)));
    }
  }
  return o;
}

static bool IsAsciiLetterCp(char32_t c) {
  return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z');
}

static bool IsAsciiWsCp(char32_t c) {
  return c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == U'\f' || c == U'\v';
}

static bool IsUnicodeLetterCp(char32_t c) {
  if (IsAsciiLetterCp(c)) return true;
  if (c < 0x80) return false;
  if ((c >= 0x00C0 && c <= 0x00D6) || (c >= 0x00D8 && c <= 0x00F6) ||
      (c >= 0x00F8 && c <= 0x02AF))
    return true;
  if ((c >= 0x0370 && c <= 0x03FF) || (c >= 0x0400 && c <= 0x04FF)) return true;
  if ((c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF)) return true;
  if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) ||
      (c >= 0xF900 && c <= 0xFAFF))
    return true;
  return false;
}

// Python 3 UNICODE `[\W_^\d]`: ASCII non-letters; Unicode letters stay out.
static bool IsNoletterCp(char32_t c) {
  if (IsAsciiLetterCp(c)) return false;
  if (c < 0x80) return true;
  if (IsUnicodeLetterCp(c)) return false;
  return true;
}

static bool StartsWithAscii(const std::u32string& s, size_t i, const char* ascii) {
  for (size_t k = 0; ascii[k]; ++k) {
    if (i + k >= s.size() || s[i + k] != (char32_t)(unsigned char)ascii[k]) return false;
  }
  return true;
}

static size_t AsciiLen(const char* ascii) {
  size_t n = 0;
  while (ascii[n]) ++n;
  return n;
}

// PaddleX 3.7.2 UniMERNetDecode.remove_chinese_text_wrapping, then global `"`.
static std::u32string RemoveChineseTextWrapping(const std::u32string& s) {
  std::u32string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    if (s[i] == U'\\' && StartsWithAscii(s, i + 1, "text")) {
      const size_t after = i + 1 + 4;
      if (after < n && IsAsciiLetterCp(s[after])) {
        out.push_back(s[i]);
        ++i;
        continue;
      }
      size_t j = after;
      while (j < n && IsAsciiWsCp(s[j])) ++j;
      if (j < n && s[j] == U'{') {
        size_t k = j + 1;
        bool has_cjk = false;
        bool bad = false;
        while (k < n && s[k] != U'}') {
          if (s[k] == U'{') {
            bad = true;
            break;
          }
          if (s[k] >= 0x4E00 && s[k] <= 0x9FFF) has_cjk = true;
          ++k;
        }
        if (!bad && k < n && s[k] == U'}' && has_cjk) {
          out.append(s, j + 1, k - (j + 1));
          i = k + 1;
          continue;
        }
      }
    }
    out.push_back(s[i]);
    ++i;
  }
  std::u32string stripped;
  stripped.reserve(out.size());
  for (char32_t c : out)
    if (c != U'"') stripped.push_back(c);
  return stripped;
}

// `\mathrm {T N F}` -> `\mathrm{TNF}` (PaddleX LaTeXOCRDecode.post_process /
// original UniMER normalize_text). The `{` must have a space before it;
// `\mathrm{T N F}` is left to the space-collapse loop.
static std::u32string StripTextCommandSpaces(const std::u32string& s) {
  static const char* kCmds[] = {"operatorname", "mathrm", "mathbf", "text"};
  std::u32string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    if (s[i] == U'\\') {
      const char* matched = nullptr;
      size_t cmd_len = 0;
      for (const char* cmd : kCmds) {
        const size_t cl = AsciiLen(cmd);
        if (StartsWithAscii(s, i + 1, cmd)) {
          const size_t endc = i + 1 + cl;
          if (endc < n && IsAsciiLetterCp(s[endc])) continue;
          matched = cmd;
          cmd_len = cl;
          break;
        }
      }
      if (matched) {
        const size_t j = i + 1 + cmd_len;
        auto try_open = [&](size_t k) -> size_t {
          if (k < n && s[k] == U'*') ++k;
          if (k >= n || s[k] != U' ') return (size_t)-1;
          ++k;
          if (k >= n || s[k] != U'{') return (size_t)-1;
          return k;
        };
        size_t brace = (size_t)-1;
        if (j < n && IsAsciiWsCp(s[j])) brace = try_open(j + 1);
        if (brace == (size_t)-1) brace = try_open(j);
        if (brace != (size_t)-1) {
          size_t k = brace + 1;
          size_t found = (size_t)-1;
          while (k < n && s[k] != U'\n') {
            if (s[k] == U'}') {
              found = k;
              break;
            }
            ++k;
          }
          if (found != (size_t)-1) {
            for (size_t p = i; p <= found; ++p)
              if (s[p] != U' ') out.push_back(s[p]);
            i = found + 1;
            continue;
          }
        }
      }
    }
    out.push_back(s[i]);
    ++i;
  }
  return out;
}

// One Python re.sub of `(?!\\ )?(left)\s+?(right)` -> `\1\2`, left-to-right,
// non-overlapping, `\s+?` non-greedy. protect_bs is the `(?!\\ )` lookahead.
template <typename LeftPred, typename RightPred>
static std::u32string SubAdj(const std::u32string& s, LeftPred left, RightPred right,
                             bool protect_bs) {
  std::u32string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const char32_t ch = s[i];
    if (left(ch) && i + 1 < n && IsAsciiWsCp(s[i + 1])) {
      if (protect_bs && ch == U'\\' && s[i + 1] == U' ') {
        out.push_back(ch);
        ++i;
        continue;
      }
      bool matched = false;
      size_t L = 1;
      while (i + 1 + L <= n) {
        bool all_ws = true;
        for (size_t t = 0; t < L; ++t) {
          if (!IsAsciiWsCp(s[i + 1 + t])) {
            all_ws = false;
            break;
          }
        }
        if (!all_ws) break;
        const size_t rpos = i + 1 + L;
        if (rpos < n && right(s[rpos])) {
          out.push_back(ch);
          out.push_back(s[rpos]);
          i = rpos + 1;
          matched = true;
          break;
        }
        ++L;
        if (i + L >= n || !IsAsciiWsCp(s[i + L])) break;
      }
      if (matched) continue;
    }
    out.push_back(ch);
    ++i;
  }
  return out;
}

static std::u32string CollapseSpaces(std::u32string s) {
  while (true) {
    std::u32string news =
        SubAdj(s, IsNoletterCp, IsNoletterCp, true);
    news = SubAdj(news, IsNoletterCp, IsAsciiLetterCp, true);
    news = SubAdj(news, IsAsciiLetterCp, IsNoletterCp, false);
    if (news == s) return news;
    s.swap(news);
  }
}

// UniMER / Paddle LaTeX post-process. PaddleX 3.7.2
// paddlex/inference/models/formula_recognition/processors.py:
// UniMERNetDecode.remove_chinese_text_wrapping, then the original UniMER
// space cleanup (LaTeXOCRDecode.post_process in the same file; PaddleOCR
// UniMERNetDecode.normalize). ftfy.fix_text is a no-op on plus-M output.
std::string UnimerPostProcess(const std::string& text) {
  std::u32string s = Utf8ToU32(text);
  s = RemoveChineseTextWrapping(s);
  s = StripTextCommandSpaces(s);
  s = CollapseSpaces(s);
  return EncodeUtf8(s);
}

std::string DecodeTokens(const std::vector<std::string>& vocab,
                                const std::vector<int64_t>& tokens, const FormulaModelConfig& cfg) {
  return UnimerPostProcess(DecodeRaw(vocab, tokens, cfg.special_max_id));
}

namespace {

enum class TokKind { kSpace, kPunct, kCmd, kEscSym, kGroup, kEmptyGroup, kOther };

struct LatexTok {
  TokKind kind;
  size_t pos;
  size_t end;
};

bool IsAsciiWsByte(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool IsEdgeSentencePunct(char c) {
  return c == ',' || c == '.' || c == ';' || c == ':' || c == '!' || c == '?';
}

// Finds the matching '}' for '{' at `open`, skipping backslash-escaped characters.
size_t FindMatchingBrace(const std::string& s, size_t open) {
  int depth = 0;
  for (size_t i = open; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) {
      ++i;
      continue;
    }
    if (s[i] == '{') {
      ++depth;
    } else if (s[i] == '}') {
      if (--depth == 0) return i;
    }
  }
  return std::string::npos;
}

bool IsEmptyBraceSpan(const std::string& s, size_t lo, size_t hi) {
  for (size_t i = lo; i < hi; ++i) {
    const unsigned char c = (unsigned char)s[i];
    if (IsAsciiWsByte(c) || c == '~') continue;
    if (c == '{') {
      const size_t close = FindMatchingBrace(s, i);
      if (close == std::string::npos || close >= hi) return false;
      if (!IsEmptyBraceSpan(s, i + 1, close)) return false;
      i = close;
      continue;
    }
    return false;
  }
  return true;
}

std::vector<LatexTok> TokenizeTopLevel(const std::string& s) {
  std::vector<LatexTok> toks;
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = (unsigned char)s[i];
    if (IsAsciiWsByte(c) || c == '~') {
      toks.push_back({TokKind::kSpace, i, i + 1});
      ++i;
    } else if (c == '\\') {
      if (i + 1 < n && std::isalpha((unsigned char)s[i + 1])) {
        size_t j = i + 2;
        while (j < n && std::isalpha((unsigned char)s[j])) ++j;
        toks.push_back({TokKind::kCmd, i, j});
        i = j;
      } else {
        const size_t end = (i + 1 < n) ? i + 2 : i + 1;
        toks.push_back({TokKind::kEscSym, i, end});
        i = end;
      }
    } else if (c == '{') {
      const size_t close = FindMatchingBrace(s, i);
      if (close != std::string::npos) {
        const bool empty = IsEmptyBraceSpan(s, i + 1, close);
        toks.push_back({empty ? TokKind::kEmptyGroup : TokKind::kGroup, i, close + 1});
        i = close + 1;
      } else {
        toks.push_back({TokKind::kOther, i, i + 1});
        ++i;
      }
    } else if (IsEdgeSentencePunct((char)c)) {
      toks.push_back({TokKind::kPunct, i, i + 1});
      ++i;
    } else {
      toks.push_back({TokKind::kOther, i, i + 1});
      ++i;
    }
  }
  return toks;
}

}  // namespace

InlinePunct SplitInlineEdgePunct(const std::string& latex) {
  const std::vector<LatexTok> toks = TokenizeTopLevel(latex);
  if (toks.empty()) return {"", latex, ""};
  size_t L = 0, R = toks.size();
  std::string leading;
  while (L < R) {
    size_t i = L;
    while (i < R && (toks[i].kind == TokKind::kSpace || toks[i].kind == TokKind::kEmptyGroup)) ++i;
    if (i >= R || toks[i].kind != TokKind::kPunct) break;
    const char c = latex[toks[i].pos];
    if (c == '.' && i + 1 < R && toks[i + 1].kind == TokKind::kPunct && latex[toks[i + 1].pos] == '.')
      break;
    if (c == '.' && i + 1 < R && toks[i + 1].kind == TokKind::kOther &&
        std::isdigit((unsigned char)latex[toks[i + 1].pos]))
      break;
    if (c == ':' && i + 1 < R && toks[i + 1].kind == TokKind::kOther && latex[toks[i + 1].pos] == '=')
      break;
    leading.push_back(c);
    L = i + 1;
  }
  if (!leading.empty()) {
    while (L < R && (toks[L].kind == TokKind::kSpace || toks[L].kind == TokKind::kEmptyGroup)) ++L;
  }

  std::string trail_rev;
  while (R > L) {
    size_t j = R;
    while (j > L && (toks[j - 1].kind == TokKind::kSpace || toks[j - 1].kind == TokKind::kEmptyGroup))
      --j;
    if (j == L || toks[j - 1].kind != TokKind::kPunct) break;
    const size_t p = j - 1;
    const char c = latex[toks[p].pos];
    if (c == '.' && p > L && toks[p - 1].kind == TokKind::kPunct && latex[toks[p - 1].pos] == '.')
      break;
    size_t prev = p;
    while (prev > L && toks[prev - 1].kind == TokKind::kSpace) --prev;
    if (prev > L && toks[prev - 1].kind == TokKind::kOther &&
        (latex[toks[prev - 1].pos] == '^' || latex[toks[prev - 1].pos] == '_'))
      break;
    trail_rev.push_back(c);
    R = p;
  }
  const std::string trailing(trail_rev.rbegin(), trail_rev.rend());
  if (!trailing.empty()) {
    while (R > L) {
      if (toks[R - 1].kind == TokKind::kSpace) {
        --R;
        continue;
      }
      if (toks[R - 1].kind == TokKind::kEmptyGroup) {
        size_t prev = R - 1;
        while (prev > L && toks[prev - 1].kind == TokKind::kSpace) --prev;
        const bool bound =
            prev > L &&
            (toks[prev - 1].kind == TokKind::kCmd ||
             (toks[prev - 1].kind == TokKind::kOther &&
              (latex[toks[prev - 1].pos] == '^' || latex[toks[prev - 1].pos] == '_')));
        if (!bound) {
          --R;
          continue;
        }
      }
      break;
    }
  }
  if (leading.empty() && trailing.empty()) return {"", latex, ""};
  if (L >= R) return {"", latex, ""};
  return {leading, latex.substr(toks[L].pos, toks[R - 1].end - toks[L].pos), trailing};
}

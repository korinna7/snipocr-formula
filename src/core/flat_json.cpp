// Minimal parser for flat JSON config files (model.json, det.json, rec.json, *.tuning.json).

#include "flat_json.h"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

class Parser {
 public:
  Parser(const std::string& s, const std::string& path) : s_(s), path_(path) {}

  std::vector<std::pair<std::string, Value>> ParseObject() {
    std::vector<std::pair<std::string, Value>> kv;
    Ws();
    Expect('{');
    Ws();
    if (Peek() == '}') {
      ++i_;
    } else {
      for (;;) {
        Ws();
        std::string key = ParseString();
        Ws();
        Expect(':');
        Ws();
        kv.emplace_back(std::move(key), ParseValue());
        Ws();
        if (Peek() == ',') {
          ++i_;
          continue;
        }
        Expect('}');
        break;
      }
    }
    Ws();
    if (i_ != s_.size()) Fail("trailing data");
    return kv;
  }

 private:
  [[noreturn]] void Fail(const std::string& why) const {
    throw std::runtime_error("malformed config " + path_ + ": " + why + " at byte " + std::to_string(i_));
  }
  char Peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
  void Ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
  }
  void Expect(char c) {
    if (Peek() != c) Fail(std::string("expected '") + c + "'");
    ++i_;
  }
  std::string ParseString() {
    Expect('"');
    std::string o;
    for (;;) {
      if (i_ >= s_.size()) Fail("unterminated string");
      const char c = s_[i_++];
      if (c == '"') break;
      if (c != '\\') {
        o.push_back(c);
        continue;
      }
      if (i_ >= s_.size()) Fail("unterminated string");
      const char e = s_[i_++];
      switch (e) {
        case '"': o.push_back('"'); break;
        case '\\': o.push_back('\\'); break;
        case '/': o.push_back('/'); break;
        case 'n': o.push_back('\n'); break;
        case 't': o.push_back('\t'); break;
        case 'r': o.push_back('\r'); break;
        case 'b': o.push_back('\b'); break;
        case 'f': o.push_back('\f'); break;
        case 'u': {  // keep BMP code points as UTF-8
          if (i_ + 4 > s_.size()) Fail("bad \\u escape");
          unsigned cp = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
            else Fail("bad \\u escape");
          }
          if (cp < 0x80) {
            o.push_back((char)cp);
          } else if (cp < 0x800) {
            o.push_back((char)(0xC0 | (cp >> 6)));
            o.push_back((char)(0x80 | (cp & 0x3F)));
          } else {
            o.push_back((char)(0xE0 | (cp >> 12)));
            o.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back((char)(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default: Fail("bad escape");
      }
    }
    return o;
  }
  double ParseNumber() {
    const char* b = s_.c_str() + i_;
    char* end = nullptr;
    const double d = std::strtod(b, &end);
    if (end == b) Fail("expected a value");
    i_ += (size_t)(end - b);
    return d;
  }
  void SkipLiteral(const char* lit) {
    const size_t n = std::string(lit).size();
    if (s_.compare(i_, n, lit) != 0) Fail("expected a value");
    i_ += n;
  }
  void SkipComposite() {  // array or object, contents ignored but must be well-formed
    const char open = s_[i_++];
    const char close = open == '[' ? ']' : '}';
    Ws();
    if (Peek() == close) {
      ++i_;
      return;
    }
    for (;;) {
      Ws();
      if (open == '{') {
        ParseString();
        Ws();
        Expect(':');
        Ws();
      }
      ParseValue();
      Ws();
      if (Peek() == ',') {
        ++i_;
        continue;
      }
      Expect(close);
      return;
    }
  }
  Value ParseValue() {
    Value v;
    const char c = Peek();
    if (c == '"') {
      v.kind = Value::kStr;
      v.str = ParseString();
    } else if (c == '[') {
      const size_t save = i_;
      ++i_;
      Ws();
      bool all_num = true;
      std::vector<double> a;
      if (Peek() != ']') {
        for (;;) {
          Ws();
          const char d = Peek();
          if (d == '-' || (d >= '0' && d <= '9')) a.push_back(ParseNumber());
          else { all_num = false; break; }
          Ws();
          if (Peek() == ',') { ++i_; continue; }
          break;
        }
      }
      Ws();
      if (all_num && Peek() == ']') {
        ++i_;
        v.kind = Value::kNumArr;
        v.arr = std::move(a);
      } else {
        i_ = save;
        SkipComposite();
      }
    } else if (c == '{') {
      SkipComposite();
    } else if (c == 't') {
      SkipLiteral("true");
      v.kind = Value::kBool;
      v.b = true;
    } else if (c == 'f') {
      SkipLiteral("false");
      v.kind = Value::kBool;
    } else if (c == 'n') {
      SkipLiteral("null");
      v.kind = Value::kNull;
    } else {
      v.kind = Value::kNum;
      v.num = ParseNumber();
    }
    return v;
  }

  const std::string& s_;
  const std::string& path_;
  size_t i_ = 0;
};

}  // namespace

FlatJson ParseFlatJson(const std::string& text, const std::string& path) {
  return Parser(text, path).ParseObject();
}

ReadResult ReadFlatJson(const std::string& path, FlatJson& kv, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return ReadResult::kMissing;
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  try {
    kv = ParseFlatJson(text, path);
  } catch (const std::runtime_error& e) {
    if (error) *error = e.what();
    return ReadResult::kMalformed;
  }
  return ReadResult::kOk;
}

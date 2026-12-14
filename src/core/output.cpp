// Result output: JSON formatting and the debug overlay PNG writer.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "output.h"
#include "detect.h"
#include "image.h"
#include "pipeline.h"
#include "util.h"

// Length of the valid UTF-8 sequence at s[i], or 0 when invalid or truncated
// (overlong forms, surrogates and code points above U+10FFFF are invalid).
static size_t Utf8SeqLen(const std::string& s, size_t i) {
  const unsigned char c = (unsigned char)s[i];
  auto cont = [&](size_t k) { return i + k < s.size() && ((unsigned char)s[i + k] & 0xC0) == 0x80; };
  if (c < 0x80) return 1;
  if (c >= 0xC2 && c <= 0xDF) return cont(1) ? 2 : 0;
  if (c >= 0xE0 && c <= 0xEF) {
    if (!cont(1) || !cont(2)) return 0;
    const unsigned char c1 = (unsigned char)s[i + 1];
    if (c == 0xE0 && c1 < 0xA0) return 0;  // overlong
    if (c == 0xED && c1 > 0x9F) return 0;  // surrogate
    return 3;
  }
  if (c >= 0xF0 && c <= 0xF4) {
    if (!cont(1) || !cont(2) || !cont(3)) return 0;
    const unsigned char c1 = (unsigned char)s[i + 1];
    if (c == 0xF0 && c1 < 0x90) return 0;  // overlong
    if (c == 0xF4 && c1 > 0x8F) return 0;  // above U+10FFFF
    return 4;
  }
  return 0;
}

// Always valid UTF-8 JSON string content: invalid bytes become U+FFFD.
std::string JsonEscape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    if (c >= 0x80) {
      const size_t n = Utf8SeqLen(s, i);
      if (n == 0) {
        o += "\xEF\xBF\xBD";
        ++i;
      } else {
        o.append(s, i, n);
        i += n;
      }
      continue;
    }
    ++i;
    switch (c) {
      case '"':
        o += "\\\"";
        break;
      case '\\':
        o += "\\\\";
        break;
      case '\n':
        o += "\\n";
        break;
      case '\r':
        o += "\\r";
        break;
      case '\t':
        o += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o.push_back((char)c);
        }
    }
  }
  return o;
}

std::string FormatJson(const PipelineResult& r) {
  std::ostringstream os;
  os << std::fixed;
  os << "{\n";
  os << "  \"width\": " << r.width << ",\n";
  os << "  \"height\": " << r.height << ",\n";
  os << "  \"tiled\": " << (r.tiled ? "true" : "false") << ",\n";
  os << std::setprecision(3);
  os << "  \"text_height\": " << r.text_height << ",\n";
  os << "  \"letterbox_scale\": " << r.letterbox_scale << ",\n";
  os << "  \"window_size\": " << r.window_size << ",\n";
  os << "  \"windows\": [";
  for (size_t i = 0; i < r.windows.size(); ++i) {
    const Window& w = r.windows[i];
    if (i) os << ", ";
    os << "[" << w.x0 << "," << w.y0 << "," << w.x1 << "," << w.y1 << "]";
  }
  os << "],\n";
  os << "  \"spans\": [\n";
  for (size_t i = 0; i < r.spans.size(); ++i) {
    const Span& s = r.spans[i];
    os << "    {\"kind\": \"" << s.kind << "\", \"cls\": ";
    if (s.cls.empty())
      os << "null";
    else
      os << "\"" << s.cls << "\"";
    os << std::setprecision(2);
    os << ", \"box\": [" << s.box.x0 << "," << s.box.y0 << "," << s.box.x1 << "," << s.box.y1
       << "]";
    os << std::setprecision(4);
    os << ", \"score\": " << s.box.score;
    os << ", \"text\": \"" << JsonEscape(s.text) << "\"";
    if (!s.chars.empty()) {
      os << std::setprecision(1) << ", \"chars\": [";
      for (size_t k = 0; k < s.chars.size(); ++k)
        os << (k ? "," : "") << "[" << s.chars[k][0] << "," << s.chars[k][1] << "]";
      os << "]";
    }
    os << ", \"latex\": \"" << JsonEscape(s.latex) << "\"";
    if (s.line >= 0) {
      os << ", \"block\": " << s.block << ", \"line\": " << s.line << ", \"order\": " << s.order
         << ", \"rendered\": \"" << JsonEscape(s.rendered) << "\"";
      if (s.attach_prev) os << ", \"attach\": true";
    }
    if (s.has_probe) {
      os << ", \"rec\": \"" << JsonEscape(s.rec_text) << "\", \"rec_score\": "
         << std::setprecision(4) << s.rec_score;
      if (s.demoted) os << ", \"demoted\": true";
    }
    os << "}";
    if (i + 1 < r.spans.size()) os << ",";
    os << "\n";
  }
  os << "  ]\n}\n";
  return os.str();
}

static uint32_t Crc32(const uint8_t* data, size_t n) {
  static uint32_t table[256];
  static bool once = false;
  if (!once) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      table[i] = c;
    }
    once = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

static uint32_t Adler32(const uint8_t* data, size_t n) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < n; ++i) {
    a += data[i];
    if (a >= 65521) a -= 65521;
    b += a;
    if (b >= 65521) b -= 65521;
  }
  return (b << 16) | a;
}

static void PngBe32(std::vector<uint8_t>& o, uint32_t v) {
  o.push_back((uint8_t)((v >> 24) & 0xFF));
  o.push_back((uint8_t)((v >> 16) & 0xFF));
  o.push_back((uint8_t)((v >> 8) & 0xFF));
  o.push_back((uint8_t)(v & 0xFF));
}

static void PngChunk(std::vector<uint8_t>& o, const char* tag, const uint8_t* data, size_t n) {
  PngBe32(o, (uint32_t)n);
  const size_t at = o.size();
  o.insert(o.end(), tag, tag + 4);
  if (n && data) o.insert(o.end(), data, data + n);
  PngBe32(o, Crc32(&o[at], 4 + n));
}

static void DrawRect(RgbImage& im, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b,
                     int thick) {
  if (im.w <= 0 || im.h <= 0) return;
  x0 = std::clamp(x0, 0, im.w - 1);
  y0 = std::clamp(y0, 0, im.h - 1);
  x1 = std::clamp(x1, 0, im.w - 1);
  y1 = std::clamp(y1, 0, im.h - 1);
  if (x1 < x0 || y1 < y0) return;
  auto plot = [&](int x, int y) {
    uint8_t* p = &im.rgb[((size_t)y * im.w + x) * 3];
    p[0] = r;
    p[1] = g;
    p[2] = b;
  };
  for (int y = y0; y <= y1; ++y) {
    for (int k = 0; k < thick; ++k) {
      if (x0 + k <= x1) plot(x0 + k, y);
      if (x1 - k >= x0) plot(x1 - k, y);
    }
  }
  for (int x = x0; x <= x1; ++x) {
    for (int k = 0; k < thick; ++k) {
      if (y0 + k <= y1) plot(x, y0 + k);
      if (y1 - k >= y0) plot(x, y1 - k);
    }
  }
}

void WriteOverlayPng(const fs::path& path, const RgbImage& src, const PipelineResult& r) {
  RgbImage im = src;
  for (const Window& w : r.windows)
    DrawRect(im, w.x0, w.y0, w.x1 - 1, w.y1 - 1, 40, 120, 255, 2);
  for (const Box& b : r.text)
    DrawRect(im, (int)std::floor(b.x0), (int)std::floor(b.y0), (int)std::ceil(b.x1) - 1,
             (int)std::ceil(b.y1) - 1, 40, 200, 80, 2);
  for (const Span& s : r.spans) {  // character boundaries (Live Text hit-test cells)
    if (s.chars.size() < 2) continue;
    const int y0 = (int)std::floor(s.box.y0), y1 = (int)std::ceil(s.box.y1) - 1;
    for (size_t k = 1; k < s.chars.size(); ++k) {
      const int x = (int)std::lround(s.chars[k][0]);
      DrawRect(im, x, y0, x, y1, 230, 0, 230, 1);
    }
  }
  for (const Box& b : r.formulas) {
    if (b.cls == 1)
      DrawRect(im, (int)std::floor(b.x0), (int)std::floor(b.y0), (int)std::ceil(b.x1) - 1,
               (int)std::ceil(b.y1) - 1, 255, 160, 0, 2);
    else
      DrawRect(im, (int)std::floor(b.x0), (int)std::floor(b.y0), (int)std::ceil(b.x1) - 1,
               (int)std::ceil(b.y1) - 1, 220, 40, 40, 2);
  }

  std::vector<uint8_t> raw((size_t)(im.w * 3 + 1) * im.h);
  for (int y = 0; y < im.h; ++y) {
    raw[(size_t)y * (im.w * 3 + 1)] = 0;
    std::memcpy(&raw[(size_t)y * (im.w * 3 + 1) + 1], &im.rgb[(size_t)y * im.w * 3],
                (size_t)im.w * 3);
  }
  std::vector<uint8_t> z;
  z.push_back(0x78);
  z.push_back(0x01);
  size_t off = 0;
  while (off < raw.size()) {
    const size_t n = std::min<size_t>(raw.size() - off, 65535);
    const bool last = off + n >= raw.size();
    z.push_back(last ? 0x01 : 0x00);
    z.push_back((uint8_t)(n & 0xFF));
    z.push_back((uint8_t)((n >> 8) & 0xFF));
    const uint16_t nlen = (uint16_t)~(uint16_t)n;
    z.push_back((uint8_t)(nlen & 0xFF));
    z.push_back((uint8_t)((nlen >> 8) & 0xFF));
    z.insert(z.end(), raw.begin() + (std::ptrdiff_t)off,
             raw.begin() + (std::ptrdiff_t)(off + n));
    off += n;
  }
  PngBe32(z, Adler32(raw.data(), raw.size()));

  std::vector<uint8_t> png;
  const uint8_t sig[] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), sig, sig + 8);
  uint8_t ihdr[13] = {};
  ihdr[0] = (uint8_t)((im.w >> 24) & 0xFF);
  ihdr[1] = (uint8_t)((im.w >> 16) & 0xFF);
  ihdr[2] = (uint8_t)((im.w >> 8) & 0xFF);
  ihdr[3] = (uint8_t)(im.w & 0xFF);
  ihdr[4] = (uint8_t)((im.h >> 24) & 0xFF);
  ihdr[5] = (uint8_t)((im.h >> 16) & 0xFF);
  ihdr[6] = (uint8_t)((im.h >> 8) & 0xFF);
  ihdr[7] = (uint8_t)(im.h & 0xFF);
  ihdr[8] = 8;
  ihdr[9] = 2;
  PngChunk(png, "IHDR", ihdr, 13);
  PngChunk(png, "IDAT", z.data(), z.size());
  PngChunk(png, "IEND", nullptr, 0);

  if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
  std::ofstream f(path, std::ios::binary);
  if (!f) Die("cannot write overlay " + path.string());
  f.write(reinterpret_cast<const char*>(png.data()), (std::streamsize)png.size());
}

std::string ClsLabel(int cls) {
  if (cls == 1) return "inline";
  if (cls == 2) return "isolated";
  return {};
}

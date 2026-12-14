// Input bytes (stdin / file), image decoding (WIC on Windows, stb elsewhere), text output and generic crops.

#include "platform.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

// OpenVINO before windows.h, as in the original single file (util.h pulls it in below).
#include <openvino/openvino.hpp>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <ole2.h>
#include <wincodec.h>
#include <windows.h>
#include <wrl/client.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "image.h"
#include "util.h"

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

std::string Magic(const std::vector<uint8_t>& b) {
  std::ostringstream os;
  os << std::hex;
  const size_t n = std::min<size_t>(b.size(), 16);
  for (size_t i = 0; i < n; ++i) {
    if (i) os << ' ';
    os.width(2);
    os.fill('0');
    os << (int)b[i];
  }
  return os.str();
}

#ifdef _WIN32
// Same contract as sp-oneocr: block until Snipaste closes the pipe.
static std::vector<uint8_t> ReadStdinWin() {
  _setmode(_fileno(stdin), _O_BINARY);
  std::vector<uint8_t> b;
  b.reserve(1 << 20);
  char tmp[4096];
  int n = 0;
  while ((n = _read(_fileno(stdin), tmp, sizeof(tmp))) > 0)
    b.insert(b.end(), tmp, tmp + n);
  return b;
}
#endif

#ifndef _WIN32
static std::vector<uint8_t> ReadStdinPosix() {
  std::vector<uint8_t> b;
  b.reserve(1 << 20);
  char tmp[4096];
  ssize_t n = 0;
  while ((n = ::read(STDIN_FILENO, tmp, sizeof(tmp))) > 0)
    b.insert(b.end(), tmp, tmp + n);
  return b;
}
#endif

std::vector<uint8_t> ReadAll(const std::string& path) {
  if (path == "stdin" || path == "-") {
#ifdef _WIN32
    return ReadStdinWin();
#else
    return ReadStdinPosix();
#endif
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  in.seekg(0, std::ios::end);
  const auto n = static_cast<size_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> b(n);
  in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n));
  return b;
}

void WriteText(const std::string& path, const std::string& text, bool json) {
  if (path == "stdout" || path == "-") {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::cout.write(text.data(), (std::streamsize)text.size());
    std::cout.flush();
    return;
  }
  fs::path out = path;
  if (out.extension().empty()) out += json ? ".json" : ".txt";
  std::ofstream f(out, std::ios::binary);
  if (!f) Die("cannot write " + out.string());
  f << text;
}

// SNIPOCR_DEBUG=1: keep a copy of the stdin image (%TEMP%\snipocr_last.bin) for
// reproducing a Snipaste snip. Off by default (it rewrote ~1 MB on every run).
static bool DebugEnabled() {
  const char* v = std::getenv("SNIPOCR_DEBUG");
  return v && *v && std::atoi(v) != 0;
}

void DumpLastInput(const std::vector<uint8_t>& b) {
  if (!DebugEnabled()) return;
#ifdef _WIN32
  wchar_t tmp[MAX_PATH];
  if (GetTempPathW(MAX_PATH, tmp) == 0) return;
  const fs::path p = fs::path(tmp) / L"snipocr_last.bin";
  std::ofstream f(p, std::ios::binary);
  if (f) f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
  Log("dumped stdin to " + p.string());
#endif
}

#ifdef _WIN32
static bool DecodeWic(const std::vector<uint8_t>& bytes, RgbImage* out) {
  if (bytes.empty()) return false;
  HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  const bool need_uninit = SUCCEEDED(hr);
  if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) return false;

  bool ok = false;
  do {
    HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, bytes.size());
    if (!hMem) break;
    void* pMem = GlobalLock(hMem);
    if (!pMem) {
      GlobalFree(hMem);
      break;
    }
    std::memcpy(pMem, bytes.data(), bytes.size());
    GlobalUnlock(hMem);
    ComPtr<IStream> stream;
    if (FAILED(CreateStreamOnHGlobal(hMem, TRUE, &stream))) {
      GlobalFree(hMem);
      break;
    }
    ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))))
      break;
    ComPtr<IWICBitmapDecoder> decoder;
    if (FAILED(factory->CreateDecoderFromStream(stream.Get(), nullptr,
                                                WICDecodeMetadataCacheOnDemand,
                                                &decoder)))
      break;
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(decoder->GetFrame(0, &frame))) break;
    ComPtr<IWICFormatConverter> conv;
    if (FAILED(factory->CreateFormatConverter(&conv))) break;
    if (FAILED(conv->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
                                WICBitmapDitherTypeNone, nullptr, 0.0,
                                WICBitmapPaletteTypeCustom)))
      break;
    UINT w = 0, h = 0;
    if (FAILED(conv->GetSize(&w, &h)) || w == 0 || h == 0) break;
    const UINT stride = w * 3;
    const UINT size = stride * h;
    std::vector<uint8_t> rgb(size);
    if (FAILED(conv->CopyPixels(nullptr, stride, size, rgb.data()))) break;
    out->w = (int)w;
    out->h = (int)h;
    out->rgb = std::move(rgb);
    ok = true;
  } while (false);
  if (need_uninit) CoUninitialize();
  return ok;
}
#endif

static bool DecodeStb(const std::vector<uint8_t>& bytes, RgbImage* out) {
  int w = 0, h = 0, n = 0;
  uint8_t* rgb =
      stbi_load_from_memory(bytes.data(), (int)bytes.size(), &w, &h, &n, 3);
  if (!rgb) return false;
  out->w = w;
  out->h = h;
  out->rgb.assign(rgb, rgb + (size_t)w * h * 3);
  stbi_image_free(rgb);
  return true;
}

RgbImage DecodeImage(const std::vector<uint8_t>& bytes) {
  RgbImage im;
#ifdef _WIN32
  if (DecodeWic(bytes, &im)) {
    Log("decode WIC " + std::to_string(im.w) + "x" + std::to_string(im.h));
    return im;
  }
  Log("WIC decode failed, trying stb");
#endif
  if (DecodeStb(bytes, &im)) {
    Log("decode stb " + std::to_string(im.w) + "x" + std::to_string(im.h));
    return im;
  }
  Die(std::string("image decode failed (magic ") + Magic(bytes) +
      "). stbi: " + (stbi_failure_reason() ? stbi_failure_reason() : "?"));
  return im;
}

RgbImage CropRgb(const RgbImage& im, float x0, float y0, float x1, float y1,
                        float pad_frac, int pad_px, uint8_t fill) {
  const float bw = std::max(1.f, x1 - x0);
  const float bh = std::max(1.f, y1 - y0);
  x0 -= bw * pad_frac + pad_px;
  y0 -= bh * pad_frac + pad_px;
  x1 += bw * pad_frac + pad_px;
  y1 += bh * pad_frac + pad_px;
  const int ix0 = std::clamp((int)std::floor(x0), 0, im.w - 1);
  const int iy0 = std::clamp((int)std::floor(y0), 0, im.h - 1);
  const int ix1 = std::clamp((int)std::ceil(x1), ix0 + 1, im.w);
  const int iy1 = std::clamp((int)std::ceil(y1), iy0 + 1, im.h);
  RgbImage out;
  out.w = ix1 - ix0;
  out.h = iy1 - iy0;
  out.rgb.assign((size_t)out.w * out.h * 3, fill);
  for (int y = 0; y < out.h; ++y)
    std::memcpy(&out.rgb[(y * out.w) * 3], &im.rgb[((iy0 + y) * im.w + ix0) * 3],
                out.w * 3);
  return out;
}

// Left image column of CropRgb(im, x0, ..., /*pad_frac=*/0, pad_px, ...), same rounding and clamp.
float CropX0(const RgbImage& im, float x0, int pad_px) {
  return (float)std::clamp((int)std::floor(x0 - pad_px), 0, im.w - 1);
}

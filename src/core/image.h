// Input bytes (stdin / file), image decoding (WIC on Windows, stb elsewhere), text output and generic crops.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

std::string Magic(const std::vector<uint8_t>& b);
std::vector<uint8_t> ReadAll(const std::string& path);
void WriteText(const std::string& path, const std::string& text, bool json);
void DumpLastInput(const std::vector<uint8_t>& b);

struct RgbImage {
  int w = 0, h = 0;
  std::vector<uint8_t> rgb;  // packed RGB, 3 bytes/pixel
};

RgbImage DecodeImage(const std::vector<uint8_t>& bytes);
RgbImage CropRgb(const RgbImage& im, float x0, float y0, float x1, float y1,
                 float pad_frac, int pad_px, uint8_t fill);
float CropX0(const RgbImage& im, float x0, int pad_px);

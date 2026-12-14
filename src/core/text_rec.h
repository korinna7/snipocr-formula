// PP-OCR text recognition: keys, CTC decode and per-character x ranges.
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>
#include <openvino/openvino.hpp>
#include "image.h"
#include "model_config.h"
#include "util.h"

std::vector<std::string> LoadKeys(const fs::path& path);
std::string RecText(ov::InferRequest& req, const RgbImage& crop, const TextRecConfig& cfg,
                    const std::vector<std::string>& keys, float* score = nullptr,
                    std::vector<float>* centers = nullptr);
std::vector<std::array<float, 2>> CharRanges(const std::vector<float>& centers,
                                              const RgbImage& crop, float crop_x0,
                                              float box_x0, float box_x1,
                                              const TextRecConfig& cfg);

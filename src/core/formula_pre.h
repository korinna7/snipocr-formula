// Formula crop preprocessing for plus-M: PaddleX / PIL parity canvas and tensor (direct-resize fallback for oversized crops).
#pragma once

#include <cstdint>
#include <vector>
#include "image.h"

void ResizeBilinear(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw,
                    int dh);
// `pre_max_mb`: largest intermediate image of the PaddleX path in MB (formula tuning pre_max_mb);
// wider or taller crops resize straight to the output size instead.
std::vector<float> Preprocess(const RgbImage& im, int out_h, int out_w, double pre_max_mb,
                              std::vector<uint8_t>* canvas_out = nullptr);

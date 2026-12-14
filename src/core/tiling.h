// Tile windows over wide snips and merging of boxes found in neighbouring tiles.
#pragma once

#include <vector>
#include "detect.h"
#include "image.h"

float MedianHeight(const std::vector<Box>& boxes);
// Windows of size W over the image, stepping by W * step_ratio (pipeline.tuning.json tile_step_ratio).
std::vector<Window> MakeWindows(int img_w, int img_h, int W, double step_ratio);
RgbImage CropExact(const RgbImage& im, const Window& w);
void OffsetBoxes(std::vector<Box>& boxes, int dx, int dy);
bool NearInnerEdge(const Box& b, const Window& w, int img_w, int img_h, float thr);
// merge_* and seam_* values of `pt`.
std::vector<Box> MergeTiled(std::vector<Box> interior, std::vector<Box> edge,
                            float nms_iou, const PipelineTuning& pt);

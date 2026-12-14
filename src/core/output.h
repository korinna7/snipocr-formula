// Result output: JSON formatting and the debug overlay PNG writer.
#pragma once

#include <filesystem>
#include <string>
#include "image.h"
#include "pipeline.h"
#include "util.h"

std::string JsonEscape(const std::string& s);
std::string FormatJson(const PipelineResult& r);
void WriteOverlayPng(const fs::path& path, const RgbImage& src, const PipelineResult& r);
std::string ClsLabel(int cls);

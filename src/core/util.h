// Logging, fatal errors, exe paths and small OpenVINO property helpers shared by every module.
#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <openvino/openvino.hpp>

namespace fs = std::filesystem;

void Log(const std::string& m);
// Logs "warning: <m>" (same sinks as Log: stderr and the log file, never the OCR output). Used when
// configuration is missing or invalid and a built-in default is used instead.
void Warn(const std::string& m);
double SecondsSince(std::chrono::steady_clock::time_point t0);
[[noreturn]] void Die(const std::string& m);
fs::path ExeDir();
void OpenLog(const std::string& path);
// `pcore_only` / `cpu_pin` (pipeline.tuning.json): core-type hint and thread pinning.
void AddCpuProps(ov::AnyMap& props, bool pcore_only, bool cpu_pin);
void LogCompiled(const std::string& name, ov::CompiledModel& m);

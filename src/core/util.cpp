// Logging, fatal errors, exe paths and small OpenVINO property helpers shared by every module.

#include "platform.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif
#include <openvino/openvino.hpp>
#include <openvino/runtime/properties.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

#include "util.h"

static std::ofstream g_log;
static std::string g_log_path;

static std::string NowStamp() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
  return buf;
}

static std::mutex g_log_mu;  // plus-M workers log concurrently

void Log(const std::string& m) {
  const std::string line = NowStamp() + " " + m;
  std::lock_guard<std::mutex> lk(g_log_mu);
  if (g_log.is_open()) {
    g_log << line << "\n";
    g_log.flush();
  }
  std::cerr << line << "\n";
}

void Warn(const std::string& m) { Log("warning: " + m); }

double SecondsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Die(const std::string& m) {
  Log("ERROR: " + m);
  std::exit(1);
}

fs::path ExeDir() {
#ifdef _WIN32
  wchar_t buf[MAX_PATH];
  GetModuleFileNameW(nullptr, buf, MAX_PATH);
  return fs::path(buf).parent_path();
#else
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return fs::current_path();
  buf[n] = '\0';
  return fs::path(buf).parent_path();
#endif
}

static fs::path DefaultLogPath() {
#ifdef _WIN32
  wchar_t tmp[MAX_PATH];
  if (GetTempPathW(MAX_PATH, tmp) > 0) return fs::path(tmp) / L"snipocr.log";
  return ExeDir() / "snipocr.log";
#else
  const char* tmp = std::getenv("TMPDIR");
  fs::path dir = (tmp && tmp[0]) ? fs::path(tmp) : fs::path("/tmp");
  return dir / "snipocr.log";
#endif
}

void OpenLog(const std::string& path) {
  g_log_path = path.empty() ? DefaultLogPath().string() : path;
  g_log.open(g_log_path, std::ios::app);
}

// Hybrid Intel CPUs (P + E cores): keep inference on the P-cores, so single-thread
// streams do not land on E-cores.
// pipeline.tuning.json pcore_only (SNIPOCR_PCORE_ONLY=0 overrides) disables it.
// cpu_pin (SNIPOCR_CPU_PIN=0/1) sets ENABLE_CPU_PINNING explicitly on all models.
void AddCpuProps(ov::AnyMap& props, bool pcore_only, bool cpu_pin) {
  if (pcore_only)
    props[ov::hint::scheduling_core_type.name()] = ov::hint::SchedulingCoreType::PCORE_ONLY;
  props[ov::hint::enable_cpu_pinning.name()] = cpu_pin;
}

// Log what OpenVINO actually used for a compiled model.
void LogCompiled(const std::string& name, ov::CompiledModel& m) {
  std::string s = "props " + name + ":";
  auto get = [&](const char* label, auto prop) {
    try {
      std::ostringstream os;
      os << m.get_property(prop);
      s += std::string(" ") + label + "=" + os.str();
    } catch (...) {
      s += std::string(" ") + label + "=n/a";
    }
  };
  get("inference_num_threads", ov::inference_num_threads);
  get("num_streams", ov::num_streams);
  get("scheduling_core_type", ov::hint::scheduling_core_type);
  get("enable_hyper_threading", ov::hint::enable_hyper_threading);
  get("enable_cpu_pinning", ov::hint::enable_cpu_pinning);
  Log(s);
}

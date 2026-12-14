// Windows-only Live Text hand-off: finds the Snipaste pin and talks to snipocr-live.exe.

#include "platform.h"

#include <cstdint>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// OpenVINO before windows.h, as in the original single file (util.h pulls it in below).
#include <openvino/openvino.hpp>

#ifdef _WIN32
#include <windows.h>
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#endif

#include "live_handoff.h"
#include "args.h"
#include "image.h"
#include "util.h"

// ---- Live Text hand-off ----
// Snipaste starts us with the same argv for the snip button and for a pin's "Extract text and
// copy". For a pin, the pin is the foreground window at startup
// (the cursor is often elsewhere). A pin is a Snipaste.exe window whose class ends in
// "QWindowToolSaveBits" and whose client area is the image plus the shadow margin. Then, after
// the text is written, snipocr-live.exe (next to this exe) shows the overlay on that pin.
#ifdef _WIN32

void SetPerMonitorDpiAware() {
  using Fn = BOOL(WINAPI*)(HANDLE);
  auto fn = reinterpret_cast<Fn>(
      GetProcAddress(GetModuleHandleW(L"user32.dll"), "SetProcessDpiAwarenessContext"));
  if (fn) fn(reinterpret_cast<HANDLE>(static_cast<intptr_t>(-4)));  // per-monitor v2
}

bool LiveEnabled() {
  const char* v = std::getenv("SNIPOCR_LIVE");
  return !(v && *v && std::atoi(v) == 0);
}

// Is `hwnd` a Snipaste pin (class *QWindowToolSaveBits of Snipaste.exe)? Fills its client size.
static bool IsSnipastePin(HWND hwnd, PinCandidate* c) {
  wchar_t cls[256] = {0};
  GetClassNameW(hwnd, cls, 256);
  const std::wstring k = cls;
  const std::wstring suffix = L"QWindowToolSaveBits";
  if (k.size() < suffix.size() || k.compare(k.size() - suffix.size(), suffix.size(), suffix) != 0)
    return false;
  DWORD pid = 0;
  GetWindowThreadProcessId(hwnd, &pid);
  HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (!h) return false;
  wchar_t path[MAX_PATH] = {0};
  DWORD n = MAX_PATH;
  const bool got = QueryFullProcessImageNameW(h, 0, path, &n) != 0;
  CloseHandle(h);
  if (!got || _wcsicmp(fs::path(path).filename().c_str(), L"Snipaste.exe") != 0) return false;
  RECT r{};
  if (!GetClientRect(hwnd, &r)) return false;
  c->hwnd = hwnd;
  c->cw = r.right;
  c->ch = r.bottom;
  return true;
}

PinCandidate ForegroundPin() {
  PinCandidate c;
  const HWND fg = GetForegroundWindow();
  if (fg) IsSnipastePin(fg, &c);
  return c;
}

// Shadow margin observed on Snipaste pins: +36 px both axes at 144 DPI, +36 / +32 at 120 DPI; 0 when
// the shadow is off. A window covering the whole virtual screen is the capture overlay, not a pin.
bool PinMatchesImage(const PinCandidate& c, int iw, int ih) {
  if (!c.hwnd) return false;
  const int dw = c.cw - iw, dh = c.ch - ih;
  if (dw < 0 || dh < 0 || dw > 96 || dh > 96 || std::abs(dw - dh) > 12) return false;
  if (c.cw >= GetSystemMetrics(SM_CXVIRTUALSCREEN) && c.ch >= GetSystemMetrics(SM_CYVIRTUALSCREEN))
    return false;
  return true;
}

// Snipaste runs OCR once per pin image (later "Extract text and copy" clicks reuse its stored
// text), so there is no toggle here: a request for a pin that has an overlay replaces it in the
// host (the image changed, e.g. "Replace by file"); hiding is the overlay's own menu.
// Mean absolute grey difference between the image and what the screen shows where the pin draws
// it (image centred in the client area), on a 32x32 grid of point samples; -1 if unreadable.
// Snipaste sends the pin as displayed, so a match is near 0 (our overlay is invisible there).
static double PinPixelDiff(const PinCandidate& c, const RgbImage& img) {
  POINT org{0, 0};
  if (!ClientToScreen(c.hwnd, &org)) return -1;
  const int x0 = org.x + (c.cw - img.w) / 2, y0 = org.y + (c.ch - img.h) / 2;
  BITMAPINFO bi{};
  bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bi.bmiHeader.biWidth = img.w;
  bi.bmiHeader.biHeight = -img.h;  // top-down
  bi.bmiHeader.biPlanes = 1;
  bi.bmiHeader.biBitCount = 32;
  bi.bmiHeader.biCompression = BI_RGB;
  HDC sdc = GetDC(nullptr);
  HDC mdc = CreateCompatibleDC(sdc);
  void* bits = nullptr;
  HBITMAP bmp = CreateDIBSection(sdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
  double diff = -1;
  if (bmp && bits) {
    HGDIOBJ old = SelectObject(mdc, bmp);
    if (BitBlt(mdc, 0, 0, img.w, img.h, sdc, x0, y0, SRCCOPY)) {
      const uint8_t* px = static_cast<const uint8_t*>(bits);  // BGRA
      const int n = 32;
      double sum = 0;
      for (int gy = 0; gy < n; ++gy)
        for (int gx = 0; gx < n; ++gx) {
          const int x = (int)((gx + 0.5) * img.w / n), y = (int)((gy + 0.5) * img.h / n);
          const uint8_t* s = px + ((size_t)y * img.w + x) * 4;
          const uint8_t* d = img.rgb.data() + ((size_t)y * img.w + x) * 3;
          const int gs = (s[2] * 299 + s[1] * 587 + s[0] * 114) / 1000;
          const int gd = (d[0] * 299 + d[1] * 587 + d[2] * 114) / 1000;
          sum += std::abs(gs - gd);
        }
      diff = sum / (n * n);
    }
    SelectObject(mdc, old);
  }
  if (bmp) DeleteObject(bmp);
  DeleteDC(mdc);
  ReleaseDC(nullptr, sdc);
  return diff;
}

// The pin to show the overlay on. The foreground window at startup when it is a pin of the right
// size (the usual case). Otherwise, e.g. Snipaste queued this OCR behind another pin's and the
// foreground has moved on (fast A then B), the visible pin of the right size whose screen pixels
// match the image.
PinCandidate FindPin(const PinCandidate& fg, const RgbImage& img) {
  if (PinMatchesImage(fg, img.w, img.h)) return fg;
  struct Ctx {
    const RgbImage* img;
    PinCandidate best;
    double best_diff = 1e9;
    int candidates = 0;
  } ctx{&img};
  EnumWindows(
      [](HWND h, LPARAM lp) -> BOOL {
        auto* x = reinterpret_cast<Ctx*>(lp);
        PinCandidate c;
        if (!IsWindowVisible(h) || !IsSnipastePin(h, &c) || !PinMatchesImage(c, x->img->w, x->img->h))
          return TRUE;
        ++x->candidates;
        const double d = PinPixelDiff(c, *x->img);
        Log("live: pin " + std::to_string((uintptr_t)h) + " client " + std::to_string(c.cw) + "x" +
            std::to_string(c.ch) + " pixel diff " + std::to_string(d));
        if (d >= 0 && d < x->best_diff) {
          x->best_diff = d;
          x->best = c;
        }
        return TRUE;
      },
      reinterpret_cast<LPARAM>(&ctx));
  if (ctx.best.hwnd && ctx.best_diff < 12.0) {
    Log("live: foreground is not the pin; matched pin " + std::to_string((uintptr_t)ctx.best.hwnd) +
        " by pixels (" + std::to_string(ctx.candidates) + " size candidate(s))");
    return ctx.best;
  }
  if (ctx.candidates) Log("live: no pin shows this image (" + std::to_string(ctx.candidates) + " size candidate(s))");
  return {};
}

// Hand a message to the overlay host (snipocr-live.exe): kind "working" (arg "WxH": the OCR for
// this pin started), "update" (arg = JSON file: text done, formulas pending) or "final" (arg =
// JSON file). `worker` is the pid of the process doing the OCR (the host watches it: if it exits
// without a final result, the working overlay closes; nothing is retried). A running host gets
// it by WM_COPYDATA; otherwise snipocr-live.exe is started with it on its command line.
static void SendLive(HWND pin, const std::string& kind, const std::wstring& arg, DWORD worker) {
  wchar_t pinhex[32];
  std::swprintf(pinhex, 32, L"%llx", (unsigned long long)(uintptr_t)pin);
  const std::wstring wkind(kind.begin(), kind.end());
  if (HWND host = FindWindowExW(HWND_MESSAGE, nullptr, L"SnipocrLiveHost", nullptr)) {
    const std::wstring msg = std::wstring(pinhex) + L"\n" + wkind + L"\n" + arg + L"\n" +
                             std::to_wstring(worker);
    COPYDATASTRUCT cd{0x534C3032 /* 'SL02' */, (DWORD)(msg.size() * sizeof(wchar_t)),
                      const_cast<wchar_t*>(msg.c_str())};
    DWORD host_pid = 0;
    GetWindowThreadProcessId(host, &host_pid);
    AllowSetForegroundWindow(host_pid);
    DWORD_PTR res = 0;
    if (SendMessageTimeoutW(host, WM_COPYDATA, 0, reinterpret_cast<LPARAM>(&cd), SMTO_ABORTIFHUNG,
                            3000, &res) &&
        res) {
      Log("live: " + kind + " sent to the host");
      return;
    }
    Log("live: host did not take the " + kind + " message; starting snipocr-live");
  }
  const fs::path exe = ExeDir() / "snipocr-live.exe";
  if (!fs::exists(exe)) {
    Log("live: snipocr-live.exe not found next to exe");
    return;
  }
  std::wstring cmd = L"\"" + exe.wstring() + L"\" --pin " + pinhex + L" --kind " + wkind +
                     L" --arg \"" + arg + L"\" --worker " + std::to_wstring(worker);
  AllowSetForegroundWindow(ASFW_ANY);  // we were started by the foreground app (Snipaste)
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  // No inherited handles: Snipaste's stdout pipe must close when we exit.
  if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                      DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
    Log("live: CreateProcess failed " + std::to_string(GetLastError()));
    return;
  }
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  Log("live: started snipocr-live (" + kind + ") for pin " +
      std::to_string((unsigned long long)(uintptr_t)pin));
}

static fs::path LiveDir() {
  wchar_t tmp[MAX_PATH];
  if (!GetTempPathW(MAX_PATH, tmp)) return {};
  const fs::path dir = fs::path(tmp) / L"snipocr" / L"live";
  std::error_code ec;
  fs::create_directories(dir, ec);
  return dir;
}

// Write the result JSON to a one-shot file (the host deletes it after reading) and send it.
bool LiveWorkerEnabled() {
  const char* v = std::getenv("SNIPOCR_LIVE_WORKER");
  return !(v && *v && std::atoi(v) == 0);
}

void LaunchLive(const PinCandidate& c, const std::string& json, const char* kind,
                       DWORD worker) {
  static int n = 0;
  const fs::path dir = LiveDir();
  if (dir.empty()) return;
  const fs::path file =
      dir / ("req-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n++) + ".json");
  {
    std::ofstream f(file, std::ios::binary);
    if (!f) {
      Log("live: cannot write " + file.string());
      return;
    }
    f << json;
  }
  SendLive(c.hwnd, kind, file.wstring(), worker);
}

// Run the OCR in a detached worker (this exe with --live-pin) and relay its output. Snipaste
// cancels a running OCR process when the next OCR starts (fast A then B); the worker survives
// that and still delivers A's overlay. Returns false if the worker could not be started (the
// caller then runs the OCR itself).
bool RunLiveWorker(const Args& a, const std::vector<uint8_t>& bytes, const RgbImage& rgb,
                          const PinCandidate& pin, int* exit_code) {
  const fs::path dir = LiveDir();
  if (dir.empty()) return false;
  const std::string id = std::to_string(GetCurrentProcessId());
  const fs::path img = dir / ("img-" + id + ".bin"), out = dir / ("out-" + id + ".txt");
  {
    std::ofstream f(img, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
    if (!f) return false;
  }
  wchar_t pinhex[32];
  std::swprintf(pinhex, 32, L"%llx", (unsigned long long)(uintptr_t)pin.hwnd);
  wchar_t self[MAX_PATH];
  GetModuleFileNameW(nullptr, self, MAX_PATH);
  const fs::path exe = self;
  std::wstring cmd = L"\"" + exe.wstring() + L"\" \"" + img.wstring() + L"\" \"" + out.wstring() + L"\"";
  for (const std::string& f : a.flags) cmd += L" \"" + fs::path(f).wstring() + L"\"";
  cmd += L" --live-pin " + std::wstring(pinhex) + L" --live-parent " + std::to_wstring(GetCurrentProcessId());
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  const DWORD flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
  BOOL ok = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                           flags | CREATE_BREAKAWAY_FROM_JOB, nullptr, nullptr, &si, &pi);
  if (!ok) ok = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE, flags, nullptr,
                               nullptr, &si, &pi);  // the job may not allow breakaway
  if (!ok) {
    Log("live: worker CreateProcess failed " + std::to_string(GetLastError()) + ", OCR in process");
    std::error_code ec;
    fs::remove(img, ec);
    return false;
  }
  CloseHandle(pi.hThread);
  Log("live: worker " + std::to_string(pi.dwProcessId) + " started");
  SendLive(pin.hwnd, "working", std::to_wstring(rgb.w) + L"x" + std::to_wstring(rgb.h), pi.dwProcessId);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hProcess);
  std::error_code ec;
  fs::remove(img, ec);  // normally gone already (the worker deletes it after reading)
  if (code != 0 || !fs::exists(out)) {
    Log("live: worker failed (exit " + std::to_string(code) + "), see the worker lines above");
    std::cerr << "snipocr: OCR worker failed (exit " << code << "), see %TEMP%\\snipocr.log\n";
    fs::remove(out, ec);
    *exit_code = code ? (int)code : 1;
    return true;
  }
  std::string text;
  {
    std::ifstream f(out, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  fs::remove(out, ec);
  WriteText(a.output, text, a.json);
  Log("live: worker done, output chars " + std::to_string(text.size()));
  *exit_code = 0;
  return true;
}
#endif

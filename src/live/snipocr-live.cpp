// snipocr-live: Live Text overlay host. Windows only, Win32 + GDI.
//
//   snipocr-live.exe --pin <hex hwnd> --json <path>
//
// snipocr.exe starts this after it wrote the OCR text, when the OCR was asked for by a Snipaste
// pin. One host process serves all pins: a second start forwards its request to the running
// host (WM_COPYDATA) and exits. Each pin gets one layered, borderless overlay window covering
// the pin image. Pixels outside text/formula boxes have alpha 0, so clicks there reach the pin.
//
// An overlay lives as long as its pin: Snipaste runs OCR only once per pin image (later "Extract
// text and copy" clicks copy its stored text without starting snipocr), so the overlay is hidden
// and shown again from its own menu instead of being closed. A new request for the same pin
// (Snipaste re-ran OCR, e.g. after "Replace by file") replaces the overlay.
// Follows the pin when it moves or zooms; hides while the pin is hidden or does not show the
// image at its aspect ratio (rotated 90 deg, thumbnail, collapsed) and comes back with it.
// Closes only when the pin is destroyed.
// Mouse: drag selects characters across boxes (formulas are atomic), double-click selects a line;
// right-click on text opens our menu (Copy / Copy all / Select all / Hide or Show Live Text /
// Pin menu, which opens the pin's own menu at the same point); the wheel goes to the pin. While
// hidden, left clicks and drags on text go to the pin as well (move it, double-click it).
// Keys while focused: Esc hide, Ctrl+C copy, Ctrl+A select all, D debug view (box outlines +
// character ticks; on at start when SNIPOCR_LIVE_DEBUG=1).
// Log: %TEMP%\snipocr-live.log

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef UNICODE
#define UNICODE
#endif
#include <windows.h>
#include <shellapi.h>

#include "live_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <ctime>
#include <memory>
#include <string>
#include <vector>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "shell32.lib")

namespace {

const wchar_t kHostClass[] = L"SnipocrLiveHost";
const wchar_t kOverlayClass[] = L"SnipocrLiveOverlay";
const wchar_t kBarClass[] = L"SnipocrLiveBusyBar";
const wchar_t kMutexName[] = L"Local\\snipocr-live-host";
const ULONG_PTR kCopyDataOpen = 0x534C3032;  // 'SL02': "<pin hex>\n<kind>\n<arg>\n<worker pid>"
const UINT_PTR kIdleTimer = 1;
const UINT_PTR kStatusTimer = 4;
const UINT kStatusMs = 60000;  // log the tracked overlays every minute while there are any
const int kEscHotkey = 1;  // RegisterHotKey id on the host window
const UINT kIdleMs = 120000;  // host exits 2 min after its last overlay closed

// ---------------------------------------------------------------- log

std::string Narrow(const std::wstring& w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
  std::string s((size_t)n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr);
  return s;
}

void Log(const std::string& m) {
  wchar_t tmp[MAX_PATH];
  if (!GetTempPathW(MAX_PATH, tmp)) return;
  std::wstring path = std::wstring(tmp) + L"snipocr-live.log";
  FILE* f = _wfopen(path.c_str(), L"ab");
  if (!f) return;
  SYSTEMTIME st;
  GetLocalTime(&st);
  std::fprintf(f, "%04d-%02d-%02d %02d:%02d:%02d.%03d [%lu] %s\n", st.wYear, st.wMonth, st.wDay,
               st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, GetCurrentProcessId(), m.c_str());
  std::fclose(f);
}

std::string Hex(const void* p) {
  char b[32];
  std::snprintf(b, sizeof(b), "0x%llx", (unsigned long long)(uintptr_t)p);
  return b;
}

std::string RectStr(const RECT& r) {
  char b[96];
  std::snprintf(b, sizeof(b), "(%ld,%ld %ldx%ld)", r.left, r.top, r.right - r.left, r.bottom - r.top);
  return b;
}

// ---------------------------------------------------------------- result file

bool LoadResult(const std::wstring& path, live::Result& r) {
  FILE* f = _wfopen(path.c_str(), L"rb");
  if (!f) return false;
  std::string buf;
  char tmp[65536];
  size_t n;
  while ((n = std::fread(tmp, 1, sizeof(tmp), f)) > 0) buf.append(tmp, n);
  std::fclose(f);
  return live::ParseResult(buf, r);
}

// ---------------------------------------------------------------- overlays

const UINT_PTR kPassTimer = 2;
const UINT kPassTickMs = 50;  // poll while passing input through
const UINT kPassMs = 250;     // minimum time the overlay lets mouse input through to the pin
const UINT_PTR kHiddenPinTimer = 3;
const UINT kHiddenPinMs = 5 * 60 * 1000;
const UINT_PTR kEscRearmTimer = 5;  // host: re-register Esc after giving one press back
const UINT_PTR kBusyTimer = 6;      // overlay: animate the busy bar, watch the worker
const UINT kBusyMs = 40;
const UINT kWorkerGraceMs = 3000;   // worker gone without a final result: wait this, then close  // a pin hidden this long was closed: drop its overlay
enum MenuId { kMenuCopy = 1, kMenuCopyAll, kMenuSelectAll, kMenuHide, kMenuShow, kMenuPin };

// Working: the OCR runs (busy cursor and bar, input goes to the pin). Partial: text spans are in
// and selectable, formulas pending. Done: the final result.
enum class State { kWorking, kPartial, kDone };

struct Overlay {
  State state = State::kDone;
  HANDLE worker = nullptr;  // OCR worker process while not done (SYNCHRONIZE)
  DWORD worker_pid = 0;
  UINT worker_gone_ms = 0;
  HWND bar = nullptr;       // busy bar window while not done
  int phase = 0;
  HWND wnd = nullptr;
  HWND pin = nullptr;
  DWORD pin_pid = 0;
  RECT pin_client{};  // screen coords, last seen
  int mw = 0, mh = 0;  // pin client minus image at open (shadow margin), at dpi0
  UINT dpi0 = 0;
  float sc = 1.f;      // display px per image px (pin zoom since open)
  int dw = 0, dh = 0;  // displayed image size
  int ox = 0, oy = 0;  // displayed image origin on screen
  live::Result res;
  live::Layout layout;
  live::Range sel;
  bool dragging = false;
  float ax = 0, ay = 0;  // drag anchor, image px
  bool debug = true;
  bool created = false;  // CreateWindowEx returned; WM_DESTROY owns the cleanup from then on
  bool owned = false;    // the pin owns the overlay window
  bool hidden = false;   // Hide Live Text: nothing drawn, left clicks go to the pin
  bool suspended = false;  // pin hidden or not showing the image at its aspect ratio
  ULONGLONG pass_until = 0;  // GetTickCount64 until which input passes through to the pin
  HWINEVENTHOOK hook_obj = nullptr;
  HWINEVENTHOOK hook_fg = nullptr;
};

HINSTANCE g_inst = nullptr;
HWND g_host = nullptr;
std::vector<std::unique_ptr<Overlay>> g_ovs;

Overlay* FindByWnd(HWND w) {
  for (auto& o : g_ovs)
    if (o->wnd == w) return o.get();
  return nullptr;
}

bool SameAspect(float w0, float h0, float w1, float h1) {
  if (h0 <= 0 || h1 <= 0) return false;
  const float a0 = w0 / h0, a1 = w1 / h1;
  return std::fabs(a0 - a1) <= 0.05f * std::max(a0, a1);
}

// Esc goes to the overlay, not the pin, while the foreground window is a pin (or overlay) with
// a shown overlay: Esc on a focused pin would close the pin. A hotkey only while that holds.
bool g_esc_hotkey = false;
bool g_in_menu = false;  // our popup menu is open: Esc must close the menu

// Snipaste's own menu (a Qt popup window of the pin's process) is open: Esc is for that menu.
bool PopupOpen(DWORD pid) {
  struct Ctx {
    DWORD pid;
    bool found;
  } ctx{pid, false};
  EnumWindows(
      [](HWND h, LPARAM lp) -> BOOL {
        auto* c = reinterpret_cast<Ctx*>(lp);
        DWORD p = 0;
        GetWindowThreadProcessId(h, &p);
        if (p != c->pid || !IsWindowVisible(h)) return TRUE;
        wchar_t cls[256] = {0};
        GetClassNameW(h, cls, 256);
        if (std::wcsstr(cls, L"Popup")) {
          c->found = true;
          return FALSE;
        }
        return TRUE;
      },
      reinterpret_cast<LPARAM>(&ctx));
  return ctx.found;
}

Overlay* EscTarget() {
  if (g_in_menu) return nullptr;
  const HWND fg = GetForegroundWindow();
  for (auto& o : g_ovs)
    if ((o->pin == fg || o->wnd == fg) && !o->hidden && !o->suspended &&
        o->state != State::kWorking)
      return o.get();
  return nullptr;
}

// "N overlay(s): pin 0x.. shown|hidden|suspended[, pin gone|pin hidden]; ..." for the log.
std::string OverlaySummary() {
  std::string s = std::to_string(g_ovs.size()) + " overlay(s) tracked";
  for (auto& o : g_ovs) {
    s += "; pin " + Hex(o->pin) + (o->suspended ? " suspended" : o->hidden ? " hidden" : " shown");
    if (o->state != State::kDone) s += o->state == State::kWorking ? " working" : " partial";
    if (!IsWindow(o->pin)) s += ", pin gone";
    else if (!IsWindowVisible(o->pin)) s += ", pin hidden";
  }
  return s;
}

// Arm the host's idle exit when nothing is tracked; log what is tracked otherwise.
void AfterOverlayChange(const char* what) {
  Log(std::string(what) + ": " + OverlaySummary());
  if (g_ovs.empty()) {
    KillTimer(g_host, kStatusTimer);
    SetTimer(g_host, kIdleTimer, kIdleMs, nullptr);
    Log("no overlays left, host exits in " + std::to_string(kIdleMs / 1000) + " s");
  } else {
    KillTimer(g_host, kIdleTimer);
    SetTimer(g_host, kStatusTimer, kStatusMs, nullptr);
  }
}

void UpdateEscHotkey() {
  const bool want = EscTarget() != nullptr;
  if (want == g_esc_hotkey) return;
  if (want) {
    g_esc_hotkey = RegisterHotKey(g_host, kEscHotkey, MOD_NOREPEAT, VK_ESCAPE) != 0;
    if (!g_esc_hotkey) Log("RegisterHotKey(Esc) failed " + std::to_string(GetLastError()));
  } else {
    UnregisterHotKey(g_host, kEscHotkey);
    g_esc_hotkey = false;
  }
}

bool PinClientScreen(HWND pin, RECT& out) {
  RECT c{};
  if (!GetClientRect(pin, &c)) return false;
  POINT org{0, 0};
  if (!ClientToScreen(pin, &org)) return false;
  out = {org.x, org.y, org.x + c.right, org.y + c.bottom};
  return true;
}

UINT WindowDpi(HWND h) {
  using Fn = UINT(WINAPI*)(HWND);
  static Fn fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow"));
  return fn ? fn(h) : 0;
}

void CloseOverlay(Overlay* o, const char* why) {
  if (!o || !o->wnd) return;
  Log(std::string("close overlay for pin ") + Hex(o->pin) + ": " + why);
  DestroyWindow(o->wnd);  // WM_DESTROY removes it from g_ovs
}

void Render(Overlay& o) {
  const int w = std::max(1, o.dw), h = std::max(1, o.dh);
  const float sc = o.sc;
  BITMAPINFO bi{};
  bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bi.bmiHeader.biWidth = w;
  bi.bmiHeader.biHeight = -h;  // top-down
  bi.bmiHeader.biPlanes = 1;
  bi.bmiHeader.biBitCount = 32;
  bi.bmiHeader.biCompression = BI_RGB;
  HDC sdc = GetDC(nullptr);
  HDC mdc = CreateCompatibleDC(sdc);
  void* bits = nullptr;
  HBITMAP bmp = CreateDIBSection(sdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
  if (!bmp || !bits) {
    Log("CreateDIBSection failed " + std::to_string(GetLastError()));
    if (bmp) DeleteObject(bmp);
    DeleteDC(mdc);
    ReleaseDC(nullptr, sdc);
    return;
  }
  HGDIOBJ old = SelectObject(mdc, bmp);
  uint32_t* px = static_cast<uint32_t*>(bits);
  std::fill(px, px + (size_t)w * h, 0u);
  auto premul = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return ((uint32_t)a << 24) | ((uint32_t)(r * a / 255) << 16) | ((uint32_t)(g * a / 255) << 8) |
           (uint32_t)(b * a / 255);
  };
  auto put = [&](int x, int y, uint32_t v) {
    if (x >= 0 && y >= 0 && x < w && y < h) px[(size_t)y * w + x] = v;
  };
  // Image rect -> display pixel rect (inclusive).
  auto drect = [&](float x0, float y0, float x1, float y1, int& X0, int& Y0, int& X1, int& Y1) {
    X0 = std::clamp((int)std::floor(x0 * sc), 0, w - 1);
    Y0 = std::clamp((int)std::floor(y0 * sc), 0, h - 1);
    X1 = std::clamp((int)std::ceil(x1 * sc) - 1, 0, w - 1);
    Y1 = std::clamp((int)std::ceil(y1 * sc) - 1, 0, h - 1);
  };
  // Not done: the whole image takes the mouse (busy cursor; clicks are passed to the pin).
  if (o.state != State::kDone) std::fill(px, px + (size_t)w * h, 0x01000000u);
  // Alpha 1 inside boxes: invisible, but the window gets the mouse there.
  for (const live::Span& s : o.res.spans) {
    int x0, y0, x1, y1;
    drect(s.x0, s.y0, s.x1, s.y1, x0, y0, x1, y1);
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) px[(size_t)y * w + x] = 0x01000000u;
  }
  // Selection highlight: one translucent accent rectangle per selected line part.
  const uint32_t hl = premul(0, 120, 215, 90);
  for (const live::Rect& r : o.hidden ? std::vector<live::Rect>{} : live::HighlightRects(o.layout, o.sel)) {
    int x0, y0, x1, y1;
    drect(r.x0, r.y0, r.x1, r.y1, x0, y0, x1, y1);
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) px[(size_t)y * w + x] = hl;
  }
  if (o.debug && !o.hidden) {
    for (const live::Span& s : o.res.spans) {
      int x0, y0, x1, y1;
      drect(s.x0, s.y0, s.x1, s.y1, x0, y0, x1, y1);
      uint32_t c = premul(40, 200, 80, 230);  // text green
      if (s.formula) c = s.isolated ? premul(220, 40, 40, 230) : premul(255, 160, 0, 230);
      for (int x = x0; x <= x1; ++x) {
        put(x, y0, c);
        put(x, y1, c);
      }
      for (int y = y0; y <= y1; ++y) {
        put(x0, y, c);
        put(x1, y, c);
      }
      const uint32_t tick = premul(230, 0, 230, 150);
      for (size_t k = 1; k < s.chars.size(); ++k) {
        const int x = (int)std::lround(s.chars[k][0] * sc);
        for (int y = y0 + 1; y < y1; ++y) put(x, y, tick);
      }
    }
  }
  POINT pos{o.ox, o.oy};
  SIZE sz{w, h};
  POINT src{0, 0};
  BLENDFUNCTION bf{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
  if (!UpdateLayeredWindow(o.wnd, sdc, &pos, &sz, mdc, &src, 0, &bf, ULW_ALPHA))
    Log("UpdateLayeredWindow failed " + std::to_string(GetLastError()));
  SelectObject(mdc, old);
  DeleteObject(bmp);
  DeleteDC(mdc);
  ReleaseDC(nullptr, sdc);
}

void SetSelection(Overlay& o, live::Range r) {
  if (r.u0 == o.sel.u0 && r.u1 == o.sel.u1) return;
  o.sel = r;
  Render(o);
}

int SpanAt(const Overlay& o, float x, float y) {  // image px
  for (size_t i = 0; i < o.res.spans.size(); ++i) {
    const live::Span& s = o.res.spans[i];
    if (x >= s.x0 && x < s.x1 && y >= s.y0 && y < s.y1) return (int)i;
  }
  return -1;
}

void ClientToImage(const Overlay& o, LPARAM lp, float& x, float& y) {
  x = (float)(short)LOWORD(lp) / o.sc;
  y = (float)(short)HIWORD(lp) / o.sc;
}

bool SetClipboardUtf8(HWND owner, const std::string& utf8) {
  std::string s;  // "\n" -> "\r\n" for the Windows clipboard
  for (char c : utf8) {
    if (c == '\n') s += '\r';
    s += c;
  }
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, ((size_t)n + 1) * sizeof(wchar_t));
  if (!mem) return false;
  auto* dst = static_cast<wchar_t*>(GlobalLock(mem));
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), dst, n);
  dst[n] = 0;
  GlobalUnlock(mem);
  bool ok = false;
  for (int tries = 0; tries < 10 && !ok; ++tries) {  // another app may hold the clipboard briefly
    if (OpenClipboard(owner)) {
      EmptyClipboard();
      ok = SetClipboardData(CF_UNICODETEXT, mem) != nullptr;
      CloseClipboard();
    } else {
      Sleep(20);
    }
  }
  if (!ok) GlobalFree(mem);
  return ok;
}

void CopySelection(Overlay& o, bool all) {
  const std::string text =
      all ? live::CopyAll(o.res, o.layout) : live::CopyText(o.res, o.layout, o.sel);
  if (text.empty()) return;
  const bool ok = SetClipboardUtf8(o.wnd, text);
  Log(std::string(all ? "copy all " : "copy ") + std::to_string(text.size()) + " bytes" +
      (ok ? "" : " FAILED"));
}

// Let a burst of mouse input through to the pin: make the overlay transparent to the mouse,
// replay the input at the cursor, and take the mouse back once `hold_ms` passed and no mouse
// button is down (a drag of the pin or a double-click goes on natively meanwhile). Posting
// messages to the pin does not work (Snipaste ignores posted mouse messages; 2a test).
void PassThrough(Overlay& o, INPUT* in, UINT n, UINT hold_ms = kPassMs) {
  const LONG_PTR ex = GetWindowLongPtrW(o.wnd, GWL_EXSTYLE);
  SetWindowLongPtrW(o.wnd, GWL_EXSTYLE, ex | WS_EX_TRANSPARENT);
  o.pass_until = std::max(o.pass_until, GetTickCount64() + hold_ms);
  SendInput(n, in, sizeof(INPUT));
  SetTimer(o.wnd, kPassTimer, kPassTickMs, nullptr);
}

bool MouseButtonDown() {
  return (GetAsyncKeyState(VK_LBUTTON) | GetAsyncKeyState(VK_RBUTTON) | GetAsyncKeyState(VK_MBUTTON)) &
         0x8000;
}

void PassLeftDown(Overlay& o) {  // hidden overlay: the press (and what follows) is the pin's
  INPUT in{};
  in.type = INPUT_MOUSE;
  in.mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
  PassThrough(o, &in, 1, GetDoubleClickTime() + 50);
}

void PassRightClick(Overlay& o) {
  INPUT in[2] = {};
  in[0].type = in[1].type = INPUT_MOUSE;
  in[0].mi.dwFlags = MOUSEEVENTF_RIGHTDOWN;
  in[1].mi.dwFlags = MOUSEEVENTF_RIGHTUP;
  PassThrough(o, in, 2);
}

void PassWheel(Overlay& o, bool horizontal, int delta) {
  INPUT in{};
  in.type = INPUT_MOUSE;
  in.mi.dwFlags = horizontal ? MOUSEEVENTF_HWHEEL : MOUSEEVENTF_WHEEL;
  in.mi.mouseData = (DWORD)delta;
  PassThrough(o, &in, 1);
}

void SetHidden(Overlay& o, bool hidden) {
  if (o.hidden == hidden) return;
  o.hidden = hidden;
  o.sel = {};
  o.dragging = false;
  Log(std::string(hidden ? "hide" : "show") + " live text for pin " + Hex(o.pin));
  Render(o);
  UpdateEscHotkey();
}

void ShowMenu(Overlay& o) {
  HMENU m = CreatePopupMenu();
  if (!m) return;
  if (o.hidden) {
    AppendMenuW(m, MF_STRING, kMenuShow, L"Show Live Text");
    AppendMenuW(m, MF_STRING, kMenuCopyAll, L"Copy all");
  } else {
    AppendMenuW(m, MF_STRING | (o.sel.empty() ? MF_GRAYED : 0u), kMenuCopy, L"Copy\tCtrl+C");
    AppendMenuW(m, MF_STRING, kMenuCopyAll, L"Copy all");
    AppendMenuW(m, MF_STRING, kMenuSelectAll, L"Select all\tCtrl+A");
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING, kMenuHide, L"Hide Live Text\tEsc");
  }
  AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
  AppendMenuW(m, MF_STRING, kMenuPin, L"Pin menu");
  POINT p;
  GetCursorPos(&p);
  SetForegroundWindow(o.wnd);  // required for the menu to close on an outside click
  g_in_menu = true;
  UpdateEscHotkey();
  const UINT cmd = (UINT)TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY, p.x, p.y,
                                        0, o.wnd, nullptr);
  g_in_menu = false;
  UpdateEscHotkey();
  PostMessageW(o.wnd, WM_NULL, 0, 0);
  DestroyMenu(m);
  switch (cmd) {
    case kMenuCopy: CopySelection(o, false); break;
    case kMenuCopyAll: CopySelection(o, true); break;
    case kMenuSelectAll: SetSelection(o, live::Range{0, (int)o.layout.units.size()}); break;
    case kMenuHide: SetHidden(o, true); break;
    case kMenuShow: SetHidden(o, false); break;
    case kMenuPin:  // the pin's own menu, opened where our menu was asked for
      SetCursorPos(p.x, p.y);
      PassRightClick(o);
      break;
    default: break;
  }
}

// The pin moved or was resized: follow it. Moving keeps the size; a zoom changes the displayed
// image size (Snipaste sends the pin as displayed, so boxes scale with it); the shadow margin is
// fixed in logical px, so it scales with the DPI only.
// Hide the overlay window while the pin is hidden or does not show the image as it was (rotated,
// thumbnail, collapsed); show it again when it does. Snipaste will not run OCR again for the pin,
// so closing would lose the overlay for good.
// A pin that stays hidden for kHiddenPinMs was closed (Snipaste may keep closed pins as hidden
// windows): the timer then drops the overlay, so the host can exit.
void Suspend(Overlay& o, bool on, const char* why, bool pin_hidden = false) {
  if (pin_hidden) SetTimer(o.wnd, kHiddenPinTimer, kHiddenPinMs, nullptr);
  if (!on) KillTimer(o.wnd, kHiddenPinTimer);
  if (o.suspended == on) return;
  o.suspended = on;
  Log(std::string(on ? "suspend" : "resume") + " overlay for pin " + Hex(o.pin) + ": " + why);
  if (on) {
    o.sel = {};
    o.dragging = false;
    if (GetCapture() == o.wnd) ReleaseCapture();
  }
  ShowWindow(o.wnd, on ? SW_HIDE : SW_SHOWNA);
  UpdateEscHotkey();
}

void FollowPin(Overlay& o) {
  RECT now{};
  if (!PinClientScreen(o.pin, now)) return;
  if (!IsWindowVisible(o.pin)) {
    Suspend(o, true, "pin hidden", true);
    return;
  }
  if (EqualRect(&now, &o.pin_client) && !o.suspended) return;
  const int cw = now.right - now.left, ch = now.bottom - now.top;
  const int pw = o.pin_client.right - o.pin_client.left, ph = o.pin_client.bottom - o.pin_client.top;
  if (cw == pw && ch == ph && !o.suspended) {
    o.ox += now.left - o.pin_client.left;
    o.oy += now.top - o.pin_client.top;
    o.pin_client = now;
    SetWindowPos(o.wnd, nullptr, o.ox, o.oy, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    return;
  }
  const UINT dpi = WindowDpi(o.pin);
  const float f = (o.dpi0 && dpi) ? (float)dpi / (float)o.dpi0 : 1.f;
  const float iw = (float)(cw - (int)std::lround(o.mw * f));
  const float ih = (float)(ch - (int)std::lround(o.mh * f));
  o.pin_client = now;
  if (iw < 4 || ih < 4) {
    Suspend(o, true, "pin too small (collapsed)");
    return;
  }
  const float sx = iw / (float)o.res.w, sy = ih / (float)o.res.h;
  if (std::fabs(sx - sy) > 0.05f * std::max(sx, sy)) {  // rotated 90 deg, thumbnail, ...
    Suspend(o, true, "pin does not show the image at its aspect ratio");
    return;
  }
  o.sc = sx;
  o.dw = std::max(1, (int)std::lround(o.res.w * o.sc));
  o.dh = std::max(1, (int)std::lround(o.res.h * o.sc));
  o.ox = now.left + (cw - o.dw) / 2;
  o.oy = now.top + (ch - o.dh) / 2;
  Render(o);
  Suspend(o, false, "pin shows the image again");
}

void CALLBACK WinEvent(HWINEVENTHOOK, DWORD ev, HWND hwnd, LONG id_object, LONG id_child, DWORD,
                       DWORD) {
  if (id_object != OBJID_WINDOW || id_child != CHILDID_SELF || !hwnd) return;
  std::vector<Overlay*> hits;
  for (auto& up : g_ovs)
    if (up->pin == hwnd) hits.push_back(up.get());
  for (Overlay* o : hits) {
    if (ev == EVENT_OBJECT_DESTROY) {
      CloseOverlay(o, "pin destroyed");
    } else if (ev == EVENT_OBJECT_HIDE) {
      Suspend(*o, true, "pin hidden", true);
    } else if (ev == EVENT_OBJECT_SHOW || ev == EVENT_OBJECT_LOCATIONCHANGE) {
      FollowPin(*o);
    } else if (ev == EVENT_SYSTEM_FOREGROUND && !o->owned) {
      // Unowned fallback only: the pin was activated, keep the overlay above it. An owned overlay
      // stays above the pin by itself; raising it would also raise the pin over the pin's own
      // context menu (2b test: the menu opened behind the pin).
      SetWindowPos(o->wnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    }
  }
}

bool EnvOff(const wchar_t* name) {
  wchar_t v[8];
  const DWORD n = GetEnvironmentVariableW(name, v, 8);
  return n > 0 && v[0] == L'0';
}

enum class Kind { kWorking, kUpdate, kFinal };

struct Request {
  HWND pin = nullptr;
  Kind kind = Kind::kFinal;
  std::wstring arg;  // working: "WxH"; update / final: JSON file
  DWORD worker = 0;  // pid of the process doing the OCR, 0 if unknown
};

const char* KindName(Kind k) {
  return k == Kind::kWorking ? "working" : k == Kind::kUpdate ? "update" : "final";
}

// ---------------------------------------------------------------- busy bar

// A thin animated accent bar along the bottom edge of the image while the OCR runs: a separate
// small layered window (redrawing the whole overlay 25 times a second would be heavy on big
// pins), click-through, owned by the overlay.
void RenderBar(Overlay& o) {
  if (!o.bar) return;
  if (o.hidden || o.suspended) {
    if (IsWindowVisible(o.bar)) ShowWindow(o.bar, SW_HIDE);
    return;
  }
  const UINT dpi = WindowDpi(o.pin);
  const int w = std::max(1, o.dw), h = std::max(3, (int)(dpi ? dpi : 96) / 36);
  BITMAPINFO bi{};
  bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bi.bmiHeader.biWidth = w;
  bi.bmiHeader.biHeight = -h;
  bi.bmiHeader.biPlanes = 1;
  bi.bmiHeader.biBitCount = 32;
  bi.bmiHeader.biCompression = BI_RGB;
  HDC sdc = GetDC(nullptr);
  HDC mdc = CreateCompatibleDC(sdc);
  void* bits = nullptr;
  HBITMAP bmp = CreateDIBSection(sdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
  if (bmp && bits) {
    HGDIOBJ old = SelectObject(mdc, bmp);
    auto premul = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
      return ((uint32_t)a << 24) | ((uint32_t)(r * a / 255) << 16) | ((uint32_t)(g * a / 255) << 8) |
             (uint32_t)(b * a / 255);
    };
    uint32_t* px = static_cast<uint32_t*>(bits);
    const uint32_t track = premul(0, 120, 215, 60), seg = premul(0, 120, 215, 230);
    const int len = std::max(24, w / 5), step = std::max(4, w / 60);
    const int x0 = (o.phase * step) % (w + len) - len;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) px[(size_t)y * w + x] = (x >= x0 && x < x0 + len) ? seg : track;
    POINT pos{o.ox, o.oy + o.dh - h};
    SIZE sz{w, h};
    POINT src{0, 0};
    BLENDFUNCTION bf{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
    UpdateLayeredWindow(o.bar, sdc, &pos, &sz, mdc, &src, 0, &bf, ULW_ALPHA);
    SelectObject(mdc, old);
  }
  if (bmp) DeleteObject(bmp);
  DeleteDC(mdc);
  ReleaseDC(nullptr, sdc);
  if (!IsWindowVisible(o.bar)) ShowWindow(o.bar, SW_SHOWNA);
}

void StopBusy(Overlay& o) {
  KillTimer(o.wnd, kBusyTimer);
  if (o.bar) DestroyWindow(o.bar);
  o.bar = nullptr;
  if (o.worker) CloseHandle(o.worker);
  o.worker = nullptr;
}

void StartBusy(Overlay& o) {
  if (o.worker_pid) o.worker = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, o.worker_pid);
  o.bar = CreateWindowExW(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE |
                              WS_EX_TOPMOST,
                          kBarClass, L"", WS_POPUP, o.ox, o.oy, 1, 1, o.wnd, nullptr, g_inst, nullptr);
  RenderBar(o);
  SetTimer(o.wnd, kBusyTimer, kBusyMs, nullptr);
}

// Busy timer tick: animate; if the worker exited without a final result (crash, killed), close
// the overlay after a grace period (its last message may still be on the way). No retry.
void BusyTick(Overlay& o) {
  ++o.phase;
  RenderBar(o);
  if (!o.worker || WaitForSingleObject(o.worker, 0) != WAIT_OBJECT_0) return;
  o.worker_gone_ms += kBusyMs;
  if (o.worker_gone_ms < kWorkerGraceMs) return;
  DWORD code = 0;
  GetExitCodeProcess(o.worker, &code);
  CloseOverlay(&o, ("worker exited without a result (exit " + std::to_string(code) + ")").c_str());
}

// An update or the final result for an overlay already open (working or partial) for this worker.
void Fill(Overlay& o, live::Result&& res, bool final) {
  if (final && res.spans.empty()) {
    CloseOverlay(&o, "final result has no text");
    return;
  }
  o.res = std::move(res);
  o.layout = live::BuildLayout(o.res);
  o.sel = {};
  o.dragging = false;
  o.state = final ? State::kDone : State::kPartial;
  if (final) StopBusy(o);
  Log(std::string(final ? "final" : "update") + " for pin " + Hex(o.pin) + ": spans " +
      std::to_string(o.res.spans.size()) + " units " + std::to_string(o.layout.units.size()));
  Render(o);
  UpdateEscHotkey();
}

void Open(const Request& q) {
  const HWND pin = q.pin;
  Overlay* mine = nullptr;  // the overlay this worker already opened
  if (q.worker)
    for (auto& o : g_ovs)
      if (o->pin == pin && o->worker_pid == q.worker) mine = o.get();
  live::Result res;
  if (q.kind == Kind::kWorking) {
    if (mine) return;  // a late "working" after the worker's own update
    if (std::swscanf(q.arg.c_str(), L"%dx%d", &res.w, &res.h) != 2 || res.w <= 0 || res.h <= 0) {
      Log("bad working size " + Narrow(q.arg));
      return;
    }
  } else {
    const bool loaded = LoadResult(q.arg, res);
    DeleteFileW(q.arg.c_str());  // one-shot handoff file written by snipocr
    if (!loaded) {
      Log("cannot read result " + Narrow(q.arg));
      return;
    }
    if (mine) {
      Fill(*mine, std::move(res), q.kind == Kind::kFinal);
      return;
    }
  }
  if (!IsWindow(pin)) {
    Log("pin " + Hex(pin) + " is gone");
    return;
  }
  // Snipaste re-ran OCR for this pin: its image changed. "Replace by file": the new result
  // replaces the overlay. Rotated 90 deg: the old overlay (other aspect ratio) stays suspended and
  // comes back when the pin is rotated back; each overlay shows only while the pin matches its
  // aspect ratio. An empty final result (rotated text is not recognised) adds no overlay.
  std::vector<Overlay*> same;
  for (auto& o : g_ovs)
    if (o->pin == pin && SameAspect((float)o->res.w, (float)o->res.h, (float)res.w, (float)res.h))
      same.push_back(o.get());
  for (Overlay* o : same) CloseOverlay(o, "replaced by a new result");
  if (q.kind == Kind::kFinal && res.spans.empty()) {
    Log("empty result for pin " + Hex(pin) + ": no overlay");
    return;
  }
  auto o = std::make_unique<Overlay>();
  o->pin = pin;
  o->state = q.kind == Kind::kWorking ? State::kWorking
             : q.kind == Kind::kUpdate ? State::kPartial
                                       : State::kDone;
  o->worker_pid = o->state == State::kDone ? 0 : q.worker;
  o->res = std::move(res);
  o->layout = live::BuildLayout(o->res);
  GetWindowThreadProcessId(pin, &o->pin_pid);
  if (!PinClientScreen(pin, o->pin_client)) {
    Log("pin client rect failed");
    return;
  }
  const int cw = o->pin_client.right - o->pin_client.left;
  const int ch = o->pin_client.bottom - o->pin_client.top;
  // The pin draws the image centred in its client area, inside a shadow margin.
  o->mw = cw - o->res.w;
  o->mh = ch - o->res.h;
  o->dpi0 = WindowDpi(pin);
  o->dw = o->res.w;
  o->dh = o->res.h;
  o->ox = o->pin_client.left + o->mw / 2;
  o->oy = o->pin_client.top + o->mh / 2;
  o->debug = !EnvOff(L"SNIPOCR_LIVE_DEBUG") && GetEnvironmentVariableW(L"SNIPOCR_LIVE_DEBUG", nullptr, 0) > 0;
  Log(std::string("open (") + KindName(q.kind) + ") pin " + Hex(pin) + " client " + RectStr(o->pin_client) + " image " +
      std::to_string(o->res.w) + "x" + std::to_string(o->res.h) + " origin " +
      std::to_string(o->ox) + "," + std::to_string(o->oy) + " spans " +
      std::to_string(o->res.spans.size()) + " units " + std::to_string(o->layout.units.size()) +
      " dpi " + std::to_string(o->dpi0));

  const DWORD ex = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST;
  Overlay* raw = o.get();
  g_ovs.push_back(std::move(o));
  HWND owner = pin;
  HWND wnd = CreateWindowExW(ex, kOverlayClass, L"snipocr live text", WS_POPUP, raw->ox, raw->oy,
                             raw->dw, raw->dh, owner, nullptr, g_inst, raw);
  if (!wnd && owner) {
    Log("CreateWindowEx with pin as owner failed " + std::to_string(GetLastError()) +
        ", retrying without owner");
    wnd = CreateWindowExW(ex, kOverlayClass, L"snipocr live text", WS_POPUP, raw->ox, raw->oy,
                          raw->dw, raw->dh, nullptr, nullptr, g_inst, raw);
    owner = nullptr;
  }
  if (!wnd) {
    Log("CreateWindowEx failed " + std::to_string(GetLastError()));
    g_ovs.erase(std::remove_if(g_ovs.begin(), g_ovs.end(),
                               [&](const std::unique_ptr<Overlay>& q) { return q.get() == raw; }),
                g_ovs.end());
    return;
  }
  raw->created = true;
  raw->wnd = wnd;
  raw->owned = owner != nullptr;
  Log(std::string("overlay ") + Hex(wnd) + (owner ? " owned by the pin" : " not owned"));
  Render(*raw);
  // Shown without activation: taking the foreground here made the next queued OCR (another pin,
  // fast A then B) miss its pin. Esc reaches the overlay through the hotkey; a click activates it.
  ShowWindow(wnd, SW_SHOWNA);
  if (raw->state != State::kDone) StartBusy(*raw);
  raw->hook_obj = SetWinEventHook(EVENT_OBJECT_DESTROY, EVENT_OBJECT_LOCATIONCHANGE, nullptr,
                                  WinEvent, raw->pin_pid, 0, WINEVENT_OUTOFCONTEXT);
  raw->hook_fg = SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, nullptr,
                                 WinEvent, raw->pin_pid, 0, WINEVENT_OUTOFCONTEXT);
  if (!raw->hook_obj || !raw->hook_fg) Log("SetWinEventHook failed");
  AfterOverlayChange("opened");
  UpdateEscHotkey();
}

// The OCR is still running and the point has no text yet: input there belongs to the pin.
bool PendingAt(const Overlay& o, LPARAM lp) {
  if (o.state == State::kDone) return false;
  float x, y;
  ClientToImage(o, lp, x, y);
  return SpanAt(o, x, y) < 0;
}

LRESULT CALLBACK OverlayProc(HWND w, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_NCCREATE) {
    auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
    static_cast<Overlay*>(cs->lpCreateParams)->wnd = w;
  }
  Overlay* o = FindByWnd(w);
  if (!o) return DefWindowProcW(w, msg, wp, lp);
  switch (msg) {
    case WM_SETCURSOR:
      if (LOWORD(lp) == HTCLIENT && o->state != State::kDone) {  // OCR still running here
        POINT p;
        GetCursorPos(&p);
        ScreenToClient(w, &p);
        if (o->hidden || SpanAt(*o, (float)p.x / o->sc, (float)p.y / o->sc) < 0) {
          SetCursor(LoadCursorW(nullptr, IDC_APPSTARTING));
          return TRUE;
        }
      }
      if (LOWORD(lp) == HTCLIENT && !o->hidden) {
        POINT p;
        GetCursorPos(&p);
        ScreenToClient(w, &p);
        const int i = SpanAt(*o, (float)p.x / o->sc, (float)p.y / o->sc);
        if (o->dragging || i >= 0) {
          const bool formula = i >= 0 && o->res.spans[(size_t)i].formula;
          SetCursor(LoadCursorW(nullptr, formula && !o->dragging ? IDC_HAND : IDC_IBEAM));
          return TRUE;
        }
      }
      break;
    case WM_LBUTTONDOWN: {
      if (o->hidden || PendingAt(*o, lp)) {
        PassLeftDown(*o);
        return 0;
      }
      ClientToImage(*o, lp, o->ax, o->ay);
      o->dragging = true;
      SetCapture(w);
      SetSelection(*o, live::SelectionFor(o->layout, o->ax, o->ay, o->ax, o->ay));
      return 0;
    }
    case WM_MOUSEMOVE:
      if (o->dragging) {
        float x, y;
        ClientToImage(*o, lp, x, y);
        SetSelection(*o, live::SelectionFor(o->layout, o->ax, o->ay, x, y));
      }
      return 0;
    case WM_LBUTTONUP:
      if (o->dragging) {
        o->dragging = false;
        ReleaseCapture();
      }
      return 0;
    case WM_CAPTURECHANGED:
      o->dragging = false;
      return 0;
    case WM_LBUTTONDBLCLK: {  // select the whole line
      if (o->hidden || PendingAt(*o, lp)) {
        PassLeftDown(*o);
        return 0;
      }
      float x, y;
      ClientToImage(*o, lp, x, y);
      const int c = live::CaretAt(o->layout, x, y);
      for (const live::Line& ln : o->layout.lines)
        if (c >= ln.u0 && c <= ln.u1 && ln.u1 > ln.u0) {
          SetSelection(*o, live::Range{ln.u0, ln.u1});
          break;
        }
      return 0;
    }
    case WM_RBUTTONDOWN:
      return 0;
    case WM_RBUTTONUP:  // our menu; its "Pin menu" item opens the pin's own one
      if (PendingAt(*o, lp))
        PassRightClick(*o);  // no text here yet: the pin's own menu
      else
        ShowMenu(*o);
      return 0;
    case WM_CONTEXTMENU:
      return 0;
    case WM_MOUSEWHEEL:
    case WM_MOUSEHWHEEL:
      PassWheel(*o, msg == WM_MOUSEHWHEEL, GET_WHEEL_DELTA_WPARAM(wp));
      return 0;
    case WM_TIMER:
      if (wp == kPassTimer) {
        if (GetTickCount64() < o->pass_until || MouseButtonDown()) return 0;
        KillTimer(w, kPassTimer);
        o->pass_until = 0;
        const LONG_PTR ex = GetWindowLongPtrW(w, GWL_EXSTYLE);
        SetWindowLongPtrW(w, GWL_EXSTYLE, ex & ~(LONG_PTR)WS_EX_TRANSPARENT);
        return 0;
      }
      if (wp == kBusyTimer) {
        BusyTick(*o);
        return 0;
      }
      if (wp == kHiddenPinTimer) {
        KillTimer(w, kHiddenPinTimer);
        if (!IsWindowVisible(o->pin)) CloseOverlay(o, "pin hidden for 5 min (closed)");
        return 0;
      }
      break;
    case WM_KEYDOWN: {
      const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
      if (wp == VK_ESCAPE) {
        SetHidden(*o, true);
        return 0;
      }
      if (o->hidden) break;
      if (ctrl && wp == 'C') {
        CopySelection(*o, false);
        return 0;
      }
      if (ctrl && wp == 'A') {
        SetSelection(*o, live::Range{0, (int)o->layout.units.size()});
        return 0;
      }
      if (!ctrl && wp == 'D') {
        o->debug = !o->debug;
        Render(*o);
        return 0;
      }
      break;
    }
    case WM_DESTROY:
      KillTimer(w, kBusyTimer);
      o->bar = nullptr;  // owned windows are destroyed with their owner
      if (o->worker) CloseHandle(o->worker);
      o->worker = nullptr;
      if (o->created) {
        if (o->hook_obj) UnhookWinEvent(o->hook_obj);
        if (o->hook_fg) UnhookWinEvent(o->hook_fg);
        g_ovs.erase(std::remove_if(g_ovs.begin(), g_ovs.end(),
                                   [&](const std::unique_ptr<Overlay>& p) { return p.get() == o; }),
                    g_ovs.end());
        AfterOverlayChange("closed");
        UpdateEscHotkey();
      }
      return 0;
  }
  return DefWindowProcW(w, msg, wp, lp);
}

// Any foreground change: a click outside the overlay (the pin's own area, another window) clears
// its selection; Esc is routed to the overlay while its pin is in front.
void CALLBACK ForegroundEvent(HWINEVENTHOOK, DWORD, HWND fg, LONG, LONG, DWORD, DWORD) {
  for (auto& o : g_ovs)
    if (o->wnd != fg && !o->sel.empty()) SetSelection(*o, live::Range{});
  UpdateEscHotkey();
}

Kind ParseKind(const std::wstring& k) {
  return k == L"working" ? Kind::kWorking : k == L"update" ? Kind::kUpdate : Kind::kFinal;
}

// Command line: --pin <hex> --kind working|update|final --arg <WxH or JSON path> --worker <pid>
// (--json <path> = --kind final --arg <path>).
bool ParseRequest(int argc, wchar_t** argv, Request& r) {
  for (int i = 1; i + 1 < argc; ++i) {
    const std::wstring a = argv[i];
    if (a == L"--pin") r.pin = reinterpret_cast<HWND>((uintptr_t)std::wcstoull(argv[++i], nullptr, 16));
    else if (a == L"--kind") r.kind = ParseKind(argv[++i]);
    else if (a == L"--arg" || a == L"--json") r.arg = argv[++i];
    else if (a == L"--worker") r.worker = (DWORD)std::wcstoul(argv[++i], nullptr, 10);
  }
  return r.pin && !r.arg.empty();
}

// Forwarded request (same format as snipocr's SendLive): "<pin hex>\n<kind>\n<arg>\n<worker>".
std::wstring EncodeRequest(const Request& r) {
  wchar_t b[32];
  std::swprintf(b, 32, L"%llx", (unsigned long long)(uintptr_t)r.pin);
  const std::string k = KindName(r.kind);
  return std::wstring(b) + L"\n" + std::wstring(k.begin(), k.end()) + L"\n" + r.arg + L"\n" +
         std::to_wstring(r.worker);
}

bool DecodeRequest(const std::wstring& s, Request& r) {
  std::vector<std::wstring> f;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i)
    if (i == s.size() || s[i] == L'\n') {
      f.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  if (f.size() != 4) return false;
  r.pin = reinterpret_cast<HWND>((uintptr_t)std::wcstoull(f[0].c_str(), nullptr, 16));
  r.kind = ParseKind(f[1]);
  r.arg = f[2];
  r.worker = (DWORD)std::wcstoul(f[3].c_str(), nullptr, 10);
  return r.pin && !r.arg.empty();
}

LRESULT CALLBACK HostProc(HWND w, UINT msg, WPARAM wp, LPARAM lp) {
  switch (msg) {
    case WM_COPYDATA: {
      auto* cd = reinterpret_cast<COPYDATASTRUCT*>(lp);
      if (!cd || cd->dwData != kCopyDataOpen || !cd->lpData) return FALSE;
      std::wstring s(static_cast<const wchar_t*>(cd->lpData), cd->cbData / sizeof(wchar_t));
      Request r;
      if (!DecodeRequest(s, r)) return FALSE;
      Log(std::string("request (") + KindName(r.kind) + ") for pin " + Hex(r.pin) + " worker " +
          std::to_string(r.worker));
      // Open after SendMessage returns, so the sender is not blocked while we render.
      auto* heap = new Request(std::move(r));
      PostMessageW(w, WM_APP, 0, reinterpret_cast<LPARAM>(heap));
      return TRUE;
    }
    case WM_APP: {
      std::unique_ptr<Request> r(reinterpret_cast<Request*>(lp));
      Open(*r);
      if (g_ovs.empty()) AfterOverlayChange("request without overlay");
      return 0;
    }
    case WM_HOTKEY:
      if (wp == kEscHotkey) {
        Overlay* o = EscTarget();
        if (o && !PopupOpen(o->pin_pid)) {
          SetHidden(*o, true);
        } else {  // Snipaste's menu is open, or a stale registration: give the key back
          UnregisterHotKey(w, kEscHotkey);
          g_esc_hotkey = false;
          INPUT in[2] = {};
          in[0].type = in[1].type = INPUT_KEYBOARD;
          in[0].ki.wVk = in[1].ki.wVk = VK_ESCAPE;
          in[1].ki.dwFlags = KEYEVENTF_KEYUP;
          SendInput(2, in, sizeof(INPUT));
          SetTimer(w, kEscRearmTimer, 150, nullptr);
        }
      }
      return 0;
    case WM_TIMER:
      if (wp == kEscRearmTimer) {
        KillTimer(w, kEscRearmTimer);
        UpdateEscHotkey();
        return 0;
      }
      if (wp == kStatusTimer) {
        Log("status: " + OverlaySummary());
        if (g_ovs.empty()) AfterOverlayChange("status");
        return 0;
      }
      if (wp == kIdleTimer && g_ovs.empty()) {
        Log("idle, host exits");
        PostQuitMessage(0);
      }
      return 0;
  }
  return DefWindowProcW(w, msg, wp, lp);
}

void SetDpiAware() {
  using Fn = BOOL(WINAPI*)(HANDLE);
  auto fn = reinterpret_cast<Fn>(
      GetProcAddress(GetModuleHandleW(L"user32.dll"), "SetProcessDpiAwarenessContext"));
  if (fn) fn(reinterpret_cast<HANDLE>(static_cast<intptr_t>(-4)));  // per-monitor v2
}

}  // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
  g_inst = inst;
  SetDpiAware();
  int argc = 0;
  wchar_t** argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  Request req;
  const bool have_req = argv && ParseRequest(argc, argv, req);
  if (argv) LocalFree(argv);
  if (!have_req) {
    Log("usage: snipocr-live.exe --pin <hex hwnd> --kind working|update|final --arg <WxH|json> --worker <pid>");
    return 2;
  }

  HANDLE mutex = CreateMutexW(nullptr, FALSE, kMutexName);
  if (mutex && GetLastError() == ERROR_ALREADY_EXISTS) {
    // Another host runs: hand the request over. Its window may still be starting up.
    for (int tries = 0; tries < 20; ++tries) {
      HWND host = FindWindowExW(HWND_MESSAGE, nullptr, kHostClass, nullptr);
      if (host) {
        const std::wstring s = EncodeRequest(req);
        COPYDATASTRUCT cd{kCopyDataOpen, (DWORD)(s.size() * sizeof(wchar_t)),
                          const_cast<wchar_t*>(s.c_str())};
        DWORD_PTR res = 0;
        DWORD pid = 0;
        GetWindowThreadProcessId(host, &pid);
        AllowSetForegroundWindow(pid);
        if (SendMessageTimeoutW(host, WM_COPYDATA, 0, reinterpret_cast<LPARAM>(&cd),
                                SMTO_ABORTIFHUNG, 3000, &res) && res) {
          CloseHandle(mutex);
          return 0;
        }
        break;
      }
      Sleep(50);
    }
    Log("running host did not take the request; serving it here");
  }

  WNDCLASSEXW hc{sizeof(hc)};
  hc.lpfnWndProc = HostProc;
  hc.hInstance = inst;
  hc.lpszClassName = kHostClass;
  RegisterClassExW(&hc);
  WNDCLASSEXW oc{sizeof(oc)};
  oc.lpfnWndProc = OverlayProc;
  oc.hInstance = inst;
  oc.style = CS_DBLCLKS;
  oc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
  oc.lpszClassName = kOverlayClass;
  RegisterClassExW(&oc);
  WNDCLASSEXW bc{sizeof(bc)};
  bc.lpfnWndProc = DefWindowProcW;
  bc.hInstance = inst;
  bc.lpszClassName = kBarClass;
  RegisterClassExW(&bc);
  g_host = CreateWindowExW(0, kHostClass, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, inst, nullptr);
  if (!g_host) {
    Log("host window failed " + std::to_string(GetLastError()));
    return 1;
  }
  Log("host started");
  SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, nullptr, ForegroundEvent, 0, 0,
                  WINEVENT_OUTOFCONTEXT);
  Open(req);
  if (g_ovs.empty()) AfterOverlayChange("request without overlay");

  MSG m;
  while (GetMessageW(&m, nullptr, 0, 0) > 0) {
    TranslateMessage(&m);
    DispatchMessageW(&m);
  }
  if (mutex) CloseHandle(mutex);
  return 0;
}

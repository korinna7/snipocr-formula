// Windows-only Live Text hand-off: finds the Snipaste pin and talks to snipocr-live.exe.
#pragma once

#include "platform.h"

#include <cstdint>
#include <string>
#include <vector>
#include "args.h"
#include "image.h"

#ifdef _WIN32
#include <windows.h>

struct PinCandidate {
  HWND hwnd = nullptr;
  int cw = 0, ch = 0;  // client size, physical pixels
};

void SetPerMonitorDpiAware();
bool LiveEnabled();
PinCandidate ForegroundPin();
bool PinMatchesImage(const PinCandidate& c, int iw, int ih);
PinCandidate FindPin(const PinCandidate& fg, const RgbImage& img);
bool LiveWorkerEnabled();
void LaunchLive(const PinCandidate& c, const std::string& json, const char* kind = "final",
                DWORD worker = 0);
bool RunLiveWorker(const Args& a, const std::vector<uint8_t>& bytes, const RgbImage& rgb,
                   const PinCandidate& pin, int* exit_code);

#endif  // _WIN32

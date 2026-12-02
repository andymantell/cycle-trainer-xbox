// The desktop host: the same renderer and bridge client as the Xbox app,
// in a window on Windows, or with --shot, with no window at all, so a run
// can be driven and checked without a person (CI renders with WARP).
//
//   trainer_desktop                          a window; Esc quits
//   trainer_desktop --shot out.png --warp    one frame to a PNG, no window
//   trainer_desktop --bridge 192.168.1.40    talk to this bridge (else probe)
//   --wait-bridge 10   before the shot, wait up to 10 s for the trainer to be ready; fail if not
//   --w 1920 --h 1080  the picture's size     --secs 5  quit after 5 s
#include <windows.h>
#include <xinput.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include "bridge_central.h"
#include "gpu.h"
#include "paths.h"
#include "spike.h"

namespace {

struct Args {
  std::string shot, bridge;
  int w = 1920, h = 1080;
  bool warp = false, probe = true;
  double waitBridge = 0, secs = 0;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--shot") a.shot = next();
    else if (k == "--bridge") a.bridge = next();
    else if (k == "--w") a.w = std::atoi(next().c_str());
    else if (k == "--h") a.h = std::atoi(next().c_str());
    else if (k == "--warp") a.warp = true;
    else if (k == "--no-probe") a.probe = false;
    else if (k == "--wait-bridge") a.waitBridge = std::atof(next().c_str());
    else if (k == "--secs") a.secs = std::atof(next().c_str());
    else std::printf("unknown option %s\n", k.c_str());
  }
  return a;
}

PadState readPad() {
  PadState p;
  XINPUT_STATE s{};
  if (XInputGetState(0, &s) != ERROR_SUCCESS) return p;
  auto axis = [](SHORT v) {
    float f = v / 32767.0f;
    return std::abs(f) < 0.15f ? 0.0f : (f > 1 ? 1 : f);
  };
  p.connected = true;
  p.lx = axis(s.Gamepad.sThumbLX);
  p.ly = axis(s.Gamepad.sThumbLY);
  p.rt = s.Gamepad.bRightTrigger / 255.0f;
  p.a = s.Gamepad.wButtons & XINPUT_GAMEPAD_A;
  p.b = s.Gamepad.wButtons & XINPUT_GAMEPAD_B;
  return p;
}

FrameParams toFrame(const SpikeView& v) {
  FrameParams f;
  for (int i = 0; i < 4; i++) f.clear[i] = v.clear[i], f.tint[i] = v.tint[i];
  f.offset[0] = v.offset[0];
  f.offset[1] = v.offset[1];
  f.angle = v.angle;
  f.scale = v.scale;
  return f;
}

bool quit = false;
LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_DESTROY || (msg == WM_KEYDOWN && wp == VK_ESCAPE)) {
    quit = true;
    PostQuitMessage(0);
    return 0;
  }
  return DefWindowProcW(hwnd, msg, wp, lp);
}

std::string exeDir() {
  char p[MAX_PATH];
  DWORD n = GetModuleFileNameA(nullptr, p, MAX_PATH);
  std::string s(p, n);
  return s.substr(0, s.find_last_of("\\/"));
}

}  // namespace

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  setSaveRoot(exeDir());

  BridgeCentral::Options o;
  o.clientName = "desktop";
  o.discover = a.probe;
  if (!a.bridge.empty()) {
    auto colon = a.bridge.find(':');
    o.host = a.bridge.substr(0, colon);
    if (colon != std::string::npos) o.port = std::atoi(a.bridge.c_str() + colon + 1);
  }
  BridgeCentral bridge(o);
  std::string err;
  if (!bridge.start(&err)) std::printf("bridge: %s\n", err.c_str());

  Gpu gpu;
  if (!gpu.init(a.warp, &err)) {
    std::printf("D3D12: %s\n", err.c_str());
    return 1;
  }
  std::printf("D3D12 on %s%s\n", gpu.adapterName().c_str(), gpu.isWarp() ? " (WARP)" : "");
  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto flushLog = [&] {
    for (auto& l : bridge.takeLog()) std::printf("bridge: %s\n", l.c_str());
  };

  if (!a.shot.empty()) {
    // No window: wait for the bridge if asked, then draw one frame to a file.
    bool ok = true;
    if (a.waitBridge > 0) {
      while (secs() < a.waitBridge) {
        auto s = bridge.status();
        if (s.link == BridgeCentral::Link::Up && s.trainerState == TL_READY) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      auto s = bridge.status();
      ok = s.link == BridgeCentral::Link::Up && s.trainerState == TL_READY;
    }
    flushLog();
    PadState pad = readPad();
    std::printf("%s\n", spikeLine(bridge.status(), pad).c_str());
    if (!gpu.resize(a.w, a.h, &err) || !gpu.frame(toFrame(spikeView(bridge.status(), pad, 1.0)), a.shot, &err)) {
      std::printf("frame: %s\n", err.c_str());
      return 1;
    }
    std::printf("wrote %s (%dx%d)\n", a.shot.c_str(), a.w, a.h);
    bridge.stop();
    if (!ok) std::printf("the bridge's trainer wasn't ready within %.0f s\n", a.waitBridge);
    return ok ? 0 : 2;
  }

  WNDCLASSW wc{};
  wc.lpfnWndProc = wndProc;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  wc.lpszClassName = L"CycleTrainer";
  RegisterClassW(&wc);
  RECT r{0, 0, a.w, a.h};
  AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
  HWND hwnd = CreateWindowW(wc.lpszClassName, L"Cycle Trainer", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                            r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
  ShowWindow(hwnd, SW_SHOW);
  RECT cr;
  GetClientRect(hwnd, &cr);
  if (!gpu.attachHwnd(hwnd, cr.right, cr.bottom, &err)) {
    std::printf("swap chain: %s\n", err.c_str());
    return 1;
  }
  std::string last;
  while (!quit && (a.secs <= 0 || secs() < a.secs)) {
    MSG m;
    while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) {
      TranslateMessage(&m);
      DispatchMessageW(&m);
    }
    if (quit) break;
    GetClientRect(hwnd, &cr);
    if (!gpu.resize(cr.right, cr.bottom, &err)) std::printf("resize: %s\n", err.c_str());
    PadState pad = readPad();
    auto s = bridge.status();
    std::string line = spikeLine(s, pad);
    if (line != last) std::printf("%s\n", line.c_str()), last = line;
    flushLog();
    if (!gpu.frame(toFrame(spikeView(s, pad, secs())), "", &err)) {
      std::printf("frame: %s\n", err.c_str());
      break;
    }
  }
  bridge.stop();
  return 0;
}

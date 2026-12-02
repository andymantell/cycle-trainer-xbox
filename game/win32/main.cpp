// The desktop host: the same renderer and bridge client as the Xbox app,
// in a window on Windows, or with --shot, with no window at all, so a run
// can be driven and checked without a person (CI renders with WARP).
//
//   trainer_desktop                          a window riding along the stage; Esc quits
//   trainer_desktop --shot out.png --warp    one frame to a PNG, no window
//   --view overview|follow|chase|cockpit     the camera (V or pad A changes it in a window)
//   --mode climb --seed 7 --biome alpine --bike road|mtb --s 600 --zoom 1 --quality medium
//   --bridge 192.168.1.40    talk to this bridge (else probe);  --no-probe  don't look for one
//   --wait-bridge 10   before the shot, wait up to 10 s for the trainer to be ready; fail if not
//   --w 1920 --h 1080  the picture's size     --secs 5  quit after 5 s
//   --safe 0.9  keep the HUD in the middle 90%      --no-hud  the land alone
#include <windows.h>
#include <xinput.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include "biome.h"
#include "draw2d.h"
#include "hud.h"
#include "bridge_central.h"
#include "paths.h"
#include "renderer.h"
#include "spike.h"
#include "stage_demo.h"

namespace {

struct Args {
  std::string shot, bridge;
  int w = 1920, h = 1080;
  bool warp = false, probe = true;
  double waitBridge = 0, secs = 0;
  float safe = 1;   // --safe 0.9: keep the 2D inside the middle 90% (a TV that overscans)
  bool hud = true;  // --no-hud: the land alone
  DemoOptions demo;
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
    else if (k == "--safe") a.safe = float(std::atof(next().c_str()));
    else if (k == "--no-hud") a.hud = false;
    else if (parseDemoOption(k, i + 1 < argc ? argv[i + 1] : "", a.demo)) i++;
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

bool quit = false, nextView = false;
LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_DESTROY || (msg == WM_KEYDOWN && wp == VK_ESCAPE)) {
    quit = true;
    PostQuitMessage(0);
    return 0;
  }
  if (msg == WM_KEYDOWN && wp == 'V') nextView = true;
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

  Renderer renderer;
  if (!renderer.init(a.warp, &err)) {
    std::printf("D3D12: %s\n", err.c_str());
    return 1;
  }
  std::printf("D3D12 on %s%s\n", renderer.adapterName().c_str(), renderer.isWarp() ? " (WARP)" : "");
  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto flushLog = [&] {
    for (auto& l : bridge.takeLog()) std::printf("bridge: %s\n", l.c_str());
  };

  StageDemo demo;
  if (!demo.build(a.demo, &err)) {
    std::printf("stage: %s\n", err.c_str());
    return 1;
  }
  std::printf("stage %s (%s), %.0f m, built in %.0f ms; %.1f MB of vertices\n", demo.stage().course.name.c_str(),
              biome(demo.stage().course.biome).name, demo.stage().course.length, demo.stage().buildMs,
              renderer.meshBytes() / 1048576.0);
  Hud hud;
  hud.load();
  const GraphicsPreset& gfx = demo.preset();
  auto render = [&](int w, int h, const std::string& shot, float dt) {
    if (!renderer.setQuality(gfx.shadowMap, gfx.renderScale, gfx.msaa, &err)) return false;
    StageShot sh = demo.shot(w, h);
    ui2d::begin(w, h, dt, a.safe);
    if (a.hud) drawDemoHud(hud, demo, bridge.status());
    return renderer.frame(
        sh.frame,
        [&](Pass p, const Matrix& vp, const Matrix& cvp, SceneSink& out) { demo.draw(sh, out, p, vp, cvp); },
        nullptr, shot, &err);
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
    std::printf("%s\n", spikeLine(bridge.status(), readPad()).c_str());
    auto f0 = std::chrono::steady_clock::now();
    demo.warmUp(60);  // a minute in, so the numbers mean something
    if (!renderer.resize(a.w, a.h, &err) || !render(a.w, a.h, a.shot, 1.0f / 60)) {
      std::printf("frame: %s\n", err.c_str());
      return 1;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
    std::printf("wrote %s (%dx%d, %d x MSAA) in %.0f ms\n", a.shot.c_str(), a.w, a.h, renderer.msaaSamples(), ms);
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
  if (!renderer.attachHwnd(hwnd, cr.right, cr.bottom, &err)) {
    std::printf("swap chain: %s\n", err.c_str());
    return 1;
  }
  std::string last;
  bool padA = false;
  double prev = secs();
  while (!quit && (a.secs <= 0 || secs() < a.secs)) {
    MSG m;
    while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) {
      TranslateMessage(&m);
      DispatchMessageW(&m);
    }
    if (quit) break;
    GetClientRect(hwnd, &cr);
    if (!renderer.resize(cr.right, cr.bottom, &err)) std::printf("resize: %s\n", err.c_str());
    PadState pad = readPad();
    if (pad.a && !padA) nextView = true;
    padA = pad.a;
    if (nextView) demo.view = ShotView((int(demo.view) + 1) % 4), nextView = false;
    auto s = bridge.status();
    std::string line = spikeLine(s, pad);
    if (line != last) std::printf("%s\n", line.c_str()), last = line;
    flushLog();
    double now = secs();
    const float dt = float(std::min(0.1, now - prev));
    prev = now;
    demo.advance(dt * (1 + 3 * pad.rt));  // the trigger rides faster
    if (!render(renderer.width(), renderer.height(), "", dt)) {
      std::printf("frame: %s\n", err.c_str());
      break;
    }
  }
  bridge.stop();
  return 0;
}

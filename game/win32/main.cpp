// The desktop host: the same game, renderer and bridge client as the Xbox
// app, in a window on Windows, or with --shot, with no window at all, so a
// run can be driven and checked without a person (CI renders with WARP).
//
//   trainer_desktop                          the game in a window: pad or keyboard
//   trainer_desktop --shot out.png --warp    one frame to a PNG, no window: a minute into a ride
//   --screen menu    the shot is of the ride screen instead
//   --screen places|routes|riders   another of the menu's screens (with --frames 2)
//   --screen title   the shot is of the title card shown while the game loads
//   --view overview|chase|cockpit     the shot's camera
//   --mode climb --seed 7 --biome alpine --bike road|mtb --s 600 --zoom 1 --quality medium
//   --bridge 192.168.1.40    talk to this bridge (else probe);  --no-probe  don't look for one
//   --wait-bridge 10   before the shot, wait up to 10 s for the trainer to be ready; fail if not
//   --w 1920 --h 1080  the picture's size     --secs 5  quit after 5 s
//   --safe 0.9  keep the 2D in the middle 90%      --no-hud  the land alone
//   --no-sound  play silently (a shot never plays sound)
//   --frames 3  with --shot, draw this many frames (the last is the shot) and
//               print the GPU's time per pass
//   --shot-list shots/x.txt --out dir   every picture of a shots file in one run
//               (shot_list.h), as dir/<name>.png, and dir/report.txt
//
// Keys: arrows, Enter (A), Esc (B), Space pauses, [ ] shift, C camera, + - difficulty,
// F3 (View on the pad) the GPU's timings.
#include <windows.h>
#include <psapi.h>
#include <xinput.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "audio_out.h"
#include "biome.h"
#include "bridge_central.h"
#include "draw2d.h"
#include "ftms.h"
#include "game.h"
#include "geo_cull.h"
#include "http.h"
#include "grass.h"
#include "detail.h"
#include "leaf_sprays.h"
#include "lighting.h"
#include "patches.h"
#include "paths.h"
#include "renderer.h"
#include "shot_list.h"
#include "spike.h"
#include "title_card.h"

HttpResponse winHttp(const HttpRequest& r);  // http_winhttp.cpp

namespace {

struct Args {
  std::string shot, bridge, screen = "ride", shotList, out = ".";
  int w = 1920, h = 1080, frames = 1;
  bool warp = false, probe = true, hud = true, sound = true;
  double waitBridge = 0, secs = 0;
  float safe = 1;
  bool async = true;  // --async on|off: Renderer::asyncCompute
  bool ground = true;  // --ground new|old: Renderer::scannedGround
  bool bark = true, barkRelief = true;  // --bark new|flat|old: Renderer::fullBark, barkRelief
  bool gi = true;  // --gi on|off: Renderer::globalIllumination
  bool clouds = true;  // --clouds new|old: Renderer::volumetricClouds
  bool fog = true;  // --fog new|old: Renderer::volumetricFog
  bool riderLook = true;  // --rider-look new|old: Renderer::riderLook
  bool reflect = true;  // --reflect on|off: Renderer::reflections
  bool motionBlur = true;  // --motion-blur on|off: Renderer::motionBlur
  bool upscale = true;  // --upscale new|old: Renderer::setTemporalUpscale
  float res = 0;  // --res 70: the 3D picture at this % of the output's size
  DemoOptions demo;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--shot") a.shot = next();
    else if (k == "--shot-list") a.shotList = next();
    else if (k == "--out") a.out = next();
    else if (k == "--frames") a.frames = std::max(1, std::atoi(next().c_str()));
    else if (k == "--bridge") a.bridge = next();
    else if (k == "--screen") a.screen = next();
    else if (k == "--w") a.w = std::atoi(next().c_str());
    else if (k == "--h") a.h = std::atoi(next().c_str());
    else if (k == "--warp") a.warp = true;
    else if (k == "--no-probe") a.probe = false;
    else if (k == "--wait-bridge") a.waitBridge = std::atof(next().c_str());
    else if (k == "--secs") a.secs = std::atof(next().c_str());
    else if (k == "--safe") a.safe = float(std::atof(next().c_str()));
    else if (k == "--no-hud") a.hud = false;
    else if (k == "--no-sound") a.sound = false;
    else if (k == "--async") a.async = next() != "off";
    else if (k == "--ground") a.ground = next() != "old";
    else if (k == "--bark") {
      const std::string v = next();
      a.bark = v != "old", a.barkRelief = v == "new";
    }
    else if (k == "--gi") a.gi = next() != "off";
    else if (k == "--clouds") a.clouds = next() != "old";
    else if (k == "--fog") a.fog = next() != "old";
    else if (k == "--rider-look") a.riderLook = next() != "old";
    else if (k == "--reflect") a.reflect = next() != "off";
    else if (k == "--motion-blur") a.motionBlur = next() != "off";
    else if (k == "--upscale") a.upscale = next() != "old";
    else if (k == "--res") a.res = resArg(next());
    else if (parseDemoOption(k, i + 1 < argc ? argv[i + 1] : "", a.demo)) i++;
    else std::printf("unknown option %s\n", k.c_str());
  }
  return a;
}

// The gamepad and the keyboard, as actions (input.h).
Input::Held readHeld(bool focused, PadState* padOut) {
  Input::Held h{};
  auto on = [&](Action a) { h[size_t(a)] = true; };
  XINPUT_STATE s{};
  if (XInputGetState(0, &s) == ERROR_SUCCESS) {
    const WORD b = s.Gamepad.wButtons;
    const float lx = s.Gamepad.sThumbLX / 32767.0f, ly = s.Gamepad.sThumbLY / 32767.0f;
    if (b & XINPUT_GAMEPAD_DPAD_UP || ly > 0.6f) on(Action::Up);
    if (b & XINPUT_GAMEPAD_DPAD_DOWN || ly < -0.6f) on(Action::Down);
    if (b & XINPUT_GAMEPAD_DPAD_LEFT || lx < -0.6f) on(Action::Left);
    if (b & XINPUT_GAMEPAD_DPAD_RIGHT || lx > 0.6f) on(Action::Right);
    if (b & XINPUT_GAMEPAD_A) on(Action::Accept);
    if (b & XINPUT_GAMEPAD_B) on(Action::Back);
    if (b & XINPUT_GAMEPAD_START) on(Action::Pause);
    if (b & XINPUT_GAMEPAD_RIGHT_SHOULDER) on(Action::ShiftUp);
    if (b & XINPUT_GAMEPAD_LEFT_SHOULDER) on(Action::ShiftDown);
    if (b & XINPUT_GAMEPAD_Y) on(Action::Camera);
    if (s.Gamepad.bRightTrigger > 200) on(Action::Harder);
    if (s.Gamepad.bLeftTrigger > 200) on(Action::Easier);
    padOut->connected = true;
    padOut->a = b & XINPUT_GAMEPAD_A;
    padOut->view = b & XINPUT_GAMEPAD_BACK;
    padOut->b = b & XINPUT_GAMEPAD_B;
  }
  if (focused) {
    auto key = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
    if (key(VK_UP)) on(Action::Up);
    if (key(VK_DOWN)) on(Action::Down);
    if (key(VK_LEFT)) on(Action::Left);
    if (key(VK_RIGHT)) on(Action::Right);
    if (key(VK_RETURN)) on(Action::Accept);
    if (key(VK_ESCAPE)) on(Action::Back);
    if (key(VK_SPACE)) on(Action::Pause);
    if (key(VK_OEM_6)) on(Action::ShiftUp);    // ]
    if (key(VK_OEM_4)) on(Action::ShiftDown);  // [
    if (key('C')) on(Action::Camera);
    if (key(VK_OEM_PLUS) || key(VK_ADD)) on(Action::Harder);
    if (key(VK_OEM_MINUS) || key(VK_SUBTRACT)) on(Action::Easier);
  }
  return h;
}

bool quit = false;
LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_DESTROY) {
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

  Input input;
  BridgeCentral::Options o;
  o.clientName = "desktop";
  o.discover = a.probe;
  if (!a.bridge.empty()) {
    auto colon = a.bridge.find(':');
    o.host = a.bridge.substr(0, colon);
    if (colon != std::string::npos) o.port = std::atoi(a.bridge.c_str() + colon + 1);
  }
  // The bridge, and the trainer through it (FtmsTrainer speaks FTMS over
  // the bridge's GATT relay). If the game vanishes, the bridge resets the
  // trainer (the last will), so it doesn't hold an ERG power for nobody.
  auto owned = std::make_unique<BridgeCentral>(o);
  BridgeCentral& bridge = *owned;
  FtmsTrainer hub(std::move(owned), FtmsTrainer::Options{});
  bridge.setLastWill(ftms::kControl, {ftms::Reset});
  bridge.onInput([&](const tl_input_event& e) {
    Action act;
    MenuEvent me;
    ChoiceEvent ce;
    if (inputAction(e.event, &act)) input.tap(act);
    else if (menuEvent(e, &me)) input.menuTap(me);
    else if (choiceEvent(e, &ce)) input.choiceTap(ce);
  });
  std::string err;
  hub.start();

  Renderer renderer;
  if (!renderer.init(a.warp, &err)) {
    std::printf("D3D12: %s\n", err.c_str());
    return 1;
  }
  renderer.asyncCompute = a.async;
  renderer.scannedGround = a.ground;
  renderer.fullBark = a.bark, renderer.barkRelief = a.barkRelief;
  renderer.globalIllumination = a.gi;
  renderer.volumetricClouds = a.clouds;
  renderer.volumetricFog = a.fog;
  renderer.riderLook = a.riderLook;
  renderer.reflections = a.reflect;
  renderer.motionBlur = a.motionBlur;
  renderer.setTemporalUpscale(a.upscale, &err);  // (no targets yet: it can't fail)
  float res = a.res;  // (a shot list's line may say its own)
  std::printf("D3D12 on %s%s; %s\n", renderer.adapterName().c_str(), renderer.isWarp() ? " (WARP)" : "",
              renderer.materialNote().c_str());
  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto flushLog = [&] {
    for (auto& l : bridge.takeLog()) std::printf("bridge: %s\n", l.c_str());
    for (auto& l : hub.takeLog()) std::printf("trainer: %s\n", l.c_str());
  };

  Font titleFont = LoadFontEx((dataRoot() + "/assets/fonts/Fredoka.ttf").c_str(), 72, nullptr, 0);
  TrainerGame game;
  if (!game.init(a.demo.quality, &err)) {
    std::printf("game: %s\n", err.c_str());
    return 1;
  }
  game.setTrainer(&hub);
  setHttp(winHttp);  // sending rides to the bridge (ride_share.h)
  const double cardFrom = secs();  // the title card fades from here
  const GraphicsPreset gfx = presetFor(a.demo.quality);
  bool perf = false;
  char fps[32] = "";
  bool hud = a.hud;  // (a shot list's line may say --no-hud)
  auto render = [&](int w, int h, const std::string& shot, float dt) {
    if (!renderer.setQuality(gfx.shadowMap, res > 0 ? res : gfx.renderScale, gfx.msaa, &err)) return false;
    StageShot sh = game.shot(w, h);
    ui2d::begin(w, h, dt, a.safe);
    if (hud) {
      game.drawUi();
      const bool picture = game.picturing() || game.birdMode();  // nothing of the host's over the ride's picture
      if (!picture) drawBridgeLine(game.hud(), bridge.status(), game.state() == TrainerGame::State::Riding);
      if (a.screen == "title") drawTitleCard(titleFont, "Loading...", 1);
      else if (shot.empty() && a.shot.empty() && !picture) drawTitleCard(titleFont, "", titleCardAlpha(float(secs() - cardFrom)));
      if (perf && !picture) {
        drawPerfLine(game.hud(), std::string(fps) + renderer.gpuLine());
        drawPerfLine(game.hud(), renderer.drawLine(), 1);
        drawPerfLine(game.hud(), game.where(), 2);
      }
    }
    bridge.setDisplay(toDisplay(game.display()));
    bridge.setMenu(toMenu(game.handlebarMenu()));
    bridge.setChoice(toChoice(game.handlebarChoice()));
    // The ride's picture for the phone, when the game wants this frame saved
    // (never with --shot, whose rides go nowhere).
    const std::string picturePath = shot.empty() ? game.shotWanted() : std::string();
    const bool drawn = renderer.frame(
        sh.frame, [&](Pass p, const Matrix& vp, const Matrix& cvp, SceneSink& out) { game.draw(sh, out, p, vp, cvp); },
        nullptr, picturePath.empty() ? shot : picturePath, &err);
    if (!picturePath.empty()) {
      game.shotTaken(drawn);
      if (!drawn) std::printf("%s\n", err.c_str());
      return true;  // a picture that didn't save isn't the window's end
    }
    return drawn;
  };

  if (!a.shotList.empty()) {
    // No window: every picture of the list, the stage built once for those
    // that share it (shot_list.h).
    std::FILE* f = std::fopen(a.shotList.c_str(), "rb");
    if (!f) {
      std::printf("can't read %s\n", a.shotList.c_str());
      return 1;
    }
    std::string text;
    for (int c; (c = std::fgetc(f)) != EOF;) text += char(c);
    std::fclose(f);
    std::vector<ShotLine> lines;
    if (!parseShotList(text, &lines, &err)) {
      std::printf("%s: %s\n", a.shotList.c_str(), err.c_str());
      return 1;
    }
    if (!renderer.resize(a.w, a.h, &err)) {
      std::printf("frame: %s\n", err.c_str());
      return 1;
    }
    ShotRunner shots;
    shots.start(std::move(lines), a.out, "png", 1);  // (a frame each, as --shot: WARP is slow)
    for (;;) {
      const ShotRunner::Frame sf = shots.step(game);
      if (shots.done()) break;
      const LaunchArgs& la = sf.line->args;
      if (sf.begin) {
        renderer.asyncCompute = la.async;
        renderer.scannedGround = la.ground;
        renderer.globalIllumination = la.gi;
        renderer.volumetricClouds = la.clouds;
        renderer.volumetricFog = la.fog;
        renderer.riderLook = la.riderLook;
        renderer.gpuMarks = la.gpuMarks;
        renderer.moveMeshesIn = la.meshesMove;
        renderer.reflections = la.reflect;
        gContactShadows = la.demo.contact;
        gRuts = la.demo.ruts;
        gToneFilm = la.demo.toneFilm;
        gGrassCull = la.demo.grassCull;
        gGrassFine = la.demo.grassFine;
        gGrassFirst = la.demo.grassFirst;
        gGroundReadsEvery = la.demo.groundReadsEvery;
        gFarCover = la.demo.farCover;
        renderer.motionBlur = la.motionBlur;
        res = la.res > 0 ? la.res : a.res;
        if (!renderer.setTemporalUpscale(la.upscale, &err)) std::printf("upscaling: %s\n", err.c_str());
        gLodFade = la.demo.lodFade;
        gShadowFade = la.demo.shadowFade;
        gShadowSteady = la.demo.shadowSteady;
        gSoftShadows = la.demo.softShadows;
        gCloudBeams = la.demo.cloudBeams;
        gRoughLight = la.demo.roughLight;
        gBedLight = la.demo.bedLight;
        gSnowSparkle = la.demo.snowSparkle;
        gMossShells = la.demo.mossShells;
        gGeoCull = la.demo.geoCull;
        gPatchError = la.demo.patchError;
        gMeshError = la.demo.meshError;
        gBoles = la.demo.boles;
        gShortShaders = la.demo.shortShaders;
        renderer.patchesFirst = la.frames > 1;  // (they are asked for by the first frame, and drawn from the next)
        gForestFloor = la.demo.forestFloor;
        gSkyLight = la.demo.skyLight;
        gLeafLight = la.demo.leafLight;
        gLeafSprays = la.demo.leafSprays;
        gLeafEdgeFade = la.demo.leafEdges;
        gLeafFlutter = la.demo.leafFlutter;
        gTreeSpray = la.demo.leafReach > 0 ? la.demo.leafReach : kTreeSpray;
        gWetMirrors = la.demo.wetMirrors;
        gLightMoves = la.demo.lightMoves;
        gWeatherFronts = la.demo.fronts;
        gWaterChop = la.demo.waterChop;
        gRealWater = la.demo.realWater;
        gSkyField = la.demo.skyField;
        gOneWind = la.demo.oneWind;
        gFarCrags = la.demo.farCrags;
        hud = a.hud && la.hud;
      }
      if (sf.cut) renderer.cut();
      game.world().hold = !sf.ride || la.demo.still;  // (--still on: a clip from where they stand)
      game.update(input, sf.ride ? 1.0f / float(la.fps) : 1.0f / 60);
      const bool drawn = render(a.w, a.h, sf.save, 1.0f / 60);
      if (!sf.save.empty()) {
        shots.saved(drawn, err);
        std::printf("%s: %s\n", sf.save.c_str(), drawn ? "written" : err.c_str());
        if (la.frames > 1) std::printf("  %s; %s\n", renderer.cullLine().c_str(), renderer.meshHeapLine().c_str());
      } else if (!drawn) {
        std::printf("frame: %s\n", err.c_str());
        return 1;
      }
    }
    const std::string report = shots.report();
    std::FILE* r = std::fopen((a.out + "/report.txt").c_str(), "wb");
    if (r) std::fputs(report.c_str(), r), std::fclose(r);
    std::printf("%s", report.c_str());
    bridge.stop();
    return shots.allMade() ? 0 : 2;
  }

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
    std::printf("%s\n", spikeLine(bridge.status(), PadState{}).c_str());
    const bool page = a.screen == "places" || a.screen == "routes" || a.screen == "riders";  // (TrainerGame::openPage)
    if (a.screen != "menu" && a.screen != "title" && !page) {
      if (!game.rideDemo(a.demo, &err)) {
        std::printf("stage: %s\n", err.c_str());
        return 1;
      }
      game.world().warmUp(60);  // a minute in, so the numbers mean something
    }
    const Stage& st = game.world().stage();
    std::printf("stage %s (%s), %.0f m, built in %.0f ms; %.1f MB of vertices\n", st.course.name.c_str(),
                biome(st.course.biome).name, st.course.length, st.buildMs, renderer.meshBytes() / 1048576.0);
    game.openPage(a.screen);
    game.update(input, 0);  // the menu takes its (no) actions
    auto f0 = std::chrono::steady_clock::now();
    if (!renderer.resize(a.w, a.h, &err)) {
      std::printf("frame: %s\n", err.c_str());
      return 1;
    }
    renderer.patchesFirst = a.frames > 1;  // (as for the shots above)
    for (int i = 0; i < a.frames; i++) {
      if (!render(a.w, a.h, i + 1 == a.frames ? a.shot : "", 1.0f / 60)) {
        std::printf("frame: %s\n", err.c_str());
        return 1;
      }
    }
    if (a.frames > 1) std::printf("%s\n", renderer.gpuLine().c_str());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
    std::printf("%s; %s\n", renderer.cullLine().c_str(), renderer.meshHeapLine().c_str());
    std::printf("wrote %s (%dx%d, %d x MSAA) in %.0f ms\n", a.shot.c_str(), a.w, a.h, renderer.msaaSamples(), ms);
    bridge.stop();
    if (!ok) std::printf("the bridge's trainer wasn't ready within %.0f s\n", a.waitBridge);
    return ok ? 0 : 2;
  }

  // Sound, in the window only. Stopped before the game goes (declared after it).
  AudioOut audio;
  if (a.sound) {
    if (audio.start(sfx::kRate, [&](float* lr, int n) { game.sound().render(lr, n); }, &err)) game.loadSounds();
    else std::printf("sound: %s, playing silently\n", err.c_str());
  }

  WNDCLASSW wc{};
  wc.lpfnWndProc = wndProc;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  wc.lpszClassName = L"CycleTrainer";
  RegisterClassW(&wc);
  RECT r{0, 0, a.w, a.h};
  AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
  HWND hwnd = CreateWindowW(wc.lpszClassName, L"Trailhead", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                            r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
  ShowWindow(hwnd, SW_SHOW);
  RECT cr;
  GetClientRect(hwnd, &cr);
  if (!renderer.attachHwnd(hwnd, cr.right, cr.bottom, &err)) {
    std::printf("swap chain: %s\n", err.c_str());
    return 1;
  }
  std::string last;
  double prev = secs(), fpsFrom = prev;
  int frames = 0;
  bool perfKey = false;
  // The performance report's (perf_report.h): what it's drawn on, and the
  // last frame's CPU times.
  PerfSetup su;
  su.host = "Windows desktop";
  su.adapter = renderer.adapterName();
  su.warp = renderer.isWarp();
  su.materials = renderer.materialsLoaded() ? "photo materials loaded" : "photo materials NOT loaded: " + renderer.materialNote();
  su.pipeline = std::string("async compute ") + (renderer.asyncCompute ? "on" : "off") + (renderer.globalIllumination ? ", GI on" : ", GI off") +
                (renderer.reflections ? ", reflections on" : ", reflections off") +
                (renderer.volumetricClouds ? ", volumetric clouds" : ", old clouds");
  renderer.videoMemory(nullptr, &su.gpuBudgetMB);
  float lastUpdate = -1, lastRender = -1, memApp = -1, memGpu = -1;
  double memFrom = -10;
  while (!quit && (a.secs <= 0 || secs() < a.secs)) {
    MSG m;
    while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) {
      TranslateMessage(&m);
      DispatchMessageW(&m);
    }
    if (quit) break;
    GetClientRect(hwnd, &cr);
    if (!renderer.resize(cr.right, cr.bottom, &err)) std::printf("resize: %s\n", err.c_str());
    PadState pad;
    const double now = secs();
    input.update(readHeld(GetForegroundWindow() == hwnd, &pad), now);
    auto s = bridge.status();
    game.setBridgeAddress(s.link == BridgeCentral::Link::Up ? s.host : "");
    std::string line = spikeLine(s, pad);
    if (line != last) std::printf("%s\n", line.c_str()), last = line;
    flushLog();
    const float frameMs = float((now - prev) * 1000);
    const float dt = float(std::min(0.1, now - prev));
    prev = now;
    if (su.width != renderer.width() || su.height != renderer.height()) {
      su.width = renderer.width(), su.height = renderer.height(), su.msaa = renderer.msaaSamples();
      game.setPerfSetup(su);
    }
    if (now - memFrom >= 1) {
      memFrom = now;
      PROCESS_MEMORY_COUNTERS pmc{};
      memApp = K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? float(double(pmc.WorkingSetSize) / 1048576.0) : -1;
      if (!renderer.videoMemory(&memGpu, nullptr)) memGpu = -1;
    }
    {
      PerfSample ps;
      ps.frameMs = frameMs, ps.cpuUpdateMs = lastUpdate, ps.cpuRenderMs = lastRender, ps.waitMs = renderer.lastWaitMs();
      if (!renderer.isWarp() && renderer.gpuTimes().frames > 0)
        for (int i = 0; i < kPerfPasses; i++) ps.gpu[i] = renderer.gpuTimes().last[i];
      const Renderer::DrawStats& ds = renderer.drawStats();
      ps.shadowDraws = ds.shadowDraws, ps.sceneDraws = ds.sceneDraws, ps.shadowTris = ds.shadowTris, ps.sceneTris = ds.sceneTris;
      ps.appMemMB = memApp, ps.gpuMemMB = memGpu;
      game.framePerf(ps);  // the tour's timings too
    }
    game.update(input, dt);
    lastUpdate = float((secs() - now) * 1000);
    // F3 or View: the timings on and off.
    bool perfNow = (GetForegroundWindow() == hwnd && (GetAsyncKeyState(VK_F3) & 0x8000)) || pad.view;
    if (perfNow && !perfKey) perf = !perf;
    perfKey = perfNow;
    frames++;
    if (now - fpsFrom >= 1) {
      std::snprintf(fps, sizeof fps, "%d fps, ", int(frames / (now - fpsFrom) + 0.5));
      frames = 0, fpsFrom = now;
    }
    const double renderFrom = secs();
    if (!render(renderer.width(), renderer.height(), "", dt)) {
      std::printf("frame: %s\n", err.c_str());
      break;
    }
    lastRender = float((secs() - renderFrom) * 1000);
  }
  bridge.stop();
  return 0;
}

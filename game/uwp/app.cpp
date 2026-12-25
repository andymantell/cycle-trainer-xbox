// The Xbox app (UWP, CoreWindow, C++/WinRT): the game (core/game.h) on
// Direct3D 12, driven by the gamepad and the bridge's taps. It looks for
// the bridge (the address it found last time, else a UDP probe), says
// HELLO and keeps its screen up to date; bottom left says how the bridge
// is doing. The log goes to the debugger and to LocalState\spike.log. The game's data (models,
// courses) is in the package, next to the exe.
#include <Unknwn.h>
#include <winrt/Windows.ApplicationModel.Core.h>
#include <winrt/Windows.ApplicationModel.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Gaming.Input.h>
#include <winrt/Windows.Graphics.Display.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.System.h>
#include <winrt/Windows.UI.Core.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "audio_out.h"
#include "bridge_central.h"
#include "draw2d.h"
#include "hud.h"
#include "paths.h"
#include "renderer.h"
#include "shot_list.h"
#include "spike.h"
#include "ftms.h"
#include "game.h"
#include "geo_cull.h"
#include "http.h"
#include "input.h"
#include "grass.h"
#include "detail.h"
#include "leaf_sprays.h"
#include "lighting.h"
#include "load_log.h"
#include "meshes.h"
#include "patches.h"
#include "stage_draw.h"
#include "title_card.h"

using namespace winrt;

HttpResponse winrtHttp(const HttpRequest& r);  // http_winrt.cpp
using namespace winrt::Windows::ApplicationModel::Core;
using namespace winrt::Windows::Gaming::Input;
using namespace winrt::Windows::UI::Core;

namespace {

std::string narrow(const std::wstring& w) {
  std::string s;
  for (wchar_t c : w) s += c < 128 ? char(c) : '?';
  return s;
}

std::string readText(const std::string& path) {
  std::ifstream in(path);
  std::string s;
  std::getline(in, s);
  return s;
}

}  // namespace

struct App : implements<App, IFrameworkViewSource, IFrameworkView> {
  IFrameworkView CreateView() { return *this; }
  void Initialize(CoreApplicationView const&) {}
  void Load(hstring const&) {}
  void Uninitialize() {}
  void SetWindow(CoreWindow const& window) {
    window.Closed([this](auto&&, auto&&) { closed_ = true; });
    // A keyboard on the USB port, or a small keypad that says it is one (the
    // four arrow keys): as the d-pad (Run, below). A key pressed and let go
    // between two frames still counts for one.
    window.KeyDown([this](auto&&, KeyEventArgs const& e) {
      const int k = keyOf(e.VirtualKey());
      if (k < 0) {
        // (What a keypad set to other keys sends, for the log; the gamepad's own, 195 to 218, come here too.)
        const int code = int(e.VirtualKey());
        if ((code < 195 || code > 218) && code != lastOddKey_) lastOddKey_ = code, log("key: code " + std::to_string(code) + ", not used");
        return;
      }
      if (!keyHeld_[k] && !keySeen_[k]) keySeen_[k] = true, log("key: " + std::string(kKeyNames[k]) + " (the first time)");
      keyHeld_[k] = keyTapped_[k] = true;
      e.Handled(true);
    });
    window.KeyUp([this](auto&&, KeyEventArgs const& e) {
      if (const int k = keyOf(e.VirtualKey()); k >= 0) keyHeld_[k] = false;
    });
    // B is the game's Back: keep the system from taking it as "go back",
    // which would leave the app.
    winrt::Windows::UI::Core::SystemNavigationManager::GetForCurrentView().BackRequested(
        [](auto&&, winrt::Windows::UI::Core::BackRequestedEventArgs const& e) { e.Handled(true); });
  }

  void log(const std::string& line) {
    OutputDebugStringA((line + "\n").c_str());
    std::lock_guard<std::mutex> l(logM_);  // (a load's marks come from any thread)
    if (logFile_) logFile_ << line << std::endl;
  }

  void Run() {
    loadMark("app start");
    CoreWindow window = CoreWindow::GetForCurrentThread();
    window.Activate();

    std::string local = narrow(std::wstring(winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path()));
    setSaveRoot(local);
    setDataRoot(narrow(std::wstring(winrt::Windows::ApplicationModel::Package::Current().InstalledLocation().Path())));
    logFile_.open(local + "\\spike.log", std::ios::app);
    // LocalState's clear-shots.txt (tools/xbox.py clear-shots, once a shot
    // list's pictures are copied off): the files a shot list made gone from
    // LocalState\shots in one go (clearShotFiles: pictures, clip packs, the
    // report; nothing else, nothing outside it), then the game closes before
    // anything loads. The Device Portal takes ~1.3 s a file, and a clip run
    // leaves hundreds.
    {
      const std::string req = local + "\\clear-shots.txt";
      if (std::ifstream(req)) {
        std::remove(req.c_str());
        const int gone = clearShotFiles(local + "\\shots");
        log("clear-shots: " + std::to_string(gone) + " files gone from LocalState\\shots");
        CoreApplication::Exit();
        return;
      }
    }
    auto appMemMB = [] {
      return float(double(winrt::Windows::System::MemoryManager::AppMemoryUsage()) / 1048576.0);
    };
    // The load's marks straight to the log, with the memory in use: the Xbox closes a game that goes over its limit
    // without a word.
    setLoadSink([this](const std::string& l) { log(l); },
                [appMemMB] { return "; memory " + std::to_string(int(appMemMB())) + " MB"; });
    // The routes first (a real place's survey is a second's reading and
    // reckoning, and the ride screen names them), then
    // the models (assets/models/models.pack) on their own threads from now,
    // while the GPU, the window and the title card are set up.
    preloadRoutesAsync();
    preloadPartsAsync();
    const std::string savedPath = local + "\\bridge.txt";

    BridgeCentral::Options o;
    o.clientName = "xbox";
    o.savedHost = readText(savedPath);
    // The bridge, and the trainer through it. If the game vanishes, the
    // bridge resets the trainer (the last will).
    auto owned = std::make_unique<BridgeCentral>(o);
    BridgeCentral* bridge = owned.get();
    FtmsTrainer hub(std::move(owned), FtmsTrainer::Options{});
    bridge->setLastWill(ftms::kControl, {ftms::Reset});
    std::string err;
    hub.start();

    float dpi = winrt::Windows::Graphics::Display::DisplayInformation::GetForCurrentView().LogicalDpi();
    auto pixels = [&](float dips) { return int(std::lround(dips * dpi / 96.0f)); };
    auto b = window.Bounds();
    // Started for a test (below): read first, since a start straight into a
    // ride needs no menu backdrop (a whole stage, ~13 s of the Xbox's load).
    std::string launchText;
    LaunchArgs launchArgs;
    bool haveArgs = false;
    {
      const std::string argsPath = local + "\\launch-args.txt";
      std::ifstream in(argsPath);
      if (in) {
        launchText.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        std::remove(argsPath.c_str());
        launchArgs = parseLaunchArgs(launchText);
        haveArgs = true;
      }
    }
    Renderer renderer;
    // Only what the 2D needs for now: the rest is made and read behind the
    // ride screen (or, for a start straight into a ride, waited for there).
    renderer.deferPipelines = renderer.deferMaterials = true;
    if (!renderer.init(false, &err) ||
        !renderer.attachCoreWindow(winrt::get_unknown(window), pixels(b.Width), pixels(b.Height), &err)) {
      log("D3D12: " + err);
      std::string why;
      if (!renderer.finishLoading(&why)) log("D3D12: " + why);  // (what the pipelines' threads saw)
      if (const std::string l = renderer.lost(); !l.empty()) log(l);
      return;
    }
    loadMark("swap chain");
    log("D3D12 on " + renderer.adapterName() + (renderer.isWarp() ? " (WARP)" : "") + ", " +
        std::to_string(renderer.width()) + "x" + std::to_string(renderer.height()) + "; " + renderer.materialNote());

    // The title card at once, before the long load (the frame stays on
    // screen until the next), so the console's splash hands over to it.
    Font titleFont = LoadFontEx((dataRoot() + "/assets/fonts/Fredoka.ttf").c_str(), 72, nullptr, 0);
    {
      ui2d::begin(renderer.width(), renderer.height(), 1.0f / 60, 1);
      drawTitleCard(titleFont, "Loading...", 1);
      if (!renderer.flatFrame(&err))
        log("title card: " + err + "; " + renderer.lost());
    }
    loadMark("title card");

    Input input;
    bridge->onInput([&](const tl_input_event& e) {
      Action act;
      MenuEvent me;
      ChoiceEvent ce;
      if (inputAction(e.event, &act)) input.tap(act);
      else if (menuEvent(e, &me)) input.menuTap(me);
      else if (choiceEvent(e, &ce)) input.choiceTap(ce);
    });
    // A shot list (shot_list.h; tools/xbox.py shots): shot-list.txt in
    // LocalState, used up at once as launch-args.txt is; every picture in
    // one run, into LocalState\shots, then the game closes.
    std::vector<ShotLine> shotLines;
    {
      const std::string listPath = local + "\\shot-list.txt";
      std::ifstream in(listPath);
      if (in) {
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        std::remove(listPath.c_str());
        std::string e;
        if (!parseShotList(text, &shotLines, &e) || shotLines.empty()) {
          log("shot list: " + (e.empty() ? std::string("no shots in it") : e));
          shotLines.clear();
        }
      }
    }
    TrainerGame game;
    if (!game.init(Quality::Medium, &err, false)) {
      log("game: " + err);
      return;
    }
    // The ordinary start: the ride screen now, with the world behind it to
    // come (the main loop's `flat`). A ride or pictures asked for at launch
    // wait for all of it instead, as there's nothing else to show.
    const bool rideScreen = shotLines.empty() && !(haveArgs && launchArgs.screen != "menu" && launchArgs.screen != "places" &&
                                                   launchArgs.screen != "routes" && launchArgs.screen != "riders");
    loadMark("game ready");
    std::string meshTrouble;
    setHttp(winrtHttp);  // sending rides to the bridge (ride_share.h)
    AudioOut audio;  // stopped before the game goes (declared after it)
    auto startSound = [&] {
      return audio.start(sfx::kRate, [&](float* lr, int n) { game.sound().render(lr, n); }, &err);
    };
    if (startSound()) game.loadSounds();
    else log("sound: " + err + ", playing silently");

    // Suspended (the Home button, another app, standby): pause the ride,
    // stop the sound and give the GPU's memory back before the handler
    // returns, as UWP asks; then undo it on resume. The bridge connection
    // may be cut while suspended: BridgeCentral reconnects by itself, and
    // the bridge's last will resets the trainer meanwhile. Unverified on
    // the console.
    auto onSuspend = CoreApplication::Suspending(winrt::auto_revoke, [&](auto&&, auto&&) {
      log("suspending");
      game.pauseRide();
      audio.stop();
      renderer.suspend();
      if (logFile_) logFile_.flush();
    });
    auto onResume = CoreApplication::Resuming(winrt::auto_revoke, [&](auto&&, auto&&) {
      log("resuming");
      renderer.resume();
      if (!startSound()) log("sound: " + err + ", playing silently");
    });
    // (A shot list's rider pedals by themselves: with the trainer on and nobody
    // on it they'd coast to a stop, and a clip pair wouldn't ride alike.)
    if (shotLines.empty()) game.setTrainer(&hub);
    const GraphicsPreset gfx = presetFor(Quality::Medium);
    if (!renderer.setQuality(gfx.shadowMap, gfx.renderScale, gfx.msaa, &err)) log("quality: " + err);
    // What the performance report (perf_report.h) says it was drawn on.
    PerfSetup su;
    auto setUpReport = [&] {
      su.host = "Xbox (UWP)";
      su.adapter = renderer.adapterName();
      su.warp = renderer.isWarp();
      su.width = renderer.width(), su.height = renderer.height(), su.msaa = renderer.msaaSamples();
      su.materials = renderer.materialsLoaded() ? "photo materials loaded" : "photo materials NOT loaded: " + renderer.materialNote();
      su.pipeline = std::string("async compute ") + (renderer.asyncCompute ? "on" : "off") + (renderer.globalIllumination ? ", GI on" : ", GI off") +
                    (renderer.reflections ? ", reflections on" : ", reflections off") +
                    (renderer.volumetricClouds ? ", volumetric clouds" : ", old clouds") + ", locked 30 fps, motion blur";
      su.appMemLimitMB = float(double(winrt::Windows::System::MemoryManager::AppMemoryUsageLimit()) / 1048576.0);
      renderer.videoMemory(nullptr, &su.gpuBudgetMB);
      game.setPerfSetup(su);
    };
    setUpReport();
    float memApp = -1, memGpu = -1;
    double memFrom = -10;
    // Dynamic resolution: the 3D picture's scale follows the GPU's time,
    // so a heavy stretch drops a little sharpness rather than to 30 fps (with
    // vsync on, a frame over 16.7 ms waits for the next vblank). Changed by a
    // step at most every 2 s, with a gap between the down and up thresholds,
    // since each change rebuilds the targets (a brief hitch).
    float dynScale = gfx.renderScale;
    double dynFrom = 0;
    float dynGpu = 0;
    int dynFrames = 0, dynMissed = 0;  // dynMissed: frames in the window that missed a vblank
    constexpr float kDynMin = 0.7f, kDynStep = 0.15f, kDynDown = 15.0f, kDynUp = 11.5f, kDynFar = 18.0f;
    // Every size it can step to made now, while the game loads, and kept
    // (the renderer keeps each size's targets once made): making one the
    // first time it was reached took 100-190 ms mid-ride (the 114 ms frame
    // in Alpine's village, tour 9cec8b1). A ride that works hard reaches
    // them all anyway, so this holds no more memory than one does. (Each is
    // about 75 to 150 MB, reckoned from its targets' sizes, of the 5 GB a
    // game has: so three sizes, not four.)
    for (float sc = gfx.renderScale - kDynStep; sc > kDynMin - 0.05f; sc -= kDynStep)
      if (!renderer.setQuality(gfx.shadowMap, std::max(kDynMin, sc), gfx.msaa, &err)) log("quality: " + err);
    if (!renderer.setQuality(gfx.shadowMap, gfx.renderScale, gfx.msaa, &err)) log("quality: " + err);
    loadMark("dynamic resolution's targets");
    // The pipelines and the gigabyte of textures, now that every target is made and the small files are read; and the
    // ride behind the ride screen, begun after the launch args below.
    renderer.startLoading();
    if (!rideScreen) {
      if (!renderer.finishLoading(&err)) {
        log("D3D12: " + err);
        if (const std::string l = renderer.lost(); !l.empty()) log(l);
        return;
      }
      setUpReport();
      log(renderer.materialNote());
    }

    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::string last, savedHost = o.savedHost;
    double prev = secs(), fpsFrom = prev, fps1From = prev;
    int frames = 0, frames1 = 0;
    // The timings readout: CPU time for the game's update and for handing
    // the frame to the GPU (which includes waiting on it), and the longest
    // frame of the last 5 s, so a brief stall still shows on a photo.
    float cpuUpdate = 0, cpuRender = 0, lastRender = 0, lastUpdate = 0, lastDraw = -1;
    std::vector<std::pair<double, float>> recent;  // (when, frame ms)
    std::string fps1Text = "-- fps";
    bool perf = false, perfKey = false;
    bool asyncWanted = true;  // launch args --async: what the probe puts back
    bool groundWanted = true;  // launch args --ground
    bool barkWanted = true, reliefWanted = true;  // launch args --bark
    bool giWanted = true;  // launch args --gi
    bool reflectWanted = true;  // launch args --reflect
    bool cloudsWanted = true;  // launch args --clouds
    bool fogWanted = true;  // launch args --fog
    bool riderLookWanted = true;  // launch args --rider-look
    int marksWanted = 1;          // launch args --gpu-marks
    // The frame rate (launch args --fps): locked to 30 (a frame every 2
    // vblanks) with motion blur, realism step 4 (Andy 2026-12-16: "happy to
    // drop to 30fps"); --fps 60 as before.
    int fpsWanted = 30;
    bool upscaleWanted = true;
    float resWanted = 0;  // launch args --res: the 3D picture held at this scale (0: dynamic)
    int probeApplied = -1;  // the GPU probe's configuration the renderer is set to (-1: none)
    // Started for a test (tools/xbox.py shoot): launch-args.txt in LocalState
    // says where to start, with the desktop's flags (parseLaunchArgs), since
    // the Device Portal can't pass a launch any arguments. It's used up at
    // once, so the next launch (a ride from the handlebars) starts as usual.
    if (haveArgs) {
      {
        const LaunchArgs& la = launchArgs;
        log("launch args: " + launchText);
        for (const std::string& u : la.unknown) log("launch args: not known: " + u);
        perf = la.perf;
        renderer.depthPrepass = la.prepass;
        renderer.asyncCompute = asyncWanted = la.async;
        su.pipeline = std::string("async compute ") + (renderer.asyncCompute ? "on" : "off") + (la.gi ? ", GI on" : ", GI off") +
                      (la.reflect ? ", reflections on" : ", reflections off") + (la.clouds ? ", volumetric clouds" : ", old clouds") +
                      (la.fps >= 60 ? ", 60 fps" : ", locked 30 fps") + (la.motionBlur ? ", motion blur" : ", no motion blur") +
                      (la.upscale ? ", temporal upscaling" : ", plain upscaling");
        game.setPerfSetup(su);
        renderer.scannedGround = groundWanted = la.ground;
        renderer.fullBark = barkWanted = la.bark;
        renderer.barkRelief = reliefWanted = la.barkRelief;
        renderer.globalIllumination = giWanted = la.gi;
        renderer.reflections = reflectWanted = la.reflect;
        renderer.volumetricClouds = cloudsWanted = la.clouds;
        renderer.volumetricFog = fogWanted = la.fog;
        renderer.riderLook = riderLookWanted = la.riderLook;
        renderer.gpuMarks = marksWanted = la.gpuMarks;
        renderer.motionBlur = la.motionBlur;
        upscaleWanted = la.upscale;
        if (!renderer.setTemporalUpscale(la.upscale, &err)) log("upscaling: " + err);
        resWanted = la.res;
        if (resWanted > 0) {
          dynScale = resWanted;
          if (!renderer.setQuality(gfx.shadowMap, dynScale, gfx.msaa, &err)) log("quality: " + err);
        }
        fpsWanted = la.fps;
        renderer.moveMeshesIn = la.meshesMove;
        renderer.weldMeshes = la.weld;  // (for what goes up from here on: the ride's stage)
        if (rideScreen) game.beginBackdrop();  // (before its other pages, which are over it too)
        if (la.screen != "menu" && !game.openPage(la.screen)) {  // (places, routes and riders: the menu's other pages)
          // A ride warmed up a minute, as the desktop's --shot; the tour
          // from its first stop, timed as from the ride screen.
          if (!game.rideDemo(la.demo, &err)) {
            log("launch args: " + err);
            if (!game.buildBackdrop(&err)) log("backdrop: " + err);
          }
          else if (!game.world().tour().on) game.world().warmUp(60);
        }
        prev = secs();  // (the stage's build isn't the first frame's time)
      }
    }
    if (rideScreen && !haveArgs) game.beginBackdrop();
    renderer.presentInterval = fpsWanted >= 60 ? 1 : 2;
    // The shot list's run: a still camera at each picture, its frames drawn
    // as fast as the GPU goes (no vsync), each picture written while the
    // next is set up.
    ShotRunner shots;
    constexpr int kShotFrames = 16;  // frames from a camera's cut to its picture (--frames N for a line)
    if (!shotLines.empty()) {
      log("shot list: " + std::to_string(shotLines.size()) + " pictures into LocalState\\shots");
      renderer.presentInterval = 0;
      renderer.shotsInBackground = true;
      renderer.jpegQuality = 92;
      shots.start(std::move(shotLines), local + "\\shots", "jpg", kShotFrames);
    }
    loadMark("first frame");
    // Till the renderer has all it needs and there's a world to draw, the
    // ride screen is the 2D alone over a painted land (drawMenuLand), which
    // then fades out over the world.
    bool wasFlat = false, loaded = false;
    double landFrom = -10;  // when the world first showed
    bool pickedRiding = false;
    int flatFrames = 0;
    double pickAt = -1;  // launch args --pick: when
    bool picked = false;
    while (!closed_) {
      for (const std::string& l : takeLoadMarks()) log(l);  // (loads: where the time went)
      window.Dispatcher().ProcessEvents(CoreProcessEventsOption::ProcessAllIfPresent);
      b = window.Bounds();
      if (!renderer.resize(pixels(b.Width), pixels(b.Height), &err)) log("resize: " + err);

      // The first gamepad, as actions (input.h).
      PadState pad;
      Input::Held held{};
      auto pads = Gamepad::Gamepads();
      if (pads.Size() > 0) {
        GamepadReading r = pads.GetAt(0).GetCurrentReading();
        auto down = [&](GamepadButtons x) { return (r.Buttons & x) == x; };
        auto on = [&](Action a, bool v) { held[size_t(a)] = held[size_t(a)] || v; };
        on(Action::Up, down(GamepadButtons::DPadUp) || r.LeftThumbstickY > 0.6);
        on(Action::Down, down(GamepadButtons::DPadDown) || r.LeftThumbstickY < -0.6);
        on(Action::Left, down(GamepadButtons::DPadLeft) || r.LeftThumbstickX < -0.6);
        on(Action::Right, down(GamepadButtons::DPadRight) || r.LeftThumbstickX > 0.6);
        on(Action::Accept, down(GamepadButtons::A));
        on(Action::Back, down(GamepadButtons::B));
        on(Action::Pause, down(GamepadButtons::Menu));
        on(Action::ShiftUp, down(GamepadButtons::RightShoulder));
        on(Action::ShiftDown, down(GamepadButtons::LeftShoulder));
        on(Action::Camera, down(GamepadButtons::Y));
        on(Action::Harder, r.RightTrigger > 0.8);
        on(Action::Easier, r.LeftTrigger > 0.8);
        pad.connected = true;
        pad.a = down(GamepadButtons::A);
        pad.b = down(GamepadButtons::B);
        pad.view = down(GamepadButtons::View);
      }
      for (int k = 0; k < kKeys; k++) {
        if (keyHeld_[k] || keyTapped_[k]) held[size_t(kKeyActions[k])] = true;
        keyTapped_[k] = false;
      }
      double now = secs();
      if (haveArgs && launchArgs.pick >= 0 && !picked && flatFrames > 0) {
        if (pickAt < 0) pickAt = now + double(launchArgs.pick);
        if (now >= pickAt) {
          picked = true;
          input.tap(Action::Accept);
          loadMark("--pick: a ride picked, the world " + std::string(game.worldUp() ? "up" : "not up yet"));
        }
      }
      input.update(held, now);
      // View: the GPU's timings on screen, on and off.
      if (pad.view && !perfKey) perf = !perf;
      perfKey = pad.view;

      auto s = bridge->status();
      game.setBridgeAddress(s.link == BridgeCentral::Link::Up ? s.host : "");
      for (auto& l : bridge->takeLog()) log("bridge: " + l);
      for (auto& l : hub.takeLog()) log("trainer: " + l);
      std::string line = spikeLine(s, pad);
      if (line != last) log(line), last = line;
      // Remember a bridge that answered, for next time.
      if (s.link == BridgeCentral::Link::Up && s.host != savedHost) {
        savedHost = s.host;
        std::ofstream(savedPath) << savedHost << "\n";
      }

      const float frameMs = float((now - prev) * 1000);
      const float dt = float(std::min(0.1, now - prev));
      prev = now;
      recent.emplace_back(now, frameMs);
      {
        // The last frame's timings, for the tour and the performance report.
        if (now - memFrom >= 1) {
          memFrom = now;
          memApp = appMemMB();
          if (!renderer.videoMemory(&memGpu, nullptr)) memGpu = -1;
        }
        if (su.width != renderer.width() || su.height != renderer.height()) {  // (the window's size came after)
          su.width = renderer.width(), su.height = renderer.height(), su.msaa = renderer.msaaSamples();
          game.setPerfSetup(su);
        }
        PerfSample ps;
        ps.frameMs = frameMs;
        ps.cpuUpdateMs = lastUpdate;
        ps.cpuRenderMs = lastRender;
        ps.waitMs = renderer.lastWaitMs();
        ps.drawMs = lastDraw;
        if (!renderer.isWarp() && renderer.gpuTimes().frames > 0)
          for (int i = 0; i < kPerfPasses; i++) ps.gpu[i] = renderer.gpuTimes().last[i];
        const Renderer::DrawStats& ds = renderer.drawStats();
        ps.shadowDraws = ds.shadowDraws, ps.sceneDraws = ds.sceneDraws;
        ps.shadowTris = ds.shadowTris, ps.sceneTris = ds.sceneTris;
        ps.resScale = dynScale;
        ps.appMemMB = memApp, ps.gpuMemMB = memGpu;
        game.framePerf(ps);
        // The GPU probe (gpu_probe.h, launch args --probe): the renderer's
        // quality follows the configuration being timed; at the end the
        // report is saved and sent, and the quality put back.
        GpuProbe& probe = game.world().probe;
        probe.frame(ps);
        renderer.patchesFirst = probe.on() || shots.on();
        if (probe.on() && probe.config() != probeApplied) {
          probeApplied = probe.config();
          const ProbeSwitches& sw = probe.switches();
          dynScale = sw.scale;
          if (!renderer.setQuality(std::max(256, int(float(gfx.shadowMap) * sw.shadowMapScale)), dynScale, gfx.msaa, &err))
            log("quality: " + err);
          if (!renderer.setTemporalAA(sw.taa, &err)) log("antialiasing: " + err);
          if (!renderer.setTemporalUpscale(upscaleWanted && sw.upscale, &err)) log("upscaling: " + err);
          renderer.shadowLinearCutout = sw.shadowLinearCutout, renderer.shadowSolidLand = sw.shadowSolidLand;
          renderer.shadowPcfLite = sw.pcfLite, renderer.probeNoCloudShadows = !sw.cloudShadows, renderer.probeNoMeanReads = !sw.meanReads;
          renderer.shadowNearEvery = sw.nearShadowEvery;
          renderer.depthPrepass = sw.prepass;
          renderer.asyncCompute = asyncWanted && sw.async;
          renderer.ambientOcclusion = sw.ao;
          renderer.scannedGround = groundWanted && sw.scannedGround;
          renderer.fullBark = barkWanted && sw.fullBark, renderer.barkRelief = reliefWanted && sw.barkRelief;
          renderer.globalIllumination = giWanted && sw.gi;
          renderer.canopyLight = sw.canopy;
          renderer.probeNoMist = !sw.mist, renderer.probeNoWet = !sw.wet, renderer.probeNoRain = !sw.rain;
          renderer.probeFairClouds = !sw.cloud;
          renderer.probeNoFront = !sw.front;
          renderer.lightShafts = sw.shafts;
          renderer.reflections = reflectWanted && sw.reflections;
          renderer.volumetricClouds = cloudsWanted && sw.clouds;
          renderer.volumetricFog = fogWanted && sw.fog;
          renderer.riderLook = riderLookWanted && sw.riderLook;
          renderer.gpuMarks = sw.gpuMarks < 0 ? marksWanted : sw.gpuMarks;
          float gpuNow = -1;
          renderer.videoMemory(&gpuNow, nullptr);
          log(probe.progress() + "; memory " + std::to_string(int(appMemMB())) + " of " + std::to_string(int(su.appMemLimitMB)) + " MB, GPU " +
              std::to_string(int(gpuNow)) + " MB; " + renderer.meshHeapLine() + "; " + game.world().streamsLine());
        }
        if (probe.done() && probeApplied >= 0) {
          probeApplied = -1;
          if (!renderer.setQuality(gfx.shadowMap, dynScale, gfx.msaa, &err)) log("quality: " + err);
          if (!renderer.setTemporalAA(true, &err)) log("antialiasing: " + err);
          if (!renderer.setTemporalUpscale(upscaleWanted, &err)) log("upscaling: " + err);
          renderer.shadowLinearCutout = renderer.shadowSolidLand = true;
          renderer.shadowPcfLite = renderer.probeNoCloudShadows = renderer.probeNoMeanReads = false;
          renderer.shadowNearEvery = 2;
          renderer.depthPrepass = true;
          renderer.asyncCompute = asyncWanted;
          renderer.ambientOcclusion = true;
          renderer.scannedGround = groundWanted;
          renderer.fullBark = barkWanted, renderer.barkRelief = reliefWanted;
          renderer.globalIllumination = giWanted;
          renderer.canopyLight = true;
          renderer.probeNoMist = renderer.probeNoWet = renderer.probeNoRain = renderer.probeFairClouds = renderer.probeNoFront = false;
          renderer.lightShafts = true;
          renderer.reflections = reflectWanted;
          renderer.volumetricClouds = cloudsWanted;
          renderer.volumetricFog = fogWanted;
          renderer.riderLook = riderLookWanted;
          renderer.gpuMarks = marksWanted;
          const std::string report = game.finishProbe();
          log(probe.on() ? "GPU probe: next place, " + probe.place() : "GPU probe done:\n" + report);
          dynGpu = 0, dynFrames = 0, dynFrom = now;
        }
      }
      while (!recent.empty() && recent.front().first < now - 5) recent.erase(recent.begin());
      ShotRunner::Frame shotFrame;
      if (shots.on()) {
        shotFrame = shots.step(game);
        if (shots.done()) {
          if (!renderer.finishShots(&err)) log("shot list: " + err);
          shots.packClips();  // (each clip's frames into one .tar: one file to fetch and to clear; writes report.txt)
          log(shots.report());
          CoreApplication::Exit();  // (the next launch, from the handlebars, starts as usual)
          break;
        }
        if (shotFrame.begin) {
          const LaunchArgs& la = shotFrame.line->args;
          perf = la.perf;
          renderer.depthPrepass = la.prepass;
          renderer.asyncCompute = la.async;
          renderer.scannedGround = la.ground;
          renderer.globalIllumination = la.gi;
          renderer.reflections = la.reflect;
          renderer.volumetricClouds = la.clouds;  // (--weld: as the list started; the stage is up by now)
          gContactShadows = la.demo.contact;
          gRuts = la.demo.ruts;
          gToneFilm = la.demo.toneFilm;
          gGrassCull = la.demo.grassCull;
          gGrassFine = la.demo.grassFine;
          gGrassFirst = la.demo.grassFirst;
          gGroundReadsEvery = la.demo.groundReadsEvery;
          gFarCover = la.demo.farCover;
          renderer.motionBlur = la.motionBlur;
          if (!renderer.setTemporalUpscale(la.upscale, &err)) log("upscaling: " + err);
          dynScale = la.res > 0 ? la.res : gfx.renderScale;
          if (!renderer.setQuality(gfx.shadowMap, dynScale, gfx.msaa, &err)) log("quality: " + err);
          renderer.volumetricFog = la.fog;
          renderer.riderLook = la.riderLook;
          renderer.gpuMarks = la.gpuMarks;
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
        }
        if (shotFrame.cut) renderer.cut();
        game.world().hold = !shotFrame.ride || shotFrame.line->args.demo.still;  // (--still on: a clip from where they stand)
      }
      const bool hud = !shotFrame.line || shotFrame.line->args.hud;
      // (A clip's frames: as at the frame rate asked for, however fast they're drawn.)
      game.update(input, shotFrame.ride ? 1.0f / float(shotFrame.line->args.fps) : dt);
      const bool flat = !game.worldUp();
      if (picked && !pickedRiding && game.state() == TrainerGame::State::Riding) {
        pickedRiding = true;
        loadMark("--pick: riding");
      }
      if (!loaded && (renderer.ready() || !flat)) {
        // (Waits only where a ride was picked before it was all there.)
        if (!renderer.finishLoading(&err)) {
          log("D3D12: " + err);
          if (const std::string l = renderer.lost(); !l.empty()) log(l);
          break;
        }
        loaded = game.worldReady = true;
        setUpReport();
        log(renderer.materialNote());
        loadMark("the renderer has all it needs");
      }
      StageShot sh;
      if (!flat) sh = game.shot(renderer.width(), renderer.height());
      if (wasFlat && !flat) {
        landFrom = secs();
        log("the world is up, " + std::to_string(renderer.meshBytes() / 1048576) + " MB of vertices");
        loadMark("the world behind the ride screen");
      }
      wasFlat = flat;
      lastUpdate = float((secs() - now) * 1000);
      cpuUpdate += (lastUpdate - cpuUpdate) * 0.1f;
      // Unverified: whether the TV overscans. 1 uses the whole picture.
      ui2d::begin(renderer.width(), renderer.height(), dt, 1);
      const bool menus = game.state() == TrainerGame::State::Menu;
      if (flat) drawMenuLand();
      else if (menus) drawMenuLand(titleCardAlpha(float(secs() - landFrom) + kTitleHold));
      if (hud) game.drawUi();
      // (Nothing of the host's over the ride's picture, or a shot list's.)
      const bool picture = game.picturing() || game.birdMode() || shots.on();
      if (!picture) drawBridgeLine(game.hud(), s, game.state() == TrainerGame::State::Riding);
      // The title card fading out over the menu as it first shows.
      if (!picture) drawTitleCard(titleFont, "", titleCardAlpha(float(now) + (rideScreen ? kTitleHold : 0.0f)));
      // Without a hardware GPU (on Xbox: the package isn't set to Game in Dev
      // Home, so D3D12 only gets the WARP software device) it says so on screen.
      if ((perf || renderer.isWarp()) && !picture)
        drawPerfLine(game.hud(), (renderer.isWarp() ? std::string("Software rendering (WARP): set this app's type to Game in Dev Home. ")
                                                    : std::string()) + fps1Text + ", " + renderer.gpuLine());
      const std::string drawnBy = drawnByLine();  // (resets the counts, every frame)
      if (perf && !picture) {
        float worst = 0;
        for (auto& r : recent) worst = std::max(worst, r.second);
        char b[160];
        std::snprintf(b, sizeof b, "CPU update %.1f ms, render %.1f ms (%.1f of it waiting for the GPU and vsync); worst frame %.1f ms (5 s)",
                      cpuUpdate, cpuRender, renderer.waitMs(), worst);
        drawPerfLine(game.hud(), b, 1);
        // Vsync: Present waits for a vblank (interval 1), so each frame is
        // shown for a whole number of them; how many, over the last second.
        int one = 0, two = 0, more = 0;
        for (auto& r : recent)
          if (r.first >= now - 1) (r.second < 20 ? one : r.second < 37 ? two : more)++;
        std::snprintf(b, sizeof b, "Vsync on; last 1 s: %d frames at 1 vblank, %d at 2, %d at 3+; resolution %d%%", one, two,
                      more, int(dynScale * 100 + 0.5f));
        drawPerfLine(game.hud(), b, 2);
        drawPerfLine(game.hud(), renderer.drawLine(), 3);
        drawPerfLine(game.hud(), game.where(), 4);
        drawPerfLine(game.hud(), drawnBy, 5);
        float graph[180];
        int n = 0;
        for (size_t i = recent.size() > 180 ? recent.size() - 180 : 0; i < recent.size(); i++) graph[n++] = recent[i].second;
        drawFrameGraph(game.hud(), graph, n, 6);
      }
      if (game.world().probe.on() && !picture) drawPerfLine(game.hud(), game.world().probe.progress(), perf ? 8 : 0);
      bridge->setDisplay(toDisplay(game.display()));
      bridge->setMenu(toMenu(game.handlebarMenu()));
      bridge->setChoice(toChoice(game.handlebarChoice()));
      const double renderFrom = secs();
      // The ride's picture for the phone, when the game wants this frame saved.
      const std::string picturePath = shots.on() ? shotFrame.save : game.shotWanted();
      double drawSecs = 0;  // (in the game's drawing, of the render: the perf report's stalls)
      const bool drawn = flat ? renderer.flatFrame(&err) : renderer.frame(
          sh.frame,
          [&](Pass p, const Matrix& vp, const Matrix& cvp, SceneSink& out) {
            const double from = secs();
            game.draw(sh, out, p, vp, cvp);
            drawSecs += secs() - from;
          },
          nullptr, picturePath, &err);
      if (const std::string l = flat ? std::string() : renderer.firstFrames(); !l.empty()) log(l);
      lastDraw = float(drawSecs * 1000);
      if (!picturePath.empty()) shots.on() ? shots.saved(drawn, err) : game.shotTaken(drawn);
      if (!drawn && !(picturePath.size() && err.rfind("couldn't write", 0) == 0)) {
        log("frame: " + err);
        if (const std::string l = renderer.lost(); !l.empty()) log(l);
        break;
      }
      if (!drawn) log("frame: " + err);
      if (flat && ++flatFrames == 1) loadMark("the ride screen is up");
      lastRender = float((secs() - renderFrom) * 1000);
      if (!flat && !renderer.isWarp() && resWanted <= 0 && !game.world().probe.on() && !shots.on()) {  // (the probe sets the resolution itself; a shot list's is full)
        // (Its limits in 60 fps frames: at 30 fps, twice as long.)
        const float per = float(std::max(1, renderer.presentInterval));
        dynGpu += renderer.gpuTimes().total / per, dynFrames++;
        if (frameMs > 25 * per) dynMissed++;
        // (Too slow already, and upscaled: down after half a second, since a
        // step then keeps the history and doesn't show. A tour's first
        // stops spent their first seconds at full size and 30 ms.)
        const bool over = renderer.upscaling() && now - dynFrom >= 0.5 && dynFrames >= 8 && dynGpu > kDynDown * float(dynFrames);
        if (now - dynFrom >= 2 || over) {
          // The average over the window, and the worst frames of it.
          const float avg = dynGpu / float(std::max(dynFrames, 1));
          float next = dynScale;
          // Well over (a heavy place straight after a jump along the tour,
          // or a new stage): two steps, so it isn't 30 fps for 6 s while
          // it walks down (Rainforest's first stop, tour 0.1.378: 7 s at
          // 31 fps, scale still 84% on average).
          if (avg > kDynDown) next = std::max(kDynMin, dynScale - (avg > kDynFar ? 2 : 1) * kDynStep);
          // The GPU's time no longer counts what runs on the compute queue
          // alongside the main one (Renderer::asyncCompute), which can still
          // make frames miss a vblank (0.1.416 tour, async on: Autumn's muddy
          // stretch held 88% at 55 fps). So the frames themselves have a say:
          // none up while any missed, and a step down while one in ten do and
          // the GPU isn't clearly idle (CPU hitches alone shouldn't blur it).
          const bool missing = dynMissed * 10 >= dynFrames;
          if (avg <= kDynDown && missing && avg > kDynUp) next = std::max(kDynMin, dynScale - kDynStep);
          // Up only if the step's own cost (the GPU's time goes nearly as the
          // pixels) still leaves it under kDynUp: otherwise a place at ~12 ms
          // full size went up, then down, up again, every few seconds (each
          // change started the antialiasing's history afresh: a flash of
          // shimmering edges over the whole picture; Andy 2026-12-17, the
          // moor at 12.1 ms. With temporal upscaling the history carries on.)
          const float up = std::min(gfx.renderScale, dynScale + kDynStep);
          const float upCost = avg * (up * up) / std::max(dynScale * dynScale, 0.01f);
          // (Without the upscaling, not while any of the last 300 frames was
          // slow, either. With it a step up doesn't show, and one slow frame
          // now and then as a ride settles in kept a tour's first 20 s at 70%
          // with the GPU at 13 of 33 ms: tour 7c87ace6.)
          const bool calm = renderer.upscaling() || renderer.gpuTimes().worst < 15 * per;
          if (avg < kDynUp && upCost < kDynUp && calm && dynMissed == 0) next = up;
          if (std::fabs(next - dynScale) > 0.01f) {
            dynScale = next;
            if (!renderer.setQuality(gfx.shadowMap, dynScale, gfx.msaa, &err)) log("quality: " + err);
            log("resolution scale " + std::to_string(dynScale));
          }
          dynGpu = 0, dynFrames = 0, dynMissed = 0, dynFrom = now;
        }
      }
      cpuRender += (lastRender - cpuRender) * 0.1f;
      if (++frames1, now - fps1From >= 1) {
        fps1Text = std::to_string(int(frames1 / (now - fps1From) + 0.5)) + " fps";
        frames1 = 0, fps1From = now;
      }
      // Frame rate and the GPU's timings to the log every 10 s.
      frames++;
      if (now - fpsFrom >= 10) {
        const int fps = int(frames / (now - fpsFrom) + 0.5);
        log("fps " + std::to_string(fps) + "; " + renderer.gpuLine() + "; " + renderer.drawLine() + "; " + renderer.skyLine() + game.where());
        log(renderer.meshHeapLine());
        if (const std::string t = renderer.meshTrouble(); t != meshTrouble) log(meshTrouble = t);
        frames = 0, fpsFrom = now;
      }
    }
    bridge->stop();
    setLoadSink(nullptr);  // (it was this App's log)
  }

 private:
  // The keys taken from a keyboard or keypad, and the action each holds.
  static constexpr int kKeys = 6;
  static constexpr const char* kKeyNames[kKeys] = {"up", "down", "left", "right", "enter", "escape"};
  static constexpr Action kKeyActions[kKeys] = {Action::Up, Action::Down, Action::Left, Action::Right, Action::Accept, Action::Back};
  int keyOf(winrt::Windows::System::VirtualKey v) {
    using K = winrt::Windows::System::VirtualKey;
    static constexpr K kVk[kKeys] = {K::Up, K::Down, K::Left, K::Right, K::Enter, K::Escape};
    for (int k = 0; k < kKeys; k++)
      if (kVk[k] == v) return k;
    return -1;
  }
  bool keyHeld_[kKeys]{}, keyTapped_[kKeys]{}, keySeen_[kKeys]{};
  int lastOddKey_ = -1;
  bool closed_ = false;
  std::ofstream logFile_;
  std::mutex logM_;
};

int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
  CoreApplication::Run(make<App>());
  return 0;
}

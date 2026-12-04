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
#include <winrt/Windows.UI.Core.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>

#include "audio_out.h"
#include "bridge_central.h"
#include "draw2d.h"
#include "hud.h"
#include "paths.h"
#include "renderer.h"
#include "spike.h"
#include "ftms.h"
#include "game.h"
#include "input.h"

using namespace winrt;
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
    // B is the game's Back: keep the system from taking it as "go back",
    // which would leave the app.
    winrt::Windows::UI::Core::SystemNavigationManager::GetForCurrentView().BackRequested(
        [](auto&&, winrt::Windows::UI::Core::BackRequestedEventArgs const& e) { e.Handled(true); });
  }

  void log(const std::string& line) {
    OutputDebugStringA((line + "\n").c_str());
    if (logFile_) logFile_ << line << std::endl;
  }

  void Run() {
    CoreWindow window = CoreWindow::GetForCurrentThread();
    window.Activate();

    std::string local = narrow(std::wstring(winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path()));
    setSaveRoot(local);
    setDataRoot(narrow(std::wstring(winrt::Windows::ApplicationModel::Package::Current().InstalledLocation().Path())));
    logFile_.open(local + "\\spike.log", std::ios::app);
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
    Renderer renderer;
    if (!renderer.init(false, &err) ||
        !renderer.attachCoreWindow(winrt::get_unknown(window), pixels(b.Width), pixels(b.Height), &err)) {
      log("D3D12: " + err);
      return;
    }
    log("D3D12 on " + renderer.adapterName() + (renderer.isWarp() ? " (WARP)" : "") + ", " +
        std::to_string(renderer.width()) + "x" + std::to_string(renderer.height()) + "; " + renderer.materialNote());

    Input input;
    bridge->onInput([&](const tl_input_event& e) {
      Action act;
      MenuEvent me;
      if (inputAction(e.event, &act)) input.tap(act);
      else if (menuEvent(e, &me)) input.menuTap(me);
    });
    TrainerGame game;
    if (!game.init(Quality::Medium, &err)) {
      log("game: " + err);
      return;
    }
    log("game ready, " + std::to_string(renderer.meshBytes() / 1048576) + " MB of vertices");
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
    game.setTrainer(&hub);
    const GraphicsPreset gfx = presetFor(Quality::Medium);
    if (!renderer.setQuality(gfx.shadowMap, gfx.renderScale, gfx.msaa, &err)) log("quality: " + err);

    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::string last, savedHost = o.savedHost;
    double prev = secs(), fpsFrom = prev;
    int frames = 0;
    bool perf = false, perfKey = false;
    std::string fpsText;
    while (!closed_) {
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
      double now = secs();
      input.update(held, now);
      // View: the GPU's timings on screen, on and off.
      if (pad.view && !perfKey) perf = !perf;
      perfKey = pad.view;

      auto s = bridge->status();
      for (auto& l : bridge->takeLog()) log("bridge: " + l);
      for (auto& l : hub.takeLog()) log("trainer: " + l);
      std::string line = spikeLine(s, pad);
      if (line != last) log(line), last = line;
      // Remember a bridge that answered, for next time.
      if (s.link == BridgeCentral::Link::Up && s.host != savedHost) {
        savedHost = s.host;
        std::ofstream(savedPath) << savedHost << "\n";
      }

      const float dt = float(std::min(0.1, now - prev));
      prev = now;
      game.update(input, dt);
      StageShot sh = game.shot(renderer.width(), renderer.height());
      // Unverified: whether the TV overscans. 1 uses the whole picture.
      ui2d::begin(renderer.width(), renderer.height(), dt, 1);
      game.drawUi();
      drawBridgeLine(game.hud(), s);
      // Without a hardware GPU (on Xbox: the package isn't set to Game in Dev
      // Home, so D3D12 only gets the WARP software device) it says so on screen.
      if (perf || renderer.isWarp())
        drawPerfLine(game.hud(), (renderer.isWarp() ? std::string("Software rendering (WARP): set this app's type to Game in Dev Home. ")
                                                    : std::string()) + fpsText + renderer.gpuLine());
      bridge->setDisplay(toDisplay(game.display()));
      bridge->setMenu(toMenu(game.handlebarMenu()));
      if (!renderer.frame(
              sh.frame,
              [&](Pass p, const Matrix& vp, const Matrix& cvp, SceneSink& out) { game.draw(sh, out, p, vp, cvp); },
              nullptr, "", &err)) {
        log("frame: " + err);
        break;
      }
      // Frame rate and the GPU's timings to the log every 10 s.
      frames++;
      if (now - fpsFrom >= 10) {
        const int fps = int(frames / (now - fpsFrom) + 0.5);
        fpsText = std::to_string(fps) + " fps, ";
        log("fps " + std::to_string(fps) + "; " + renderer.gpuLine());
        frames = 0, fpsFrom = now;
      }
    }
    bridge->stop();
  }

 private:
  bool closed_ = false;
  std::ofstream logFile_;
};

int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
  CoreApplication::Run(make<App>());
  return 0;
}

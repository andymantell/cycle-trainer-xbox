// The Xbox app (UWP, CoreWindow, C++/WinRT). For now (G2) it rides along
// a stage drawn with Direct3D 12 (pad A changes the camera, the right
// trigger rides faster), and looks for the bridge (the address it found
// last time, else a UDP probe) and says HELLO. The HUD, bottom left,
// shows how the bridge is doing (see spike.h); the log goes to the
// debugger and to LocalState\spike.log. The game's data (models,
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

#include "bridge_central.h"
#include "draw2d.h"
#include "hud.h"
#include "paths.h"
#include "renderer.h"
#include "spike.h"
#include "stage_demo.h"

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
    auto bridge = std::make_unique<BridgeCentral>(o);
    std::string err;
    if (!bridge->start(&err)) log("bridge: " + err);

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
        std::to_string(renderer.width()) + "x" + std::to_string(renderer.height()));

    StageDemo demo;
    if (!demo.build(DemoOptions{}, &err)) {
      log("stage: " + err);
      return;
    }
    log("stage " + demo.stage().course.name + ", " + std::to_string(renderer.meshBytes() / 1048576) + " MB of vertices");
    Hud hud;
    hud.load();
    const GraphicsPreset& gfx = demo.preset();
    if (!renderer.setQuality(gfx.shadowMap, gfx.renderScale, gfx.msaa, &err)) log("quality: " + err);

    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::string last, savedHost = o.savedHost;
    bool padA = false;
    double prev = secs(), fpsFrom = prev;
    int frames = 0;
    while (!closed_) {
      window.Dispatcher().ProcessEvents(CoreProcessEventsOption::ProcessAllIfPresent);
      b = window.Bounds();
      if (!renderer.resize(pixels(b.Width), pixels(b.Height), &err)) log("resize: " + err);

      PadState pad;
      auto pads = Gamepad::Gamepads();
      if (pads.Size() > 0) {
        GamepadReading r = pads.GetAt(0).GetCurrentReading();
        auto dead = [](double v) { return std::abs(v) < 0.15 ? 0.0f : float(v); };
        pad.connected = true;
        pad.lx = dead(r.LeftThumbstickX);
        pad.ly = dead(r.LeftThumbstickY);
        pad.rt = float(r.RightTrigger);
        pad.a = (r.Buttons & GamepadButtons::A) == GamepadButtons::A;
        pad.b = (r.Buttons & GamepadButtons::B) == GamepadButtons::B;
      }
      if (pad.a && !padA) demo.view = ShotView((int(demo.view) + 1) % 4);
      padA = pad.a;

      auto s = bridge->status();
      for (auto& l : bridge->takeLog()) log("bridge: " + l);
      std::string line = spikeLine(s, pad);
      if (line != last) log(line), last = line;
      // Remember a bridge that answered, for next time.
      if (s.link == BridgeCentral::Link::Up && s.host != savedHost) {
        savedHost = s.host;
        std::ofstream(savedPath) << savedHost << "\n";
      }

      double now = secs();
      const float dt = float(std::min(0.1, now - prev));
      prev = now;
      demo.advance(dt * (1 + 3 * pad.rt));
      StageShot sh = demo.shot(renderer.width(), renderer.height());
      // Unverified: whether the TV overscans. 1 uses the whole picture.
      ui2d::begin(renderer.width(), renderer.height(), dt, 1);
      drawDemoHud(hud, demo, s);
      if (!renderer.frame(
              sh.frame,
              [&](Pass p, const Matrix& vp, const Matrix& cvp, SceneSink& out) { demo.draw(sh, out, p, vp, cvp); },
              nullptr, "", &err)) {
        log("frame: " + err);
        break;
      }
      // Frame rate to the log every 10 s, until there's a HUD.
      frames++;
      if (now - fpsFrom >= 10) {
        log("fps " + std::to_string(int(frames / (now - fpsFrom) + 0.5)));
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

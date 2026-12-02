// The Xbox app (UWP, CoreWindow, C++/WinRT): the G0 spike. Draws the
// triangle with Direct3D 12, reads the gamepad, and looks for the bridge
// (the address it found last time, else a UDP probe) and says HELLO. The
// background shows how the bridge is doing (see spike.h); the log goes to
// the debugger and to LocalState\spike.log.
#include <Unknwn.h>
#include <winrt/Windows.ApplicationModel.Core.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Gaming.Input.h>
#include <winrt/Windows.Graphics.Display.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.UI.Core.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>

#include "bridge_central.h"
#include "gpu.h"
#include "paths.h"
#include "spike.h"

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
    Gpu gpu;
    if (!gpu.init(false, &err) || !gpu.attachCoreWindow(winrt::get_unknown(window), pixels(b.Width), pixels(b.Height), &err)) {
      log("D3D12: " + err);
      return;
    }
    log("D3D12 on " + gpu.adapterName() + (gpu.isWarp() ? " (WARP)" : "") + ", " + std::to_string(gpu.width()) + "x" +
        std::to_string(gpu.height()));

    auto t0 = std::chrono::steady_clock::now();
    std::string last, savedHost = o.savedHost;
    while (!closed_) {
      window.Dispatcher().ProcessEvents(CoreProcessEventsOption::ProcessAllIfPresent);
      b = window.Bounds();
      if (!gpu.resize(pixels(b.Width), pixels(b.Height), &err)) log("resize: " + err);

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

      auto s = bridge->status();
      for (auto& l : bridge->takeLog()) log("bridge: " + l);
      std::string line = spikeLine(s, pad);
      if (line != last) log(line), last = line;
      // Remember a bridge that answered, for next time.
      if (s.link == BridgeCentral::Link::Up && s.host != savedHost) {
        savedHost = s.host;
        std::ofstream(savedPath) << savedHost << "\n";
      }

      double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      SpikeView v = spikeView(s, pad, t);
      FrameParams f;
      for (int i = 0; i < 4; i++) f.clear[i] = v.clear[i], f.tint[i] = v.tint[i];
      f.offset[0] = v.offset[0], f.offset[1] = v.offset[1], f.angle = v.angle, f.scale = v.scale;
      if (!gpu.frame(f, "", &err)) {
        log("frame: " + err);
        break;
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

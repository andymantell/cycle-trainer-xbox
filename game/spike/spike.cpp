#include "spike.h"

#include "guidance.h"
#include "hr_zones.h"


void bridgeBadge(const BridgeCentral::Status& s, float v[4]) {
  auto set = [&](float r, float g, float b) { v[0] = r, v[1] = g, v[2] = b, v[3] = 1; };
  using L = BridgeCentral::Link;
  if (s.link == L::Refused) set(0.85f, 0.15f, 0.15f);
  else if (s.link == L::Up && s.trainerState == TL_READY) set(0.15f, 0.75f, 0.25f);
  else if (s.link == L::Up) set(0.95f, 0.65f, 0.10f);
  else set(0.55f, 0.55f, 0.58f);
}

std::string spikeLine(const BridgeCentral::Status& s, const PadState& pad) {
  using L = BridgeCentral::Link;
  static const char* links[] = {"idle", "searching", "connecting", "hello", "up", "refused"};
  std::string line = std::string("bridge ") + links[int(s.link)];
  if (!s.host.empty()) line += " " + s.host;
  if (s.link == L::Up) line += " (" + s.bridgeName + ")";
  if (s.trainerState == TL_READY) line += ", trainer ready: " + s.trainerName;
  else if (s.trainerState >= 0) line += ", trainer state " + std::to_string(s.trainerState);
  line += pad.connected ? std::string("; pad") + (pad.a ? " A" : "") + (pad.b ? " B" : "") : "; no pad";
  return line;
}

void drawDemoHud(Hud& hud, const StageDemo& demo, const BridgeCentral::Status& s) {
  const float ftp = 230;
  HudGuide guide;
  guide.zone = powerZone(demo.ride().power, ftp);
  if (demo.ride().heartRate > 0) guide.hrZone = hrZone(demo.ride().heartRate, 190);
  hud.draw(demo.stage().course, demo.ride(), 0, 1, ftp, "", &guide);

  // The bridge, bottom left, clear of the stage profile.
  using L = BridgeCentral::Link;
  std::string line;
  if (s.link == L::Refused) line = "Bridge refused this version";
  else if (s.link == L::Up && s.trainerState == TL_READY) line = "Trainer: " + s.trainerName;
  else if (s.link == L::Up) line = "Bridge " + s.bridgeName + ": no trainer yet";
  else line = "Looking for the bridge...";
  float rgba[4];
  bridgeBadge(s, rgba);
  const float k = hudK(), H = float(GetScreenHeight()), size = 24 * k;
  const float w = hud.measure(line, size) + 64 * k;
  Rectangle r{28 * k, H - 28 * k - 52 * k, w, 52 * k};
  hud.panel(r);
  DrawCircleV({r.x + 24 * k, r.y + r.height / 2}, 9 * k,
              Color{(unsigned char)(rgba[0] * 255), (unsigned char)(rgba[1] * 255), (unsigned char)(rgba[2] * 255), 255});
  hud.text(line, r.x + 44 * k, r.y + (r.height - size) / 2, size, kInk);
}

#include "spike.h"

#include <cmath>

SpikeView spikeView(const BridgeCentral::Status& s, const PadState& pad, double t) {
  SpikeView v{};
  auto set = [&](float r, float g, float b) { v.clear[0] = r, v.clear[1] = g, v.clear[2] = b, v.clear[3] = 1; };
  using L = BridgeCentral::Link;
  if (s.link == L::Refused) set(0.45f, 0.08f, 0.08f);
  else if (s.link == L::Up && s.trainerState == TL_READY) set(0.08f, 0.35f, 0.12f);
  else if (s.link == L::Up) set(0.45f, 0.32f, 0.06f);
  else set(0.16f, 0.16f, 0.18f);
  v.offset[0] = pad.lx * 0.6f;
  v.offset[1] = pad.ly * 0.6f;
  v.angle = float(t * 0.5) + pad.rt * 3.14159f;
  v.scale = pad.b ? 0.3f : 0.5f;
  float k = pad.a ? 0.4f : 1.0f;
  v.tint[0] = 1, v.tint[1] = k, v.tint[2] = k, v.tint[3] = 1;
  return v;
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

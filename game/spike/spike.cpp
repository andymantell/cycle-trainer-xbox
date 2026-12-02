#include "spike.h"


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

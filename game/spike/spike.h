// What the hosts share about the bridge and the pad until there is a real
// HUD (G3): a badge in the corner says how the bridge is doing (grey
// looking for it, amber talking to it with no trainer, green with the
// trainer ready, red if it refused our protocol version), and one line
// for the log.
#pragma once
#include "bridge_central.h"

struct PadState {
  bool connected = false;
  float lx = 0, ly = 0;  // -1..1, up is +
  float rt = 0;          // 0..1
  bool a = false, b = false;
};

void bridgeBadge(const BridgeCentral::Status& bridge, float rgba[4]);
// One line for the log: "bridge up (Fake bridge), trainer ready: Fake Hub; pad: A".
std::string spikeLine(const BridgeCentral::Status& bridge, const PadState& pad);

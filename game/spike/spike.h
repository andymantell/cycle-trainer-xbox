// What the hosts share about the bridge and the pad until the game proper
// runs in them: the bridge's state as a colour (grey looking for it, amber
// talking to it with no trainer, green with the trainer ready, red if it
// refused our protocol version), one line for the log, and the riding HUD
// over the demo ride.
#pragma once
#include "bridge_central.h"
#include "hud.h"
#include "stage_demo.h"

struct PadState {
  bool connected = false;
  float lx = 0, ly = 0;  // -1..1, up is +
  float rt = 0;          // 0..1
  bool a = false, b = false;
};

void bridgeBadge(const BridgeCentral::Status& bridge, float rgba[4]);
// One line for the log: "bridge up (Fake bridge), trainer ready: Fake Hub; pad: A".
std::string spikeLine(const BridgeCentral::Status& bridge, const PadState& pad);

// The riding HUD over the demo ride, with the bridge's state in words
// bottom left. Call between ui2d::begin and the renderer's frame.
void drawDemoHud(Hud& hud, const StageDemo& demo, const BridgeCentral::Status& bridge);

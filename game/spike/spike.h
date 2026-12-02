// What the G0 spike shows, the same in both hosts: the triangle follows the
// left stick and turns with the right trigger, A tints it, and the
// background says how the bridge is doing: grey looking for it, amber
// talking to it with no trainer, green with the trainer ready, red if it
// refused our protocol version. No text yet (G3).
#pragma once
#include "bridge_central.h"

struct PadState {
  bool connected = false;
  float lx = 0, ly = 0;  // -1..1, up is +
  float rt = 0;          // 0..1
  bool a = false, b = false;
};

struct SpikeView {
  float clear[4];
  float offset[2];
  float angle;
  float scale;
  float tint[4];
};

SpikeView spikeView(const BridgeCentral::Status& bridge, const PadState& pad, double seconds);
// One line for the log: "bridge up (Fake bridge), trainer ready: Fake Hub; pad: A".
std::string spikeLine(const BridgeCentral::Status& bridge, const PadState& pad);

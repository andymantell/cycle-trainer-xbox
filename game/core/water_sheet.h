// The lakes' and the sea's surface: one level sheet, cut to a grid over
// the stage and out to the horizon, whose vertices say what the water
// there is like, for water_ps: how far it is to the shore, how open it is
// (a pool a few steps across lies still, the sea never does) and whether
// the shore is a beach or a rock face. So waves break along a beach, wash
// white round the rocks under a cliff, and leave a tarn alone.
#pragma once

#include <functional>
#include <vector>

#include "meshes.h"

struct WaterSheetSpec {
  float minX, minZ, maxX, maxZ;          // the stage's block
  float farX0, farZ0, farX1, farZ1;      // out to here beyond it
  float level;                           // the water's height
  float step = 8;                        // the grid's size (metres, about)
  bool alone = false;                    // just the block's own water, nothing beyond it (a lake up in a valley)
  bool sea = false;                      // water that runs off the block is the sea (else a big lake)
  // How steeply the land may leave the water and still be all beach, and
  // from where it's none (rise over run).
  float beachAll = 0.14f, beachNone = 0.40f;
  Color colour;
  std::function<float(float, float)> land;  // the land's height (called from several threads)
};

// The sheet's triangles, added to `out`: each vertex's normal carries (not
// a normal) x how far to the shore (metres, up to kShoreFar; below 0 on
// the land side), y how open the water is, kStillWater..1 (0: not this
// sheet, a stream or a pool), z how much of a beach the nearest shore is,
// 0..1. Only where there's water, or could be by the next vertex.
void waterSheet(const WaterSheetSpec& w, Soup& out);

constexpr float kShoreFar = 90;  // (open_water.hlsli surfAt: no surf from further out)
constexpr float kStillWater = 0.05f;

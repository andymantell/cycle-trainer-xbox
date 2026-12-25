// The lie of a stage's land, for how much of the sky its hollows see: its
// heights on a coarse grid, out past the block's edges, and over them how
// open the sky is and which way, with the hills all round taken off it. The
// renderer works the same out finely round the rider, with what stands on
// the land (d3d12/sky_field.hlsli), reading these heights for the skyline
// beyond; further off the lit world has these alone.
#pragma once
#include <vector>

#include "raymath.h"

class Terrain;

// On by default; --sky-field off: the shade lit as before (the whole sky
// everywhere but under the trees).
extern bool gSkyField;

struct SkyMap {
  static constexpr int kLand = 256, kSky = 128;  // points a side (each in the middle of its cell)
  static constexpr float kPast = 900;            // metres of land kept beyond the block
  float x0 = 0, z0 = 0, spanX = 0, spanZ = 0;    // the ground it covers; 0: none
  std::vector<float> land;   // kLand x kLand, a row per z: world y (water's face, not its bed)
  std::vector<Vector4> sky;  // kSky x kSky: x the mean visibility over all directions, y z w twice its
                             // first moments (sky_field.hlsli: open ground is 0.5, 0 0.5 0)
  float landAt(float x, float z) const;  // between its points
};
SkyMap buildSkyMap(const Terrain& t);
// How open the sky is over (x, z) at height y, from the land's own heights.
Vector4 skySeen(const SkyMap& m, float x, float y, float z);

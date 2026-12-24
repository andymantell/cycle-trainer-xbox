// The one wind that moves the world: the trees, the grass, the open water,
// the falling leaves, the slant of the rain and the sound of it all, so a
// gust seen coming over the field is the one that bends the trees by the
// trail and is heard as it gets there. (Before, 2026-12-23: each had a
// wind of its own that knew nothing of the others'.)
//
//   what blows    WindNow, a stage's wind at a point along it (stage_view.h
//                 stageWind): its way, its mean speed, how gusty
//   where         WindMap: hills shelter what is behind them, a ridge
//                 catches more, and among the trees it is stiller
//   the gusts     d3d12/wind_field.hlsli, one source for the shaders
//                 (d3d12/wind.hlsli) and for here
#pragma once
#include <cstdint>
#include <vector>

#include "course.h"
#include "raymath.h"
#include "weather.h"

class Terrain;

// On by default; --wind old: everything moves as before.
extern bool gOneWind;

struct WindNow {
  Vector2 toward{0.8f, 0.6f};  // the way the air moves (world x, z; unit): the same for all of a stage (wind_field.hlsli)
  float speed = 5;             // m/s in the open, 10 m up
  float gust = 0.8f;           // how much stronger the peaks are than the mean, and the lulls weaker (0..1)
};
Vector2 windToward(const Course& c);
float windUsual(BiomeId b);  // a fair day's mean speed there, m/s
// along: how far along the stage (0..1, NAN: its most typical), as weatherLight's.
WindNow windFor(const Course& c, WeatherKind w, float along);

// The furthest crownSway (d3d12/wind.hlsli) carries any vertex, metres: its
// strongest, times the most a vertex sways (meshes.cpp append: 200 of 255).
// What the GPU culls keeps that far outside the picture (geo_cull.cpp).
constexpr float kSwayMost = 1.1f;

struct WindMap {
  static constexpr float kCell = 32;  // metres
  // What a frame's shaders get: how it is at 4 x 4 points this far apart,
  // the camera in their middle.
  static constexpr int kPoints = 4;
  static constexpr float kApart = 64;
  float x0 = 0, z0 = 0;               // its corner (whole cells from the world's origin)
  int nx = 0, nz = 0;
  std::vector<uint16_t> cells;  // low byte: at the tree tops; high: near the ground (of 1.6 times the open wind)
  // How much of the wind gets to (x, z): x at the tree tops, y near the ground.
  Vector2 at(float x, float z) const;
  // That, round (x, z), as wind.hlsli windShelter has it: at the tree tops
  // and near the ground, a row per z; the first point. The points go along
  // with the camera, so nothing jumps from one frame to the next.
  void around(float x, float z, float tops[kPoints][kPoints], float low[kPoints][kPoints], float first[2]) const;

 private:
  uint16_t cell(int i, int j) const;
};
// trees: where each stands (x, z).
WindMap buildWindMap(const Terrain& t, const std::vector<Vector2>& trees, Vector2 toward);

// The same as the shaders' (wind.hlsli): the gust alone (0..1), and the wind
// at the tree tops (x) and near the ground (y) in m/s. map null: all open.
float windGust(const WindNow& w, float x, float z, float t);
Vector2 windSpeeds(const WindNow& w, const WindMap* map, float x, float z, float t);

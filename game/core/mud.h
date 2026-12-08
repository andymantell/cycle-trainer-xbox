// Mud on singletrack: where it lies along a trail, how wet it is and where
// water stands in it.
//
// Not random patches (the old noise): mud is where water gathers and stays.
// Along a real path that is the bottom of a dip in the trail's line, a
// level stretch the water can't run off, the approach to a stream it
// crosses (the banks trodden into a wallow), and under trees, where the
// ground never dries. A slope sheds its water and stays firm. How much of
// that a biome has (rainforest and moor most, the dry country none) is the
// biome's own wetness.
//
// planMud works it out once per stage, a value per metre of road, and the
// Terrain keeps it (Terrain::mudAt, poolAt) for everyone who asks: the
// trail's surface (scenery.cpp trailSurface: its ruts, colour and the
// puddles' water), the grass (kept off it) and the tour (a muddy stop).
#pragma once
#include <vector>

#include "course.h"
#include "road.h"

class Terrain;
struct Biome;

// Off: no mud anywhere (--mud off, to time it). Read when a stage is built.
extern bool gMudOn;

// How muddy a biome's trails get, 0 (never: desert, snow, sand) .. 1
// (rainforest): the most any stretch of its trail can be.
float biomeMud(BiomeId id);

struct MudPlan {
  // Per road point (index = s + road.lead): 0 dry .. 1 deep, wet, churned mud.
  std::vector<float> wet;
  // Per road point: the level of the water standing in the mud there
  // (world y), or -1e9 where there's none. Flat across the stretch of a
  // puddle, so the water lies level, filling the ruts first.
  std::vector<float> pool;
};

// Where the mud is (see above). Needs the trail's obstacles placed (it
// keeps off them) and the fords dipped (their banks are low points).
MudPlan planMud(const Course& c, const Road& road, const Terrain& t);

// The trail's centre-line surface at road point i as trailSurface lays it
// (the land, kTrailFlush over it, and the ground's lumps): the bottom of
// the ruts, which a puddle's level is measured from.
float trailBase(const Course& c, const Road& road, const Terrain& t, size_t i);

// The water shader's mark for a puddle (its texture coordinates' x, where
// a stream's are its current in m/s): still, and thick with mud.
constexpr float kPuddleMark = 30.0f;

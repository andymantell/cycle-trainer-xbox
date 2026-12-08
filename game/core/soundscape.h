// What can be heard where: the place round the rider at each point of a
// stage, worked out once when the stage is built, so the sound can change
// with the ground under the wheels and what stands about: a brook audible
// only near its banks and loudest crossing it, a waterfall roaring as the
// road passes its pool, surf below the cliffs and fading inland, wind in
// the leaves under the trees and an open wind on the bare ridges, and the
// tyres on gravel, dirt, mud, leaves, boards, sand, snow or a ford's water.
//
// Built from the land, the road and the scenery (CPU only, on the stage's
// worker thread); the game reads it at the rider's course distance each
// frame and hands it to the sound engine (synth.h). Each water level comes
// with which side it is on, as the rider faces, so the mix can pan it.
#pragma once
#include <cstdint>
#include <vector>

#include "course.h"

struct Road;
class Terrain;
struct Scenery;

// What the tyres are rolling on. Tarmac is the road bike's (and a trail
// village's lane); the rest are a trail's.
enum class Surface : uint8_t { Tarmac, Dirt, Gravel, Mud, Leaves, Sand, Snow, Rock, Wood, Ford };
constexpr int kSurfaces = 10;
const char* surfaceName(Surface s);

// One point of the stage. Levels are 0..1 (1: right beside it), as heard:
// they fall away with distance as each kind of source does (a brook is a
// line, quiet a few tens of metres off; a waterfall carries a few hundred).
// Pans are -1 (left) .. 1 (right), as the rider faces along the road.
struct PlaceSound {
  float woods = 0;   // trees round about: wind in their leaves
  float open = 0;    // how exposed (a bare ridge, a cliff top): wind
  float brook = 0, brookPan = 0;   // a stream in its gully, a fall's brook
  float river = 0, riverPan = 0;   // a river beside the road
  float falls = 0, fallsPan = 0;   // a waterfall
  float surf = 0, surfPan = 0;     // the sea on a shore or under cliffs
  float lake = 0, lakePan = 0;     // still water lapping (a lake, a fjord)
  Surface surface = Surface::Tarmac;
};

struct Soundscape {
  float first = 0, step = 4;  // course distance of pts[0], and the spacing
  std::vector<PlaceSound> pts;
  // At course distance s: levels and pans blended, the nearest surface.
  PlaceSound at(float s) const;
  bool empty() const { return pts.empty(); }
};

Soundscape buildSoundscape(const Course& c, const Road& road, const Terrain& t, const Scenery& sc);

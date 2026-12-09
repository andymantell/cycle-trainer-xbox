// Dry-stone walls, built stone by stone along the land.
//
// After photos of real ones (Wikimedia Commons: Dartmoor's walls on
// Hookney Down, at Batworthy and under Saddle Tor; the Dales' and the Lake
// District's; tumbled walls on the fells): a wall is no box. It stands on
// big footing stones, narrows as it rises (the batter), leans and bellies
// where it has settled, and its top is a lumpy line of rounded stones
// (granite, Dartmoor) or a row of copes set on edge (the Dales, a cottage's
// garden). Stretches have slumped into a low hump of tumbled stones with
// more spilt beside it; lichen and moss grow on it; grass grows right up
// to its foot. It follows the ground, and it is where it is for a reason:
// a field's boundary, the intake wall along the hillside, an old wall
// through a wood. Where a trail goes through it there is a gateway.
//
// The wall's core is one surface along it with a photo of unmortared
// stones on it (the "drystone" atlas); the stones that make its outline
// (footings, the top, through-stones, the tumbled ones) are modelled, each
// a few triangles, near the road only. Far off, the core alone.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "detail.h"
#include "meshes.h"
#include "road.h"
#include "terrain.h"

// Off: no dry-stone walls (--walls off, to time them; a cottage garden's
// wall the plain box it was). Read when a stage is built.
extern bool gWallsOn;

struct WallLook {
  // Granite: rounded boulders, big footings, no coping (Dartmoor).
  // Coursed: flatter stones in rough courses, copes on edge on top, through-stones (the Dales, gardens).
  enum Kind { Granite, Coursed } kind = Granite;
  float height = 1.3f;            // to the top of the core, metres (the top stones stand on it)
  float base = 0.85f, top = 0.5f;  // its width at the foot and at the top
  Color stone{143, 138, 128, 255};
  Color lichen{184, 188, 166, 255};
  Color moss{95, 112, 56, 255};
  float lichenAmt = 0.35f;  // 0..1
  float mossAmt = 0.0f;     // 0..1 (woods: much more)
  float ruin = 0.15f;       // 0: kept up .. 1: mostly tumbled
};

// What stops a wall at a point: nothing; a plain gap (water, a lane, a
// steep bank: the wall stops, its end tumbled); or a gateway (a trail or
// road through it: the wall ends square at a gatepost each side).
enum class WallCut { None, Gap, Gate };

// Where the walls stand, so nothing else grows or lies in them: the cells
// of a 0.5 m grid they cover.
class WallMap {
 public:
  void add(Vector3 at, float half);  // a round footprint
  bool on(float x, float z, float r = 0) const;
  bool empty() const { return cells_.empty(); }

 private:
  std::unordered_set<int64_t> cells_;
};

struct WallStats {
  float length = 0;  // standing (metres)
  long stones = 0;   // modelled stones
};

// One wall along `line` (points x, z; y ignored), following the land.
// cut(x, z): what stops it there. detail(x, z): whether this stretch is
// near enough the road to model its stones. With det and a palette
// (wallStoneParts: "moor", "woods"), granite's stones are drawn instanced
// from the rounded stone models; otherwise they go in the soup.
void buildWall(TiledSoup& soup, const Terrain& t, const std::vector<Vector3>& line, const WallLook& look, uint32_t seed,
               const std::function<WallCut(float, float)>& cut, const std::function<bool(float, float)>& detail, WallMap* map,
               WallStats* stats = nullptr, Detail* det = nullptr, const char* palette = nullptr);

// The stones' models, made in code (meshes.cpp adds them to the parts):
// "wallstone_<palette>_<role><n>" with "_mid" and "_far" twins, palette
// "moor" (lichened granite) or "woods" (damp, mossy); role f (a face or
// footing stone), t (a top stone, as deep as it is long or more), r
// (tumbled), p (a gatepost). Each is rounded (a superellipsoid, knocked
// about), 1 m along +X (a post 1.9 m up +Y), its origin at its foot.
void wallStoneParts(std::vector<std::pair<std::string, Soup>>& out);

// The walls of a moor's farmland, after Dartmoor's and the Dales' (OS maps
// and photos): the intake wall along the hillside at one height, the open
// moor above it, and below it the fields, walled in long straight-ish
// runs that bend a little where the builders turned, meeting each other at
// corners; some fields thrown together long ago, a wall gone. allowed(x,
// z): whether a wall may stand there at all (dry, in the block, not too
// steep). Lines of points, x and z.
std::vector<std::vector<Vector3>> fieldWalls(const Terrain& t, const Road& road, uint32_t seed,
                                             const std::function<bool(float, float)>& allowed, float* intakeOut = nullptr);

// Old walls through a wood (Lustleigh Cleave's, East Dartmoor): a few long
// lines across the block, mostly tumbled, that once bounded fields the
// trees took back.
std::vector<std::vector<Vector3>> woodWalls(const Terrain& t, const Road& road, uint32_t seed,
                                            const std::function<bool(float, float)>& allowed);

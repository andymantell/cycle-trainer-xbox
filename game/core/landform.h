// What the road passes through on a stage, so that no two stages (or two
// kilometres of one) are the same sort of place. Along the road, stretches
// of a few hundred metres each have a setting: a balcony road cut across a
// hillside (the land up on one side, falling away on the other), a gorge
// between walls, a ridge with the land dropping away on both sides, woods
// right up to the verge, or a village street. Between them the road is in
// open country as before. Here and there a stream runs down a gully across
// the road's line and the road goes over it on a bridge.
//
// The stage as a whole varies too: some sit in a closed valley with
// mountains all round, others have mountains on one side and open country
// to the horizon on the other, and the hills are bigger on some.
//
// Which settings a stage gets depends on its biome (slot canyons in the red
// rock, corniches and causeways by the sea, ridge roads in Tuscany) and its
// seed. Plain maths on the road: no GL, safe on a worker thread.
#pragma once
#include <string>
#include <vector>

#include "course.h"
#include "road.h"

// (Setting and Stretch are in course.h: a named route's stage lists its own.)
const char* settingName(Setting s);
bool settingFromName(const std::string& name, Setting* out);

// A stream's gully across the road, and the bridge over it.
struct Bridge {
  float at = 0;            // where the stream passes under the road
  float from = 0, to = 0;  // the deck: the road has no ground under it between these
  Vector3 centre{};        // on the road at `at`
  Vector3 dir{};           // unit, horizontal: the way the stream runs
  float depth = 8;         // the stream's bed below the land beside it (and the road at the crossing)
  float half = 16;         // half the gully's width at the top
  float bed = 4;           // half the width of its flat bed
  float up = 200, down = 200;  // how far up and down stream the gully goes before it has faded out
  bool dug = true;             // its gully is ours to cut (not where the map's river already has one)
  bool planned = false;        // a named route's own stream (kept even where no stream can run: see Terrain)

  // For a point on the map: how far along the stream it is from the
  // crossing (downstream positive) and how far off the stream's line.
  void locate(float x, float z, float* along, float* across) const;
  // How much of the gully is there at `along` (1 by the road, 0 past its ends).
  float presence(float along) const;
  // How far the gully lowers the land at a point (0 outside it).
  float cut(float x, float z) const;
};

// A river beside the road for a stretch: it runs along below the road on
// one side, a few lengths of the road's width away, and at each end bends
// off away from the road and out of sight, so it never just stops.
//
// The new ones (gRivers) are made to be seen: the land lies back from the
// trail down to the water for stretches (`open`), and the river goes down
// in steps, slack pools and stony rapids by turns (`rapid`), its water
// worked out as it runs (stream_sim.h).
constexpr float kRiverCut = 0.45f;  // how far a new one lies under the level ground beside it
extern bool gRivers;  // --rivers new|old: old, a painted ribbon at the foot of steep banks
struct River {
  float from = 0, to = 0;  // the stretch of road it runs beside
  int side = 1;            // +1 right, -1 left
  float half = 5;          // half the water's width
  float bank = 8;          // how far its banks run up to the land, beyond the water
  // Its line, about every 4 m, from upstream to downstream: x and z of the
  // middle, and y the water's surface (never rising downstream).
  std::vector<Vector3> path;
  // By point of the line (empty: an old one): how much of a rapid it is
  // there, 0..1; how far the trail's side lies open to the trail, 0..1;
  // and how far the trail is above the water.
  std::vector<float> rapid, open, rise;
  std::vector<float> back;  // and how far from its middle the land lies back to, on the trail's side (up to the trail's own edge)
  float trailSide = 1;  // which way the trail is: + where flow.x * dz - flow.z * dx is positive
  // The nearest point of the line to (x, z): how far off it is
  // (horizontally), the water's height there, and the way it flows (unit,
  // horizontal). false if it's further than `reach`.
  bool nearest(float x, float z, float reach, float* across, float* waterY, Vector3* flow = nullptr, float* at = nullptr) const;
  // (at: where along the line that is, in points.)
  float along(const std::vector<float>& v, float at) const;  // v (by point) there
};

struct Landform {
  std::vector<Stretch> stretches;  // in order, not overlapping
  std::vector<Bridge> bridges;
  std::vector<River> rivers;
  // The stage as a whole: the mountains round the block are lower by
  // `open` (0..1) in the direction openDir (radians, atan2(z, x) from the
  // block's centre), and the hills between are scaled by `relief`.
  float open = 0, openDir = 0, relief = 1;

  // The stretch at s, or null on open road.
  const Stretch* at(float s) const;
  // How much of a setting there is at s: 1 inside one of its stretches,
  // easing to 0 over the 70 m at each end; `st` gets the stretch.
  float weight(Setting kind, float s, const Stretch** st = nullptr) const;
  // The bridge whose deck s is on (give or take `pad` metres), or null.
  const Bridge* bridgeAt(float s, float pad = 0) const;
  // How much lower the mountains are towards (dx, dz) from the block's centre: 1 none, down to 1 - open.
  float mountains(float dx, float dz) const;
};

// How often each setting turns up in a biome, relative to the others (0: never).
float settingWeight(BiomeId biome, Setting s);

// `cell` is the land's grid spacing: a gully is made wide enough to show on it.
Landform planLandform(const Course& c, const Road& road, float cell = 3);

// A bridge is a rigid, straight thing: pull the road onto a straight line
// over each bridge's deck and a few metres of each bank, easing back to its
// own line over kBridgeEase metres either side, so the deck, its parapets
// and the riding line over it don't weave (Andy, 2026-12-05: "bridges are
// still wiggly"). Only x and z move; heights stay the course's.
constexpr float kBridgeBank = 6, kBridgeEase = 32;
void straightenBridges(Road& road, const Landform& f);

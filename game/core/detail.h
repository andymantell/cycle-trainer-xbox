// Incidental detail: the small things lying on the ground that make a
// place look lived in and real, such as fallen leaves in drifts, twigs and
// branches, ferns, fungi, and later pebbles, moss, stumps and scree. There
// are thousands of them close to the trail and none far off, so they are
// not copied into each tile's vertex soup (whose budget the English woods
// already fill: scenery.h kNearBudget, lod_test). Instead each model is
// drawn many times over from a list of instances, the way the grass is
// (grass.h).
//
// Everything is placed and settled on the CPU while the stage is built,
// through the same checks as the soup's models (scenery.cpp putDetail), so
// placement stays deterministic and testable on Linux. Each instance is a
// position, a turn, a size, a lean to the slope, a brightness, a rank and
// how far off it is still drawn. Past about two thirds of that reach they
// thin out by rank, each shrinking into the ground where it lies, so
// nothing pops.
//
// The instances are kept in squares (kDetailChunk), each model's instances
// in a square together, and a stage's squares share a few big instance
// buffers rather than one buffer each (a buffer costs ~0.7 ms to create on
// the Xbox, feature-cost-dec8). Plan: project doc "Trailhead: denser
// incidental detail".
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "meshes.h"
#include "scene.h"
#include "upload_queue.h"

constexpr float kDetailChunk = 32;
// The furthest a piece can be drawn (its reach is packed in a byte: 2 m steps).
constexpr float kDetailMaxReach = 510;  // the squares the instances are kept in (drawn or not as one, per model)
// Levels of detail by distance from the camera: the full model within
// kDetailNear, its "_mid" twin (where there is one, else the full) within
// kDetailLite, and its "_far" twin (else the mid) past that.
constexpr float kDetailNear = 5;  // 8 m and 22 m looked the same in Xbox stills and cost ~0.8 ms more
constexpr float kDetailLite = 14;
// A tree's (Scenery::treeLayer): its full model to kTreeNear, its mid twin to kTreeLite, its far twin past that.
constexpr float kTreeNear = 40, kTreeLite = 130;
// A tree's bole (build_boles.py): in patches to kBoleLite, a light twin to kBoleReach (by the square), past that the
// plain trunk inside it, whose picture is the same.
constexpr float kBoleNear = 14, kBoleLite = 36, kBoleReach = 48;
// Within this the full model's leaf cards are laid out as their clumps (leaf_sprays.h): some three or four times
// the triangles, for the trees the rider is among and those just ahead. (25 m took 0.05 to 0.4 ms more than 13 m on
// the Xbox, 35 m no more than that. Ten times the triangles, drawn behind the camera too, took 9.5 to 17 ms.)
constexpr float kTreeSpray = 25;
// A house's (tools/buildings, those with "_mid" twins; drawn with the trees):
// its full model to 45 m, its mid twin to 160, its far twin past that.
constexpr float kHouseNear = 45, kHouseLite = 160;
// The shrubs (a fifth of a tree's height) and the trail's and the shrine's props share the trees' layer, on
// distances of their own.
constexpr float kShrubNear = 18, kShrubLite = 40;
constexpr float kPropNear = 14, kPropLite = 50;
// And the bigger roadside ones (a stall, a camper, a fountain, a boat).
constexpr float kRoadsideNear = 24, kRoadsideLite = 90;
// A boulder's (DetailKind near, lite): its full model to 12 m, its mid twin to 40.
constexpr float kRockNear = 12, kRockLite = 40;
// Instances per buffer: a stage's squares are packed into buffers of up to
// this many (whole squares each).
constexpr int kDetailBlock = 65536;
// Within a square, each model's instances are in order of the smaller
// squares they lie in (kDetailSubs x kDetailSubs of them), so that near
// the camera each small square picks its own level of detail.
constexpr int kDetailSubs = 4;
constexpr float kDetailSub = kDetailChunk / kDetailSubs;

// Off for an A/B timing (--detail off; DemoOptions). Read at draw time.
extern bool gDetailOn;
// The new real-height trees (instanced, Scenery::treeLayer) or the old ones
// in their place, for an A/B (--trees new|old). Read while a stage is built.
extern bool gTreesNew;
// The boulders (kinds with levels of their own: scenery.cpp rocksToDetail)
// drawn or not, for an A/B (--boulders on|off; the probe's "no boulders").
extern bool gDetailBoulders;
// The boles round the trees near the way (tools/plants/build_boles.py: modelled bark, spreading roots) drawn or not, for
// an A/B (--boles on|off; the probe's "trunks as before").
extern bool gBoles;
// Which meshes are drawn by a pixel shader with only their own kind's work in it, not world_ps (renderer.h MeshLook):
// --short-shaders on|off or a sum of these. The picture is the same.
enum ShortShaders {
  kShortPlants = 1,  // the instanced plants (trees, the woods' floor, houses near by)
  kShortThings = 2,  // what has no plant's texture and isn't land: boulders, walls, far houses
  kShortFar = 4,     // the far trees' impostors
  kShortTiles = 8,   // plants in the scenery's tiles, and the animals
  kShortLand = 16,   // the land
  kShortAll = 31,
};
extern int gShortShaders;
// Timing only (the probe's "ground" rows; the picture is wrong): 0 the land as
// it is, 1 its surface for free, 2 looked up as if kept in memory.
extern int gGroundCost;
// The boulders' moss, lichen and soil in world_ps (--moss on|off; the probe's
// "boulders without moss"): read by the renderer.
extern bool gRockMoss;
// Every reach times this (--detail-reach N; 1 as placed).
extern float gDetailReach;
// The levels' distances (kDetailNear, kDetailLite), for an A/B (--detail-lod near,lite; the probe's configs).
extern float gDetailNear, gDetailLite;
// How far the leaves in clumps go (kTreeSpray): --leaf-reach N; the probe's configs.
extern float gTreeSpray;
// In the shadow maps, the levels of a kind with its own (the trees) at this
// share of their distances (1: as in the scene).
constexpr float kTreeShadowLevels = 0.4f;
extern float gTreeShadowLevels;

// One piece of detail, as placed (before it is packed for the GPU).
struct DetailPiece {
  int kind = 0;           // which model (Detail::kinds)
  Vector3 at{};           // where its origin stands, settled on the land
  float yaw = 0;          // its turn about up (raymath MatrixRotateY)
  float scale = 1;
  Vector3 tiltAxis{1, 0, 0};  // a lean after the turn: about this level axis,
  float tilt = 0;             // by this many radians (0: upright)
  float tint = 1;         // brightness (shade())
  float rank = 0;         // 0..1: the order in which they thin out with distance
  float reach = 40;       // metres from the camera where the last of them has sunk away (at most kDetailMaxReach)
  bool whole = false;     // never sinks away (a tree: drawn whole to its square's reach, then its impostor takes over)
};

struct DetailKind {
  std::string part;     // the model (meshes.h part)
  bool sway = false;    // sways in the wind and is pushed by the bike (as a plant in the soup)
  bool shadow = false;  // casts a shadow (the near shadow maps)
  uint8_t material = 0; // a photo material for all of it (rock), else the part's own
  bool bole = false;    // a tree's bole (gBoles)
  // Its own distances for the levels (0: gDetailNear, gDetailLite). (Not
  // "near" and "far": Windows headers define those as macros.) A
  // boulder is metres across and seen from far off: its full model holds
  // out to a dozen metres, the mid twin to forty or so. A tree: its full
  // model to a few dozen metres, its mid twin to a hundred or so.
  float levelNear = 0, levelLite = 0;
  Mesh mesh[3]{};       // full, "_mid", "_far" (a missing twin: the level before it again)
  Mesh patches{};       // the model in patches (patches.h), if it has them: drawn instead of all but the last level where it can be
  Mesh spray{};         // a tree's nearest level: the full model, its leaves in clumps (none: the full model from 0)
};

// A model's instances in one square: [first, first + count) in a block.
struct DetailRange {
  int kind = 0;
  int block = 0;
  int first = 0, count = 0;
  float reach = 0;  // the furthest any of them is drawn
  float wide = 0, low = 0, high = 0;  // how far they stand out from their origins, and their lowest and highest points
  // Where each small square's instances start, from first (the last: count).
  int sub[kDetailSubs * kDetailSubs + 1]{};
  std::vector<Vector4> at;  // a model with patches': where each stands (its size in w), for the renderer to choose by
};

struct DetailChunk {
  int cx = 0, cz = 0;  // which square: its corner at (cx, cz) * kDetailChunk
  BoundingBox box{};
  float reach = 0;  // the furthest any of its ranges is drawn
  std::vector<DetailRange> ranges;
};

struct DetailBlock {
  Soup inst;     // one "vertex" per instance: see detail.cpp for what each field holds
  Mesh mesh{};   // the same on the GPU
  int count = 0;
};

struct Detail {
  std::vector<DetailKind> kinds;
  std::vector<DetailPiece> pieces;  // while building; packed by finish()
  std::vector<DetailChunk> chunks;
  std::vector<DetailBlock> blocks;
  long instances = 0;
  // The trees' layer (Scenery::treeLayer: trees, shrubs, houses, props): past its last level the tiles' impostors take
  // over, and in the shadow maps its lighter levels come sooner. (Not the ground's detail and its boulders.)
  bool standing = false;
  // The trees as placed (x, y, z, height in metres), for --look oak.
  std::vector<Vector4> spots;
  // The big boulders beside the way (x, y, z, size in metres), for --look boulder.
  std::vector<Vector4> boulders;

  // The kind for a model, added the first time it is asked for.
  // levelNear, levelLite: its own distances for the levels (DetailKind; 0: the global ones).
  int kind(const std::string& part, bool sway, bool shadow, uint8_t material = 0, float levelNear = 0, float levelLite = 0);
  float levelLite = 0;  // the furthest any kind's mid level reaches (set by kind())
  void add(const DetailPiece& p) { pieces.push_back(p); }
  // Sort the pieces into squares and pack them into blocks (CPU only).
  void finish();
  void queueUpload(UploadQueue& q);  // the models, and a block a job; the CPU copies are freed once sent
  void unload();
};

// The instance as the GPU reads it (one 36-byte vertex in the world's
// layout), and back: for the tests, and the shader's twin (detail_vs.hlsl).
void packDetail(const DetailPiece& p, Soup& into);
// Where a model's point lands for an instance, as the shader puts it at
// full size (raymath place(), then the lean): for tests.
Vector3 detailPoint(const DetailPiece& p, Vector3 local);

// Draws the squares within reach of the eye and in view of viewProj. The
// scene pass draws them all; the shadow pass only the kinds that cast one.
// maxReach: no square further than this from the eye (the trees: where the
// scenery's far layer, and so their impostors, takes over).
// gated: off with gDetailOn (--detail off); the trees aren't. show (if
// given): whether to draw the square with its corner at (cx, cz) *
// kDetailChunk at all (the trees: only where their tile draws full detail).
// band (kLodBand; 0: hard switches, as before): each kind's levels
// cross-fade into the next (SceneSink::setLodFade), both drawn across the
// band round the switch; lastEdge (if > 0): the last level fades out
// round it too (the trees, as their impostors fade in).
void drawDetail(Detail& d, SceneSink& out, Pass pass, Vector3 eye, const Matrix& viewProj, float maxReach = 1e9f, bool gated = true,
                const std::function<bool(int, int)>& show = {}, float lastEdge = 0, float band = 0, bool fadeLevels = true);

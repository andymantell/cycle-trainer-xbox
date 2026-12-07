// Grass: blades, not a painted lawn. Real open ground (pasture, meadow, a
// wood's edge) is covered in grass a hand to knee high; the land's photo
// texture alone reads as a bare, mown lawn from the saddle. So near the
// road or trail the grassy ground gets clumps of real blades, one small
// clump mesh drawn many times over (instanced: SceneSink::drawGrass), each
// clump an instance of position, turn, height and colour.
//
// Only near the camera: the blades are full height out to about a third of
// kGrassReach, then thin out and sink into the ground by kGrassReach,
// where the land's own texture carries on. They cast no shadow (the shadow
// maps would cost more than the grass) but take the sun's and the AO's.
#pragma once
#include <functional>
#include <vector>

#include "course.h"
#include "meshes.h"
#include "road.h"
#include "terrain.h"
#include "upload_queue.h"

class SceneSink;

constexpr float kGrassReach = 48;  // metres from the camera where the last blades have sunk away
constexpr float kGrassBand = 36;   // built this far either side of the road or trail
constexpr float kGrassStep = 0.55f;  // the grid the clumps are set on (jittered)
constexpr float kGrassChunk = 12;    // the instances are kept in squares this wide (drawn or not as one)
constexpr float kGrassNear = 8;      // a square nearer than this draws the full clump, further the lighter one
constexpr float kGrassFar = 20;      // and further than this, the far one (a triangle a blade)

// Off for an A/B timing (--grass off; DemoOptions). Read at draw time.
extern bool gGrassOn;
// How far the blades reach (kGrassReach; --grass-reach N for an A/B, 32 as before).
extern float gGrassReach;
// The wild flowers in it (--flowers off), likewise.
extern bool gFlowersOn;

struct GrassChunk {
  BoundingBox box{};
  Soup inst;      // one "vertex" per clump: see grass.cpp for what each field holds
  Mesh mesh{};    // the instances on the GPU
  int count = 0;  // how many
};

struct Grass {
  std::vector<GrassChunk> chunks;
  std::vector<GrassChunk> flowers;  // wild flowers in the grass: the same, drawn with flowerClump
  long instances = 0;
  long flowerCount = 0;
  void queueUpload(UploadQueue& q);  // a chunk a job; the CPU copy is freed once sent
  void unload();
};

// What grows where, for a biome: false if its ground gets no blades (yet).
bool grassIn(BiomeId b);

// CPU only. scatter: the scenery's (x, z, radius) of each rock and plant,
// which the grass keeps out from under; keepOff: anywhere else it mustn't
// grow (a trail's worn line, measured exactly; a village's lanes).
Grass buildGrass(const Course& c, const Road& road, const Terrain& t, const std::vector<Vector4>& scatter,
                 const std::function<bool(float, float)>& keepOff = nullptr);

// The clump every instance draws, full or (further off) lite or far (built and sent on first use).
const Mesh& grassClump(int lod = 0);  // 0 full, 1 lite, 2 far
// The blade vertices in it, for the triangle counts.
int grassClumpVertices();
// A few flower stalks with their heads (the instance's colour), likewise.
const Mesh& flowerClump(bool lite = false);
int flowerClumpVertices();

// Scene pass only: the chunks within reach of the eye and in view.
void drawGrass(Grass& g, SceneSink& out, Vector3 eye, const Matrix& viewProj, bool flowers = true);

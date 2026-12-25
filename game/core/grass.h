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

constexpr float kGrassReach = 80;  // metres from the camera where the last blades have sunk away
constexpr float kGrassBand = 50;   // built this far either side of the road or trail
// Out to this far from the road or trail at the full density (kGrassStep);
// past it half the patches, each the wider (seen only from further off).
constexpr float kGrassDenseBand = 20;
constexpr float kGrassStep = 0.39f;  // the grid the clumps are set on (jittered)
constexpr float kGrassChunk = 12;    // the instances are kept in squares this wide (drawn or not as one)
constexpr float kGrassNear = 8;      // a square nearer than this draws the full clump, further the lighter one
constexpr float kGrassFar = 20;      // and further than this, the far one (a triangle a blade)
// The sward (gGrassNew): its three levels' distances, and the share of the
// full patch's blades each level's mesh holds. Between them the blades thin
// out one by one in the vertex shader (grass2_vs.hlsl swardDensity: the same
// numbers), each level's mesh the lowest-ranked blades of the one before,
// so nothing changes where a square changes level.
constexpr float kSwardNear = 9, kSwardFar = 22;
constexpr float kSwardLite = 0.5f, kSwardFarKeep = 0.15f;

// Where the graphics card sorts the clumps itself (gGrassCull;
// grass_cull_cs), each clump draws the one of these levels that its own
// distance asks for: level i out to kSwardEnds[i], its mesh holding just the
// leaves that stand at the level's near edge (swardShare). The first three
// have the full patch's leaves, the next three the lite one's, the last the
// far one's, changing where a square's nearest point changes them otherwise.
constexpr int kSwardLevels = 7, kSwardLiteLevel = 3, kSwardFarLevel = 6;
constexpr float kSwardEnds[kSwardLevels - 1] = {6, 7.6f, kSwardNear, 14.5f, 18.2f, kSwardFar};
// The share of a patch's leaves standing at this distance (grass.hlsli swardDensity).
float swardShare(float dist);
// Close by, each clump also draws more leaves, finer and mostly shorter, among
// its own (gGrassFine): the bottom of a real sward, which closes the
// gaps between the long leaves. All of them stand out to kFineFull, then one
// by one they sink away, none left by the last of these ends; three levels
// more, after the others (only where the graphics card sorts the clumps).
constexpr int kFineLevels = 3, kSwardMeshes = kSwardLevels + kFineLevels;
constexpr float kFineFull = 5;
constexpr float kFineEnds[kFineLevels] = {7, 12, 20};
// The share of them standing at this distance (grass.hlsli fineDensity).
float fineShare(float dist);

// Off for an A/B timing (--grass off; DemoOptions). Read at draw time.
extern bool gGrassOn;
// The sward's clumps sorted by the graphics card (grass_cull_cs): the ones
// out of view or sunk into the ground not drawn, each of the rest at its own
// level. --grass-cull off: a 12 m square at a time, as before (the same
// picture, but about three quarters of the triangles drawn never showed).
extern bool gGrassCull;
// The finer leaves close by (kFineLevels). --grass-fine off: without them, as before.
extern bool gGrassFine;
// Drawn before the land's lit pass, over its depth pre-pass, so that the
// land hidden by the leaves isn't shaded. --grass-first off: after it, as before.
extern bool gGrassFirst;

// The ground's photos all read (world_ps.hlsl everyRead), also where they add
// nothing to the picture: --ground-reads every, as before 2026-12-23.
extern bool gGroundReadsEvery;
// How far the blades reach (kGrassReach; --grass-reach N for an A/B, 52 as before).
extern float gGrassReach;
// The wild flowers in it (--flowers off), likewise.
extern bool gFlowersOn;
// The sward (--grass new, the default): thin curved blades in a continuous
// cover, with seed heads and dead thatch, lit by their own shader
// (grass2_vs, grass_ps), and the ground under and beyond them shaded as
// grass (world_ps grassGround). --grass old: the tufts lit as the land.
extern bool gGrassNew;
// The grass's colour as measured against photos of British pasture and
// moor (2026-12-22 review: the greens read lime, the moor one even gold):
// on, each green biome's tone (grassToneOf); --grass-tone old: as before.
extern bool gGrassTone;
// That tone for a biome, rgb multipliers on its blades' colour (sRGB);
// 1, 1, 1 where the grass is meant to be tawny or the photo is right.
Vector3 grassToneOf(BiomeId b);
// And how saturated it stays (1 as it was; the blades and the land under
// and beyond them greyed towards their own brightness, before the tone).
float grassSatOf(BiomeId b);
// The land's share of it (world_ps grassGround): how dark the ground is
// under the leaves (0 none), how strong the tips' sheen and the gusts'
// waves are past them (0 none). The GPU probe turns each off to time it.
extern float gGrassUnder, gGrassSheen;
constexpr float kGrassUnder = 0.9f, kGrassSheen = 0.6f;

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
// grow (a trail's worn line, measured exactly; a village's lanes); lineDist:
// how far a point is from the trail's line, exactly (else the grid's figure).
Grass buildGrass(const Course& c, const Road& road, const Terrain& t, const std::vector<Vector4>& scatter,
                 const std::function<bool(float, float)>& keepOff = nullptr,
                 const std::function<float(float, float)>& lineDist = nullptr);

// The clump every instance draws, full or (further off) lite or far (built and sent on first use).
const Mesh& grassClump(int lod = 0);  // 0 full, 1 lite, 2 far
// The sward's patch (gGrassNew), likewise, and its triangles at a level.
const Mesh& grassSward(int lod = 0);
// All kSwardMeshes of it, the finer leaves' last, one after another (nothing sent yet: gpu 0).
const Mesh* grassSwardLevels();
int grassLevelTriangles(int level);
int grassSwardTriangles(int lod);
// The blade vertices in it, for the triangle counts.
int grassClumpVertices();
// A few flower stalks with their heads (the instance's colour), likewise.
const Mesh& flowerClump(bool lite = false);
int flowerClumpVertices();

// Scene pass only: the chunks within reach of the eye and in view.
void drawGrass(Grass& g, SceneSink& out, Vector3 eye, const Matrix& viewProj, bool flowers = true);

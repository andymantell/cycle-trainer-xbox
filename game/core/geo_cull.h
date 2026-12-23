// What of the world the graphics card can leave undrawn, decided on the card
// itself piece by piece (d3d12/cull.hlsli, cull_instances_cs, cull_clusters_cs;
// Renderer's cull sets), after the ideas in Haar and Aaltonen's "GPU-Driven
// Rendering Pipelines" (SIGGRAPH 2015) and Unreal's Nanite:
//   - each instance of an instanced model (a fern, a stone, a tree) on its
//     own, where the CPU draws whole 32 m squares of them;
//   - each cluster of kClusterTris triangles of a tile's mesh, where the CPU
//     draws whole tiles.
// A piece is left out where it is outside the pass's view; in the sun's
// shadow maps also where its shadow falls nowhere the camera sees, or it is
// smaller than a texel of the map.
//
// Here: the switch, and the plain maths the shaders have twins of, for the
// tests. Every piece is a ball round it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rl.h"

// Which of it is on (--gpu-cull on|off|<sum of these>; the GPU probe). Off:
// as before.
enum GeoCull {
  kCullInstances = 1,  // instanced models, one by one
  kCullClusters = 2,   // the tiles' meshes, by clusters
  kCullUnseen = 4,     // the shadow maps: what casts no shadow the camera sees
  kCullTiny = 8,       // the shadow maps: instances under a texel across
  kCullHidden = 16,    // the lit scene: what the depth pre-pass shows to be behind other things
  kCullPatches = 32,   // the scanned boulders: each patch of them only as fine as shows (patches.h)
  kCullMeshes = 64,    // the land, the scenery's tiles, the bike and the rider: the same (mesh_patches.h)
  kCullAll = 127,
  // What the game does. Not kCullHidden: with the meshes in the GPU's own
  // memory it cost 0.1-0.5 ms more than it saved in each of four heavy places
  // on the Xbox (6dd713e): asking takes a depth pyramid and all of the culling
  // a second time. It may pay again in a scene with far more triangles.
  kCullOn = kCullAll & ~kCullHidden
};
extern int gGeoCull;
// "on", "off" or a number; anything else: on.
int geoCullFrom(const char* text);

constexpr int kClusterTris = 64;
constexpr int kClusterCorners = kClusterTris * 3;

struct CullBall {
  Vector3 c{};
  float r = 0;
};
// Round n points `stride` bytes apart (each three floats at its start).
CullBall ballRound(const uint8_t* points, size_t stride, const uint32_t* index, size_t n);
// Each run of kClusterCorners corners' (the last one's fewer). The corners in
// the order they were sent: a tile's models one after another, so a run is
// mostly one plant or one stretch of the land.
std::vector<CullBall> clusterBalls(const uint8_t* points, size_t stride, const uint32_t* index, size_t n);

// What a pass can see. As the shaders read it (cull.hlsli Cull): whole
// registers.
struct CullView {
  float side[4][4]{};  // the view's sides, facing in, xyz unit length
  float seen[5][4]{};  // a shadow map's: the sides and the near end of what the camera sees, widened (kSeen...)
  float sun[4]{};      // towards the sun; w: how far a shadow is followed (m), 0: `seen` isn't asked
  float eye[4]{};      // the camera; w: every reach times this (detail.h gDetailReach)
  float look[4]{};     // x: an instance's least radius (m); y, z: how far wind moves things, and wind and bike near the camera; w: 1: hidden by the depth pyramid is asked too
  float clip[3][4]{};  // for that: a point's clip x, y and w
  float zOf[4]{};      // and the depth at w: x + y / w; the rest unused
};
static_assert(sizeof(CullView) == 64 * 4, "whole registers, as cull.hlsli has it");

// The camera's view for the shadow maps is widened by these, since a map is
// kept for a few frames while the camera moves and turns on; and a map is
// drawn again at once if the camera has turned past kSeenTurn or moved past
// kSeenMove since.
constexpr float kSeenWider = 14, kSeenBack = 3;    // degrees of the field of view; metres
constexpr float kSeenTurn = 5, kSeenMove = 1.5f;  // degrees; metres
constexpr float kSeenSweep = 1500;                 // metres a shadow is followed

CullView cullViewOf(const Matrix& viewProj, Vector3 eye, float reach);
// The same for a shadow map: cam's view, and texel metres a texel (the least
// size, with kCullTiny).
CullView cullViewShadow(const Matrix& mapViewProj, const Camera3D& cam, float aspect, float nearPlane, Vector3 sun, float texel, float reach);
// Whether the camera has moved on from where a kept map was drawn for.
bool seenOutgrown(const Camera3D& drawnFor, const Camera3D& now);

// The depth pyramid: the furthest depth in each cell of a grid laid over the
// picture, and of coarser grids each half the one before (pyramid_cs). What
// lies behind the furthest depth of every cell it covers is hidden. It is
// taken from the frame's own depth pre-pass, just before the lit pass, so
// it knows no guess: what it leaves out would have shown in no pixel. All
// its levels are in one texture, at these places.
constexpr int kPyramidW = 512, kPyramidH = 256, kPyramidLevels = 5;
constexpr int kPyramidAt[kPyramidLevels][2] = {{0, 0}, {512, 0}, {512, 128}, {640, 128}, {704, 128}};
constexpr int kPyramidTexW = 768, kPyramidTexH = 256;
// Asks v to look at the pyramid too: its view's own projection, depths 0 to 1.
void cullHidden(CullView& v, const Matrix& viewProj);
// The shaders' twins, for the tests: the pyramid of a w x h depth picture, and
// whether a ball is hidden by it.
std::vector<float> depthPyramid(const std::vector<float>& depth, int w, int h);
bool ballHidden(const CullView& v, const std::vector<float>& pyramid, Vector3 c, float r);

// Whether any of a ball may matter to the view (cull.hlsli ballKept).
bool ballKept(const CullView& v, Vector3 c, float r);

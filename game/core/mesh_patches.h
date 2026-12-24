// Any of the world's meshes in small patches at every level of detail
// (patches.h), made while the game runs: the land, the scenery's tiles, the
// bike and the rider. The boulders' patches come from files made beforehand,
// since their scans are far finer than anything else in the game; these come
// of the mesh as it is, so they save triangles too small to see and add none.
//
// The mesh's own vertices are kept and drawn as before: only the indices
// differ. So a mesh is drawn whole till its patches are ready (the renderer
// makes them on a thread of their own, those in view first).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "geo_cull.h"
#include "patches.h"

struct MeshPatches {
  std::vector<uint16_t> index;    // kPatchCorners each
  std::vector<Patch> patches;     // coarsest first: by coarserError, falling
  std::vector<float> coarser;     // their coarserErrors alone
  CullBall round;                 // round all the balls distances are taken to
  int levels = 0;
};

// The mesh as the renderer packs it: 36 bytes a vertex (position; colour, its
// alpha how much it sways; normal; material, a second one, its share; texture
// coordinates as halves), 16-bit indices, three a triangle.
constexpr size_t kPackedVertex = 36;
// holdRims: the mesh's open edges stay as they are at every level: for the
// land, whose tiles meet there. close: seen close up all the while (the bike
// and the rider): how it is shaded is kept nearer to what it was.
MeshPatches buildMeshPatches(const uint8_t* vertices, size_t count, const uint16_t* index, size_t corners, bool holdRims, bool close);

// As patchesWanted: how many patches, from the first, may be wanted by a mesh
// whose `round` is centred `distance` from the eye.
int meshPatchesWanted(const PatchView& v, const MeshPatches& m, float distance, float size);

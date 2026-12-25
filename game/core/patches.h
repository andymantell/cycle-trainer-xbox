// A model in small patches at every level of detail, after Unreal's Nanite
// (Karis, "Nanite: A Deep Dive", SIGGRAPH 2021): the scanned boulders with
// all of their scans' triangles, of which each frame draws, patch by patch,
// the coarsest that can't be told from the scan at that distance. So one
// boulder is fine where it is near and coarse where it is further, and there
// are no whole levels to switch between.
//
// Made beforehand (tools/rocks/build_rock_patches.py): patches of up to 64
// triangles; neighbouring ones in groups; each group simplified to half its
// triangles with its rim held still, then cut into patches again; till one
// patch is left. Every patch knows how far off the scan it may be
// (selfError), and how far off the coarser patches that could stand in for it
// (coarserError). It is drawn where its own error is too small to see and
// the coarser one's isn't. A group's patches share both numbers, and the
// balls the distance is taken to, so they all go or stay together, and what
// is left fits without a crack.
//
// The choice is the GPU's (d3d12/cull_patches_cs.hlsl); patchDrawn here is
// its twin, for the tests.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "rl.h"

// As the file has it and the shader reads it: 80 bytes. Metres, in the
// model's own space. The balls: centre and radius.
struct Patch {
  float self[4], coarser[4];  // the balls the errors' distances are taken to
  float ball[4];              // round its triangles, for leaving it out of a view
  float cone[4];              // which way they face (meshoptimizer's axis and cutoff)
  float selfError, coarserError;
  uint32_t tris, pad;
};
static_assert(sizeof(Patch) == 80, "as tools/rocks/cluster_rocks.cpp writes it");
constexpr int kPatchCorners = 192;  // indices each, the unused ones making triangles of no size

constexpr float kPatchNear = 0.1f;  // metres: an error is never taken to be nearer than this (cull_patches_cs, cull_meshes_cs)

struct PatchModel {
  std::vector<Vector3> pos, nrm;
  std::vector<Vector2> uv;  // as the boulders' models: how open to the sky; -(1 + height). A fallen trunk's: where on its atlas
  std::vector<uint16_t> index;
  std::vector<Patch> patches;  // coarsest first: by coarserError, falling
  float reach = 0;             // from the origin to the furthest of the balls' edges
};
// Of the model (assets/models/<name>.patches), or nullptr if it has none.
const PatchModel* patchModel(const std::string& name);

// How big an error may be before it is seen: `scale` turns metres of error
// into pixels a metre from the eye over the most allowed (for a shadow map,
// whose texels are one size everywhere: into texels, `flat`).
struct PatchView {
  float scale = 0;
  bool flat = false;
};
// lines: the picture's; fovy: degrees; most: pixels of error allowed (gPatchError).
PatchView patchView(float lines, float fovy, float most);
PatchView patchViewShadow(float texel, float most);
extern float gPatchError;  // --patch-error N: the boulders'
extern float gMeshError;   // --mesh-error N: the land's, the scenery tiles', the bike's and the rider's (mesh_patches.h)

// The error at that ball, over the most allowed: drawn finer past 1.
// eye: in the model's space. size: how much bigger the model is drawn (the
// ball and the error with it; the eye's distance is in metres of the world).
float patchError(const PatchView& v, const float ball[4], float error, Vector3 eye, float size);
bool patchDrawn(const PatchView& v, const Patch& p, Vector3 eye, float size);
// How many patches, from the first, may be wanted by a model `distance` from
// the eye to its origin: none past them can be drawn.
int patchesWanted(const PatchView& v, const std::vector<Patch>& patches, float reach, float distance, float size);

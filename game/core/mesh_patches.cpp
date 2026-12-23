#include "mesh_patches.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

#include "meshoptimizer.h"
// (clusterlod.h is one header, its code compiled here.)
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

namespace {
// How much a change of each counts for as error, against one of place: a
// change of 1 over a stretch is as bad as moving it by this share of the
// stretch.
constexpr float kNormal = 0.2f, kNormalClose = 0.6f, kUv = 0.3f, kColour = 0.1f, kSway = 0.3f, kMaterial = 1, kShare = 0.5f;

struct Vertex {
  Vector3 pos, nrm;
  float uv[2], colour[3], sway, material, share;
};
constexpr int kAttributes = 11;
static_assert(sizeof(Vertex) == (3 + kAttributes) * sizeof(float), "the attributes run on from the position");

Vertex unpack(const uint8_t* p) {
  Vertex v;
  std::memcpy(&v.pos, p, 12);
  for (int k = 0; k < 3; k++) v.colour[k] = float(p[12 + k]) / 255.0f;
  v.sway = float(p[15]) / 255.0f;
  std::memcpy(&v.nrm, p + 16, 12);
  // (A second material is only ever read by its share.)
  v.material = float(p[28]), v.share = float(p[30]) / 255.0f;
  uint16_t uv[2];
  std::memcpy(uv, p + 32, 4);
  v.uv[0] = meshopt_dequantizeHalf(uv[0]), v.uv[1] = meshopt_dequantizeHalf(uv[1]);
  return v;
}

// Which vertices stand on an edge with a triangle on one side only.
std::vector<unsigned char> rims(const std::vector<Vertex>& v, const std::vector<unsigned>& ix) {
  std::vector<unsigned> at(v.size());
  meshopt_generatePositionRemap(at.data(), &v[0].pos.x, v.size(), sizeof(Vertex));
  std::unordered_set<uint64_t> edges;
  auto edge = [&](size_t t, size_t k, bool back) {
    const uint64_t a = at[ix[t + k]], b = at[ix[t + (k + 1) % 3]];
    return back ? b << 32 | a : a << 32 | b;
  };
  for (size_t t = 0; t < ix.size(); t += 3)
    for (size_t k = 0; k < 3; k++) edges.insert(edge(t, k, false));
  std::vector<unsigned char> open(v.size());
  for (size_t t = 0; t < ix.size(); t += 3)
    for (size_t k = 0; k < 3; k++)
      if (!edges.count(edge(t, k, true))) open[at[ix[t + k]]] = open[at[ix[t + (k + 1) % 3]]] = 1;
  std::vector<unsigned char> held(v.size());
  for (size_t i = 0; i < v.size(); i++) held[i] = open[at[i]] ? meshopt_SimplifyVertex_Lock : 0;
  return held;
}
}  // namespace

MeshPatches buildMeshPatches(const uint8_t* vertices, size_t count, const uint16_t* index, size_t corners, bool holdRims, bool close) {
  MeshPatches out;
  std::vector<Vertex> v(count);
  for (size_t i = 0; i < count; i++) v[i] = unpack(vertices + i * kPackedVertex);
  std::vector<unsigned> ix;
  ix.reserve(corners);
  for (size_t t = 0; t + 2 < corners; t += 3) {
    const unsigned a = index[t], b = index[t + 1], c = index[t + 2];
    if (a != b && b != c && a != c) ix.insert(ix.end(), {a, b, c});
  }
  if (ix.empty()) return out;

  clodConfig config = clodDefaultConfig(size_t(kPatchCorners) / 3);
  config.optimize_clusters = false;  // (the time is better spent on the next mesh)
  clodMesh mesh{};
  const float nw = close ? kNormalClose : kNormal;
  const float weights[kAttributes] = {nw, nw, nw, kUv, kUv, kColour, kColour, kColour, kSway, kMaterial, kShare};
  mesh.indices = ix.data(), mesh.index_count = ix.size(), mesh.vertex_count = count;
  mesh.vertex_positions = &v[0].pos.x, mesh.vertex_positions_stride = sizeof(Vertex);
  mesh.vertex_attributes = &v[0].nrm.x, mesh.vertex_attributes_stride = sizeof(Vertex);
  mesh.attribute_weights = weights, mesh.attribute_count = size_t(kAttributes);
  std::vector<unsigned char> held;
  if (holdRims) held = rims(v, ix), mesh.vertex_lock = held.data();

  std::vector<clodBounds> groups;
  std::vector<Patch> made;
  std::vector<uint16_t> madeIndex;
  clodBuild(config, mesh, [&](clodGroup g, const clodCluster* c, size_t n) {
    out.levels = std::max(out.levels, g.depth + 1);
    for (size_t i = 0; i < n; i++) {
      Patch p{};
      auto put = [](float* to, float& error, const clodBounds& b) {
        std::memcpy(to, b.center, 12), to[3] = b.radius, error = std::min(b.error, 1e9f);  // (the last patches': never small enough to be left for a coarser)
      };
      const bool whole = c[i].refined < 0;
      put(p.self, p.selfError, whole ? c[i].bounds : groups[size_t(c[i].refined)]);
      if (whole) p.selfError = 0;
      put(p.coarser, p.coarserError, g.simplified);
      const meshopt_Bounds b = meshopt_computeClusterBounds(c[i].indices, c[i].index_count, &v[0].pos.x, count, sizeof(Vertex));
      std::memcpy(p.ball, b.center, 12), p.ball[3] = b.radius;
      std::memcpy(p.cone, b.cone_axis, 12), p.cone[3] = b.cone_cutoff;
      p.tris = uint32_t(c[i].index_count / 3);
      made.push_back(p);
      for (size_t k = 0; k < size_t(kPatchCorners); k++) madeIndex.push_back(uint16_t(c[i].indices[std::min(k, c[i].index_count - 1)]));
    }
    groups.push_back(g.simplified);
    return int(groups.size()) - 1;
  });

  // The coarsest first (patchesWanted).
  std::vector<uint32_t> order(made.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = uint32_t(i);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return made[a].coarserError > made[b].coarserError; });
  Vector3 lo = v[ix[0]].pos, hi = lo;
  for (unsigned i : ix) lo = Vector3Min(lo, v[i].pos), hi = Vector3Max(hi, v[i].pos);
  out.round.c = Vector3Scale(Vector3Add(lo, hi), 0.5f);
  for (uint32_t i : order) {
    const Patch& p = made[i];
    out.patches.push_back(p), out.coarser.push_back(p.coarserError);
    const auto from = madeIndex.begin() + std::ptrdiff_t(size_t(i) * size_t(kPatchCorners));
    out.index.insert(out.index.end(), from, from + kPatchCorners);
    for (const float* b : {p.self, p.coarser, p.ball}) out.round.r = std::max(out.round.r, Vector3Distance(out.round.c, {b[0], b[1], b[2]}) + b[3]);
  }
  return out;
}

int meshPatchesWanted(const PatchView& v, const MeshPatches& m, float distance, float size) {
  const float d = v.flat ? 1 : std::max(distance - m.round.r * size, kPatchNear);
  const float least = d / (v.scale * size) * 0.999f;
  return int(std::partition_point(m.coarser.begin(), m.coarser.end(), [&](float e) { return e > least; }) - m.coarser.begin());
}

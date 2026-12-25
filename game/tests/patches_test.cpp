// The boulders and kopjes in patches (patches.h): from anywhere, the patches chosen
// make one whole surface with no crack and nothing twice; it lies as near
// the scan as was asked; it gets lighter with distance; and none is wanted
// past what patchesWanted says.
#include "patches.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

#include "material.h"
#include "meshes.h"
#include "paths.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      if (++failures > 20) return 1;                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

namespace {
using Edge = std::pair<int, int>;
// Each corner's first namesake: where the photo laid on a trunk has a seam, one place has two corners.
std::vector<int> places(const PatchModel& m) {
  std::map<std::array<float, 3>, int> first;
  std::vector<int> to;
  for (size_t i = 0; i < m.pos.size(); i++) to.push_back(first.emplace(std::array<float, 3>{m.pos[i].x, m.pos[i].y, m.pos[i].z}, int(i)).first->second);
  return to;
}
// The edges with a triangle on one side only, and how many have the same way round twice (a surface drawn double).
std::set<Edge> rim(const PatchModel& m, const std::vector<int>& place, const std::vector<int>& drawn, int* twice) {
  std::map<Edge, int> n;
  for (int p : drawn)
    for (uint32_t t = 0; t < m.patches[size_t(p)].tris; t++) {
      const uint16_t* c = &m.index[size_t(p) * kPatchCorners + t * 3];
      const int at[3] = {place[c[0]], place[c[1]], place[c[2]]};
      if (at[0] == at[1] || at[1] == at[2] || at[2] == at[0]) continue;  // (folded to nothing along a seam)
      for (int k = 0; k < 3; k++) n[{at[k], at[(k + 1) % 3]}]++;
    }
  std::set<Edge> open;
  for (const auto& [e, count] : n) {
    if (count > 1 && twice) ++*twice;
    if (!n.count({e.second, e.first})) open.insert(e);
  }
  return open;
}
}  // namespace

int main() {
  setDataRoot(TRAINER_ROOT);
  CHECK(!patchModel("rock_0_mid"), "a model without patches has them");
  for (const std::string name : {"rock_0", "rock_1", "rock_2", "rock_3", "rock_4", "kopje_0", "kopje_1", "kopje_2", "mossrock_0", "mossrock_1", "mossrock_2",
                                 "fallen_0", "fallen_1", "oldstump_0", "trailroots_0", "oakbole_0", "oakbole_1", "oakbole_2", "oakaubole_0", "beechbole_0", "beechbole_1", "beechbole_2", "hornbeambole_0", "hornbeambole_1", "hornbeambole_2", "maplebole_0", "maplebole_1", "maplebole_2",
                                 "sequoiabole_0", "sequoiabole_1", "sequoiabole_2", "radiatabole_0", "radiatabole_1", "radiatabole_2", "sprucebole_0", "sprucebole_1", "sprucebole_2", "larchbole_0", "larchbole_1", "larchbole_2", "sugibole_0", "sugibole_1", "sugibole_2", "nordpinebole_0", "nordpinebole_1", "nordpinebole_2", "corsicanbole_0", "corsicanbole_1", "corsicanbole_2", "dunescotsbole_0", "dunescotsbole_1", "dunescotsbole_2",
                                 "olivetreebole_0", "olivetreebole_1", "olivetreebole_2", "ccypressbole_0", "ccypressbole_1", "ccypressbole_2", "umbrellabole_0", "umbrellabole_1", "umbrellabole_2", "yoshinobole_0", "yoshinobole_1", "yoshinobole_2", "tortilisbole_0", "tortilisbole_1", "tortilisbole_2", "osteobole_0", "osteobole_1", "osteobole_2", "edulisbole_0", "edulisbole_1", "edulisbole_2",
                                 "gavilanbole_0", "gavilanbole_1", "virolabole_0", "ceibabole_0", "ceibabole_1", "almendrobole_0"}) {
    const PatchModel* m = patchModel(name);
    CHECK(m, "%s has no patches", name.c_str());
    if (!m) continue;
    const bool wood = isWoodScan(name.c_str()) || name.find("bole_") != std::string::npos;
    // The same rock as the model it stands in for (which physics and placement go by).
    const Soup old = loadPart(name);
    Vector3 lo = old.pos[0], hi = lo, plo = m->pos[0], phi = plo;
    for (Vector3 p : old.pos) lo = Vector3Min(lo, p), hi = Vector3Max(hi, p);
    for (Vector3 p : m->pos) plo = Vector3Min(plo, p), phi = Vector3Max(phi, p);
    CHECK(std::fabs(lo.x - plo.x) < 0.08f && std::fabs(lo.z - plo.z) < 0.08f && std::fabs(hi.x - phi.x) < 0.08f && std::fabs(hi.z - phi.z) < 0.08f &&
              std::fabs(hi.y - phi.y) < 0.06f && plo.y < (wood ? 0.0f : -0.08f),
          "%s: %.2f %.2f %.2f to %.2f %.2f %.2f, its patches %.2f %.2f %.2f to %.2f %.2f %.2f", name.c_str(), lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, plo.x, plo.y, plo.z,
          phi.x, phi.y, phi.z);
    for (size_t i = 1; i < m->patches.size(); i++) CHECK(m->patches[i].coarserError <= m->patches[i - 1].coarserError, "%s: patch %zu out of order", name.c_str(), i);

    std::vector<int> all;
    for (int i = 0; i < int(m->patches.size()); i++)
      if (m->patches[size_t(i)].selfError == 0) all.push_back(i);
    int twiceScan = 0;
    const std::vector<int> place = places(*m);
    const std::set<Edge> whole = rim(*m, place, all, &twiceScan);
    long before = 1 << 30;
    std::printf("%s:", name.c_str());
    for (float size : {0.4f, 1.0f})
      for (float d : {1.8f, 3.0f, 6.0f, 12.0f, 25.0f, 60.0f, 150.0f}) {
        if (size < 1 && d == 1.8f) before = 1 << 30;
        if (size == 1 && d == 1.8f) before = 1 << 30;
        const PatchView v = patchView(1080, 60, 1);
        long most = 0;
        for (float a : {0.3f, 2.4f, 4.4f}) {
          const Vector3 eye{d * std::cos(a), 1.2f, d * std::sin(a)};
          std::vector<int> drawn;
          long tris = 0;
          for (int i = 0; i < int(m->patches.size()); i++)
            if (patchDrawn(v, m->patches[size_t(i)], eye, size)) drawn.push_back(i), tris += m->patches[size_t(i)].tris;
          most = std::max(most, tris);
          CHECK(!drawn.empty(), "%s from %.0f m: nothing", name.c_str(), d);
          const int wanted = patchesWanted(v, m->patches, m->reach, Vector3Length(eye), size);
          CHECK(drawn.back() < wanted, "%s from %.0f m: patch %d drawn, %d said to be wanted", name.c_str(), d, drawn.back(), wanted);
          // No crack: the only open edges are the scan's own rim (the cut under the ground, and its pinholes), or
          // those standing in for stretches of it: every corner of an open edge is on the scan's rim.
          std::set<int> onRim;
          for (const Edge& e : whole) onRim.insert(e.first), onRim.insert(e.second);
          // (Twice: a few slivers the simplifier folds flat, more where thin splinters stand off a trunk; one patch drawn over its coarser one would
          // be 192: three edges to each of its 64 triangles.)
          int cracks = 0, twice = 0;
          for (const Edge& e : rim(*m, place, drawn, &twice))
            if (!onRim.count(e.first) || !onRim.count(e.second)) cracks++;
          CHECK(cracks == 0, "%s from %.1f m at %.1f: %d edges open", name.c_str(), d, size, cracks);
          CHECK(twice <= twiceScan + (wood ? 120 : 8) + (wood ? 0 : tris / 500), "%s from %.1f m: %d edges twice", name.c_str(), d, twice);
        }
        CHECK(most <= before, "%s: %ld triangles at %.0f m, more than nearer (%ld)", name.c_str(), most, d, before);
        before = d < m->reach * size ? 1 << 30 : most;  // (among the roots, less of them is near than from beside them)
        if (size == 1) std::printf(" %.0f m %ld", d, most);
      }
    std::printf("\n");
    // In a shadow map: the same everywhere.
    const PatchView s = patchViewShadow(0.02f, 1);
    CHECK(patchError(s, m->patches[0].self, 0.01f, {1, 2, 3}, 2) == patchError(s, m->patches[0].self, 0.01f, {90, 2, 3}, 2), "a shadow map's error changes with distance");
  }
  if (failures) return 1;
  std::printf("patches_test: ok\n");
  return 0;
}

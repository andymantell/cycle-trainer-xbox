// The nearest trees' leaves as clumps (leaf_sprays.h): the same tree, its
// bark untouched, its leaves off their cards, at a cost that is bounded.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "leaf_patches.h"
#include "leaf_sprays.h"
#include "material.h"
#include "meshes.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

static void testLeafSprays() {
  for (const LeafTree& t : kLeafTrees) {
    bool known = false;
    for (int a = 0; a < kPlantLayers; a++) known |= std::string(kPlantAtlases[a]) == t.atlas;
    CHECK(known, "no plant atlas %s", t.atlas);
    CHECK(t.count >= 0 && t.first + t.count <= int(sizeof kLeafPatches / sizeof kLeafPatches[0]), "%s: %d clumps from %d", t.atlas, t.count, t.first);
  }
  for (const LeafPatch& p : kLeafPatches) {
    CHECK(p.corners >= 3 && p.corners <= 4, "a clump of %d corners", p.corners);
    for (int k = 0; k < p.corners; k++)
      CHECK(p.at[k][0] >= p.cell[0] - 1 && p.at[k][0] <= p.cell[2] + 1 && p.at[k][1] >= p.cell[1] - 1 && p.at[k][1] <= p.cell[3] + 1,
            "a clump out of its cell");
  }
  for (const char* name : {"oak_0", "beech_0", "silverbirch_0", "spruce_0", "corsican_0", "gavilan_0", "tortilis_0", "ccypress_0", "thorn_0"}) {
    const Soup& was = part(name);
    CHECK(std::any_of(was.mat.begin(), was.mat.end(), hasLeafClumps), "%s: its leaves aren't known", name);
    const Soup now = leafSprays(was), again = leafSprays(was);
    const size_t a = was.pos.size() / 3, b = now.pos.size() / 3;
    CHECK(b > a && b < 30000, "%s: %zu triangles from %zu", name, b, a);
    CHECK(now.pos.size() == again.pos.size() && std::memcmp(now.pos.data(), again.pos.data(), now.pos.size() * sizeof(Vector3)) == 0, "%s: not the same twice", name);
    BoundingBox w{{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}}, n = w;
    long barkWas = 0, barkNow = 0;
    bool sound = true;
    for (size_t i = 0; i < was.pos.size(); i++) w.min = Vector3Min(w.min, was.pos[i]), w.max = Vector3Max(w.max, was.pos[i]), barkWas += was.uv[i].x < 0.09f;
    for (size_t i = 0; i < now.pos.size(); i++) {
      n.min = Vector3Min(n.min, now.pos[i]), n.max = Vector3Max(n.max, now.pos[i]), barkNow += now.uv[i].x < 0.09f;
      sound = sound && std::isfinite(now.pos[i].x + now.pos[i].y + now.pos[i].z) && std::fabs(Vector3Length(now.nrm[i]) - 1) < 0.05f;
    }
    // (How the clumps flutter: every one of them, none of the bark.)
    long swings = 0;
    int far = 0;
    for (size_t i = 0; i < now.pos.size(); i++) {
      const bool moves = i < now.blend.size() && (now.blend[i] & 255) > 0;
      swings += moves;
      if (moves) far = std::max(far, int(now.blend[i] & 255));
      if (moves) CHECK(hasLeafClumps(now.mat[i]) && now.uv[i].x >= 0.09f, "%s: its bark flutters", name);
    }
    // (Half centimetres; the shader's most, and the largest a tree is planted.)
    const float reach = float(far) * 0.005f * kFlutterTurn;
    CHECK(reach * 1.25f < kFlutterMost, "%s: its leaves flutter %.2f m, further than the culling allows for", name, double(reach));
    std::printf("%s: flutters up to %.2f m (lever %d)\n", name, double(reach), far);
    CHECK(swings > long(b), "%s: only %ld corners flutter", name, swings);
    CHECK(sound, "%s: a position or a normal that isn't one", name);
    CHECK(barkWas == barkNow, "%s: the bark is %ld corners from %ld", name, barkNow, barkWas);
    const Vector3 lo = Vector3Subtract(w.min, n.min), hi = Vector3Subtract(n.max, w.max);
    const float grew = std::max({lo.x, lo.y, lo.z, hi.x, hi.y, hi.z}), shrank = -std::min({lo.x, lo.y, lo.z, hi.x, hi.y, hi.z});
    CHECK(grew < 0.8f && shrank < 1.2f, "%s: its size out by +%.2f/-%.2f m", name, double(grew), double(shrank));
    std::printf("%s: %zu triangles to %zu, size +%.2f/-%.2f m\n", name, a, b, double(grew), double(shrank));
  }
}

int main() {
  preloadParts();
  testLeafSprays();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("leaf sprays: all passed\n");
  return failures ? 1 : 0;
}

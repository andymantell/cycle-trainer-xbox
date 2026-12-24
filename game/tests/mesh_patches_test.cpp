// Meshes in patches made while the game runs (mesh_patches.h): from anywhere,
// the patches chosen make one whole surface with no crack and nothing twice;
// a tile of land's edge stays where its neighbour's is; triangles aren't
// joined across materials; it gets lighter with distance; and none is wanted
// past what meshPatchesWanted says.
#include "mesh_patches.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>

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
struct Packed {
  std::vector<uint8_t> v;
  std::vector<uint16_t> ix;
  size_t count() const { return v.size() / kPackedVertex; }
  Vector3 at(int i) const {
    Vector3 p;
    std::memcpy(&p, &v[size_t(i) * kPackedVertex], 12);
    return p;
  }
  uint8_t material(int i) const { return v[size_t(i) * kPackedVertex + 28]; }
  void add(Vector3 p, Vector3 n, uint8_t mat) {
    uint8_t b[kPackedVertex] = {};
    std::memcpy(b, &p, 12), std::memset(b + 12, 200, 3), std::memcpy(b + 16, &n, 12), b[28] = mat;
    v.insert(v.end(), b, b + kPackedVertex);
  }
};

// 64 x 64 m of land, half a metre a square: a hill, small bumps, and one material beside another.
Packed land() {
  Packed m;
  constexpr int n = 128;
  auto h = [](float x, float z) { return 6 * std::sin(x * 0.06f) * std::cos(z * 0.05f) + 0.03f * std::sin(x * 2.1f) * std::sin(z * 1.7f); };
  for (int j = 0; j <= n; j++)
    for (int i = 0; i <= n; i++) {
      const float x = float(i) * 0.5f, z = float(j) * 0.5f;
      const Vector3 nrm = Vector3Normalize({h(x - 0.1f, z) - h(x + 0.1f, z), 0.2f, h(x, z - 0.1f) - h(x, z + 0.1f)});
      m.add({x, h(x, z), z}, nrm, i < n / 2 ? 1 : 3);
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      const uint16_t a = uint16_t(j * (n + 1) + i), b = uint16_t(a + 1), c = uint16_t(a + n + 1), d = uint16_t(c + 1);
      for (uint16_t k : {a, c, b, b, c, d}) m.ix.push_back(k);
    }
  return m;
}
Packed model(const std::string& name) {
  const Soup s = loadPart(name);
  Packed m;
  std::map<std::string, uint16_t> seen;
  for (size_t i = 0; i < s.pos.size(); i++) {
    Packed one;
    one.add(s.pos[i], s.nrm[i], 0);
    const std::string key(one.v.begin(), one.v.end());
    const auto [it, fresh] = seen.emplace(key, uint16_t(seen.size()));
    if (fresh) m.v.insert(m.v.end(), one.v.begin(), one.v.end());
    m.ix.push_back(it->second);
  }
  return m;
}

using Place = std::array<int, 3>;
using Edge = std::pair<Place, Place>;
Place placeOf(Vector3 p) { return {int(std::lround(p.x * 8192)), int(std::lround(p.y * 8192)), int(std::lround(p.z * 8192))}; }
// The edges (by place) with a triangle on one side only.
std::set<Edge> rim(const Packed& m, const MeshPatches& mp, const std::vector<int>& drawn) {
  std::set<Edge> all, open;
  for (int p : drawn)
    for (uint32_t t = 0; t < mp.patches[size_t(p)].tris; t++) {
      const uint16_t* c = &mp.index[size_t(p) * kPatchCorners + t * 3];
      for (int k = 0; k < 3; k++) all.insert({placeOf(m.at(c[k])), placeOf(m.at(c[(k + 1) % 3]))});
    }
  for (const Edge& e : all)
    if (!all.count({e.second, e.first})) open.insert(e);
  return open;
}
}  // namespace

int main() {
  setDataRoot(TRAINER_ROOT);
  CHECK(buildMeshPatches(nullptr, 0, nullptr, 0, false, false).patches.empty(), "patches of nothing");
  for (const std::string name : {"land", "mtb_body", "rock_0"}) {
    const bool isLand = name == "land";
    const Packed m = isLand ? land() : model(name);
    const MeshPatches mp = buildMeshPatches(m.v.data(), m.count(), m.ix.data(), m.ix.size(), isLand, name == "mtb_body");
    CHECK(!mp.patches.empty() && mp.index.size() == mp.patches.size() * size_t(kPatchCorners) && mp.coarser.size() == mp.patches.size(), "%s: %zu patches, %zu corners",
          name.c_str(), mp.patches.size(), mp.index.size());
    if (mp.patches.empty()) continue;
    for (uint16_t i : mp.index) CHECK(i < m.count(), "%s: vertex %d of %zu", name.c_str(), i, m.count());
    for (size_t i = 1; i < mp.patches.size(); i++) CHECK(mp.coarser[i] <= mp.coarser[i - 1], "%s: patch %zu out of order", name.c_str(), i);

    std::vector<int> all;
    for (int i = 0; i < int(mp.patches.size()); i++)
      if (mp.patches[size_t(i)].selfError == 0) all.push_back(i);
    const std::set<Edge> whole = rim(m, mp, all);
    std::set<Place> onRim;
    for (const Edge& e : whole) onRim.insert(e.first), onRim.insert(e.second);
    long finest = 0, first = 0, last = 0;
    for (int i : all) finest += mp.patches[size_t(i)].tris;
    std::printf("%s: %zu triangles, %zu patches in %d levels;", name.c_str(), m.ix.size() / 3, mp.patches.size(), mp.levels);
    for (float d : {2.0f, 8.0f, 30.0f, 120.0f, 500.0f}) {
      const PatchView v = patchView(756, 60, 1);
      long most = 0;
      for (float a : {0.3f, 2.4f, 4.4f}) {
        const Vector3 eye{mp.round.c.x + d * std::cos(a), mp.round.c.y + 1.5f, mp.round.c.z + d * std::sin(a)};
        std::vector<int> drawn;
        long tris = 0;
        int mixed = 0;
        for (int i = 0; i < int(mp.patches.size()); i++)
          if (patchDrawn(v, mp.patches[size_t(i)], eye, 1)) drawn.push_back(i), tris += mp.patches[size_t(i)].tris;
        most = std::max(most, tris);
        CHECK(!drawn.empty(), "%s from %.0f m: nothing", name.c_str(), d);
        CHECK(drawn.back() < meshPatchesWanted(v, mp, Vector3Distance(eye, mp.round.c), 1), "%s from %.0f m: patch %d drawn, unwanted", name.c_str(), d, drawn.back());
        const std::set<Edge> open = rim(m, mp, drawn);
        int cracks = 0;
        for (const Edge& e : open)
          if (!onRim.count(e.first) || !onRim.count(e.second)) cracks++;
        // (The rider's body has a few places where more than two sheets of cloth share an edge; joined into one
        // there, they leave an edge or two: the coarsest patches alone, with no others to fit, have nine.)
        CHECK(cracks <= (name == "mtb_body" ? 12 : 0), "%s from %.0f m: %d edges open", name.c_str(), d, cracks);
        if (isLand) {
          CHECK(open == whole, "%s from %.0f m: %zu edges round it, %zu made", name.c_str(), d, open.size(), whole.size());
          // Near by, the join between the materials is where it was.
          for (int p : drawn)
            for (uint32_t t = 0; t < mp.patches[size_t(p)].tris; t++) {
              const uint16_t* c = &mp.index[size_t(p) * kPatchCorners + t * 3];
              if (m.material(c[0]) == m.material(c[1]) && m.material(c[1]) == m.material(c[2])) continue;
              for (int k = 0; k < 3; k++) mixed += std::fabs(m.at(c[k]).x - 31.75f) > 0.6f;
            }
          CHECK(d > 30 || mixed == 0, "%s from %.0f m: %d corners of the materials' join moved", name.c_str(), d, mixed);
        }
      }
      if (first == 0) first = most;
      last = most;
      std::printf(" %.0f m %ld", d, most);
    }
    std::printf("\n");
    CHECK(first <= finest && last * 4 < finest, "%s: %ld triangles near by, %ld far off, of %ld", name.c_str(), first, last, finest);
  }
  if (failures) return 1;
  std::printf("mesh_patches_test: ok\n");
  return 0;
}

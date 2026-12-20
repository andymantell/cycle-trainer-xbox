// Dry-stone walls (walls.h): the moor's field walls and the English woods'
// old walls are built, their stones (instanced) stand on the land and out
// of the water, the trail goes through them (nothing on its line), nothing
// else grows or lies in them, they cost what they should, and the stage
// comes out the same every time.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "biome.h"
#include "stage.h"
#include "walls.h"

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

namespace {

std::unique_ptr<Stage> stageOf(BiomeId b, bool mtb, unsigned seed = 7) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = mtb ? 1 : 0;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

// The instanced stones as placed, read back from the packed blocks.
struct Stone {
  Vector3 at;
  char role;
};
std::vector<Stone> stonesOf(const Detail& d) {
  std::vector<Stone> out;
  for (const DetailChunk& ch : d.chunks)
    for (const DetailRange& r : ch.ranges) {
      const std::string& name = d.kinds[size_t(r.kind)].part;
      if (name.rfind("wallstone_", 0) != 0) continue;
      const char role = name[name.find('_', 10) + 1];
      const Soup& inst = d.blocks[size_t(r.block)].inst;
      for (int i = r.first; i < r.first + r.count; i++) out.push_back({inst.pos[size_t(i)], role});
    }
  return out;
}

void testStoneModels() {
  std::vector<std::pair<std::string, Soup>> parts;
  wallStoneParts(parts);
  CHECK(parts.size() == 2 * 4 * 3 * 3, "two palettes, four roles, three shapes, three levels: %zu", parts.size());
  for (const auto& [name, s] : parts) {
    const size_t tris = s.pos.size() / 3;
    const bool far = name.find("_far") != std::string::npos, mid = name.find("_mid") != std::string::npos;
    CHECK(tris <= (far ? 24u : mid ? 50u : 130u), "%s: %zu triangles", name.c_str(), tris);
    CHECK(s.nrm.size() == s.pos.size() && s.uv.size() == s.pos.size(), "%s keeps its own normals", name.c_str());
    float lo = 1e9f;
    for (const Vector3& v : s.pos) lo = std::min(lo, v.y);
    CHECK(std::fabs(lo) < 1e-3f, "%s: its foot at its origin (%.3f)", name.c_str(), double(lo));
    CHECK(hasPart(name), "%s is among the parts", name.c_str());
  }
}

void testWalls() {
  long counts[2] = {0, 0};
  for (BiomeId b : {BiomeId::Moor, BiomeId::Autumn, BiomeId::Spring})
    for (bool mtb : {false, true}) {
      auto st = stageOf(b, mtb);
      const Terrain& t = *st->terrain;
      const float hw = st->road.width / 2;
      const std::vector<Stone> stones = stonesOf(st->scenery.detail);
      long tops = 0, onLine = 0, wet = 0, floating = 0;
      for (const Stone& s : stones) {
        tops += s.role == 't';
        // (Measured against the line itself, not roadDistAt: the land grid's
        // guess is metres over near the line, and walls once stood across
        // the singletrack beside their gateways for it. A gatepost stands
        // at the gateway's side; nothing else within 0.6 m of the trail.)
        if (s.role != 'p' && t.roadDistAt(s.at.x, s.at.z) < 30 &&
            st->road.distTo(s.at.x, s.at.z, 0, float(st->road.pts.size())) < hw + 0.6f)
          onLine++;
        if (t.riverAt(s.at.x, s.at.z) > 0.5f || s.at.y < t.waterY) wet++;
        // (The tumbled ones lie on the land, a little into it, or on the
        // hump a slumped stretch has sunk to; none hangs in the air.)
        if (s.role == 'r' && s.at.y > t.surfaceAt(s.at.x, s.at.z) + 1.1f) floating++;
        if (s.role == 'f' && s.at.y > t.surfaceAt(s.at.x, s.at.z) + 1.6f) floating++;
      }
      // No stone twice: one laid over again is wasted, and (before the
      // instance streams were kept unwelded) shifted every stone after it.
      {
        std::vector<std::tuple<float, float, float, char>> at;
        for (const Stone& s : stones) at.emplace_back(s.at.x, s.at.y, s.at.z, s.role);
        std::sort(at.begin(), at.end());
        const long twice = long(at.size()) - long(std::unique(at.begin(), at.end()) - at.begin());
        CHECK(twice == 0, "%s %s: %ld stones laid twice in the same place", biomeKey(b), mtb ? "mtb" : "road", twice);
      }
      // What the riding camera would draw of them (all round it, as if in
      // view): the most triangles at any point along the way.
      long worst = 0;
      {
        const Detail& d = st->scenery.detail;
        auto tris = [&](const std::string& n) { return hasPart(n) ? long(part(n).pos.size() / 3) : 0L; };
        for (float sAt = st->road.first() + 50; sAt < st->road.last() - 50; sAt += 100) {
          const Vector3 eye = st->road.at(sAt).pos;
          long sum = 0;
          for (const DetailChunk& ch : d.chunks)
            for (const DetailRange& r : ch.ranges) {
              const std::string& name = d.kinds[size_t(r.kind)].part;
              if (name.rfind("wallstone_", 0) != 0) continue;
              const Soup& inst = d.blocks[size_t(r.block)].inst;
              for (int i = r.first; i < r.first + r.count; i++) {
                const Vector3 p = inst.pos[size_t(i)];
                const float dd = std::hypot(p.x - eye.x, p.z - eye.z);
                if (dd > inst.col[size_t(i)].b / 255.0f * 128) continue;
                sum += tris(dd < kDetailNear ? name : dd < kDetailLite ? name + "_mid" : name + "_far");
              }
            }
          worst = std::max(worst, sum);
        }
      }
      std::printf("%s %s: %zu wall stones (%ld on top), at most %.0fk of their triangles round the camera\n", biomeKey(b), mtb ? "mtb" : "road",
                  stones.size(), tops, worst / 1000.0);
      CHECK(tops > (b == BiomeId::Moor ? 2000 : 150), "%s: walls built (%ld top stones)", biomeKey(b), tops);
      CHECK(long(stones.size()) < (b == BiomeId::Moor ? 120000 : 30000), "%s: within budget (%zu stones)", biomeKey(b), stones.size());
      CHECK(onLine == 0, "%s %s: the trail goes through them: %ld stones on its line", biomeKey(b), mtb ? "mtb" : "road", onLine);
      CHECK(wet == 0, "%s: none in the water: %ld", biomeKey(b), wet);
      CHECK(floating == 0, "%s: tumbled stones on the land: %ld floating", biomeKey(b), floating);
      // Nothing else in them: no plant or rock's foot on a wall's top line.
      long inWall = 0;
      for (const Stone& s : stones) {
        if (s.role != 't') continue;
        for (const Vector4& v : st->scenery.scatter)
          if (std::fabs(v.x - s.at.x) < 0.3f && std::fabs(v.y - s.at.z) < 0.3f) inWall++;
      }
      CHECK(inWall == 0, "%s: nothing growing in the walls: %ld", biomeKey(b), inWall);
      if (b == BiomeId::Moor) counts[mtb] = long(stones.size());
    }
  // The same stage, built again, the same walls.
  auto again = stageOf(BiomeId::Moor, false);
  CHECK(long(stonesOf(again->scenery.detail).size()) == counts[0], "the same every time: %ld then %zu", counts[0],
        stonesOf(again->scenery.detail).size());
  // No walls where there are none to build.
  for (BiomeId b : {BiomeId::Alpine, BiomeId::Canyon}) {
    auto st = stageOf(b, true);
    CHECK(stonesOf(st->scenery.detail).empty(), "%s has no dry-stone walls", biomeKey(b));
  }
}

}  // namespace

int main() {
  preloadParts();
  testStoneModels();
  testWalls();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("walls: all passed\n");
  return failures ? 1 : 0;
}

// The grass (grass.h): blades only on grassy open ground near the road,
// none on the trail's worn line, in water or on rock, a sane number per
// stage, and the same every time for the same stage.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "material.h"
#include "stage.h"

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

void testWhereItGrows() {
  const BiomeId grassy[] = {BiomeId::Autumn, BiomeId::Spring, BiomeId::Alpine, BiomeId::Fjord, BiomeId::Moor,
                            BiomeId::Coast,  BiomeId::CoastPath, BiomeId::Tuscany, BiomeId::Sakura, BiomeId::Savanna,
                            BiomeId::Canyon, BiomeId::Provence, BiomeId::Volcano, BiomeId::Dunes, BiomeId::Winter};
  for (BiomeId b : grassy)
  for (int mtb = 0; mtb < 2; mtb++) {
    CHECK(grassIn(b), "%s has grass", biomeKey(b));
    auto t0 = std::chrono::steady_clock::now();
    auto st = stageOf(b, mtb);
    const Terrain& t = *st->terrain;
    const Grass& g = st->scenery.grass;
    std::printf("%s %s: %ld clumps in %zu chunks, %ld flowers (stage built in %.0f ms)\n", biomeKey(b), mtb ? "mtb" : "road", g.instances,
                g.chunks.size(), g.flowerCount, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    // (Lone tufts in the deserts and the snow; Rotorua is forest end to end,
    // its floor needles and litter, grass only in the open by the lakes.)
    const long least = b == BiomeId::Dunes || b == BiomeId::Winter || b == BiomeId::Canyon ? 300 : b == BiomeId::Volcano ? 1500 : 5000;
    CHECK(g.instances > least, "%s's open ground has grass: %ld clumps", biomeKey(b), g.instances);
    CHECK(g.instances < 2600000, "a stage's grass stays a few tens of MB: %ld clumps", g.instances);
    long onLine = 0, wet = 0, notGrass = 0, far = 0;
    for (const GrassChunk& ck : g.chunks) {
      CHECK(ck.count == int(ck.inst.pos.size()), "a chunk counts its clumps");
      for (size_t i = 0; i < ck.inst.pos.size(); i++) {
        const Vector3 p = ck.inst.pos[i];
        uint8_t m = 0;
        t.groundAt(p.x, p.z, &m);
        notGrass += m == mat(Material::Rock) || m == mat(Material::Dirt) || m == mat(Material::Asphalt) ||
                    (m != mat(Material::Grass) && (b == BiomeId::Autumn || b == BiomeId::Alpine || b == BiomeId::Moor));
        wet += p.y < t.waterY + 0.5f;
        const float rd = t.roadDistAt(p.x, p.z);
        far += rd > kGrassBand + 0.5f;
        if (mtb) onLine += rd < 0.2f;
        else onLine += rd < st->road.width / 2;
        CHECK(ck.inst.nrm[i].y > 0.045f && ck.inst.nrm[i].y < 1.4f, "a clump is a hand to knee high (waist high by the Savanna's water): %.2f m", ck.inst.nrm[i].y);
        CHECK(ck.inst.mat.size() == ck.inst.pos.size(), "each clump says how far it has gone to seed");
        CHECK(p.x >= ck.box.min.x && p.x <= ck.box.max.x && p.z >= ck.box.min.z && p.z <= ck.box.max.z, "a chunk's box holds its clumps");
      }
    }
    CHECK(onLine == 0, "none on the road or the worn line: %ld", onLine);
    CHECK(wet == 0, "none in the water: %ld", wet);
    CHECK(notGrass == 0, "only on grassy ground: %ld", notGrass);
    CHECK(far == 0, "only near the road: %ld", far);
  }
}

// Beside a trail, by the exact distance from its line (the land's own figure
// is read off a coarse grid): none where the wheels run, and the short turf
// next to it standing on the trail's ribbon, not under it.
void testBesideTheTrail() {
  for (BiomeId b : {BiomeId::Moor, BiomeId::Fjord, BiomeId::Sakura}) {
    auto st = stageOf(b, true);
    const Terrain& t = *st->terrain;
    const Road& road = st->road;
    long onLine = 0, beside = 0, sunk = 0;
    for (const GrassChunk& ck : st->scenery.grass.chunks)
      for (size_t i = 0; i < ck.inst.pos.size(); i++) {
        const Vector3 p = ck.inst.pos[i];
        if (t.roadDistAt(p.x, p.z) > t.cell() + 1) continue;
        const long mid = std::lround(t.roadSAt(p.x, p.z) + road.lead);
        float d = 1e9f;
        for (long k = std::max(0L, mid - 14); k + 1 < std::min(long(road.pts.size()), mid + 15); k++) {
          const Vector3 u = road.pts[size_t(k)].pos, v = road.pts[size_t(k) + 1].pos;
          const float ex = v.x - u.x, ez = v.z - u.z;
          const float f = std::clamp(((p.x - u.x) * ex + (p.z - u.z) * ez) / std::max(1e-6f, ex * ex + ez * ez), 0.0f, 1.0f);
          d = std::min(d, std::hypot(p.x - u.x - ex * f, p.z - u.z - ez * f));
        }
        onLine += d < 0.2f;
        if (d < 0.3f || d > 0.7f) continue;
        beside++;
        sunk += p.y < t.surfaceAt(p.x, p.z) - 0.006f;
      }
    std::printf("%s: %ld clumps within a stride of the trail's line\n", biomeKey(b), beside);
    CHECK(onLine == 0, "%s: none under the wheels: %ld", biomeKey(b), onLine);
    CHECK(beside > 2000, "%s: the trail's edge is grassy: %ld clumps", biomeKey(b), beside);
    CHECK(sunk == 0, "%s: on the trail's ribbon, not under it: %ld of %ld", biomeKey(b), sunk, beside);
  }
}

void testOnlyWhereItsOn() {
  for (BiomeId b : {BiomeId::Rainforest}) {
    auto st = stageOf(b, false);
    CHECK(st->scenery.grass.instances == 0 || grassIn(b), "%s: biomes without grass yet have none: %ld", biomeKey(b), st->scenery.grass.instances);
  }
}

void testSameEveryTime() {
  auto a = stageOf(BiomeId::Autumn, true, 3), b = stageOf(BiomeId::Autumn, true, 3);
  CHECK(a->scenery.grass.instances == b->scenery.grass.instances, "the same stage, the same grass: %ld vs %ld", a->scenery.grass.instances,
        b->scenery.grass.instances);
}

void testClump() {
  // The sward: each level's patch lighter than the one before, the full
  // one a few hundred triangles (most of a meadow's cost is the full ones
  // close by: a 12 m square holds about 1,500 patches).
  const int full = grassSwardTriangles(0), lite = grassSwardTriangles(1), far = grassSwardTriangles(2);
  std::printf("sward: %d / %d / %d triangles a patch\n", full, lite, far);
  CHECK(full > 150 && full < 1100, "the full patch: %d triangles", full);
  CHECK(lite * 2 < full + 40 && lite > far * 3, "the lite patch is about half the full one: %d", lite);
  CHECK(far > 8 && far < 90, "the far patch is a triangle a leaf: %d", far);
  // The levels the graphics card picks from: each lighter than the last,
  // the ones at a square's level the same patch, and the leaves thinning
  // steadily, so that a level's near edge is where it needs the most.
  for (int i = 1; i < kSwardLevels; i++)
    CHECK(grassLevelTriangles(i) < grassLevelTriangles(i - 1), "level %d: %d triangles, the one before %d", i, grassLevelTriangles(i), grassLevelTriangles(i - 1));
  CHECK(grassLevelTriangles(0) == full && grassLevelTriangles(kSwardLiteLevel) == lite && grassLevelTriangles(kSwardFarLevel) == far, "a square's levels are among them");
  CHECK(kSwardEnds[kSwardLiteLevel - 1] == kSwardNear && kSwardEnds[kSwardFarLevel - 1] == kSwardFar, "changing where a square's do");
  for (float d = 0; d < 30; d += 0.5f) CHECK(swardShare(d + 0.5f) <= swardShare(d), "the leaves thin out with distance: %.1f m", double(d));
  // The finer leaves close by: lighter level by level, all of them near, none past the last.
  for (int i = kSwardLevels; i < kSwardMeshes; i++) {
    std::printf("finer leaves, level %d: %d triangles\n", i - kSwardLevels, grassLevelTriangles(i));
    CHECK(grassLevelTriangles(i) > 0 && grassLevelTriangles(i) < 1500, "finer level %d: %d triangles", i, grassLevelTriangles(i));
    if (i > kSwardLevels) CHECK(grassLevelTriangles(i) < grassLevelTriangles(i - 1), "finer level %d: %d triangles, the one before %d", i, grassLevelTriangles(i), grassLevelTriangles(i - 1));
  }
  CHECK(fineShare(0) == 1 && fineShare(kFineFull) == 1 && fineShare(kFineEnds[kFineLevels - 1]) == 0, "all near, none at the end");
  for (float d = 0; d < 20; d += 0.5f) CHECK(fineShare(d + 0.5f) <= fineShare(d), "the finer leaves thin out with distance: %.1f m", double(d));
  CHECK(grassClumpVertices() % 3 == 0 && grassClumpVertices() > 0, "the clump is whole triangles: %d", grassClumpVertices());
}

}  // namespace

int main() {
  preloadParts();
  testClump();
  testWhereItGrows();
  testBesideTheTrail();
  testOnlyWhereItsOn();
  testSameEveryTime();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("grass: all passed\n");
  return failures ? 1 : 0;
}

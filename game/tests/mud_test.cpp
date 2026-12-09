// Mud on singletrack (mud.h): only in the wet biomes, never in the dry
// ones; where water gathers (low, level, by streams), not on climbs; none
// on a bridge or an obstacle; puddles lying level, inside the mud; and the
// trail surface's water in the water pass.
#include <cmath>
#include <cstdio>
#include <string>

#include "biome.h"
#include "meshes.h"
#include "obstacle.h"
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

std::unique_ptr<Stage> stageOf(BiomeId b, unsigned seed) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = 1;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

struct Stats {
  float share = 0;      // of the trail muddy (over 0.3)
  int stretches = 0;    // separate muddy stretches
  int puddles = 0;      // separate puddles
  float wetFlat = 0, wetSteep = 0;  // mean mud on level and on steep stretches
};

Stats measure(const Stage& st) {
  Stats o;
  const Terrain& t = *st.terrain;
  const Road& road = st.road;
  bool in = false, inPool = false;
  int n = 0, flatN = 0, steepN = 0;
  for (float s = 0; s < st.course.length; s += 1) {
    const float m = t.mudAt(s);
    n++;
    if (m > 0.3f) o.share += 1;
    if (m > 0.3f && !in) o.stretches++;
    in = m > 0.3f;
    const bool pool = t.poolLevelAt(s) > -1e8f;
    if (pool && !inPool) o.puddles++;
    inPool = pool;
    const Vector3 a = road.at(s - 3).pos, b = road.at(s + 3).pos;
    const float grade = std::fabs(t.heightAt(b.x, b.z) - t.heightAt(a.x, a.z)) / 6;
    if (grade < 0.02f) o.wetFlat += m, flatN++;
    if (grade > 0.1f) o.wetSteep += m, steepN++;
    // None on a bridge or an obstacle.
    if (t.form.bridgeAt(s, 1.5f)) CHECK(m == 0, "mud on a bridge at %.0f", s);
    if (obstacleAt(st.course, s, 1.5f)) CHECK(m == 0, "mud on an obstacle at %.0f", s);
    // A puddle only where it's muddy, and its water over the trail's bottom.
    if (pool) {
      CHECK(m > 0.15f, "a puddle on firm ground at %.0f", s);
      // (Nor in an obstacle's run-in: its water lay over the approach.)
      for (const Obstacle& ob : st.course.obstacles)
        CHECK(s < ob.at - kObstacleLead - 2 || s > ob.at + ob.length + 3, "a puddle in an obstacle's run-in at %.0f", s);
      const float base = trailBase(st.course, road, t, size_t(std::lround(s + road.lead)));
      CHECK(t.poolLevelAt(s) - base < 0.25f, "a puddle %.2f m deep at %.0f", t.poolLevelAt(s) - base, s);
    }
  }
  o.share /= float(n);
  o.wetFlat /= float(std::max(flatN, 1));
  o.wetSteep /= float(std::max(steepN, 1));
  return o;
}

}  // namespace

int main() {
  preloadParts();
  // The dry country: never.
  for (BiomeId b : {BiomeId::Canyon, BiomeId::Dunes, BiomeId::Winter, BiomeId::Volcano}) {
    auto st = stageOf(b, 7);
    const Stats s = measure(*st);
    CHECK(s.share == 0 && s.puddles == 0, "mud in %s", biome(b).name);
  }
  // The wet: some, in stretches, more on the level than on the climbs.
  int puddles = 0;
  for (BiomeId b : {BiomeId::Rainforest, BiomeId::Autumn, BiomeId::Moor, BiomeId::Spring, BiomeId::Fjord}) {
    float share = 0, flat = 0, steep = 0;
    int stretches = 0;
    for (unsigned seed : {4u, 7u}) {
      auto st = stageOf(b, seed);
      const Stats s = measure(*st);
      share += s.share / 2, flat += s.wetFlat / 2, steep += s.wetSteep / 2, stretches += s.stretches, puddles += s.puddles;
      std::printf("%-10s seed %u: %4.1f%% muddy, %2d stretches, %2d puddles, mean mud level %.2f steep %.2f\n", biome(b).name, seed,
                  100 * s.share, s.stretches, s.puddles, s.wetFlat, s.wetSteep);
    }
    CHECK(share > 0.02f && share < 0.4f, "%s: %.0f%% of the trail muddy", biome(b).name, 100 * share);
    CHECK(stretches >= 2, "%s: only %d muddy stretches", biome(b).name, stretches);
    CHECK(flat > steep, "%s: muddier on the climbs (%.2f) than the level (%.2f)", biome(b).name, steep, flat);
  }
  CHECK(puddles >= 3, "only %d puddles in the wet biomes", puddles);
  if (failures) std::printf("%d failures\n", failures);
  else std::printf("ok\n");
  return failures ? 1 : 0;
}

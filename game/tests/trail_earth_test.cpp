// A trail's earthworks (trail_earth.h) and the folds in it
// (road.cpp foldForPlay), on real stages: berms on the outside of the tight
// bends and nowhere else, no taller than a trail builder's; the riding line
// up on them and over the stones; the bike in the air off a drop and back
// on the ground after it. No window or GPU.
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "obstacle.h"
#include "rider.h"
#include "stage.h"
#include "trail_earth.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c, ...)                                             \
  do {                                                            \
    if (!(c)) {                                                   \
      std::printf("FAIL line %d: %s  ", __LINE__, #c);            \
      std::printf(__VA_ARGS__), std::printf("\n"), failures++;    \
    }                                                             \
  } while (0)

static std::unique_ptr<Stage> stageOf(BiomeId b, unsigned seed) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed, spec.bike = 1, spec.scenery = int(b) + 1;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

int main() {
  preloadParts();
  int berms = 0, played = 0, rides = 0;
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Canyon, BiomeId::Winter, BiomeId::CoastPath}) {
    const char* key = biome(b).key;
    auto st = stageOf(b, 7);
    const Terrain& t = *st->terrain;
    const Road& road = st->road;
    int here = 0;
    for (const EarthWork& w : t.earth().works) {
      if (!w.berm) continue;
      here++;
      CHECK(w.height > 0.1f && w.height <= 1.15f, "%s: a berm %.2f m high", key, w.height);
      CHECK(w.to - w.from >= 6 && !obstacleAt(st->course, (w.from + w.to) / 2), "%s: a berm %.0f to %.0f", key, w.from, w.to);
      // On the outside: the trail turns away from it.
      const Vector3 a = road.at(w.from + 1).forward, z = road.at(w.to - 2).forward;
      const Vector3 m = road.at((w.from + w.to) / 2).forward;
      const float turn = std::atan2(a.x * m.z - a.z * m.x, a.x * m.x + a.z * m.z) + std::atan2(m.x * z.z - m.z * z.x, m.x * z.x + m.z * z.z);
      CHECK(turn * float(w.side) < 0, "%s: the berm at %.0f is inside the bend (%.2f, side %d)", key, w.from, turn, w.side);
      // Its face rises outwards from the inside of the line to its crest.
      const float x = (w.to - w.from) / 2;
      float last = -1;
      for (float o = -0.8f; o <= kBermCrest - 0.1f; o += 0.2f) {
        const float h = TrailEarth::heightOf(w, x, o * float(w.side));
        CHECK(h >= last, "%s: the berm at %.0f dips at %.1f m", key, w.from, o);
        last = h;
      }
      CHECK(last > 0.6f * w.height, "%s: only %.2f of %.2f m near its crest", key, last, w.height);
      CHECK(TrailEarth::heightOf(w, 0, 1) == 0 && TrailEarth::heightOf(w, w.to - w.from, 1) == 0, "%s: a berm ends on the land", key);
    }
    if (bermScale(b) == 0) CHECK(here == 0, "%s: %d berms where there are none", key, here);
    else CHECK(here >= 12, "%s: only %d berms", key, here);
    berms += here;
    for (const RoadPoint& p : road.pts) played += p.played && p.hairpin > 0.5f;
    // The line over the features: from the trail's own height at both ends,
    // never into the ground, never higher than the thing itself.
    for (const Road::Over& v : road.over) {
      rides++;
      CHECK(!v.y.empty() && std::fabs(v.y.front()) < 0.02f && std::fabs(v.y.back()) < 0.02f, "%s: a feature at %.0f starts off the trail", key, v.from);
      for (float y : v.y) CHECK(y > -0.05f && y < 1.1f, "%s: a feature at %.0f lifts the line %.2f m", key, v.from, y);
      for (size_t i = 1; i < v.y.size(); i++) CHECK(std::fabs(v.y[i] - v.y[i - 1]) < 0.36f, "%s: a wall at %.0f", key, v.from);
    }
  }
  CHECK(berms > 20 && played > 60 && rides > 20, "%d berms, %d m of hairpins folded for play, %d features", berms, played, rides);
  std::printf("%d berms, %d m of hairpins folded for play, %d features ridden\n", berms, played, rides);
  if (failures) return std::printf("%d failures\n", failures), 1;
  std::printf("ok\n");
  return 0;
}

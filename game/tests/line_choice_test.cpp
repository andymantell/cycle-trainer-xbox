// The easier ways round a trail's obstacles (line_choice.h), on real stages:
// clear of the obstacle, on the ground, joining the trail at both ends, no
// trees on them; and taking one moves the rider and drops the push. No
// window or GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "line_choice.h"
#include "meshes.h"
#include "obstacle.h"
#include "stage.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c, ...)                                             \
  do {                                                            \
    if (!(c)) {                                                   \
      std::printf("FAIL line %d: %s  ", __LINE__, #c);            \
      std::printf(__VA_ARGS__), std::printf("\n"), failures++;    \
    }                                                             \
  } while (0)

int main() {
  preloadParts();
  int ways = 0;
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Canyon, BiomeId::Moor, BiomeId::Winter}) {
    const char* key = biome(b).key;
    WorkoutSpec spec = defaultSpec(Mode::Rolling);
    spec.seed = 7, spec.bike = 1, spec.scenery = int(b) + 1;
    Journey j(spec, false);
    auto st = buildStage(j.nextCourse(), 0);
    Course& c = st->course;
    Road& road = st->road;
    const Terrain& t = *st->terrain;
    std::printf("%s: %zu ways round %zu obstacles\n", key, road.ways.size(), c.obstacles.size());
    if (b == BiomeId::Winter) CHECK(road.ways.empty(), "%s: a way round through deep snow", key);
    ways += int(road.ways.size());
    for (int i = 0; i < int(road.ways.size()); i++) {
      const Road::Way& w = road.ways[size_t(i)];
      const Obstacle o = c.obstacles[size_t(w.obstacle)];
      const float mid = o.at + o.length / 2;
      CHECK(wayAhead(road, w.from - 20) == i && wayAhead(road, w.from + 1) != i, "%s: the choice at %.0f", key, w.from);
      std::vector<RoadPoint> before;
      for (float s = w.from - 5; s <= w.to + 5; s += 0.25f) before.push_back(road.at(s));
      const std::vector<float> grade = c.grade;
      const float push = obstacleGrade(o, mid);
      takeWay(c, road, i, true);
      CHECK(!obstacleAt(c, mid), "%s: still over the %s at %.0f", key, obstacleName(o.kind), o.at);
      CHECK(std::fabs(c.grade[size_t(mid)] - (grade[size_t(mid)] - obstacleGrade(o, float(int(mid))))) < 1e-4f, "%s: the push at %.0f (%.3f)", key, mid, push);
      size_t k = 0;
      Vector3 last{};
      for (float s = w.from - 5; s <= w.to + 5; s += 0.25f, k++) {
        const RoadPoint r = road.at(s);
        const float aside = std::hypot(r.pos.x - before[k].pos.x, r.pos.z - before[k].pos.z);
        if (s >= o.at && s <= o.at + o.length) CHECK(aside > 1.2f, "%s: %.2f m from the %s at %.1f", key, aside, obstacleName(o.kind), s);
        if (s <= w.from || s >= w.to) CHECK(aside < 0.01f, "%s: off the trail at %.1f", key, s);
        if (s > w.from + 2 && s < w.to - 2) {
          const float up = r.pos.y - t.heightAt(r.pos.x, r.pos.z);
          CHECK(up > -0.02f && up < 0.12f, "%s: %.2f m over the ground at %.1f", key, up, s);
        }
        // No jolt anywhere, nor a sideways leap.
        if (k > 0) {
          const float dy = std::fabs(r.pos.y - last.y), dl = std::hypot(r.pos.x - last.x, r.pos.z - last.z);
          CHECK(dy < 0.16f && dl < 0.42f, "%s: %.2f m up and %.2f along in 0.25 at %.1f", key, dy, dl, s);
        }
        CHECK(std::fabs(Vector3Length(r.forward) - 1) < 0.01f && std::fabs(Vector3DotProduct(r.forward, r.right)) < 0.01f, "%s: frame at %.1f", key, s);
        last = r.pos;
      }
      // And back on the main line, everything as it was.
      takeWay(c, road, i, false);
      float worst = 0;
      for (size_t q = 0; q < grade.size(); q++) worst = std::max(worst, std::fabs(grade[q] - c.grade[q]));
      CHECK(worst < 1e-4f && obstacleAt(c, mid) && Vector3Distance(road.at(mid).pos, before[size_t((mid - w.from + 5) * 4)].pos) < 0.3f, "%s: not put back (%.5f)", key, worst);
    }
  }
  CHECK(ways >= 6, "only %d ways round in all", ways);
  if (failures == 0) std::printf("line_choice: all passed\n");
  return failures ? 1 : 0;
}

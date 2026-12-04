// Nothing scattered about (plants, rocks, logs) puts its foot on the line
// the wheels run on, on a road or a trail, in any biome: every one kept is
// measured against the whole of the road's centre line, point by point.
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "stage.h"
#include "workout.h"

static int failures = 0;
#define CHECK(cond, ...)                \
  do {                                  \
    if (!(cond)) {                      \
      std::printf("FAIL " __VA_ARGS__); \
      std::printf("\n");                \
      failures++;                       \
    }                                   \
  } while (0)

// The exact distance from (x, z) to the road's centre line.
static float lineDist(const Road& road, float x, float z) {
  float best = 1e9f;
  for (size_t i = 0; i + 1 < road.pts.size(); i++) {
    Vector3 a = road.pts[i].pos, b = road.pts[i + 1].pos;
    float abx = b.x - a.x, abz = b.z - a.z;
    float l2 = abx * abx + abz * abz;
    float f = l2 > 0 ? std::fmax(0.0f, std::fmin(1.0f, ((x - a.x) * abx + (z - a.z) * abz) / l2)) : 0.0f;
    best = std::fmin(best, std::hypot(x - a.x - abx * f, z - a.z - abz * f));
  }
  return best;
}

int main() {
  preloadParts();
  int checked = 0;
  for (int bike = 0; bike < 2; bike++)
    for (int k = 0; k < kBiomeCount; k++) {
      WorkoutSpec spec = defaultSpec(Mode::Climb);
      spec.seed = 11 + unsigned(k);
      spec.bike = bike;
      spec.scenery = k + 1;
      Journey j(spec, false);
      auto st = buildStage(j.nextCourse(), 0, true, 1, false);
      const Scenery& s = st->scenery;
      CHECK(!s.scatter.empty(), "%s: nothing scattered", biomeKey(BiomeId(k)));
      int bad = 0;
      for (const Vector4& f : s.scatter) {
        // (Only those near enough to matter: the rest are metres off.)
        if (st->terrain->roadDistAt(f.x, f.y) > f.z + s.lineClear + 12) continue;
        checked++;
        float d = lineDist(st->road, f.x, f.y);
        if (d - f.z < s.lineClear - 0.02f) {
          if (bad++ < 3)
            std::printf("  %s %s: foot %.2f m across at %.2f m from the line (clear %.2f)\n", bike ? "trail" : "road",
                        biomeKey(BiomeId(k)), f.z, d, s.lineClear);
        }
      }
      CHECK(bad == 0, "%s %s: %d on the riding line", bike ? "trail" : "road", biomeKey(BiomeId(k)), bad);
    }
  CHECK(checked > 1000, "only %d checked near the line", checked);
  if (failures) std::printf("%d check(s) failed\n", failures);
  else std::printf("riding_line: all passed (%d near the line)\n", checked);
  return failures ? 1 : 0;
}

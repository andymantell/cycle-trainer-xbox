// The lie of the land for the sky's light (core/sky_map.h): what a hollow sees.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "sky_map.h"
#include "stage.h"
#include "stage_view.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c, ...)                                 \
  do {                                                \
    if (!(c)) {                                       \
      std::printf("FAIL line %d: %s  ", __LINE__, #c); \
      std::printf(__VA_ARGS__);                       \
      std::printf("\n");                              \
      failures++;                                     \
    }                                                 \
  } while (0)

namespace {
template <class F>
SkyMap shaped(F height) {
  SkyMap m;
  m.x0 = m.z0 = -1280, m.spanX = m.spanZ = 2560;
  m.land.resize(size_t(SkyMap::kLand) * SkyMap::kLand);
  for (int j = 0; j < SkyMap::kLand; j++)
    for (int i = 0; i < SkyMap::kLand; i++) m.land[size_t(j) * SkyMap::kLand + size_t(i)] = height(-1275 + 10.0f * float(i), -1275 + 10.0f * float(j));
  return m;
}
float share(Vector4 v, Vector3 n) { return v.x + v.y * n.x + v.z * n.y + v.w * n.z; }
}  // namespace

static void open() {
  const SkyMap m = shaped([](float, float) { return 5.0f; });
  const Vector4 v = skySeen(m, 30, 6, -40);
  CHECK(std::fabs(v.x - 0.5f) < 1e-4f, "%.4f", v.x);
  const float up = share(v, {0, 1, 0}), side = share(v, {1, 0, 0}), down = share(v, {0, -1, 0});
  CHECK(std::fabs(up - 1) < 1e-3f && std::fabs(side - 0.5f) < 1e-3f && std::fabs(down) < 1e-3f, "%.3f %.3f %.3f", up, side, down);
}

static void gorge() {
  const SkyMap m = shaped([](float x, float) { return std::fabs(x) < 20 ? 0.0f : 80.0f; });
  const float floor = share(skySeen(m, 0, 1, 0), {0, 1, 0}), rim = share(skySeen(m, 200, 81, 0), {0, 1, 0});
  CHECK(floor < 0.6f && floor > 0.1f, "%.3f", floor);
  CHECK(std::fabs(rim - 1) < 0.01f, "%.3f", rim);
}

// Under a cliff the side away from it is the lighter.
static void cliff() {
  const SkyMap m = shaped([](float x, float) { return x < -30 ? 100.0f : 0.0f; });
  const Vector4 v = skySeen(m, 0, 1, 0);
  CHECK(v.y > 0.1f && std::fabs(v.w) < 0.02f, "%.3f %.3f", v.y, v.w);
  CHECK(share(v, {1, 0, 0}) > share(v, {-1, 0, 0}) + 0.2f, "%.3f %.3f", share(v, {1, 0, 0}), share(v, {-1, 0, 0}));
}

static void stages() {
  for (BiomeId b : {BiomeId::Alpine, BiomeId::Canyon, BiomeId::Autumn}) {
    WorkoutSpec spec;
    spec.scenery = int(b), spec.seed = 7;
    Journey j(spec, false);
    const auto st = buildStage(j.nextCourse(), 0, true, 1);
    const auto t0 = std::chrono::steady_clock::now();
    const SkyMap m = buildSkyMap(*st->terrain);
    const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(m.land.size() == size_t(SkyMap::kLand) * SkyMap::kLand && m.sky.size() == size_t(SkyMap::kSky) * SkyMap::kSky, "sizes");
    CHECK(st->sky.land == m.land, "the stage has its own");
    const Terrain& t = *st->terrain;
    // It follows the land, coarsely, and has no holes past the block's edge.
    double off = 0;
    int n = 0;
    for (const RoadPoint& p : st->road.pts)
      if (t.inside(p.pos.x, p.pos.z)) off += std::fabs(m.landAt(p.pos.x, p.pos.z) - std::max(t.heightAt(p.pos.x, p.pos.z), t.waterY)), n++;
    CHECK(off / n < 8, "%.1f m off", off / n);
    float low = 1e9f, least = 1, most = 0;
    for (const float h : m.land) low = std::min(low, h);
    CHECK(low >= t.waterY - 1e-3f && std::isfinite(low), "%.1f", low);
    for (const Vector4& v : m.sky) {
      CHECK(std::isfinite(v.x) && v.x >= 0 && v.x <= 0.5001f, "%.3f", v.x);
      least = std::min(least, v.x), most = std::max(most, v.x);
    }
    CHECK(most > 0.48f, "%.3f", most);
    float trail = 1, sum = 0;
    for (const RoadPoint& p : st->road.pts) {
      const Vector4 v = skySeen(m, p.pos.x, p.pos.y + 1, p.pos.z);
      trail = std::min(trail, v.x + v.z), sum += v.x + v.z;
    }
    std::printf("%s: %.0f ms, land %.1f m off along the trail, %.2f to %.2f of the sky; the trail sees %.2f at least, %.2f on average\n",
                biome(b).name, ms, off / n, 2 * least, 2 * most, trail, sum / float(st->road.pts.size()));
  }
}

int main() {
  open();
  gorge();
  cliff();
  preloadParts();
  stages();
  std::printf(failures ? "%d failed\n" : "ok\n", failures);
  return failures ? 1 : 0;
}

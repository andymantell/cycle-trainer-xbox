// The one wind (wind.h): gusts that roll down it, hills and woods that keep
// it off, and the window of the shelter map the shaders read saying what
// the map says.
//
//   wind_test            run the checks
//   wind_test --map DIR  also write each stage's shelter as pictures (PGM)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "meshes.h"
#include "stage.h"
#include "stage_view.h"
#include "wind.h"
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

static std::unique_ptr<Stage> stageFor(BiomeId biome) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 5;
  spec.scenery = int(biome) + 1;
  spec.bike = int(Bike::Mtb);
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0, true, 1);
}

// wind.hlsli windCell and windShelter, as the shaders read the window.
static Vector2 fromWindow(const uint32_t* w, const float* corner, float x, float z) {
  constexpr int N = WindMap::kWindow;
  auto cell = [&](int i, int j) {
    const uint32_t two = w[(j * N + i) / 2], v = (i & 1) ? two >> 16 : two & 0xffff;
    return Vector2{float(v & 255) * (1.6f / 255), float(v >> 8) * (1.6f / 255)};
  };
  const float u = std::clamp((x - corner[0]) / WindMap::kCell - 0.5f, 0.0f, float(N - 1)), v = std::clamp((z - corner[1]) / WindMap::kCell - 0.5f, 0.0f, float(N - 1));
  const int i = std::min(int(u), N - 2), j = std::min(int(v), N - 2);
  return Vector2Lerp(Vector2Lerp(cell(i, j), cell(i + 1, j), u - float(i)), Vector2Lerp(cell(i, j + 1), cell(i + 1, j + 1), u - float(i)), v - float(j));
}

int main(int argc, char** argv) {
  const std::string dir = argc > 2 && !std::strcmp(argv[1], "--map") ? argv[2] : "";
  {
    // The gusts: 0..1, about half on average, both lulls and blows, moving
    // down the wind at about 13 m/s and smoothly.
    WindNow w;
    double sum = 0, same = 0, still = 0;
    float lo = 1, hi = 0, step = 0;
    int n = 0;
    for (int i = 0; i < 20000; i++) {
      const float x = float((i * 7919) % 4001) - 2000, z = float((i * 104729) % 3989) - 2000, t = float(i % 600) * 1.7f;
      const float g = windGust(w, x, z, t);
      sum += g, lo = std::min(lo, g), hi = std::max(hi, g), n++;
      same += std::fabs(windGust(w, x + 13 * w.toward.x, z + 13 * w.toward.y, t + 1) - g);
      still += std::fabs(windGust(w, x, z, t + 1) - g);
      step = std::max(step, std::fabs(windGust(w, x, z, t + 1.0f / 30) - g));
    }
    std::printf("gusts: mean %.3f, %.2f..%.2f; a second on, %.3f here, %.3f 13 m down the wind; a frame at most %.3f\n", sum / n, double(lo), double(hi), still / n, same / n, double(step));
    CHECK(sum / n > 0.42 && sum / n < 0.58, "mean %.3f", sum / n);
    CHECK(lo < 0.05f && hi > 0.95f, "lulls and blows");
    CHECK(same < 0.6 * still, "they roll down the wind");
    CHECK(step < 0.05f, "smoothly: %.3f", double(step));
  }
  preloadParts();
  struct Want { BiomeId b; const char* name; };
  for (const Want& k : {Want{BiomeId::Moor, "moor"}, Want{BiomeId::Autumn, "autumn"}, Want{BiomeId::Fjord, "fjord"}}) {
    const std::unique_ptr<Stage> st = stageFor(k.b);
    const WindMap& m = st->wind;
    CHECK(m.nx > 8 && m.nz > 8 && m.cells.size() == size_t(m.nx) * size_t(m.nz), "%s: a map", k.name);
    double over = 0, low = 0;
    float lo = 9, hi = 0;
    for (size_t i = 0; i < m.cells.size(); i++) {
      const float a = float(m.cells[i] & 255) * (1.6f / 255), b = float(m.cells[i] >> 8) * (1.6f / 255);
      over += a, low += b, lo = std::min(lo, a), hi = std::max(hi, a);
      CHECK(b <= a, "%s: no windier under the trees", k.name);
    }
    over /= double(m.cells.size()), low /= double(m.cells.size());
    // Along the way, where they ride.
    double rOver = 0, rLow = 0;
    int n = 0;
    float worst = 0;
    for (size_t i = 0; i < st->road.pts.size(); i += 25) {
      const Vector3 p = st->road.pts[i].pos;
      const Vector2 g = m.at(p.x, p.z);
      rOver += g.x, rLow += g.y, n++;
      uint32_t w[WindMap::kWindow * WindMap::kWindow / 2];
      float corner[2];
      m.window(p.x + 40, p.z - 60, w, corner);
      const Vector2 q = fromWindow(w, corner, p.x, p.z);
      worst = std::max({worst, std::fabs(q.x - g.x), std::fabs(q.y - g.y)});
    }
    std::printf("%s: %d x %d cells; tree tops %.2f (%.2f..%.2f), near the ground %.2f; along the way %.2f and %.2f\n", k.name, m.nx, m.nz, over, double(lo), double(hi), low, rOver / n, rLow / n);
    CHECK(worst < 1e-3f, "%s: the shaders' window says %.4f else", k.name, double(worst));
    CHECK(hi > lo + 0.2f, "%s: some places sheltered, some not", k.name);
    if (k.b == BiomeId::Autumn) CHECK(rLow < 0.6 * rOver, "still among the trees");
    if (k.b == BiomeId::Moor) CHECK(rLow > 0.8 * rOver, "nothing in its way on the moor");
    auto t0 = std::chrono::steady_clock::now();
    buildWindMap(*st->terrain, {}, windToward(st->course));
    std::printf("  (%.1f ms to work out)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (!dir.empty())
      for (int shift : {0, 8}) {
        FILE* f = std::fopen((dir + "/" + k.name + (shift ? "-low" : "-over") + ".pgm").c_str(), "wb");
        if (!f) continue;
        std::fprintf(f, "P5 %d %d 255\n", m.nx, m.nz);
        for (uint16_t c : m.cells) std::fputc((c >> shift) & 255, f);
        std::fclose(f);
      }
    // The weather moves it: a misty morning is still, a shower blows.
    const Course& c = st->course;
    CHECK(windFor(c, WeatherKind::Morning, NAN).speed < 0.5f * windFor(c, WeatherKind::Fair, NAN).speed, "a still misty morning");
    CHECK(windFor(c, WeatherKind::Showers, NAN).speed > 1.2f * windFor(c, WeatherKind::Fair, NAN).speed, "a shower blows");
  }
  if (failures) std::printf("%d failures\n", failures);
  else std::printf("wind: all passed\n");
  return failures ? 1 : 0;
}

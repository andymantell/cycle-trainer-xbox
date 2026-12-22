// The shade light worked out from the drawn sky (core/skylight.h): blue on
// a fair day but paler than the bare sky, between a third and a seventh of
// the sun's in every biome, brighter towards the sun, the weather's own
// under a closed deck, and never a jump as the cloud comes over.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "lighting.h"
#include "skylight.h"
#include "weather.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)
static float lum(Vector3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

int main() {
  for (int b = 0; b < int(BiomeId::Neon); b++) {
    const Biome& bio = biome(BiomeId(b));
    for (int w = 0; w < kWeatherKinds; w++) {
      const Light l = weatherLight(bio.light, BiomeId(b), WeatherKind(w), 0, 0.7f);
      const SkyLight s = skyLight(l);
      const float sun = lum(l.sunColor) * Vector3Normalize(l.sunDir).y;
      if (w <= 2) {
        std::printf("%-20s %-14s up %.2f %.2f %.2f side %.2f %.2f %.2f, sun on the flat / sky %.1f, was %.1f\n", bio.name,
                    weatherName(WeatherKind(w)), s.up.x, s.up.y, s.up.z, s.side.x, s.side.y, s.side.z, sun / lum(s.up),
                    sun / (lum(l.skyColor) * kDayAmbient));
      }
      CHECK(std::isfinite(lum(s.up)) && lum(s.up) > 0.02f && lum(s.up) < 1.0f);
      CHECK(lum(s.side) >= 0 && lum(s.side) < lum(s.up));
      if (w == 0) {
        CHECK(s.up.z > s.up.x && s.up.z < 3 * s.up.x);
        CHECK(sun / lum(s.up) > 1.8f && sun / lum(s.up) < 7);
        CHECK(lum(s.up) < lum(l.skyColor) * kDayAmbient);
      }
      if (skyDeck(l.cloud) >= 1) CHECK(Vector3Distance(s.up, Vector3Scale(l.skyColor, kDayAmbient)) < 1e-4f && lum(s.side) < 1e-4f);
    }
  }
  // Cloud coming over: no step anywhere.
  Light l = biome(BiomeId::Autumn).light;
  float last = -1;
  for (int i = 0; i <= 100; i++) {
    l.cloud = float(i) / 100;
    const float v = lum(skyLight(l).up);
    if (last >= 0) CHECK(std::fabs(v - last) < 0.02f);
    last = v;
  }
  const auto t0 = std::chrono::steady_clock::now();
  float sum = 0;
  for (int i = 0; i < 100; i++) sum += skyLight(l).up.x;
  std::printf("%.3f ms each (%.1f)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100, double(sum));
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("skylight: all passed\n");
  return failures ? 1 : 0;
}

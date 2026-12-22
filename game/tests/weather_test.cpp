// The weather (weather.h): each stage's suits its place, a setting is kept
// where the place can have it, and the light it makes is the right way
// round: a low sun redder and dimmer, overcast with little direct sun,
// rain wet.
#include <cmath>
#include <cstdio>

#include "atmosphere.h"
#include "biome.h"
#include "weather.h"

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

int main() {
  // Every key reads back.
  for (int i = 0; i < kWeatherKinds; i++) {
    WeatherKind w;
    CHECK(weatherFromKey(weatherKey(WeatherKind(i)), &w) && int(w) == i, "key %d", i);
  }
  // Never rain where it doesn't: the canyon, the snow. (The Schoorl dunes
  // are on the North Sea: they get its showers.)
  for (BiomeId b : {BiomeId::Canyon, BiomeId::Winter}) {
    for (unsigned seed = 1; seed < 200; seed++)
      for (int i = 0; i < 4; i++) {
        WeatherKind w = stageWeather(0, b, seed, i);
        CHECK(w != WeatherKind::Showers && w != WeatherKind::AfterRain, "%s rained on (seed %u)", biomeKey(b), seed);
      }
    WeatherKind forced = stageWeather(1 + int(WeatherKind::Showers), b, 1, 0);
    CHECK(forced != WeatherKind::Showers, "%s: showers asked for, kept", biomeKey(b));
  }
  // The clouds: overcast closes the sky lower than a fair day's cumulus; showers tower, darker based, with rain under them.
  {
    const Light base = biome(BiomeId::Moor).light;
    const CloudLook fair = cloudLook(weatherLight(base, BiomeId::Moor, WeatherKind::Fair, 0));
    const CloudLook over = cloudLook(weatherLight(base, BiomeId::Moor, WeatherKind::Overcast, 0));
    const CloudLook rain = cloudLook(weatherLight(base, BiomeId::Moor, WeatherKind::Showers, 0));
    // (A fair day's cumulus are flattened, a kilometre or less deep, since
    // 2026-12-22, so the deck is lower than the towers of a building sky.)
    CHECK(over.cover > fair.cover + 0.25f && over.top < 3000 && over.base < fair.base, "overcast deck");
    CHECK(rain.top > fair.top + 2000 && rain.baseShade < fair.baseShade && rain.rain > 0 && fair.rain == 0, "showers");
    CHECK(rain.cover < over.cover, "showers keep gaps");
    CHECK(fair.sunKeep > 0.99f && fair.sunKeep < 1.01f && over.sunKeep > 1, "sun given back");
  }
  // A setting the place has is kept.
  CHECK(stageWeather(1 + int(WeatherKind::Showers), BiomeId::Moor, 3, 2) == WeatherKind::Showers, "moor showers");
  CHECK(stageWeather(1 + int(WeatherKind::Morning), BiomeId::Dunes, 3, 2) == WeatherKind::Morning, "dunes morning");
  // "As it comes" gives the Autumn woods more than one weather over a ride.
  {
    int seen[kWeatherKinds] = {};
    for (int i = 0; i < 60; i++) seen[int(stageWeather(0, BiomeId::Autumn, 5, i))]++;
    int kinds = 0;
    for (int k : seen) kinds += k > 0;
    CHECK(kinds >= 4, "autumn: %d kinds of weather in 60 stages", kinds);
  }

  // The light.
  for (int bi = 0; bi < kRideBiomes; bi++) {
    const BiomeId b = BiomeId(bi);
    const Light& base = biome(b).light;
    const Light fair = weatherLight(base, b, WeatherKind::Fair, 0);
    CHECK(std::fabs(fair.sunColor.x - base.sunColor.x) < 1e-3f && std::fabs(fair.sunColor.z - base.sunColor.z) < 1e-3f,
          "%s: fair keeps the biome's sun", biomeKey(b));
    CHECK(fair.mist == 0 && fair.rain == 0 && fair.wet == 0 && fair.cloud == 0, "%s: fair is dry and clear", biomeKey(b));
    const Light eve = weatherLight(base, b, WeatherKind::Evening, 0);
    CHECK(eve.sunDir.y < 0.2f && eve.sunDir.y > 0.05f, "%s: evening sun height %.2f", biomeKey(b), eve.sunDir.y);
    CHECK(eve.sunColor.z / eve.sunColor.x < base.sunColor.z / base.sunColor.x * 0.85f, "%s: evening sun redder", biomeKey(b));
    const Light grey = weatherLight(base, b, WeatherKind::Overcast, 0);
    CHECK(grey.sunColor.y < base.sunColor.y * 0.5f, "%s: overcast sun %.2f", biomeKey(b), grey.sunColor.y);
    CHECK(grey.skyColor.y > base.skyColor.y, "%s: overcast shade brighter", biomeKey(b));
    std::printf("%-10s evening sun %.2f %.2f %.2f sky %.2f %.2f %.2f | overcast sun %.2f sky %.2f\n", biomeKey(b), eve.sunColor.x,
                eve.sunColor.y, eve.sunColor.z, eve.skyColor.x, eve.skyColor.y, eve.skyColor.z, grey.sunColor.y,
                grey.skyColor.y);
  }
  const Light morning = weatherLight(biome(BiomeId::Autumn).light, BiomeId::Autumn, WeatherKind::Morning, 100);
  CHECK(morning.mist > 0.005f && morning.mistFloor > 100, "autumn morning mist %.4f at %.0f", morning.mist, morning.mistFloor);
  CHECK(weatherLight(biome(BiomeId::Canyon).light, BiomeId::Canyon, WeatherKind::Morning, 0).mist == 0, "no mist in the canyon");
  const Light rain = weatherLight(biome(BiomeId::Moor).light, BiomeId::Moor, WeatherKind::Showers, 0);
  CHECK(rain.rain > 0 && rain.wet >= 1, "showers wet");

  if (failures) std::printf("%d failures\n", failures);
  else std::printf("weather: all passed\n");
  return failures ? 1 : 0;
}

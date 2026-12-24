// The weather (weather.h): each stage's suits its place, a setting is kept
// where the place can have it, and the light it makes is the right way
// round: a low sun redder and dimmer, overcast with little direct sun,
// rain wet.
#include <cmath>
#include <cstdio>

#include "atmosphere.h"
#include "biome.h"
#include "lighting.h"
#include "weather.h"
#include "wind.h"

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

  // Along a stage: a mist burning off under a climbing sun, the evening's
  // sun going down, a shower coming and passing, and nothing in steps.
  {
    const Light& ab = biome(BiomeId::Autumn).light;
    auto at = [&](WeatherKind w, float t) { return weatherLight(ab, BiomeId::Autumn, w, 100, 0.5f, t); };
    CHECK(at(WeatherKind::Morning, 1).mist < 0.15f * at(WeatherKind::Morning, 0).mist, "the mist burns off");
    CHECK(at(WeatherKind::Morning, 1).sunDir.y > at(WeatherKind::Morning, 0).sunDir.y + 0.15f, "the morning sun climbs");
    CHECK(at(WeatherKind::Evening, 1).sunDir.y < at(WeatherKind::Evening, 0).sunDir.y - 0.1f && at(WeatherKind::Evening, 1).sunDir.y > 0.05f, "the evening's goes down");
    CHECK(at(WeatherKind::Showers, 0).rain == 0 && at(WeatherKind::Showers, 0.45f).rain > 0.7f && at(WeatherKind::Showers, 1).rain == 0, "a shower passes");
    for (int w = 0; w < kWeatherKinds; w++)  // the sound's rain is the light's
      for (float a : {0.0f, 0.3f, 0.45f, 0.55f, 1.0f}) {
        const Light l = at(WeatherKind(w), a);
        const RainNow r = weatherRain(WeatherKind(w), a);
        CHECK(r.rain == l.rain && r.wet == l.wet, "%s's rain at %.2f", weatherKey(WeatherKind(w)), double(a));
      }
    CHECK(at(WeatherKind::Showers, 0).wet < 0.2f && at(WeatherKind::Showers, 1).wet > 0.7f, "and leaves it wet");
    CHECK(at(WeatherKind::Showers, 1).sunColor.x > 2 * at(WeatherKind::Showers, 0.45f).sunColor.x, "with the sun out after");
    const Light f0 = at(WeatherKind::Fair, 0), f1 = at(WeatherKind::Fair, 1);
    CHECK(Vector3Distance(f0.sunDir, f1.sunDir) < 1e-5f && f0.cloud == f1.cloud, "a fair day stays put (the benchmarks)");
    for (int w = 0; w < kWeatherKinds; w++)
      for (int i = 0; i < 1000; i++) {
        const Light a = at(WeatherKind(w), i / 1000.0f), b = at(WeatherKind(w), (i + 1) / 1000.0f);
        const bool smooth = Vector3Distance(a.sunDir, b.sunDir) < 0.001f && Vector3Distance(a.sunColor, b.sunColor) < 0.02f &&
                            std::fabs(a.cloud - b.cloud) < 0.01f && std::fabs(a.wet - b.wet) < 0.015f &&
                            std::fabs(a.rain - b.rain) < 0.012f && std::fabs(a.mist - b.mist) < 5e-5f &&
                            Vector3Distance(a.skyColor, b.skyColor) < 0.01f;
        CHECK(smooth, "%s steps at %.3f", weatherKey(WeatherKind(w)), i / 1000.0);
      }
  }

  // A shower that arrives: dry, then rain, then dry again, with nothing in
  // steps; and the sun where a rainbow can be: behind the rider, low, with
  // the rain in front of them at one end of the ride or the other.
  {
    const Light& mb = biome(BiomeId::Moor).light;
    for (unsigned seed = 1; seed <= 40; seed++) {
      const float ahead = float(seed) * 0.37f;
      const bool meets = (seed & 1) != 0;
      const Front fr = stageFront(ahead, meets, seed, false);
      const float sunSide = std::cos(fr.sun - ahead), way = std::cos(fr.toward - ahead);
      CHECK(sunSide < -0.9f, "seed %u: the sun behind the rider (%.2f)", seed, double(sunSide));
      CHECK(std::fabs(way) > 0.85f, "seed %u: the front along the trail (%.2f)", seed, double(way));
      CHECK((way < 0) == meets, "seed %u: meets the rider, or comes from behind", seed);
      auto at = [&](WeatherKind w, float t) { return weatherLight(mb, BiomeId::Moor, w, 100, ahead, t, &fr); };
      const Light a = at(WeatherKind::Showers, 0), m = at(WeatherKind::Showers, 0.4f), z = at(WeatherKind::Showers, 1);
      CHECK(a.rain == 0 && a.wet < 0.15f && a.frontLead < -3000, "it starts dry, the shower kilometres off");
      CHECK(m.rain > 0.99f * kShowerRain && m.cloud > 0.9f, "then it rains");
      CHECK(z.rain == 0 && z.wet > 0.5f && z.frontLead > z.frontDepth + 3000, "and goes off, leaving it wet");
      CHECK(a.sunDir.y > 0.1f && a.sunDir.y < std::sin(42 * DEG2RAD), "the sun low enough for a bow");
      const Light wet = at(WeatherKind::AfterRain, 0);
      CHECK(wet.rain < 0.01f && wet.frontLead > wet.frontDepth && wet.wet > 0.7f, "after the rain: just gone over");
      if (seed > 4) continue;
      for (WeatherKind w : {WeatherKind::Showers, WeatherKind::AfterRain})
        for (int i = 0; i < 1000; i++) {
          const Light p = at(w, i / 1000.0f), q = at(w, (i + 1) / 1000.0f);
          const RainNow r = weatherRain(w, i / 1000.0f, true);
          CHECK(r.rain == p.rain && r.wet == p.wet, "the sound's rain at %.3f", i / 1000.0);
          CHECK(p.sunDir.x == q.sunDir.x && p.frontX == q.frontX, "the sun and the way it travels hold still");
          CHECK(Vector3Distance(p.sunColor, q.sunColor) < 0.03f && std::fabs(p.cloud - q.cloud) < 0.015f &&
                    std::fabs(p.wet - q.wet) < 0.015f && std::fabs(p.rain - q.rain) < 0.012f && std::fabs(p.mist - q.mist) < 5e-5f &&
                    Vector3Distance(p.skyColor, q.skyColor) < 0.015f,
                "%s steps at %.3f", weatherKey(w), i / 1000.0);
        }
    }
    // The other weathers have none; nor does a shower held still.
    const Front fr = stageFront(0, true, 1, false);
    CHECK(weatherLight(mb, BiomeId::Moor, WeatherKind::Fair, 0, 0, 0.3f, &fr).frontDepth == 0, "no front on a fair day");
    CHECK(weatherLight(mb, BiomeId::Moor, WeatherKind::Showers, 0, 0, NAN, &fr).frontDepth == 0, "none held still");
    // A real place's comes from the west, with the sun in the south.
    for (float ahead : {0.0f, 1.0f, 2.5f, 4.0f}) {
      const Front real = stageFront(ahead, false, 7, true);
      CHECK(std::cos(real.toward) > 0.7f && std::sin(real.sun) > 0, "west wind, southern sun");
    }
    // Its wind: a hush, the gust front ahead of the rain, then easing off after.
    {
      Course c;
      c.biome = BiomeId::Moor;
      auto blows = [&](float lead) { return windFor(c, WeatherKind::Showers, 0.3f + lead / 20000); };
      CHECK(blows(-2500).speed < 0.7f * blows(-6000).speed, "a hush before it");
      CHECK(blows(-1000).speed > 2.5f * blows(-2500).speed && blows(-1000).gust > 0.7f, "its gust front");
      CHECK(blows(2500).speed > blows(9000).speed && blows(2500).speed < blows(-1000).speed, "steadier in the rain, easing after");
      for (int i = 0; i < 1000; i++)
        CHECK(std::fabs(windFor(c, WeatherKind::Showers, i / 1000.0f).speed - windFor(c, WeatherKind::Showers, (i + 1) / 1000.0f).speed) < 0.5f, "no jumps");
    }
    const CloudLook in = frontStormLook();
    Light l;
    l.frontClear = 0.12f, l.cloud = 0.95f, l.rain = 0.75f;
    const CloudLook out = frontClearLook(l);
    CHECK(in.rain > 0 && out.rain == 0 && in.cover > out.cover + 0.2f && in.base < out.base && in.top > out.top, "the storm's cloud and the sky's");
  }

  if (failures) std::printf("%d failures\n", failures);
  else std::printf("weather: all passed\n");
  return failures ? 1 : 0;
}

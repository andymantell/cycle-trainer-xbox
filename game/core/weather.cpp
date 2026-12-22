#include "weather.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "atmosphere.h"

namespace {

const char* const kNames[kWeatherKinds] = {"Fair", "Misty morning", "Golden evening", "Overcast", "Showers", "After the rain"};
const char* const kKeys[kWeatherKinds] = {"fair", "morning", "evening", "overcast", "rain", "wet"};

// How likely each weather is, by biome (BiomeId's order), in WeatherKind's
// order: fair, misty morning, golden evening, overcast, showers, after the
// rain. From what each kind of place is like to ride through: British woods
// and moors as often damp and misty as not, the desert and the snow never
// rained on, Provence and Tuscany mostly sunny with their valley fogs at
// dawn, the rainforest wet more often than dry.
const float kWeights[][kWeatherKinds] = {
    {4, 3, 2, 1, 1, 1},          // Alpine
    {2, 4, 2, 2, 2, 2},          // Autumn woods
    {5, 3, 3, 0.5f, 0, 0},       // Red rock canyon
    {3, 2, 2, 3, 0, 0},          // Winter (snow lies: no rain)
    {3, 2, 2, 2, 2, 2},          // Seaside coast
    {4, 3, 4, 1, 0.5f, 0.5f},    // Tuscany
    {2, 3, 1, 3, 3, 2},          // Moor
    {3, 3, 2, 2, 2, 1},          // Dunes (Schoorl: the North Sea's weather, showers and all)
    {3, 3, 2, 2, 2, 1},          // Volcano (Rotorua)
    {1, 4, 1, 1, 3, 3},          // Rainforest
    {3, 3, 4, 0.5f, 0.5f, 0.5f}, // Savanna
    {2, 3, 1, 3, 2, 2},          // Fjord
    {5, 2, 4, 0.5f, 0.5f, 0.5f}, // Provence
    {3, 2, 2, 1, 1, 1},          // Sakura
    {3, 2, 2, 2, 2, 2},          // Coast path
    {3, 3, 2, 1, 2, 2},          // Spring woods
    {1, 0, 0, 0, 0, 0},          // Neon city (night: its own light)
};
static_assert(sizeof kWeights / sizeof kWeights[0] == size_t(BiomeId::Neon) + 1, "a row per biome");

// How readily mist lies in the low ground of a morning (0: none: the
// desert's dawn is clear, with only a haze).
float mistiness(BiomeId b) {
  switch (b) {
    case BiomeId::Canyon:
    case BiomeId::Neon: return 0;
    case BiomeId::Savanna: return 0.3f;
    case BiomeId::Provence: return 0.6f;
    case BiomeId::Winter:
    case BiomeId::Volcano: return 0.8f;  // (Rotorua: mist on the lakes, steam in it)
    case BiomeId::Coast:
    case BiomeId::Sakura: return 0.9f;
    case BiomeId::Autumn:
    case BiomeId::Moor:
    case BiomeId::Fjord: return 1.2f;
    case BiomeId::Rainforest: return 1.3f;
    default: return 1;
  }
}

float lum(Vector3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// A direction at a bearing (radians, atan2(z, x)) and a height above the horizon (degrees).
Vector3 sunAt(float bearing, float heightDeg) {
  const float e = heightDeg * DEG2RAD;
  return {std::cos(bearing) * std::cos(e), std::sin(e), std::sin(bearing) * std::cos(e)};
}

uint32_t mix(uint32_t h) {
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

}  // namespace

const char* weatherSettingName(int setting) {
  if (setting <= 0 || setting > kWeatherKinds) return "As it comes";
  return kNames[setting - 1];
}
const char* weatherName(WeatherKind w) { return kNames[std::clamp(int(w), 0, kWeatherKinds - 1)]; }
const char* weatherKey(WeatherKind w) { return kKeys[std::clamp(int(w), 0, kWeatherKinds - 1)]; }
bool weatherFromKey(const char* key, WeatherKind* out) {
  for (int i = 0; i < kWeatherKinds; i++)
    if (std::strcmp(key, kKeys[i]) == 0) return *out = WeatherKind(i), true;
  return false;
}

float weatherWeight(BiomeId b, WeatherKind w) {
  return kWeights[std::clamp(int(b), 0, int(BiomeId::Neon))][std::clamp(int(w), 0, kWeatherKinds - 1)];
}

WeatherKind stageWeather(int setting, BiomeId b, unsigned rideSeed, int index) {
  if (setting >= 1 && setting <= kWeatherKinds) {
    WeatherKind w = WeatherKind(setting - 1);
    // Where the place never has it, the nearest it does.
    if (weatherWeight(b, w) <= 0 && w == WeatherKind::Showers) w = WeatherKind::Overcast;
    if (weatherWeight(b, w) <= 0) w = WeatherKind::Fair;
    return w;
  }
  float total = 0;
  for (int i = 0; i < kWeatherKinds; i++) total += weatherWeight(b, WeatherKind(i));
  const uint32_t h = mix(rideSeed * 2654435761u ^ mix(uint32_t(index) * 40503u + 977u));
  float r = float(h >> 8) / float(1u << 24) * total;
  for (int i = 0; i < kWeatherKinds; i++) {
    r -= weatherWeight(b, WeatherKind(i));
    if (r < 0) return WeatherKind(i);
  }
  return WeatherKind::Fair;
}

Light weatherLight(const Light& base, BiomeId b, WeatherKind w, float groundY, float ahead) {
  Light l = base;
  if (base.glow > 0) return l;  // night: the city's own light
  const Vector3 sun0 = Vector3Normalize(base.sunDir);
  l.skyFrom = sun0;
  const float bearing = std::atan2(sun0.z, sun0.x);
  const float height0 = std::asin(std::clamp(sun0.y, -1.0f, 1.0f)) * RAD2DEG;
  float height = height0, turn = 0;
  const float misty = mistiness(b);
  switch (w) {
    case WeatherKind::Fair: break;
    case WeatherKind::Morning:
      // Low in the east, a little round from the fair day's: long shadows,
      // cool shade, dew on the ground and mist in the hollows.
      height = 16, turn = 25;  // (high enough to reach down through the tall woods)
      l.cloud = 0.1f;
      l.wet = 0.25f;
      // (Thin enough to ride in: about half a kilometre seen through it at
      // its floor, the far valley filled. Xbox shot 0.1.454.12 at 0.011
      // hid the trees 20 m off.)
      l.mist = 0.0045f * misty;
      l.mistDepth = 18;
      l.mistFloor = groundY + 6;
      l.haze *= 1.15f + 0.35f * (1 - std::min(misty, 1.0f));  // (the desert's: a dawn haze instead)
      break;
    case WeatherKind::Evening:
      // Low, round to the side and ahead: warm light raking across, long
      // shadows, the sky glowing towards it, the shade blue. (Round behind
      // the camera, 0.1.454.12, it lit the canyon flat and the sunset
      // colour was out of sight.)
      height = 9, turn = -70;
      l.cloud = 0.2f;
      l.haze *= 1.2f;
      break;
    case WeatherKind::Overcast:
      l.cloud = 0.88f;
      l.wet = 0.08f;
      l.haze *= 1.6f;
      break;
    case WeatherKind::Showers:
      height = std::min(height0, 30.0f);
      l.cloud = 0.95f;
      l.rain = 0.75f;
      l.wet = 1;
      l.haze *= 2.0f;  // (2.4 washed the far hills out under the volumetric clouds, Andy 2026-12-09)
      // A low veil of it on the hills.
      l.mist = 0.003f * std::max(misty, 0.5f);
      l.mistDepth = 60;
      l.mistFloor = groundY + 30;
      break;
    case WeatherKind::AfterRain:
      // The shower passed: broken cloud, the sun out on wet ground and
      // puddles, the air washed clear.
      height = std::min(height0, 28.0f), turn = -20;
      l.cloud = 0.45f;
      l.wet = 0.85f;
      l.haze *= 0.85f;
      l.mist = 0.002f * misty;  // (steam off the warm ground)
      l.mistDepth = 15;
      l.mistFloor = groundY + 5;
      break;
  }
  // A low sun ahead along the trail, to one side: riding into it, the
  // light comes through the trees towards the rider (the shafts) and the
  // sky glows ahead. (Xbox shots 0.1.454.21: from the biome's own bearing
  // it was often behind the camera in the woods, and the light flat.)
  float from = bearing;
  if (!std::isnan(ahead) && (w == WeatherKind::Morning || w == WeatherKind::Evening))
    from = ahead, turn = w == WeatherKind::Morning ? 28.0f : -32.0f;
  const Vector3 sun = height == height0 && turn == 0 && from == bearing ? sun0 : sunAt(from + turn * DEG2RAD, height);
  l.sunDir = sun;
  // The sun through more air when low: dimmer and redder, by the same
  // atmosphere as the sky's, against what it was for the biome's colours.
  const Vector3 t0 = atmosphere::sunlight(sun0), t = atmosphere::sunlight(sun);
  Vector3 ratio{t.x / std::max(t0.x, 1e-4f), t.y / std::max(t0.y, 1e-4f), t.z / std::max(t0.z, 1e-4f)};
  l.sunColor = Vector3Multiply(base.sunColor, ratio);
  // The sky's light into the shade, by its brightness overhead (dimmer as
  // the sun goes down, but more slowly than the sun's own); the ground's
  // bounce half that and half the sunlight that falls on it.
  const Vector3 up{0, 1, 0};
  const float sky = lum(atmosphere::skyRadiance(up, sun, 16)) / std::max(lum(atmosphere::skyRadiance(up, sun0, 16)), 1e-6f);
  const float onGround = lum(ratio) * std::max(sun.y, 0.02f) / std::max(sun0.y, 0.02f);
  l.skyColor = Vector3Scale(base.skyColor, std::clamp(sky, 0.2f, 1.5f));
  l.groundColor = Vector3Scale(base.groundColor, std::clamp(0.5f * sky + 0.5f * onGround, 0.15f, 1.5f));
  // Cloud: the direct sun cut (the shader's drifting cloud shadows take
  // the rest), the sky's light greyer and, as the cloud spreads the
  // sunlight round, brighter in the shade.
  if (l.cloud > 0) {
    const float c = l.cloud;
    l.sunColor = Vector3Scale(l.sunColor, 1 - 0.85f * c * c);
    const float sl = lum(l.skyColor), gl = lum(l.groundColor);
    const Vector3 grey{1.0f, 1.02f, 1.06f};
    l.skyColor = Vector3Scale(Vector3Lerp(l.skyColor, Vector3Scale(grey, sl), c * 0.8f), 1 + 0.9f * c);
    l.groundColor = Vector3Scale(Vector3Lerp(l.groundColor, Vector3Scale(grey, gl), c * 0.5f), 1 + 0.4f * c);
  }
  if (l.rain > 0) {
    // Under rain cloud the whole day is darker (the exposure makes up
    // some), and bluer.
    l.skyColor = Vector3Multiply(l.skyColor, {0.8f, 0.83f, 0.9f});
  }
  return l;
}

CloudLook cloudLook(const Light& l) {
  CloudLook k;
  const float c = std::clamp(l.cloud, 0.0f, 1.0f), r = std::clamp(l.rain, 0.0f, 1.0f);
  // Fair 0.55, morning ~0.59, evening ~0.63, after rain ~0.73, overcast ~0.9.
  k.cover = 0.55f + 0.4f * c;
  k.base = 1100 - 400 * c;
  // Tall cumulus on fair days; flattening into a deck as it closes over.
  const float deck = std::clamp((c - 0.5f) / 0.4f, 0.0f, 1.0f);
  // (A fair day's cumulus are humilis and mediocris, flattened, wider than
  // tall, a few hundred metres to a kilometre deep, not 2.5 km towers:
  // WMO International Cloud Atlas; reference photos 2026-12-22. They build
  // taller as the sky fills.)
  const float build = std::clamp((c - 0.25f) / 0.35f, 0.0f, 1.0f);
  k.top = 2000 + 1600 * build * build * (3 - 2 * build) - 1300 * deck * deck * (3 - 2 * deck);
  k.sigma = 0.05f;
  // The sky's light into the bases; a closed deck lets more through,
  // spread (overcast is grey, not black: reference photos).
  k.baseShade = 0.45f - 0.15f * c + 0.4f * deck;
  if (r > 0) {
    // Showers: towers 7 km tall with dark, low bases, denser, rain falling
    // from them; a few gaps where the sun gets in (reference photos:
    // project files clouds-ref/).
    k.cover = std::min(k.cover, 0.89f);
    k.base = 650;
    k.top = 3600 + 4000 * r;
    k.sigma = 0.05f + 0.04f * r;
    k.baseShade = 0.3f - 0.24f * r;
    k.rain = r;
  }
  // The weather dims the sun on the land by 1 - 0.85 c^2 (weatherLight):
  // above the cloud it is brighter than that, but a grey day's clouds
  // should still look grey, so give back only part.
  k.sunKeep = (1 - 0.55f * c * c) / std::max(1 - 0.85f * c * c, 0.05f);
  // (Rain cloud stands in its own shadow: darker still.)
  k.sunKeep *= 1 - 0.5f * r;
  return k;
}

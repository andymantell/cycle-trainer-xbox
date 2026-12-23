#include "weather.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "atmosphere.h"
#include "lighting.h"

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

namespace {

// A moment's weather: what weatherLight sets from it.
struct Moment {
  float height = 0, turn = 0;  // the sun's height (degrees), and its bearing from the biome's (or the trail's)
  float cloud = 0, wet = 0, rain = 0, haze = 1;
  float mist = 0, mistDepth = 25, mistRise = 0;  // thickness at its floor, metres it thins over, the floor above the low ground
};
Moment mix(const Moment& a, const Moment& b, float t) {
  auto m = [t](float x, float y) { return x + (y - x) * t; };
  return {m(a.height, b.height), m(a.turn, b.turn), m(a.cloud, b.cloud), m(a.wet, b.wet), m(a.rain, b.rain), m(a.haze, b.haze),
          m(a.mist, b.mist), m(a.mistDepth, b.mistDepth), m(a.mistRise, b.mistRise)};
}
float ramp(float from, float to, float x) {
  const float t = std::clamp((x - from) / (to - from), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

// Each weather as it is at one moment (its most typical).
Moment moment(WeatherKind w, float height0, float misty) {
  Moment m;
  m.height = height0;
  switch (w) {
    case WeatherKind::Fair: break;
    case WeatherKind::Morning:
      // Low in the east, a little round from the fair day's: long shadows,
      // cool shade, dew on the ground and mist in the hollows.
      m.height = 16, m.turn = 25;  // (high enough to reach down through the tall woods)
      m.cloud = 0.1f;
      m.wet = 0.25f;
      // (Thin enough to ride in: about half a kilometre seen through it at
      // its floor, the far valley filled. Xbox shot 0.1.454.12 at 0.011
      // hid the trees 20 m off.)
      m.mist = 0.0045f * misty;
      m.mistDepth = 18;
      m.mistRise = 6;
      m.haze = 1.15f + 0.35f * (1 - std::min(misty, 1.0f));  // (the desert's: a dawn haze instead)
      break;
    case WeatherKind::Evening:
      // Low, round to the side and ahead: warm light raking across, long
      // shadows, the sky glowing towards it, the shade blue. (Round behind
      // the camera, 0.1.454.12, it lit the canyon flat and the sunset
      // colour was out of sight.)
      m.height = 9, m.turn = -70;
      m.cloud = 0.2f;
      m.haze = 1.2f;
      break;
    case WeatherKind::Overcast:
      m.cloud = 0.88f;
      m.wet = 0.08f;
      m.haze = 1.6f;
      break;
    case WeatherKind::Showers:
      m.height = std::min(height0, 30.0f);
      m.cloud = 0.95f;
      m.rain = kShowerRain;
      m.wet = 1;
      m.haze = 2.0f;  // (2.4 washed the far hills out under the volumetric clouds, Andy 2026-12-09)
      // A low veil of it on the hills.
      m.mist = 0.003f * std::max(misty, 0.5f);
      m.mistDepth = 60;
      m.mistRise = 30;
      break;
    case WeatherKind::AfterRain:
      // The shower passed: broken cloud, the sun out on wet ground and
      // puddles, the air washed clear.
      m.height = std::min(height0, 28.0f), m.turn = -20;
      m.cloud = 0.45f;
      m.wet = 0.85f;
      m.haze = 0.85f;
      m.mist = 0.002f * misty;  // (steam off the warm ground)
      m.mistDepth = 15;
      m.mistRise = 5;
      break;
  }
  return m;
}

// And as it goes along a stage (along 0 its start .. 1 its finish), for a
// ride of half an hour or so seen a little sped up: a mist burning off as
// the sun climbs, the sun going down, a shower coming over and passing.
Moment momentAlong(WeatherKind w, float height0, float misty, float along) {
  Moment m = moment(w, height0, misty);
  switch (w) {
    case WeatherKind::Fair: break;  // (as it is: the benchmarks ride in it)
    case WeatherKind::Morning: {
      Moment first = m, last = m;
      first.height = 12, first.mist *= 1.2f, first.mistRise = 9, first.wet = 0.3f;
      last.height = std::max(16.0f, std::min(height0, 30.0f)), last.turn = 34;
      last.mist *= 0.08f, last.mistDepth = 10, last.mistRise = 0;
      last.wet = 0.08f, last.cloud = 0.03f, last.haze = 1.05f;
      m = mix(first, last, along);
      // (The mist goes from the middle of it on, not evenly.)
      m.mist = first.mist + (last.mist - first.mist) * ramp(0.2f, 0.85f, along);
      break;
    }
    case WeatherKind::Evening: {
      Moment first = m, last = m;
      first.height = 14, first.cloud = 0.12f, first.haze = 1.1f;
      last.height = 5, last.cloud = 0.25f, last.haze = 1.3f;
      m = mix(first, last, along);
      break;
    }
    case WeatherKind::Overcast: {
      // A long thin patch two thirds of the way on: the sun nearly through.
      Moment thin = m;
      thin.cloud = 0.62f, thin.haze = 1.35f;
      m = mix(m, thin, ramp(0.5f, 0.68f, along) * (1 - ramp(0.8f, 0.97f, along)));
      break;
    }
    case WeatherKind::Showers: {
      // Dark ahead and still dry; the rain; then the back of it, and the
      // sun out on the wet.
      Moment after = moment(WeatherKind::AfterRain, height0, misty);
      m.height = after.height, m.turn = after.turn;  // (one sun all through: it mustn't swing round as the cloud parts)
      Moment before = m;
      before.cloud = 0.72f, before.rain = 0, before.wet = 0.1f, before.haze = 1.3f, before.mist *= 0.3f;
      m = mix(before, m, ramp(0.1f, 0.3f, along));
      m.rain = kShowerRain * ramp(0.16f, 0.32f, along) * (1 - ramp(0.48f, 0.58f, along));
      m.wet = 0.1f + 0.9f * ramp(0.18f, 0.36f, along);
      const float rain = m.rain;
      m = mix(m, after, ramp(0.5f, 0.74f, along));
      m.rain = rain;
      break;
    }
    case WeatherKind::AfterRain: {
      // Clearing and drying.
      Moment first = m, last = m;
      first.cloud = 0.55f, first.wet = 0.95f;
      last.cloud = 0.15f, last.wet = 0.4f, last.mist *= 0.3f;
      m = mix(first, last, along);
      break;
    }
  }
  return m;
}

// With a front (weather.h Front). The band passes at a steady rate: some
// 20 km of sky over a stage, a few times faster than a real shower's
// 10 m/s, as the rest of the weather is.
constexpr float kFrontRun = 20000;    // metres it travels over the stage
constexpr float kFrontArrives = 0.3f;  // where along the stage its leading edge reaches the rider
constexpr float kFrontEdge = 1200;    // half the width its edges go over in (cloud_shape.hlsli's)
constexpr float kFrontCloud = 0.95f;
constexpr float kFrontClearCloud = 0.12f;
constexpr float kFrontSun = 20;  // the sun's height, degrees: under 42 or the bow is below the horizon; at 20 its top stands 22 up

Moment frontMoment(WeatherKind w, float misty, float along) {
  // How far into the band the rider is (cloud_shape.hlsli cloudStormAt).
  const float lead = frontLead(w, along);
  const float in = ramp(-kFrontEdge, kFrontEdge, lead) * (1 - ramp(kFrontDepth - kFrontEdge, kFrontDepth + kFrontEdge, lead));
  Moment m;
  m.height = kFrontSun;
  m.cloud = kFrontClearCloud + (kFrontCloud - kFrontClearCloud) * in;
  m.rain = kShowerRain * in;
  // Dry till it comes, soaked by the middle of it, then drying slowly.
  const float gone = std::max(lead - kFrontDepth, 0.0f);
  m.wet = 0.1f + 0.9f * ramp(-0.4f * kFrontEdge, 0.7f * kFrontDepth, lead);
  m.wet *= 1 - 0.35f * std::min(gone / 10000, 1.0f);
  // The air thick in the rain (most of it the shafts': cloudShafts), and
  // washed clear after.
  m.haze = 1.1f + (0.9f - 1.1f) * ramp(0, kFrontDepth, lead) + 0.3f * in;
  m.mist = 0.0015f * std::max(misty, 0.5f) * in;
  m.mistDepth = 60, m.mistRise = 30;
  return m;
}

}  // namespace

bool weatherHasFront(WeatherKind w) { return w == WeatherKind::Showers || w == WeatherKind::AfterRain; }

float frontLead(WeatherKind w, float along) {
  // (After the rain: the stage starts with the shower's back edge just gone over.)
  if (w == WeatherKind::AfterRain) return kFrontDepth + 1.3f * kFrontEdge + along * 0.5f * kFrontRun;
  return (along - kFrontArrives) * kFrontRun;
}

FrontStretch frontBefore(WeatherKind w) { return w == WeatherKind::AfterRain ? FrontStretch{0, 0} : FrontStretch{0.05f, kFrontArrives - 0.03f}; }
FrontStretch frontAfter(WeatherKind w) {
  if (w == WeatherKind::AfterRain) return {0, 0.3f};
  const float gone = kFrontArrives + kFrontDepth / kFrontRun;
  return {gone + 0.02f, gone + 0.25f};
}

Front stageFront(float ahead, bool meets, unsigned seed, bool surveyed) {
  Front f;
  if (std::isnan(ahead)) ahead = 0;
  // A little off the trail's line, to either side, so it isn't seen square on.
  const float side = (mix(seed ^ 0x9e3779b9u) & 1) ? 1.0f : -1.0f;
  if (surveyed) {
    // Its own compass (x east, z south): from the south-west, the sun
    // south of east of a morning, south of west of an evening.
    f.toward = std::atan2(-0.5f, 0.87f);
    f.sun = std::cos(ahead) < 0 ? std::atan2(0.35f, 0.94f) : std::atan2(0.35f, -0.94f);
    return f;
  }
  f.toward = ahead + side * 25 * DEG2RAD + (meets ? PI : 0);
  f.sun = ahead + PI + side * 14 * DEG2RAD;
  return f;
}

RainNow weatherRain(WeatherKind w, float along, bool front) {
  if (front && !std::isnan(along) && weatherHasFront(w)) {
    const Moment m = frontMoment(w, 1, std::clamp(along, 0.0f, 1.0f));
    return {m.rain, m.wet};
  }
  // (The sun's height and the mist don't come into it.)
  const Moment m = std::isnan(along) ? moment(w, 40, 1) : momentAlong(w, 40, 1, std::clamp(along, 0.0f, 1.0f));
  return {m.rain, m.wet};
}

Light weatherLight(const Light& base, BiomeId b, WeatherKind w, float groundY, float ahead, float along,
                   const Front* front) {
  Light l = base;
  if (base.glow > 0) return l;  // night: the city's own light
  const Vector3 sun0 = Vector3Normalize(base.sunDir);
  l.skyFrom = sun0;
  const float bearing = std::atan2(sun0.z, sun0.x);
  const float height0 = std::asin(std::clamp(sun0.y, -1.0f, 1.0f)) * RAD2DEG;
  const float misty = mistiness(b);
  if (std::isnan(along) || !weatherHasFront(w)) front = nullptr;
  const Moment m = front              ? frontMoment(w, misty, std::clamp(along, 0.0f, 1.0f))
                   : std::isnan(along) ? moment(w, height0, misty)
                                       : momentAlong(w, height0, misty, std::clamp(along, 0.0f, 1.0f));
  const float height = m.height;
  float turn = m.turn;
  l.cloud = m.cloud, l.wet = m.wet, l.rain = m.rain;
  l.haze *= m.haze;
  l.mist = m.mist;
  if (m.mist > 0) l.mistDepth = m.mistDepth, l.mistFloor = groundY + m.mistRise;
  // A low sun ahead along the trail, to one side: riding into it, the
  // light comes through the trees towards the rider (the shafts) and the
  // sky glows ahead. (Xbox shots 0.1.454.21: from the biome's own bearing
  // it was often behind the camera in the woods, and the light flat.)
  float from = bearing;
  if (!std::isnan(ahead) && (w == WeatherKind::Morning || w == WeatherKind::Evening))
    from = ahead, turn = w == WeatherKind::Morning ? turn + 3 : -32.0f;  // (28 degrees at a morning's most typical)
  if (front) {
    from = front->sun, turn = 0;
    l.frontX = std::cos(front->toward), l.frontZ = std::sin(front->toward);
    l.frontLead = frontLead(w, std::clamp(along, 0.0f, 1.0f)), l.frontDepth = kFrontDepth;
    l.frontClear = kFrontClearCloud;
  }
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
    const float r = std::min(l.rain / kShowerRain, 1.0f);
    l.skyColor = Vector3Multiply(l.skyColor, Vector3Lerp({1, 1, 1}, {0.8f, 0.83f, 0.9f}, r));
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

CloudLook frontClearLook(const Light& l) {
  Light clear = l;
  clear.cloud = l.frontClear, clear.rain = 0;
  return cloudLook(clear);
}
CloudLook frontStormLook() {
  Light storm;
  storm.cloud = kFrontCloud, storm.rain = kShowerRain;
  CloudLook k = cloudLook(storm);
  // (Seen from outside, towers 5 km tall stand over the hills; the shower
  // that fills the whole sky, above, needed 6.6 to look heavy from under it.)
  k.top = 5200;
  k.cover = 0.94f;  // (and one mass of cloud: the gaps are round it)
  return k;
}

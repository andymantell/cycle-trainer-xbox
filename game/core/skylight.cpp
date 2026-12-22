#include "skylight.h"

#include <algorithm>
#include <cmath>

#include "atmosphere.h"
#include "lighting.h"

namespace {
float lum(Vector3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
}  // namespace

float skyDeck(float cloud) {
  const float t = std::clamp((cloud - 0.4f) / 0.45f, 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

SkyLight skyLight(const Light& l) {
  const Vector3 sun = Vector3Normalize(l.sunDir);
  const Vector3 tuned = Vector3Length(l.skyFrom) > 0.5f ? Vector3Normalize(l.skyFrom) : sun;
  const Vector3 scale =
      atmosphere::skyScale(tuned, {tone::untone(l.skyHorizon.r), tone::untone(l.skyHorizon.g), tone::untone(l.skyHorizon.b)});
  const float cloud = std::clamp(l.cloud, 0.0f, 1.0f);
  // The mean radiance and its first moments over the sphere (nothing from
  // below the horizon: that's the ground's bounce). In the sun's frame: y
  // up, x along its bearing; one half of the sky, the other its mirror.
  const float flat = std::sqrt(std::max(sun.x * sun.x + sun.z * sun.z, 1e-8f));
  const Vector3 s{flat, sun.y, 0};
  const int kRows = 8, kCols = 10;
  Vector3 mean{0, 0, 0}, my{0, 0, 0}, mx{0, 0, 0};
  for (int i = 0; i < kRows; i++) {
    const float y = (float(i) + 0.5f) / kRows, r = std::sqrt(1 - y * y);
    for (int j = 0; j < kCols; j++) {
      const float a = (float(j) + 0.5f) / kCols * PI;
      const Vector3 d{r * std::cos(a), y, r * std::sin(a)};
      const Vector3 c = Vector3Multiply(atmosphere::skyRadiance(d, s, 10), scale);
      mean = Vector3Add(mean, c);
      my = Vector3Add(my, Vector3Scale(c, d.y));
      mx = Vector3Add(mx, Vector3Scale(c, d.x));
    }
  }
  const float w = 0.5f / float(kRows * kCols);  // (half the sphere is sky)
  mean = Vector3Scale(mean, w), my = Vector3Scale(my, 2 * w), mx = Vector3Scale(mx, 2 * w);
  Vector3 up = Vector3Add(mean, my), side = mx;
  // Under cloud its blue goes grey, as sky_ps greys it.
  auto greyed = [&](Vector3 c) {
    const float g = lum(c) * (1 - 0.3f * cloud);
    return Vector3Lerp(c, {g * 0.93f, g * 0.97f, g}, cloud * 0.85f);
  };
  up = greyed(up), side = greyed(side);
  // The cumulus: about a third of a fair day's sky, white with the sun on
  // it (its sides when that is low), brighter than the blue between.
  const float cover = std::clamp(0.3f + 0.6f * cloud, 0.0f, 1.0f);
  const Vector3 puff = Vector3Add(Vector3Scale(l.sunColor, 0.36f * (0.25f + 0.75f * std::max(sun.y, 0.0f))), Vector3Scale(up, 0.4f));
  up = Vector3Lerp(up, puff, cover);
  side = Vector3Scale(side, 1 - cover);
  // Closed over: the deck's.
  const float deck = skyDeck(cloud);
  SkyLight out;
  out.up = Vector3Lerp(up, Vector3Scale(l.skyColor, kDayAmbient), deck);
  out.side = Vector3Scale(side, 1 - deck);
  return out;
}

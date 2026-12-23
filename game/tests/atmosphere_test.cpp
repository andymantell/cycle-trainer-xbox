// The sky model: blue overhead at noon, paler at the horizon, red low sun,
// brightest round the sun, and the biome scale lands the horizon where asked.
#include <cmath>
#include <cstdio>

#include "atmosphere.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

using namespace atmosphere;

int main() {
  const Vector3 noon = Vector3Normalize({0.3f, 0.9f, 0.2f});
  Vector3 zenith = skyRadiance({0, 1, 0}, noon);
  Vector3 horizon = skyRadiance(Vector3Normalize({-0.2f, 0.02f, 1}), noon);
  std::printf("noon zenith %.4f %.4f %.4f, horizon %.4f %.4f %.4f\n", zenith.x, zenith.y, zenith.z, horizon.x, horizon.y,
              horizon.z);
  CHECK(zenith.z > zenith.y && zenith.y > zenith.x);           // blue overhead
  CHECK(horizon.z / horizon.x < zenith.z / zenith.x);           // paler (less blue) at the horizon
  CHECK(horizon.y > zenith.y);                                  // and brighter

  // Low sun: the sky towards it is red-orange at the horizon.
  const Vector3 low = Vector3Normalize({0, 0.03f, 1});
  Vector3 towards = skyRadiance(Vector3Normalize({0, 0.03f, 1}), low);
  CHECK(towards.x > towards.z);
  // Brightest round the sun.
  Vector3 away = skyRadiance(Vector3Normalize({0, 0.03f, -1}), low);
  CHECK(towards.x + towards.y > away.x + away.y);
  // Below the horizon (the ground), only the air in between: dim.
  Vector3 down = skyRadiance({0, -1, 0}, noon);
  CHECK(down.y < zenith.y);

  // The biome scale: the horizon across the sun comes out as asked in luminance.
  const Vector3 want{0.8f, 0.85f, 0.9f};
  Vector3 k = skyScale(noon, want);
  Vector3 flat = Vector3Normalize({noon.x, 0, noon.z});
  Vector3 across = Vector3Normalize({-flat.z, 0.02f, flat.x});
  Vector3 h = Vector3Multiply(skyRadiance(across, noon), k);
  auto lum = [](Vector3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
  std::printf("scaled horizon %.3f %.3f %.3f (want %.3f lum)\n", h.x, h.y, h.z, lum(want));
  CHECK(std::fabs(lum(h) - lum(want)) < 0.08f * lum(want));
  CHECK(std::isfinite(k.x) && std::isfinite(k.y) && std::isfinite(k.z));
  // The light scattered again and again: more light, blue by day, most of
  // it (as a share) where the sun's own glow is not, and gone after dark.
  auto gain = [&](Vector3 d, Vector3 sun) {
    gSkyBounce = false;
    const float once = lum(skyRadiance(d, sun));
    gSkyBounce = true;
    return lum(skyRadiance(d, sun)) / once;
  };
  const Vector3 evening = Vector3Normalize({0, 0.15f, 1});
  const float up = gain({0, 1, 0}, noon), to = gain(Vector3Normalize({0, 0.2f, 1}), evening), from = gain(Vector3Normalize({0, 0.2f, -1}), evening);
  std::printf("repeated scattering: overhead at noon x%.2f, evening towards the sun x%.2f, away x%.2f\n", up, to, from);
  CHECK(up > 1.05f && up < 1.8f);
  CHECK(from > to && to > 1 && from < 3);
  Vector3 b[kBounceRows], dark[kBounceRows];
  skyBounce(noon.y, b);
  skyBounce(-0.2f, dark);
  CHECK(b[0].z > b[0].x);
  CHECK(b[0].y > b[kBounceRows - 1].y * 0.5f && dark[0].y < 0.02f * b[0].y);
  if (failures) return 1;
  std::printf("atmosphere: ok\n");
  return 0;
}

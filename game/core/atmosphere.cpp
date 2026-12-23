#include "atmosphere.h"

#include <algorithm>
#include <cmath>

namespace atmosphere {
namespace {

// Kilometres. The viewer stands 0.3 km up.
constexpr float kGround = 6360.0f, kTop = 6460.0f, kEye = 0.3f;
constexpr float kRayleighH = 8.0f, kMieH = 1.2f;
// Scattering per km.
const Vector3 kRayleigh{5.802e-3f, 13.558e-3f, 33.1e-3f};
constexpr float kMieScatter = 3.996e-3f, kMieExtinct = 4.40e-3f, kMieG = 0.8f;
constexpr float kPi = 3.14159265f;

// Distance along a ray from o (relative to the planet's centre) to where it
// leaves a sphere of radius r, or -1 if it never meets it.
float exitSphere(Vector3 o, Vector3 d, float r) {
  float b = Vector3DotProduct(o, d), c = Vector3DotProduct(o, o) - r * r;
  float disc = b * b - c;
  if (disc < 0) return -1;
  return -b + std::sqrt(disc);
}
float hitGround(Vector3 o, Vector3 d) {
  float b = Vector3DotProduct(o, d), c = Vector3DotProduct(o, o) - kGround * kGround;
  float disc = b * b - c;
  if (disc < 0) return -1;
  float t = -b - std::sqrt(disc);
  return t > 0 ? t : -1;
}

Vector3 extinction(float h) {
  float r = std::exp(-h / kRayleighH), m = std::exp(-h / kMieH);
  return {kRayleigh.x * r + kMieExtinct * m, kRayleigh.y * r + kMieExtinct * m, kRayleigh.z * r + kMieExtinct * m};
}

Vector3 expv(Vector3 v) { return {std::exp(-v.x), std::exp(-v.y), std::exp(-v.z)}; }

// Light from the sun reaching p, through the air above it.
Vector3 sunTransmittance(Vector3 p, Vector3 sun) {
  if (hitGround(p, sun) > 0) return {0, 0, 0};
  float len = exitSphere(p, sun, kTop);
  const int n = 6;
  float ds = len / n;
  Vector3 depth{0, 0, 0};
  for (int i = 0; i < n; i++) {
    Vector3 q = Vector3Add(p, Vector3Scale(sun, (i + 0.5f) * ds));
    depth = Vector3Add(depth, Vector3Scale(extinction(Vector3Length(q) - kGround), ds));
  }
  return expv(depth);
}

// The repeated scattering at a height h (km), the sun's direction's y
// sunUp (Hillaire 2020, 5.5): the light arriving after two scatterings,
// evenly from all round, and what share of any light scattered there is
// scattered back to it, so all the later ones are a geometric series.
Vector3 bounceAt(float h, float sunUp) {
  const Vector3 o{0, kGround + h, 0};
  const Vector3 sun{std::sqrt(std::max(1 - sunUp * sunUp, 0.0f)), sunUp, 0};
  const float even = 1 / (4 * kPi), albedo = 0.3f;
  const int kUp = 8, kRound = 8, kSteps = 16;
  Vector3 second{0, 0, 0}, share{0, 0, 0};
  for (int i = 0; i < kUp; i++)
    for (int j = 0; j < kRound; j++) {
      const float y = -1 + 2 * (float(i) + 0.5f) / kUp, r = std::sqrt(1 - y * y), a = 2 * kPi * (float(j) + 0.5f) / kRound;
      const Vector3 d{r * std::cos(a), y, r * std::sin(a)};
      const float g = hitGround(o, d), len = g > 0 ? g : exitSphere(o, d, kTop), ds = len / kSteps;
      Vector3 depth{0, 0, 0};
      for (int k = 0; k < kSteps; k++) {
        const Vector3 p = Vector3Add(o, Vector3Scale(d, (float(k) + 0.5f) * ds));
        const float ph = Vector3Length(p) - kGround;
        const Vector3 seg = Vector3Scale(extinction(ph), ds * 0.5f);
        depth = Vector3Add(depth, seg);
        const float ra = std::exp(-ph / kRayleighH), mi = kMieScatter * std::exp(-ph / kMieH);
        const Vector3 scat{kRayleigh.x * ra + mi, kRayleigh.y * ra + mi, kRayleigh.z * ra + mi};
        const Vector3 through = Vector3Scale(Vector3Multiply(expv(depth), scat), ds);
        second = Vector3Add(second, Vector3Scale(Vector3Multiply(through, sunTransmittance(p, sun)), even));
        share = Vector3Add(share, through);
        depth = Vector3Add(depth, seg);
      }
      if (g > 0) {  // and off the ground
        const Vector3 p = Vector3Add(o, Vector3Scale(d, g * 0.9999f)), up = Vector3Normalize(p);
        const float onto = std::max(Vector3DotProduct(up, sun), 0.0f);
        second = Vector3Add(second, Vector3Scale(Vector3Multiply(expv(depth), sunTransmittance(p, sun)), onto * albedo / kPi));
      }
    }
  const float n = 1.0f / (kUp * kRound);
  auto all = [n](float s, float f) { return s * n / (1 - std::min(f * n, 0.95f)); };
  return {all(second.x, share.x), all(second.y, share.y), all(second.z, share.z)};
}

// Worked out once, by the sun's height; closer together near the horizon.
constexpr int kBounceSuns = 24;
struct BounceTable {
  Vector3 v[kBounceSuns][kBounceRows];
  static float sunAt(int i) {
    const float t = float(i) / (kBounceSuns - 1);
    return -0.2f + 1.2f * t * t;
  }
  BounceTable() {
    for (int i = 0; i < kBounceSuns; i++)
      for (int r = 0; r < kBounceRows; r++) v[i][r] = bounceAt(bounceHeight(r), std::min(sunAt(i), 0.9999f));
  }
};

}  // namespace

bool gSkyBounce = false;

float bounceHeight(int row) {
  const float t = float(row) / (kBounceRows - 1);
  return 60 * t * t + 0.01f;  // (above 60 km there is next to no air to scatter)
}

void skyBounce(float sunUp, Vector3 out[kBounceRows]) {
  if (!gSkyBounce) {
    for (int r = 0; r < kBounceRows; r++) out[r] = {0, 0, 0};
    return;
  }
  static const BounceTable table;
  const float x = std::sqrt(std::clamp((sunUp + 0.2f) / 1.2f, 0.0f, 1.0f)) * (kBounceSuns - 1);
  const int i = std::min(int(x), kBounceSuns - 2);
  for (int r = 0; r < kBounceRows; r++) out[r] = Vector3Lerp(table.v[i][r], table.v[i + 1][r], x - float(i));
}

Vector3 skyRadiance(Vector3 dir, Vector3 sunDir, int steps) {
  const Vector3 o{0, kGround + kEye, 0};
  float len = exitSphere(o, dir, kTop);
  float g = hitGround(o, dir);
  if (g > 0) len = g;
  if (len <= 0) return {0, 0, 0};
  const float mu = Vector3DotProduct(dir, sunDir);
  const float phaseR = 3.0f / (16.0f * kPi) * (1 + mu * mu);
  const float g2 = kMieG * kMieG;
  const float phaseM = 3.0f / (8.0f * kPi) * ((1 - g2) * (1 + mu * mu)) /
                       ((2 + g2) * std::pow(std::max(1 + g2 - 2 * kMieG * mu, 1e-4f), 1.5f));
  float ds = len / float(steps);
  Vector3 depth{0, 0, 0}, sum{0, 0, 0};
  Vector3 bounce[kBounceRows];
  skyBounce(sunDir.y, bounce);
  for (int i = 0; i < steps; i++) {
    Vector3 p = Vector3Add(o, Vector3Scale(dir, (i + 0.5f) * ds));
    float h = Vector3Length(p) - kGround;
    Vector3 ext = extinction(h);
    Vector3 seg = Vector3Scale(ext, ds * 0.5f);
    depth = Vector3Add(depth, seg);  // to the middle of this step
    Vector3 view = expv(depth);
    Vector3 sunT = sunTransmittance(p, sunDir);
    float r = std::exp(-h / kRayleighH), m = std::exp(-h / kMieH);
    Vector3 scat{kRayleigh.x * r * phaseR + kMieScatter * m * phaseM, kRayleigh.y * r * phaseR + kMieScatter * m * phaseM,
                 kRayleigh.z * r * phaseR + kMieScatter * m * phaseM};
    sum = Vector3Add(sum, Vector3Scale(Vector3Multiply(Vector3Multiply(view, sunT), scat), ds));
    // The light scattered before, scattered on again.
    const float row = std::sqrt(std::clamp((h - 0.01f) / 60, 0.0f, 1.0f)) * (kBounceRows - 1);
    const int lo = std::min(int(row), kBounceRows - 2);
    const Vector3 all{kRayleigh.x * r + kMieScatter * m, kRayleigh.y * r + kMieScatter * m, kRayleigh.z * r + kMieScatter * m};
    sum = Vector3Add(sum, Vector3Scale(Vector3Multiply(Vector3Multiply(view, all), Vector3Lerp(bounce[lo], bounce[lo + 1], row - float(lo))), ds));
    depth = Vector3Add(depth, seg);
  }
  return sum;
}

Vector3 sunlight(Vector3 sunDir) { return sunTransmittance({0, kGround + kEye, 0}, sunDir); }

Vector3 skyScale(Vector3 sunDir, Vector3 horizon) {
  // Looking out level, at right angles to the sun.
  Vector3 flat = Vector3Normalize({sunDir.x, 0, sunDir.z});
  if (Vector3Length({sunDir.x, 0, sunDir.z}) < 1e-4f) flat = {1, 0, 0};
  Vector3 across{-flat.z, 0.02f, flat.x};
  Vector3 sky = skyRadiance(Vector3Normalize(across), sunDir);
  auto lum = [](Vector3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
  float ls = std::max(lum(sky), 1e-6f), lh = std::max(lum(horizon), 1e-6f);
  // The luminance matched; the colour half way to the biome's.
  Vector3 out;
  const float* s = &sky.x;
  const float* hz = &horizon.x;
  float* o = &out.x;
  for (int i = 0; i < 3; i++) {
    float tint = (hz[i] / lh) / std::max(s[i] / ls, 1e-4f);
    o[i] = lh / ls * std::sqrt(std::clamp(tint, 0.05f, 20.0f));
  }
  return out;
}

}  // namespace atmosphere

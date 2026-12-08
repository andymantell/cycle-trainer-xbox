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

}  // namespace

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

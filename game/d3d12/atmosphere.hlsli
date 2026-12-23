// The sky as the air scatters sunlight: the GPU copy of core/atmosphere.cpp
// (keep the two the same), and the sky-view table it fills each frame.
//
// The table (sky_lut_ps) is the sky's radiance by direction: across, the
// angle round from the sun; down, the height above the horizon, squeezed
// so more rows sit near the horizon where the colour changes fastest.
// Unscaled: multiply what it gives by the biome's sky scale.

static const float kAtmPi = 3.14159265;
static const float kGround = 6360.0, kTop = 6460.0, kEye = 0.3;  // km
static const float kRayleighH = 8.0, kMieH = 1.2;
static const float3 kRayleigh = float3(5.802e-3, 13.558e-3, 33.1e-3);
static const float kMieScatter = 3.996e-3, kMieExtinct = 4.40e-3, kMieG = 0.8;

// (Names here keep clear of post.hlsli's constants a..f.)
float exitSphere(float3 o, float3 rd, float r) {
  float hb = dot(o, rd), hc = dot(o, o) - r * r;
  float disc = hb * hb - hc;
  return disc < 0.0 ? -1.0 : -hb + sqrt(disc);
}
float hitGround(float3 o, float3 rd) {
  float hb = dot(o, rd), hc = dot(o, o) - kGround * kGround;
  float disc = hb * hb - hc;
  if (disc < 0.0) return -1.0;
  float t = -hb - sqrt(disc);
  return t > 0.0 ? t : -1.0;
}
float3 extinctionAt(float h) {
  return kRayleigh * exp(-h / kRayleighH) + kMieExtinct * exp(-h / kMieH);
}
float3 sunTransmittance(float3 p, float3 sun) {
  if (hitGround(p, sun) > 0.0) return 0.0;
  float len = exitSphere(p, sun, kTop);
  float ds = len / 6.0;
  float3 depth = 0.0;
  [unroll] for (int i = 0; i < 6; i++) {
    float3 q = p + sun * ((i + 0.5) * ds);
    depth += extinctionAt(length(q) - kGround) * ds;
  }
  return exp(-depth);
}
// The light scattered before, from all round, at a height h (km): eight
// heights (core/atmosphere.h skyBounce; the renderer works them out).
static const int kBounceRows = 8;
float3 bounceAt(float3 bounce[kBounceRows], float h) {
  float row = sqrt(saturate((h - 0.01) / 60.0)) * (kBounceRows - 1);
  int lo = min(int(row), kBounceRows - 2);
  return lerp(bounce[lo], bounce[lo + 1], row - lo);
}
float3 skyRadiance(float3 dir, float3 sunDir, float3 bounce[kBounceRows]) {
  float3 o = float3(0.0, kGround + kEye, 0.0);
  float len = exitSphere(o, dir, kTop);
  float gnd = hitGround(o, dir);
  if (gnd > 0.0) len = gnd;
  if (len <= 0.0) return 0.0;
  float mu = dot(dir, sunDir);
  float phaseR = 3.0 / (16.0 * kAtmPi) * (1.0 + mu * mu);
  float g2 = kMieG * kMieG;
  float phaseM = 3.0 / (8.0 * kAtmPi) * ((1.0 - g2) * (1.0 + mu * mu)) /
                 ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * kMieG * mu, 1e-4), 1.5));
  const int steps = 24;
  float ds = len / steps;
  float3 depth = 0.0, sum = 0.0;
  for (int i = 0; i < steps; i++) {
    float3 p = o + dir * ((i + 0.5) * ds);
    float h = length(p) - kGround;
    float3 seg = extinctionAt(h) * (ds * 0.5);
    depth += seg;
    float3 scat = kRayleigh * exp(-h / kRayleighH) * phaseR + kMieScatter * exp(-h / kMieH) * phaseM;
    sum += exp(-depth) * sunTransmittance(p, sunDir) * scat * ds;
    float3 all = kRayleigh * exp(-h / kRayleighH) + kMieScatter * exp(-h / kMieH);
    sum += exp(-depth) * all * bounceAt(bounce, h) * ds;
    depth += seg;
  }
  return sum;
}

// The table's direction for uv, and uv for a direction, around the sun's
// bearing (sunAz = atan2(sunDir.z, sunDir.x)).
float3 lutDirection(float2 uv, float sunAz) {
  float v = uv.y * 2.0 - 1.0;  // -1 straight up .. 1 straight down (rows top down)
  float lat = -sign(v) * v * v * (kAtmPi / 2.0);
  float az = (uv.x - 0.5) * 2.0 * kAtmPi + sunAz;
  return float3(cos(lat) * cos(az), sin(lat), cos(lat) * sin(az));
}
float2 lutUv(float3 dir, float sunAz) {
  float lat = asin(clamp(dir.y, -1.0, 1.0));
  float v = -sign(lat) * sqrt(abs(lat) / (kAtmPi / 2.0));
  float az = atan2(dir.z, dir.x) - sunAz;
  az = az - 2.0 * kAtmPi * floor((az + kAtmPi) / (2.0 * kAtmPi));  // -pi..pi
  return float2(az / (2.0 * kAtmPi) + 0.5, v * 0.5 + 0.5);
}

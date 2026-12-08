// The volumetric clouds' shape (R10), shared by the sky (sky_ps, which
// marches through them) and the world (world_ps, their shadows on the
// land). Positions are in metres: x, z the world's; y above the camera.
#ifndef CLOUDS_HLSLI
#define CLOUDS_HLSLI
float cloudHash2(float2 p) {
  float3 p3 = frac(float3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return frac((p3.x + p3.y) * p3.z);
}
float cloudNoise2(float2 p) {
  float2 i = floor(p), f = frac(p);
  float2 u = f * f * (3.0 - 2.0 * f);
  return lerp(lerp(cloudHash2(i), cloudHash2(i + float2(1, 0)), u.x), lerp(cloudHash2(i + float2(0, 1)), cloudHash2(i + float2(1, 1)), u.x), u.y);
}
// Volumetric cloud (R10). Cumulus in a slab kCloudLo..kCloudHi metres over
// the camera: where there is cloud comes from a drifting 2D cover map, its
// shape from a height profile (flat bases, rounded tops), and its edges
// worn by 3D noise. The view ray is marched through the slab in kSteps
// jittered steps (TAA smooths the jitter); at each step with cloud, a
// short march towards the sun gives how much sunlight reaches it (Beer's
// law, with a "powder" darkening of thin edges facing away), scattered
// forward more than back (two Henyey-Greenstein lobes); the sky's own
// light fills the shadows. Returns the cloud's light and what fraction of
// the sky behind still shows. It runs only on sky pixels (sky_vs).
static const float kCloudLo = 1400.0, kCloudHi = 2900.0;
static const int kSteps = 18;
static const float kSigma = 0.02;  // extinction per metre at full density

float cloudHash3(float3 p3) {
  p3 = frac(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return frac((p3.x + p3.y) * p3.z);
}
float cloudNoise3(float3 p) {
  float3 i = floor(p), f = frac(p);
  float3 u = f * f * (3.0 - 2.0 * f);
  float n000 = cloudHash3(i), n100 = cloudHash3(i + float3(1, 0, 0)), n010 = cloudHash3(i + float3(0, 1, 0)), n110 = cloudHash3(i + float3(1, 1, 0));
  float n001 = cloudHash3(i + float3(0, 0, 1)), n101 = cloudHash3(i + float3(1, 0, 1)), n011 = cloudHash3(i + float3(0, 1, 1)), n111 = cloudHash3(i + float3(1, 1, 1));
  return lerp(lerp(lerp(n000, n100, u.x), lerp(n010, n110, u.x), u.y), lerp(lerp(n001, n101, u.x), lerp(n011, n111, u.x), u.y), u.z);
}
float cloudCover(float2 p) {
  float s = 0.0, amp = 0.5;
  [unroll] for (int k = 0; k < 3; k++) {
    s += amp * cloudNoise2(p);
    p = mul(float2x2(1.6, 1.2, -1.2, 1.6), p);
    amp *= 0.5;
  }
  return s / 0.875;
}
// Where the cover map turns to cloud, by the weather's cloud (0: the fair
// day's scattered cumulus, 1: overcast, the slab closed over).
float cloudCut(float cloud) { return lerp(0.56, 0.1, cloud); }
// The wind's drift of the cover map at a time (seconds).
float2 cloudWind(float time) { return float2(time * 0.004, time * 0.0015) / 1.5; }
// The cloud's density at p (0..1): cover x profile, worn by detail noise
// (left out for the light march: cheaper, and soft shadows want no more).
float cloudDensity(float3 p, float2 wind, bool detail, float cut) {
  float h = saturate((p.y - kCloudLo) / (kCloudHi - kCloudLo));
  float cover = cloudCover(p.xz * 0.00032 + wind);
  // Bigger clouds stand taller: the top rises with the cover.
  float c = saturate((cover - cut) * 3.4);
  if (c <= 0.0) return 0.0;
  float profile = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.25 + 0.65 * c, 0.3 + 0.7 * c, h));
  float d = c * profile;
  if (detail && d > 0.0) {
    float3 q = p * 0.0021 + float3(wind.x * 6.0, 0.0, wind.y * 6.0);
    float n = cloudNoise3(q) * 0.65 + cloudNoise3(q * 2.7) * 0.35;
    d = saturate(d - (1.0 - d) * n * 0.9 - 0.05);
  }
  return d;
}
float cloudPhaseHg(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5) * (0.25 / 3.14159);
}


// How much of the sun gets through the clouds to a point on the land
// (1: clear): the cover straight up the sun's line, at the slab's middle.
float cloudSun(float3 world, float3 cam, float3 sun, float time, float cut) {
  if (sun.y < 0.02) return 1.0;
  float up = cam.y + kCloudLo + 0.3 * (kCloudHi - kCloudLo) - world.y;
  float2 q = world.xz + sun.xz / max(sun.y, 0.08) * up;
  float c = saturate((cloudCover(q * 0.00032 + cloudWind(time)) - cut) * 3.4);
  return lerp(1.0, 0.3, smoothstep(0.0, 0.45, c));
}

// The mist (core/weather.h): lying in the low ground, at its thickest m
// (extinction per metre) below its floor and thinning by e every H metres
// above it. Its optical depth along a ray d metres long from height y0 to
// y1 (the mean of the exponential over the climb; heights below the floor
// count as on it).
float mistOptical(float y0, float y1, float d, float m, float floorY, float H) {
  float a = max(y0 - floorY, 0.0) / H, b = max(y1 - floorY, 0.0) / H;
  float dy = b - a;
  float mean = abs(dy) > 1e-3 ? (exp(-a) - exp(-b)) / dy : exp(-a);
  return m * d * mean;
}
// The light the mist scatters towards the eye looking along view: the
// sky's from all round, and the sun's, strongest looking towards it (the
// glow round a low sun in a misty morning). Unshadowed.
float3 mistLight(float3 view, float3 sun, float3 sunCol, float3 skyCol) {
  float phase = min(cloudPhaseHg(dot(view, sun), 0.5) * 4.0 * 3.14159, 5.0);
  return skyCol * 1.1 + sunCol * (0.12 + 0.3 * phase) * saturate(sun.y * 6.0 + 0.2);
}
#endif

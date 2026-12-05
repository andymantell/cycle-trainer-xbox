// The sky behind everything: by day the sky-view table (atmosphere.hlsli)
// scaled to the biome, the sun's disc, and ray-marched cumulus; by
// night the biome's own gradient, deepest overhead. Into the HDR target.
//
//   a: camera forward, time      b: right * tan(half fov x), night (0/1)
//   c: up * tan(half fov y), the sun's bearing
//   d: towards the sun           e: sky scale (day) or horizon colour, sRGB (night)
//   f: the sun's colour (day) or the top colour, sRGB (night)
#include "post.hlsli"
#include "atmosphere.hlsli"

float hash12(float2 p) {
  float3 p3 = frac(float3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return frac((p3.x + p3.y) * p3.z);
}
float valueNoise(float2 p) {
  float2 i = floor(p), f = frac(p);
  float2 u = f * f * (3.0 - 2.0 * f);
  return lerp(lerp(hash12(i), hash12(i + float2(1, 0)), u.x), lerp(hash12(i + float2(0, 1)), hash12(i + float2(1, 1)), u.x), u.y);
}
float fbm(float2 p) {
  float s = 0.0, amp = 0.5;
  [unroll] for (int k = 0; k < 5; k++) {
    s += amp * valueNoise(p);
    p = mul(float2x2(1.6, 1.2, -1.2, 1.6), p);
    amp *= 0.5;
  }
  return s;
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

float hash13(float3 p3) {
  p3 = frac(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return frac((p3.x + p3.y) * p3.z);
}
float valueNoise3(float3 p) {
  float3 i = floor(p), f = frac(p);
  float3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash13(i), n100 = hash13(i + float3(1, 0, 0)), n010 = hash13(i + float3(0, 1, 0)), n110 = hash13(i + float3(1, 1, 0));
  float n001 = hash13(i + float3(0, 0, 1)), n101 = hash13(i + float3(1, 0, 1)), n011 = hash13(i + float3(0, 1, 1)), n111 = hash13(i + float3(1, 1, 1));
  return lerp(lerp(lerp(n000, n100, u.x), lerp(n010, n110, u.x), u.y), lerp(lerp(n001, n101, u.x), lerp(n011, n111, u.x), u.y), u.z);
}
float fbm3(float2 p) {
  float s = 0.0, amp = 0.5;
  [unroll] for (int k = 0; k < 3; k++) {
    s += amp * valueNoise(p);
    p = mul(float2x2(1.6, 1.2, -1.2, 1.6), p);
    amp *= 0.5;
  }
  return s / 0.875;
}
// The cloud's density at p (0..1): cover x profile, worn by detail noise
// (left out for the light march: cheaper, and soft shadows want no more).
float cloudDensity(float3 p, float2 wind, bool detail) {
  float h = saturate((p.y - kCloudLo) / (kCloudHi - kCloudLo));
  float cover = fbm3(p.xz * 0.00032 + wind);
  // Bigger clouds stand taller: the top rises with the cover.
  float c = saturate((cover - 0.56) * 3.4);
  if (c <= 0.0) return 0.0;
  float profile = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.25 + 0.65 * c, 0.3 + 0.7 * c, h));
  float d = c * profile;
  if (detail && d > 0.0) {
    float3 q = p * 0.0021 + float3(wind.x * 6.0, 0.0, wind.y * 6.0);
    float n = valueNoise3(q) * 0.65 + valueNoise3(q * 2.7) * 0.35;
    d = saturate(d - (1.0 - d) * n * 0.9 - 0.05);
  }
  return d;
}
float hg(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5) * (0.25 / 3.14159);
}

float4 clouds(float3 dir, float3 sun, float3 sky, float3 sunCol, float time, float2 pixel) {
  // (No more than kSteps x 260 m of it: low down, the far side of the
  // slab is left out rather than stepped through coarsely, which bands.)
  float t0 = kCloudLo / dir.y, t1 = min(kCloudHi / dir.y, t0 + kSteps * 260.0);
  if (t0 > 40000.0) return float4(0, 0, 0, 1);
  float2 wind = float2(time * 0.004, time * 0.0015) / 1.5;
  float dt = (t1 - t0) / kSteps;
  float jitter = frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))) + frac(time * 7.1));
  float cosA = dot(dir, sun);
  float phase = min(lerp(hg(cosA, 0.6), hg(cosA, -0.25), 0.3) * 4.0 * 3.14159, 3.0);  // 1 where even
  // The sky's light from above (for the shade side) and the sun's.
  float3 ambient = sky * 0.75 + sunCol * 0.08;
  float3 lit = sunCol * 1.1 * saturate(sun.y * 4.0 + 0.15);
  float3 col = 0.0;
  float trans = 1.0;
  [loop] for (int k = 0; k < kSteps; k++) {
    float3 p = dir * (t0 + (float(k) + jitter) * dt);
    float dens = cloudDensity(p, wind, true);
    if (dens <= 0.0) continue;
    // Towards the sun: three steps, growing.
    float od = 0.0, ls = 70.0;
    float3 q = p;
    [unroll] for (int j = 0; j < 3; j++) {
      q += sun * ls;
      od += cloudDensity(q, wind, false) * ls;
      ls *= 2.2;
    }
    // Sunlight reaching it: Beer's law, with weaker, longer-reaching terms
    // standing in for the light scattered on through the cloud many times.
    float x = od * kSigma;
    float sunT = exp(-x) * 0.55 + exp(-x * 0.25) * 0.3 + exp(-x * 0.07) * 0.15;
    float powder = 1.0 - exp(-x * 2.0);
    float3 light = lit * sunT * phase * lerp(1.0, powder * 1.6 + 0.2, 0.5 * saturate(1.0 - cosA)) +
                   ambient * lerp(0.55, 1.0, saturate((p.y - kCloudLo) / (kCloudHi - kCloudLo)));
    float sigma = dens * kSigma;
    float stepT = exp(-sigma * dt);
    col += trans * light * (1.0 - stepT);
    trans *= stepT;
    if (trans < 0.02) break;
  }
  // Far off, the cloud fades into the haze along the horizon.
  float fade = smoothstep(0.012, 0.12, dir.y);
  return float4(col * fade, lerp(1.0, trans, fade));
}

float4 main(PIn i) : SV_Target {
  float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  float3 dir = normalize(a.xyz + b.xyz * ndc.x + c.xyz * ndc.y);
  if (b.w > 0.5) {
    // Night: the biome's gradient by height above the horizon.
    float t = smoothstep(0.0, 0.35, dir.y);
    float3 col = lerp(e.rgb, f.rgb, t);
    return float4(untoned(pow(col, 2.2)), 1);
  }
  float3 sun = normalize(d.xyz);
  float3 scale = e.rgb;
  // Below the horizon the table's ground colour isn't wanted: the land
  // covers it, and where it doesn't (past the edge) the horizon's colour is.
  float3 look = float3(dir.x, max(dir.y, 0.0), dir.z);
  float3 sky = tex0.SampleLevel(linearClamp, lutUv(normalize(look), c.w), 0).rgb * scale;

  // The sun's disc, a little larger than life so it reads, with a soft rim.
  float cosA = dot(dir, sun);
  float disc = smoothstep(0.99990, 0.99996, cosA);
  sky += f.rgb * disc * 25.0 * saturate(sun.y * 8.0 + 0.2);

  // Cloud: a slab 1.4 to 2.9 km up, ray marched through.
  if (dir.y > 0.012) {
    float4 cl = clouds(dir, sun, sky, f.rgb, a.w, i.pos.xy);
    sky = sky * cl.a + cl.rgb;
  }
  return float4(sky, 1.0);
}

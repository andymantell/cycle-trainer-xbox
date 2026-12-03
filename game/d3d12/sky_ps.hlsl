// The sky behind everything: by day the sky-view table (atmosphere.hlsli)
// scaled to the biome, the sun's disc, and a layer of drifting cloud; by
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

  // Cloud: a layer 1.5 km up, drifting, thinning to nothing at the horizon.
  if (dir.y > 0.01) {
    float2 p = dir.xz / dir.y * 1.5 + float2(a.w * 0.004, a.w * 0.0015);
    float n = fbm(p * 0.9);
    float cover = smoothstep(0.48, 0.78, n);
    if (cover > 0.0) {
      // Lit from the sun's side: thinner cloud towards the sun is brighter.
      float towards = fbm(p * 0.9 + sun.xz * 0.08);
      float lit = saturate(0.55 + (n - towards) * 4.0);
      float3 white = f.rgb * 0.55 * (0.6 + 0.4 * lit) + sky * 0.35;
      float3 grey = sky * 0.75 + f.rgb * 0.08;
      float3 cloud = lerp(grey, white, lit) * (1.0 + 0.6 * pow(saturate(cosA), 8.0));
      float fade = smoothstep(0.01, 0.2, dir.y);
      sky = lerp(sky, cloud, cover * fade * 0.9);
    }
  }
  return float4(sky, 1.0);
}

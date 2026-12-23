// The sky behind everything: by day the sky-view table (atmosphere.hlsli)
// scaled to the biome, the sun's disc, and ray-marched cumulus; by
// night the biome's own gradient, deepest overhead. Into the HDR target.
//
//   a: camera forward, time      b: right * tan(half fov x), night (0/1)
//   c: up * tan(half fov y), the sun's bearing
//   d: towards the sun, camera x  e: sky scale (day) or horizon colour, sRGB (night); camera z
//   f: the sun's colour (day) or the top colour, sRGB (night)
//   xa: the cloud cover (0 fair .. 1 overcast); the mist: thickness, floor, depth
//   xb: the camera's height; the sky's light into the shade (the mist's colour)
//   xc: x 1: the volumetric clouds (clouds_cs, clouds_tc_cs) drawn this frame,
//       in tex1 (y 0) or tex2 (y 1); 0: the old march here; z: the clouds' rain (CloudLook);
//       w: the volumetric fog's reach (m; 0 off): the mist within it is the fog's
#include "post.hlsli"
#include "atmosphere.hlsli"
#include "clouds.hlsli"

float4 clouds(float3 dir, float2 cam, float3 sun, float3 sky, float3 sunCol, float time, float2 pixel, float cut) {
  // (No more than kSteps x 260 m of it: low down, the far side of the
  // slab is left out rather than stepped through coarsely, which bands.)
  float t0 = kCloudLo / dir.y, t1 = min(kCloudHi / dir.y, t0 + kSteps * 260.0);
  if (t0 > 40000.0) return float4(0, 0, 0, 1);
  float2 wind = cloudWind(time);
  float dt = (t1 - t0) / kSteps;
  float jitter = frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))) + frac(time * 7.1));
  float cosA = dot(dir, sun);
  float phase = min(lerp(cloudPhaseHg(cosA, 0.6), cloudPhaseHg(cosA, -0.25), 0.3) * 4.0 * 3.14159, 3.0);  // 1 where even
  // The sky's light from above (for the shade side) and the sun's.
  float3 ambient = sky * 0.75 + sunCol * 0.08;
  float3 lit = sunCol * 1.1 * saturate(sun.y * 4.0 + 0.15);
  float3 col = 0.0;
  float trans = 1.0;
  [loop] for (int k = 0; k < kSteps; k++) {
    float3 p = dir * (t0 + (float(k) + jitter) * dt) + float3(cam.x, 0.0, cam.y);
    float dens = cloudDensity(p, wind, true, cut);
    if (dens <= 0.0) continue;
    // Towards the sun: three steps, growing.
    float od = 0.0, ls = 70.0;
    float3 q = p;
    [unroll] for (int j = 0; j < 3; j++) {
      q += sun * ls;
      od += cloudDensity(q, wind, false, cut) * ls;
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
    return float4(untoneCurve(pow(col, 2.2), f.w), 1);  // (f.w: the filmic curve)
  }
  float3 sun = normalize(d.xyz);
  float3 scale = e.rgb;
  // Below the horizon the table's ground colour isn't wanted: the land
  // covers it, and where it doesn't (past the edge) the horizon's colour is.
  float3 look = float3(dir.x, max(dir.y, 0.0), dir.z);
  float3 sky = tex0.SampleLevel(linearClamp, lutUv(normalize(look), c.w), 0).rgb * scale;
  // Under cloud the blue goes grey (the cloud itself, marched below, covers
  // the rest; this is the low sky between it and the land).
  const float cloud = xa.x;
  float grey = dot(sky, float3(0.2126, 0.7152, 0.0722));
  sky = lerp(sky, grey * float3(0.93, 0.97, 1.0) * (1.0 - 0.3 * cloud), cloud * 0.85);

  // The sun's disc, a little larger than life so it reads, with a soft rim.
  float cosA = dot(dir, sun);
  float disc = smoothstep(0.99990, 0.99996, cosA);
  sky += f.rgb * disc * 25.0 * saturate(sun.y * 8.0 + 0.2);

  float shut = 0.0;  // how much of the sky the volumetric clouds cover
  if (xc.x > 0.5) {
    // The volumetric clouds, marched at a quarter size and built up over
    // frames (clouds_cs): their light and how much sky shows through.
    float4 cl = xc.y < 0.5 ? tex1.SampleLevel(linearClamp, i.uv, 0) : tex2.SampleLevel(linearClamp, i.uv, 0);
    // (A front's rain reaches down to the land, xe.x 1: right to the horizon.)
    float fade = xe.x > 0.5 ? smoothstep(-0.002, 0.003, dir.y) : smoothstep(0.0, 0.03, dir.y);
    sky = sky * lerp(1.0, cl.a, fade) + cl.rgb * fade;
    shut = (1.0 - cl.a) * fade;
  } else if (dir.y > 0.012) {
    // Cloud: a slab 1.4 to 2.9 km up, ray marched through (as before).
    float4 cl = clouds(dir, float2(d.w, e.w), sun, sky, f.rgb, a.w, i.pos.xy, cloudCut(cloud));
    sky = sky * cl.a + cl.rgb;
  }
  // Seen from in or above a mist, the low sky through it.
  [branch] if (xa.y > 0.0) {
    const float reach = 4000.0;
    float tau = mistOptical(xb.x, xb.x + dir.y * reach, reach, xa.y, xa.z, xa.w);
    if (xc.w > 0.0) tau = max(tau - mistOptical(xb.x, xb.x + dir.y * xc.w, xc.w, xa.y, xa.z, xa.w), 0.0);
    // (Under the volumetric clouds the veil is thinner looking up, where
    // the mist lies low, and as dark as the cloud over it lets it be: a
    // shower's clouds show through it.)
    tau *= lerp(1.0, 0.45, saturate(dir.y * 4.0) * xc.x);
    // (In a shower, thinner still above the horizon and dimmer under the
    // cells, so their dark bases show over a pale band of rain low down.)
    tau *= lerp(1.0, 0.1, saturate(dir.y * 25.0) * saturate(xc.z * 1.4) * xc.x);
    float3 veil = mistLight(dir, sun, f.rgb, xb.yzw) * lerp(1.0, 0.8, shut) * lerp(1.0, 0.6, shut * xc.z);
    sky = lerp(sky, veil, 1.0 - exp(-tau));
  }
  return float4(sky, 1.0);
}

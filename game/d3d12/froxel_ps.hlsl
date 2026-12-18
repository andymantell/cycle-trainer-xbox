// The volumetric fog, first half: the light and the density in each cell of
// the view's grid (froxel.hlsli). One pixel of this pass is one cell: x
// across the screen, y down it, slice after slice. Drawn after the scene,
// with the shadow maps (as shafts_ps, which it takes the place of).
//
// In each cell the air holds two things:
// - a thin haze everywhere (the same as the light shafts': it scatters the
//   sun into beams through the trees, and is too thin to hide anything
//   near; world_ps's haze covers the distance);
// - the weather's mist (core/weather.h, mistAt): lying in the low ground,
//   thinning with height as world_ps's mistOptical has it, and now in 3D
//   drifts and wisps a few metres to tens of metres across, carried on the
//   wind, so the rider rides into and out of it.
// Lit by the sky (the mist's own, mistLight) and by the sun where it
// reaches (the shadow maps): the trees and hills cast shadows into it.
// The same light as before (the beams and the mist's glow), so only the
// mist's shape changes: in 3D, with what's behind it hidden as it should be.
//
// Out: rgb the light scattered towards the eye per metre, a the mist's
// density (extinction per metre). froxel_cs sums them along each column.
//
// Draw constants (world.hlsli's Draw, reused): model rows 0..2 the
// camera's forward, right * tan(half fov x), up * tan(half fov y); row 3:
// x the reach (m), y the haze's density (per metre), z the beams'
// strength, w this frame's offset within a slice (0..1).
#include "world.hlsli"
#include "clouds.hlsli"
#include "froxel.hlsli"

Texture2DArray<float> shadowMap : register(t0);
SamplerComparisonState shadowCmp : register(s2);

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

float sunReaches(float3 p) {
  float lit = 1.0;  // (beyond the maps: lit)
  [unroll] for (int c = 0; c < 3; c++) {
    float texel = cascadeTexel[c];
    if (texel <= 0.0 || lit < 0.0) continue;
    float4 lp = mul(cascadeVP[c], float4(p, 1.0));
    float3 ndc = lp.xyz / lp.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv <= 0.0) || any(uv >= 1.0) || ndc.z >= 1.0) continue;
    lit = -1.0 - shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv, c), ndc.z - cascadeBias[c] * texel * 2.0);
  }
  // (Found in a map: stored as -1 - lit, so the later maps are skipped.)
  return lit < 0.0 ? -1.0 - lit : lit;
}

float fhash(float3 p) {
  p = frac(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return frac((p.x + p.y) * p.z);
}
float fnoise(float3 p) {
  float3 i = floor(p), f = frac(p);
  float3 u = f * f * (3.0 - 2.0 * f);
  float lo = lerp(lerp(fhash(i), fhash(i + float3(1, 0, 0)), u.x), lerp(fhash(i + float3(0, 1, 0)), fhash(i + float3(1, 1, 0)), u.x), u.y);
  float hi = lerp(lerp(fhash(i + float3(0, 0, 1)), fhash(i + float3(1, 0, 1)), u.x),
                 lerp(fhash(i + float3(0, 1, 1)), fhash(i + float3(1, 1, 1)), u.x), u.y);
  return lerp(lo, hi, u.z);
}
float n2(float2 q) { return fnoise(float3(q, 0.5)); }

float4 main(PIn i) : SV_Target {
  const float3 fwd = float3(model[0][0], model[0][1], model[0][2]);
  const float3 right = float3(model[1][0], model[1][1], model[1][2]);
  const float3 up = float3(model[2][0], model[2][1], model[2][2]);
  const float reach = model[3][0], hazeSigma = model[3][1], strength = model[3][2], jitter = model[3][3];
  const int2 px = int2(i.pos.xy);
  const int slice = px.y / kFroxH, row = px.y - slice * kFroxH;
  const float2 uv = (float2(px.x, row) + 0.5) / float2(kFroxW, kFroxH);
  const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  const float3 ray = fwd + right * ndc.x + up * ndc.y;
  const float3 dir = normalize(ray);
  // (Depth along the view ray; the march in froxel_cs goes by the same.)
  const float d = froxDepth(float(slice) + jitter, reach);
  const float3 p = camPos + dir * d;

  // The mist: as thick as world_ps's at this height, times drifts: the
  // same broad ones (hundreds of metres, slow) and, in 3D, banks and wisps
  // carried on the wind.
  float mist = 0.0;
  [branch] if (weather.w > 0.0) {
    float broad = 0.65 + 0.7 * n2(p.xz / 260.0 + time * 0.004);
    // (Banks tens of metres long, lying flatter than they stand tall, with
    // clear air between; wisps a few metres across at their edges. Softer,
    // they read as the old even mist: Xbox 105f5e1.)
    float3 w = p * float3(1.0 / 45.0, 1.0 / 14.0, 1.0 / 45.0) + float3(time * 0.02, time * 0.004, time * 0.012);
    float banks = fnoise(w) * 0.62 + fnoise(w * 2.9 + 5.1) * 0.26 + fnoise(p / 4.5 + float3(time * 0.09, 0.0, time * 0.05)) * 0.12;
    // (Mean about 1, so the mist's amount over a stretch stays the weather's.)
    float drift = saturate((banks - 0.4) * 3.2) * 2.7;
    mist = weather.w * broad * drift * min(1.0, exp(-(p.y - mistAt.x) / mistAt.y));
  }

  // The light: as the beams (shafts_ps) and the mist's glow (world_ps
  // throughAir) had it, now in the one volume: the sun scattered forward
  // where it reaches, by the haze and the mist (strength 0 while the beams
  // would be off: at night, the sun low or behind cloud); and the mist's
  // own glow from the sky and the sun all round (mistAt.z: little of the
  // sun while the beams carry it).
  const float lit = strength > 0.0 ? sunReaches(p) : 0.0;
  const float phase = lerp(cloudPhaseHg(dot(dir, sunDir), 0.65) * 4.0 * 3.14159, 1.0, 0.3);
  float3 light = sunColor * min(phase, 8.0) * (hazeSigma + mist) * lit * strength;
  // (Under a shower's volumetric clouds the mist is lit only by what gets
  // through them, as world_ps's throughAir dims it.)
  const float dim = cloudLook0.x > 0.0 ? lerp(1.0, 0.12, weather.z) : 1.0;
  [branch] if (mist > 0.0) light += mist * mistLight(dir, sunDir, sunColor * mistAt.z, skyColor) * dim;
  return float4(light, mist);
}

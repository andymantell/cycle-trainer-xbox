// Light shafts: the sunlight the air scatters towards the eye along each
// view ray, where the sun reaches it (the shadow maps), so the beams
// through the trees and the dark lanes behind trunks show in the haze and,
// more strongly, in a morning's mist (core/weather.h). At half the scene's
// size, after the scene and the water (renderer.cpp, 2b); the resolve adds
// it to the scene before the antialiasing, which smooths the march's
// dithered steps over a few frames.
//
// Each ray is marched from the camera out to what it hits (the aux
// target's distance) or the reach, in kShaftSteps dithered steps. At each, the
// air's density (a thin haze everywhere, the weather's mist in the low
// ground) and one read of the first shadow map that holds the point.
//
// Draw constants (world.hlsli's Draw, reused): model rows 0..2 the
// camera's forward, right * tan(half fov x), up * tan(half fov y); row 3:
// x the reach (m), y the haze's density (per metre), z the strength, w the
// strength of the beams through the clouds (cloud_shape cloudBeams; 0 none).
#include "world.hlsli"
#include "clouds.hlsli"
#define FROXEL_MIST
#include "froxel.hlsli"

SamplerState linearWrap : register(s3);
Texture2D cloudMap : register(t14);  // the clouds' weather map (cloud_shape.hlsli)
float4 cloudShapeTex(float3 uvw) { return float4(0, 0, 0, 0); }  // (not marched here)
float4 cloudDetailTex(float3 uvw) { return float4(0, 0, 0, 0); }
float4 cloudMapTex(float2 uv) { return cloudMap.SampleLevel(linearWrap, uv, 0); }
#include "cloud_shape.hlsli"

Texture2DArray<float> shadowMap : register(t0);
Texture2D auxTex : register(t8);  // the scene's aux target: distance in w
SamplerState pointClamp : register(s1);
SamplerComparisonState shadowCmp : register(s2);

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

static const int kShaftSteps = 16;

// 1 where the sun reaches p, from the first map that holds it (no filter:
// the march's many steps and the antialiasing soften it).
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
  // (Found in a map: stored as -1 - lit, so the later maps are skipped; no
  // return inside the loop, fxc X4000.)
  return lit < 0.0 ? -1.0 - lit : lit;
}

float4 main(PIn i) : SV_Target {
  const float3 fwd = float3(model[0][0], model[0][1], model[0][2]);
  const float3 right = float3(model[1][0], model[1][1], model[1][2]);
  const float3 up = float3(model[2][0], model[2][1], model[2][2]);
  const float reachMax = model[3][0], hazeSigma = model[3][1], strength = model[3][2];
  float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  float3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
  float dist = auxTex.SampleLevel(pointClamp, i.uv, 0).a;
  float reach = min(dist, reachMax);
  float dt = reach / float(kShaftSteps);
  // A different offset each pixel and each frame (interleaved gradient noise).
  float2 q = i.pos.xy + frac(time * 7.13) * float2(47.0, 17.0);
  float j = frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
  float lit = 0.0, trans = 1.0;
  [loop] for (int k = 0; k < kShaftSteps; k++) {
    float3 p = camPos + dir * ((float(k) + j) * dt);
    // (With the volumetric fog, its banks: the beams lie in the same mist.)
    float sigma = hazeSigma + (fogVol.x > 0.0 ? mistDensity(p) : weather.w * min(1.0, exp(-(p.y - mistAt.x) / mistAt.y)));
    lit += trans * sigma * sunReaches(p) * dt;
    trans *= exp(-sigma * dt);
  }
  // Scattered forward most (towards the sun), some every way; 1 where even.
  float phase = lerp(cloudPhaseHg(dot(dir, sunDir), 0.65) * 4.0 * 3.14159, 1.0, 0.3);
  float3 light = sunColor * min(phase, 8.0) * lit * strength;
  [branch] if (model[3][3] > 0.0 && cloudLook0.x > 0.0) {
    CloudSky sky;
    sky.look0 = cloudLook0;
    sky.look1 = cloudLook1;
    sky.storm = cloudStorm;
    sky.front = cloudFront;
    sky.at = camPos.xz;
    sky.stormRain = frontRain.x;
    light += cloudBeams(camPos, dir, reachMax, dist, sunDir, sunColor * min(phase, 8.0) * model[3][3], skyColor, sky, 1.6 / max(fogEnd, 1.0), j);
  }
  return float4(light, 1.0);
}

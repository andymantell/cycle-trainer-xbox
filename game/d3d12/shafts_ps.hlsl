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
// x the reach (m), y the haze's density (per metre), z the strength, w the steps.
#include "world.hlsli"
#include "clouds.hlsli"

Texture2DArray<float> shadowMap : register(t0);
Texture2D auxTex : register(t8);  // the scene's aux target: distance in w
SamplerState pointClamp : register(s1);
SamplerComparisonState shadowCmp : register(s2);

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};


float4 main(PIn i) : SV_Target {
  const float3 fwd = float3(model[0][0], model[0][1], model[0][2]);
  const float3 right = float3(model[1][0], model[1][1], model[1][2]);
  const float3 up = float3(model[2][0], model[2][1], model[2][2]);
  const float reachMax = model[3][0], hazeSigma = model[3][1], strength = model[3][2];
  const int kShaftSteps = max(int(model[3][3]), 4);  // (renderer.cpp shaftSteps)
  float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  float3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
  float dist = auxTex.SampleLevel(pointClamp, i.uv, 0).a;
  float reach = min(dist, reachMax);
  float dt = reach / float(kShaftSteps);
  // A different offset each pixel and each frame (interleaved gradient noise).
  float2 q = i.pos.xy + frac(time * 7.13) * float2(47.0, 17.0);
  float j = frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
  // The shadow maps look along the sun with no perspective, so a point
  // along the ray lands in each at a + b t: worked out once per map here,
  // not a matrix per map per step. (Their depth bias folded into a.)
  float3 at[3], by[3];
  [unroll] for (int c = 0; c < 3; c++) {
    float4 a0 = mul(cascadeVP[c], float4(camPos, 1.0));
    float4 b0 = mul(cascadeVP[c], float4(dir, 0.0));
    at[c] = float3(a0.x * 0.5 + 0.5, 0.5 - a0.y * 0.5, a0.z - cascadeBias[c] * cascadeTexel[c] * 2.0);
    by[c] = float3(b0.x * 0.5, -b0.y * 0.5, b0.z);
  }
  // Without the mist the air is the same all the way: one step's
  // transmittance for every step.
  const bool mist = weather.w > 0.0;
  const float stepTrans = exp(-hazeSigma * dt);
  float lit = 0.0, trans = 1.0;
  [loop] for (int k = 0; k < kShaftSteps; k++) {
    float t = (float(k) + j) * dt;
    float sigma = hazeSigma;
    [branch] if (mist) {
      float y = camPos.y + dir.y * t;
      sigma += weather.w * min(1.0, exp(-(y - mistAt.x) / mistAt.y));
    }
    // 1 where the sun reaches the point, from the first map that holds it
    // (no filter: the march's many steps and the antialiasing soften it).
    float sun = 1.0;
    [unroll] for (int c = 0; c < 3; c++) {
      if (cascadeTexel[c] <= 0.0) continue;
      float3 u = at[c] + by[c] * t;
      if (any(u.xy <= 0.0) || any(u.xy >= 1.0) || u.z >= 1.0) continue;
      sun = shadowMap.SampleCmpLevelZero(shadowCmp, float3(u.xy, c), u.z);
      break;
    }
    lit += trans * sigma * sun * dt;
    trans *= mist ? exp(-sigma * dt) : stepTrans;
  }
  // Scattered forward most (towards the sun), some every way; 1 where even.
  float phase = lerp(cloudPhaseHg(dot(dir, sunDir), 0.65) * 4.0 * 3.14159, 1.0, 0.3);
  return float4(sunColor * min(phase, 8.0) * lit * strength, 1.0);
}

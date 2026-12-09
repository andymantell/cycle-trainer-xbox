// The rain's puddles on the land (world_ps: standing water in the hollows
// of level dirt, earth and tarmac when the ground is wet) mirror the
// scene: drawn after it, full screen, before the water (renderer.cpp,
// 2a), from the same copies of the scene and its distances. world_ps left
// each puddle's mirrored share out and wrote how much it is (its Fresnel,
// how much of it is water) in the scene's alpha, as 2 + that; elsewhere
// the alpha is 1 or less and nothing is done. Added to the scene, dimmed
// by the haze and mist between the puddle and the camera as the rest of
// it was. The puddle is level (where it lies, the land is), ringed by the
// drops while it rains.
//
// Draw constants (world.hlsli's Draw, reused): model rows 0..2 the
// camera's forward, right * tan(half fov x), up * tan(half fov y).
#define WATER_PASS 1
#include "world_ps.hlsl"
#include "mirror.hlsli"

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

float4 main(PIn i) : SV_Target {
  const int3 px = int3(i.pos.xy, 0);
  const float a = sceneBelow.Load(px).a;
  if (a < 1.5) discard;
  const float share = a - 2.0;
  const float dist = auxBelow.Load(px).w;
  const float3 fwd = float3(model[0][0], model[0][1], model[0][2]);
  const float3 right = float3(model[1][0], model[1][1], model[1][2]);
  const float3 up = float3(model[2][0], model[2][1], model[2][2]);
  const float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  const float3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
  const float3 p = camPos + dir * dist;
  float3 n = float3(0, 1, 0);
  [branch] if (weather.z > 0.0 && dist < 60.0) {
    float2 tilt = rainRings(p.xz, time) * weather.z * (1.0 - smoothstep(25.0, 60.0, dist));
    n = normalize(n + float3(tilt.x, 0.0, tilt.y) * 0.5);
  }
  const float3 col = mirrored(p, reflect(dir, n), dist, i.pos.xy);
  float keep;
  throughAir(0.0, p, keep);
  return float4(max(col, 0.0) * share * keep, 0.0);
}

// The rain's puddles on the land (world_ps: standing water in the hollows
// of level dirt, earth and tarmac when the ground is wet) mirror the
// scene: drawn after it, full screen, before the water (renderer.cpp,
// 2a), from the same copies of the scene and its distances. world_ps left
// each puddle's mirrored share out and wrote how much it is (its Fresnel,
// how much of it is water) in the scene's alpha, as 2 + that; elsewhere
// the alpha is 1 or less and nothing is done (from 4: wet rock and mud,
// smeared: mirroredWet). Added to the scene, dimmed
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
  const float dist = auxBelow.Load(px).w;
  const float3 fwd = float3(model[0][0], model[0][1], model[0][2]);
  const float3 right = float3(model[1][0], model[1][1], model[1][2]);
  const float3 up = float3(model[2][0], model[2][1], model[2][2]);
  const float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  const float3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
  const float3 p = camPos + dir * dist;
  float keep;
  throughAir(0.0, p, keep);
  // Wet rock, mud, tarmac (world_ps wetMark): facing as the surface drawn
  // there does, by the pixels round it (its fine bumps are in the share).
  [branch] if (a > 3.5) {
    const float coded = a - 4.0, level = floor(coded * 0.5), root = coded - 2.0 * level;
    const int2 last = int2(1.0 / invRes) - 1;
    float3 at[4];
    [unroll] for (int k = 0; k < 4; k++) {
      const int2 q = clamp(px.xy + int2(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0), int2(0, 0), last);
      const float2 nq = float2((q.x + 0.5) * invRes.x * 2.0 - 1.0, 1.0 - (q.y + 0.5) * invRes.y * 2.0);
      at[k] = camPos + normalize(fwd + right * nq.x + up * nq.y) * auxBelow.Load(int3(q, 0)).w;
    }
    const float3 xa = at[0] - p, xb = p - at[1], ya = at[2] - p, yb = p - at[3];
    float3 wn = cross(dot(xa, xa) < dot(xb, xb) ? xa : xb, dot(ya, ya) < dot(yb, yb) ? ya : yb);
    wn = normalize(wn + float3(0, 1e-7, 0));
    if (dot(wn, dir) > 0.0) wn = -wn;
    const float3 wetCol = mirroredWet(p, dir, wn, 0.1 + level / 6.0, dist, i.pos.xy);
    return float4(max(wetCol, 0.0) * root * root * keep, 0.0);
  }
  const float share = a - 2.0;
  float3 n = float3(0, 1, 0);
  [branch] if (weather.z > 0.0 && dist < 60.0) {
    float2 tilt = rainRings(p.xz, time) * weather.z * (1.0 - smoothstep(25.0, 60.0, dist));
    n = normalize(n + float3(tilt.x, 0.0, tilt.y) * 0.5);
  }
  const float3 col = mirrored(p, reflect(dir, n), dist, i.pos.xy);
  return float4(max(col, 0.0) * share * keep, 0.0);
}

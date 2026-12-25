// The instanced plants (core/detail.h: the trees and the woods' floor), as
// world_ps draws them but by a shader with none of the land's, the water's
// edge's or the rider's work in it: about 3,000 instructions and 17 registers
// against world_ps's 16,300 and 47. Leaves cover much of a wood's picture, in
// scraps of a pixel or two, each lit in a whole block of 2 x 2; on the Xbox
// that saves 1.6 to 2.5 ms in the woods at full resolution (core/detail.h
// gShortShaders). The picture is the same: the light is world_ps's own lit().
// What main does to a plant there must be done here too.
#define PLANT_PASS 1
#include "world_ps.hlsl"

POut main(VOut i) {
  POut o;
  o.vel = (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
  Grads g;
  g.dx = ddx(i.world) * upscale.x;
  g.dy = ddy(i.world) * upscale.x;
  const float2 duvx = ddx(i.uv) * upscale.x, duvy = ddy(i.uv) * upscale.x;
  shaftAt = shadowDither(i.pos.xy);
  if (lodCut(i.world, i.pos.xy, i.lodAt)) discard;
  const float4 pa = plantAlbedo.SampleGrad(aniso, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), duvx, duvy);
  if (pa.a < 0.5) discard;
  const float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  float trans;
  Surface surf = plantMaterial(i, pa, g, toLinear(i.col.rgb), duvx, duvy, toCam, dist, trans);
  // Wet leaves and bark: a little darker, and glossy.
  surf.albedo *= 1.0 - 0.15 * weather.y;
  surf.rough *= 1.0 - 0.35 * weather.y;
  o.col = 0;
  o.aux = float4(0, 0, 0, dist);
  return lit(i, g, o, surf, surf.albedo, surf.n, normalize(i.nrm), trans, 0.0, 0.0, 0.0, 0.0, true, false, true, toCam, dist);
}

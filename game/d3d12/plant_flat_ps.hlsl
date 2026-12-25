// For the GPU probe's timing only: a plant with no light, no texture and so
// no cut-out of its own (the pre-pass has cut the trees'). The most any other
// way of lighting them could save (core/detail.h kPlantsFlat).
#define PLANT_PASS 1
#include "world_ps.hlsl"
POut main(VOut i) {
  POut o;
  o.col = float4(toLinear(i.col.rgb) * skyColor, 1.0);
  o.aux = float4(o.col.rgb, length(camPos - i.world));
  o.vel = (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
  return o;
}

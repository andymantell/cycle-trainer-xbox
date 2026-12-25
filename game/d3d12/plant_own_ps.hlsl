// A plant lit as it is drawn, as world_ps does it, but by a shader with
// nothing of the land's in it. For timing: how much of plant_light_ps's
// saving is only that (core/detail.h kPlantsOwn).
#include "plant.hlsli"
POut main(VOut i) {
  const Grads g = gradsAt(i);
  const Plant p = plantAt(i, g);
  shaftAt = shadowDither(i.pos.xy);
  const float3 toCam = camPos - i.world;
  POut o;
  o.col = 0;
  o.aux = float4(0, 0, 0, length(toCam));
  o.vel = motionAt(i);
  return lit(i, g, o, p.surf, p.surf.albedo, p.surf.n, p.geomN, p.trans, 0.0, 0.0, 0.0, 0.0, true, false, true, toCam, o.aux.w);
}

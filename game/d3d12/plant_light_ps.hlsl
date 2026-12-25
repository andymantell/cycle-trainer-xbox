// The light on the plants, over the whole screen, once a pixel: what
// plant_ps wrote down there, where it is by the depth, and world_ps's own
// lit().
//
// Draw constants (world.hlsli's Draw, reused): model rows 0..2 the camera's
// forward, right * tan(half fov x), up * tan(half fov y); row 3 the near and
// the far plane.
#include "plant.hlsli"
Texture2D<uint4> plantA : register(t20);
Texture2D<uint4> plantB : register(t21);
Texture2D<float> sceneDepth : register(t22);

struct Lit {
  float4 col : SV_Target0;
  float4 aux : SV_Target1;
};

Lit main(float4 pos : SV_Position, float2 uv : TEXCOORD0) {
  const int3 px = int3(pos.xy, 0);
  const uint4 b = plantB.Load(px);
  if (b.w == 0) discard;
  const Plant p = readBack(plantA.Load(px), b);
  // Where it is: along the pixel's own ray, without this frame's jitter.
  const float nearZ = model[3][0], farZ = model[3][1];
  const float z = nearZ * farZ / (farZ - sceneDepth.Load(px) * (farZ - nearZ));
  const float2 ndc = float2(pos.x * invRes.x * 2.0 - 1.0, 1.0 - pos.y * invRes.y * 2.0) - jitter;
  const float3 ray = (model[0].xyz + model[1].xyz * ndc.x + model[2].xyz * ndc.y) * z;
  VOut i = (VOut)0;
  i.pos = pos;
  i.world = camPos + ray;
  Grads g;
  g.dx = g.dy = 0;
  shaftAt = shadowDither(pos.xy);
  const float dist = length(ray);
  POut o;
  o.col = 0;
  o.aux = float4(0, 0, 0, dist);
  o.vel = 0;
  o = lit(i, g, o, p.surf, p.surf.albedo, p.surf.n, p.geomN, p.trans, 0.0, 0.0, 0.0, 0.0, true, false, true, -ray, dist);
  Lit r;
  r.col = o.col, r.aux = o.aux;
  return r;
}

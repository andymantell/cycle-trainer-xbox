// Every lit thing in the world: position and a colour per vertex. Normals
// come from screen-space derivatives in world_ps (the flat, faceted
// low-poly look), unless the land brings its own (smoothShade).
#include "world.hlsli"

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  // The material again, one weight per layer (1..4, 5..7), interpolated so
  // the shader can blend where a triangle's corners differ.
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float3 prevClip : PREVCLIP;  // where it was last frame (clip x, y, w): its motion (world_ps)
  float2 uv : TEXCOORD;
  nointerpolation float lodAt : LODAT;  // (lodCut: an instanced model's distance, detail_vs; 0 else)
  float2 lee : SHELTER;  // (world_ps: how much of the wind gets here)
};

VOut main(VIn vin) {
  const VIn v = morphed(vin);
  VOut o;
#ifdef IMPOSTOR_PASS
  // (world_imp_vs.hlsl: the far trees' impostors, world.hlsli impostorCorner.)
  float4 frame;
  float4 world = float4(impostorCorner(v, normalize(camPos - impostorCentre(v)), frame), 1.0);
  o.world = world.xyz;
  o.col = v.col;
  o.mat = v.mat.x;
  o.uv = v.uv;
  o.matA = frame;                            // (world_ps reads them as the frames to show)
  o.matB = float3(frac(v.nrm.y), v.nrm.x, 0);  // translucency, size
  o.nrm = float3(0, 1, 0);
  o.pos = mul(viewProj, world);
  o.prevClip = mul(prevViewProj, world).xyw;
  o.pos.xy += jitter * o.pos.w;
#else
  float4 world;
  o.pos = worldClip(v, world);
  o.world = world.xyz;
  o.col = v.col;
  o.mat = v.mat.x;
  o.uv = v.uv;
  uint m = v.mat.x;
  o.matA = float4(m == 1, m == 2, m == 3, m == 4);
  o.matB = float3(m == 5, m == 6, m == 7);
  // A second material and its share (core/meshes.h Soup::blend): a trail's
  // edges blend as the land under them does, so the join can't be seen.
  [branch] if (v.mat.z > 0) {
    const uint m1 = v.mat.y;
    const float w1 = float(v.mat.z) / 255.0;
    o.matA = lerp(o.matA, float4(m1 == 1, m1 == 2, m1 == 3, m1 == 4), w1);
    o.matB = lerp(o.matB, float3(m1 == 5, m1 == 6, m1 == 7), w1);
  }
  // (The rider's and the bike's: not a material but how much mud lands
  // there, core/rider.cpp splashed; world_ps riderMud. Their matA is free,
  // and carries where on the part it is, in its own metres, so the mud's
  // flecks stay put on him as he rides.)
  if (v.mat.y == 255) {
    o.matB.z = float(v.mat.z) / 255.0;
    o.matA = float4(v.pos, 0.0);
  }
  o.nrm = mul((float3x3)model, v.nrm);
  o.prevClip = mul(prevViewProj, swayedAt(v.pos, v.col.a, prevModel, prevTime)).xyw;
#endif
  o.lodAt = 0.0;
  o.lee = windShelter(o.world.xz);
  return o;
}

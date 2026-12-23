// Incidental detail in the lit pass (core/detail.h, detail.hlsli): each
// instance as world_vs would draw the model in the soup, for world_ps.
#include "detail.hlsli"

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float3 prevClip : PREVCLIP;
  float2 uv : TEXCOORD;
  nointerpolation float lodAt : LODAT;  // (world_ps lodCut: its levels' cross-fade)
  float2 lee : SHELTER;  // (world_ps: how much of the wind gets here)
};

VOut main(DIn v) {
  VOut o;
  float stand = detailLodGone(v) ? 0.0 : detailStand(v);
  float4 world;
  o.pos = detailClip(v, stand, world);
  o.world = world.xyz;
  o.prevClip = mul(prevViewProj, detailWorld(v, stand, prevTime)).xyw;
  // (The soup's colours are shaded by the tint once, on the CPU: shade().)
  o.col = float4(saturate(v.col.rgb * (v.tint.r * 2.0)), v.col.a);
  o.mat = v.mat.x;
  o.uv = v.uv;
  uint m = v.mat.x;
  o.matA = float4(m == 1, m == 2, m == 3, m == 4);
  o.matB = float3(m == 5, m == 6, m == 7);
  // A textured model's own normals, turned with it (zero: world_ps facets it).
  o.nrm = detailTurn(v.nrm, v);
  o.lodAt = detailLodAt(v);
  o.lee = windShelter(o.world.xz);
  return o;
}

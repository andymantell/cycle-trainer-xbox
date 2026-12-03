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
  float4 curClip : CURCLIP;    // where it is (without the jitter) and was: its motion
  float4 prevClip : PREVCLIP;
};

VOut main(VIn v) {
  VOut o;
  float4 world = swayed(v.pos, v.col.a);
  o.world = world.xyz;
  o.col = v.col;
  o.mat = v.mat.x;
  o.nrm = mul((float3x3)model, v.nrm);
  o.pos = mul(viewProj, world);
  o.curClip = o.pos;
  o.prevClip = mul(prevViewProj, swayedAt(v.pos, v.col.a, prevModel, prevTime));
  o.pos.xy += jitter * o.pos.w;  // this frame's sub-pixel offset (taa_ps)
  return o;
}

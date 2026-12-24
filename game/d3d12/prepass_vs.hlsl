// The depth pre-pass's vertex shader (Renderer::frame, before the lit
// scene): world_vs's position through the same worldClip (world.hlsli), so
// the depths match the lit pass's to the bit, and only what prepass_ps's
// cut-out needs. World_vs hands world_ps a dozen values per vertex that the
// pre-pass would only have thrown away.
#include "world.hlsli"

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
  float3 world : WORLDPOS;  // (and the normal: for the bark's silhouette, prepass_ps)
  float3 nrm : NORMAL;
  nointerpolation float lodAt : LODAT;  // (lodCut: an instance's distance; 0 here)
};

POut main(VIn vin) {
  const VIn v = morphed(vin);
  POut o;
  float4 world;
  float2 lee;
  o.pos = worldClip(v, world, lee);
  o.mat = v.mat.x;
  o.uv = v.uv;
  o.world = world.xyz;
  o.nrm = mul((float3x3)model, v.nrm);
  o.lodAt = 0.0;
  return o;
}

// Incidental detail in the shadow maps (core/detail.h, detail.hlsli): the
// kinds that cast a shadow, placed and swaying as in the lit pass, for
// depth_lin_ps's cut-out.
#include "detail.hlsli"

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
  float3 world : WORLDPOS;  // (depth_ps: a level of detail's cross-fade)
};

DOut main(DIn v) {
  DOut o;
  const float4 world = detailWorld(v, detailStand(v), time);
  o.world = world.xyz;
  o.pos = mul(viewProj, world);
  o.uv = v.uv;
  o.mat = v.mat.x;
  o.frame = 0;
  return o;
}

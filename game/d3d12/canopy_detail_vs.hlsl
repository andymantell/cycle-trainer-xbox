// The canopy map (renderer.cpp, "canopy") for what is drawn instanced: the
// trees of Scenery::treeLayer (core/detail.h, detail.hlsli), placed and
// swaying as in the lit pass, with their colour for canopy_ps.
#include "detail.hlsli"

struct COut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
  float3 col : COLOR;
};

COut main(DIn v) {
  COut o;
  o.pos = mul(viewProj, detailWorld(v, detailStand(v), time));
  o.uv = v.uv;
  o.mat = v.mat.x;
  o.frame = 0;
  o.col = saturate(v.col.rgb * (v.tint.r * 2.0));
  return o;
}

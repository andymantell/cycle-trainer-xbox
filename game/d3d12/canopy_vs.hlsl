// The canopy map (renderer.cpp, "canopy"): what stands round the rider
// seen from straight above, swayed as the world is, with its colour for
// canopy_ps. As depth_vs, plus the vertex colour.
#include "world.hlsli"

struct COut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
  float3 col : COLOR;
};

COut main(VIn v) {
  COut o;
  o.frame = 0;
  o.col = v.col.rgb;
  o.uv = v.uv;
  o.mat = v.mat.x;
  [branch] if (v.mat.x == kImpostorMaterial) {
    o.pos = mul(viewProj, float4(impostorCorner(v, float3(0, 1, 0), o.frame), 1.0));
    return o;
  }
  o.pos = mul(viewProj, swayed(v.pos, v.col.a));
  return o;
}

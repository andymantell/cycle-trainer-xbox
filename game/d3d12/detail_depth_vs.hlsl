// Incidental detail in the shadow maps (core/detail.h, detail.hlsli): the
// kinds that cast a shadow, placed and swaying as in the lit pass, for
// depth_lin_ps's cut-out.
#include "detail.hlsli"

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
};

DOut main(DIn v) {
  DOut o;
  o.pos = mul(viewProj, detailWorld(v, detailStand(v), time));
  o.uv = v.uv;
  o.mat = v.mat.x;
  o.frame = 0;
  return o;
}

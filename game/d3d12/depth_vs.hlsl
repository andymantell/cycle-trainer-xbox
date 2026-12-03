// Shadow-map pass: the same sway as the world, so shadows move with the
// trees. A plant's texture coordinates go on to depth_ps for its cut-out.
#include "world.hlsli"

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
};

DOut main(VIn v) {
  DOut o;
  o.pos = mul(viewProj, swayed(v.pos, v.col.a));
  o.uv = v.uv;
  o.mat = v.mat.x;
  return o;
}

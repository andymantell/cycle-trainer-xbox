// Shadow-map pass: the same sway as the world, so shadows move with the
// trees. A plant's texture coordinates go on to depth_ps for its cut-out.
#include "world.hlsli"

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;  // an impostor's frames (world.hlsli)
};

DOut main(VIn v) {
  DOut o;
  o.frame = 0;
  [branch] if (v.mat.x == kImpostorMaterial) {
    // Square on to the sun, so its shadow is the tree's outline from there.
    o.pos = mul(viewProj, float4(impostorCorner(v, sunDir, o.frame), 1.0));
    o.uv = v.uv;
    o.mat = v.mat.x;
    return o;
  }
  o.uv = v.uv;
  o.mat = plainMat(v.mat.x);
  // (No shadow from it: every corner behind the map's near plane, so the
  // triangle is clipped before it costs a pixel.)
  [branch] if ((v.mat.x & kNoShadowBit) != 0) {
    o.pos = float4(0, 0, -1, 1);
    return o;
  }
  o.pos = mul(viewProj, swayed(v.pos, v.col.a));
  return o;
}

// Shadow-map pass: the same sway as the world, so shadows move with the
// trees. A plant's texture coordinates go on to depth_ps for its cut-out.
#include "world.hlsli"

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;  // an impostor's frames (world.hlsli)
  float3 world : WORLDPOS;  // (a level of detail's cross-fade: world.hlsli lodCut)
};

DOut main(VIn vin) {
  const VIn v = morphed(vin);
  DOut o;
  o.frame = 0;
  [branch] if (v.mat.x == kImpostorMaterial) {
    // Square on to the sun, so its shadow is the tree's outline from there.
    o.world = impostorCorner(v, sunDir, o.frame);
    o.pos = mul(viewProj, float4(o.world, 1.0));
    o.uv = v.uv;
    o.mat = v.mat.x;
    return o;
  }
  const float4 world = swayed(v.pos, v.col.a);
  o.world = world.xyz;
  o.pos = mul(viewProj, world);
  o.uv = v.uv;
  o.mat = v.mat.x;
  return o;
}

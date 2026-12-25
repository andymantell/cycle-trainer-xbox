// Moss that stands up off a stone near the camera (core/lighting.h
// gMossShells; Renderer::frame): the stone's own patches drawn again, once
// per shell, each pushed a little further out along its normals. moss_ps
// keeps only what is a strand of moss at that height, so the strands show
// at the stone's edge as well as on its face.
//
// The draw's constants, otherwise unused by an instanced draw: `water` how
// tall the tallest cushion is (metres), `smoothShade` this shell's height
// as a share of it.
#include "detail.hlsli"

struct VOut {  // (world_ps.hlsl's)
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 matA : MATWEIGHTA;  // x this shell's height as a share of the tallest; yzw where on the land the strand is rooted
  float3 matB : MATWEIGHTB;  // the root's place in the stone's own space, metres
  float3 prevClip : PREVCLIP;
  float2 uv : TEXCOORD;
  nointerpolation float lodAt : LODAT;
};

static const float kMossFrom = 6.0, kMossTo = 10.0;  // it lies down over these metres (renderer.cpp kMossReach: none past the last)

VOut main(DIn v) {
  VOut o;
  const float stand = detailStand(v);
  const float3 root = detailWorld(v, stand, time).xyz;
  const float3 n = normalize(detailTurn(v.nrm, v));
  const float tall = water * smoothShade * (1.0 - smoothstep(kMossFrom, kMossTo, length(camPos - root)));
  o.world = root + n * tall;
  o.pos = mul(viewProj, float4(o.world, 1.0));
  o.pos.xy += jitter * o.pos.w;
  // (The same height last frame: it changes by hairs.)
  o.prevClip = mul(prevViewProj, float4(o.world, 1.0)).xyw;
  o.col = float4(saturate(v.col.rgb * (v.tint.r * 2.0)), v.col.a);
  o.mat = v.mat.x;
  o.matA = float4(smoothShade, root);
  o.matB = v.pos * v.shape.y;
  o.nrm = n;
  o.uv = v.uv;
  o.lodAt = 0.0;
  return o;
}

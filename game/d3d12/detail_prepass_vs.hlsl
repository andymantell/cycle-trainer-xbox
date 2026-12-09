// The depth pre-pass (Renderer::frame) for what is drawn instanced (core/
// detail.h: the trees, the woods' floor): detail_vs's position through the
// same detailClip, so the lit pass can draw it depth-equal, and only what
// prepass_ps's cut-out needs. Without it every leaf card stacked over a
// pixel ran world_ps up to its discard (Spring woods' oaks, Xbox: +1.8 ms).
#include "detail.hlsli"

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
};

POut main(DIn v) {
  POut o;
  float4 world;
  o.pos = detailClip(v, detailStand(v), world);
  o.mat = v.mat.x;
  o.uv = v.uv;
  return o;
}

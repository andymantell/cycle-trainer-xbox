// The depth pre-pass (Renderer::frame) for what is drawn instanced (core/
// detail.h: the trees, the woods' floor): detail_vs's position through the
// same detailClip, so the lit pass can draw it depth-equal, and only what
// prepass_ps's cut-out needs. Without it every leaf card stacked over a
// pixel ran world_ps up to its discard (Spring woods' oaks, Xbox: +1.8 ms).
// Its output must be prepass_vs's (POut) field for field: prepass_ps reads
// all of it (the bark's silhouette wants the world position and normal),
// and a pipeline whose vertex shader leaves one out isn't made at all, so
// the pre-pass silently went (the woods' trees, Xbox: 2.8 to 23 ms).
#include "detail.hlsli"

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
  float3 world : WORLDPOS;
  float3 nrm : NORMAL;
  nointerpolation float lodAt : LODAT;
};

POut main(DIn v) {
  POut o;
  float4 world;
  o.pos = detailClip(v, detailLodGone(v) ? 0.0 : detailStand(v), world);
  o.mat = v.mat.x;
  o.uv = v.uv;
  o.world = world.xyz;
  o.nrm = detailTurn(v.nrm, v);
  o.lodAt = detailLodAt(v);
  return o;
}

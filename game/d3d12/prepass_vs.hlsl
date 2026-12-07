// The depth pre-pass's vertex shader (Renderer::frame, before the lit
// scene): world_vs's position through the same worldClip (world.hlsli), so
// the depths match the lit pass's to the bit, and only what prepass_ps's
// cut-out needs. World_vs hands world_ps a dozen values per vertex that the
// pre-pass would only have thrown away.
#include "world.hlsli"

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
};

POut main(VIn v) {
  POut o;
  float4 world;
  o.pos = worldClip(v, world);
  o.mat = v.mat.x;
  o.uv = v.uv;
  return o;
}

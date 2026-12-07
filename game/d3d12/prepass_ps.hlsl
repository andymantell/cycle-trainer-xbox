// The depth pre-pass (Renderer::frame, before the lit scene): the world's
// depth alone, cut where world_ps cuts (the plants' leaves), so that
// world_ps then runs once per pixel rather than once per leaf card stacked
// over it. Its input is prepass_vs's.
#include "world.hlsli"

SamplerState aniso : register(s0);

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
};

void main(POut i) {
  // As world_ps: a plant's cut-out (the ghost, drawn after, isn't here).
  [branch] if (i.mat >= kPlantMaterial && plants > 0.5) {
    float a = plantAlbedo.SampleGrad(aniso, float3(i.uv, i.mat - kPlantMaterial), ddx(i.uv), ddy(i.uv)).a;
    if (a < 0.5) discard;
  }
}

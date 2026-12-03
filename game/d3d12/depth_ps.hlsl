// Shadow-map pass: a plant's leaves cast their own shape, not their cards'.
#include "world.hlsli"

SamplerState aniso : register(s0);

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
};

void main(DOut i) {
  float2 dx = ddx(i.uv), dy = ddy(i.uv);
  [branch] if (i.mat >= kPlantMaterial && plants > 0.5) {
    float a = plantAlbedo.SampleGrad(aniso, float3(i.uv, i.mat - kPlantMaterial), dx, dy).a;
    if (a < 0.5) discard;
  }
}

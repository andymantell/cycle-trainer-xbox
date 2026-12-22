// Shadow-map pass: a plant's leaves cast their own shape, not their cards'.
#include "world.hlsli"

SamplerState aniso : register(s0);
// A shadow is a leaf's outline blurred over 3 x 3 texels of the map: the
// cut-out needs no better than one bilinear read (depth_lin_ps.hlsl).
#ifdef CUTOUT_LINEAR
SamplerState cutout : register(s3);
#else
#define cutout aniso
#endif

struct DOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
  float3 world : WORLDPOS;
};

void main(DOut i) {
  float2 dx = ddx(i.uv), dy = ddy(i.uv);
  // A level of detail cross-fading with the next, as in the lit pass
  // (world.hlsli lodCut): its shadow dissolves across with it.
  if (lodCut(i.world, i.pos.xy, 0.0)) discard;
  [branch] if (i.mat == kImpostorMaterial) {
    // The frame nearest the sun's way.
    float az = fmod(floor(i.frame.x + 0.5), kImpAzimuths), row = floor(i.frame.y + 0.5);
    float2 s = float2(1.0 / kImpAzimuths, 1.0 / kImpRows);
    if (impAlbedo.SampleGrad(cutout, float3(impostorUv(i.uv, az, row), i.frame.z), dx * s, dy * s).a < 0.5) discard;
    return;
  }
  [branch] if (i.mat >= kPlantMaterial && plants > 0.5) {
    float a = plantAlbedo.SampleGrad(cutout, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), dx, dy).a;
    if (a < 0.5) discard;
  }
}

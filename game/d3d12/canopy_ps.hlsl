// The canopy map's colour: what's overhead, as its own colour (linear),
// leaves cut out as in the shadow maps (depth_ps). The vertex colour is a
// plant's own mean colour (tools/plants), which is all the blurred map
// needs: it says what colour the light under it turns.
#include "world.hlsli"

SamplerState cutout : register(s3);

struct COut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint mat : MATERIAL;
  nointerpolation float4 frame : IMPOSTOR;
  float3 col : COLOR;
};

float4 main(COut i) : SV_Target {
  float2 dx = ddx(i.uv), dy = ddy(i.uv);
  [branch] if (i.mat == kImpostorMaterial) {
    float az = fmod(floor(i.frame.x + 0.5), kImpAzimuths), row = floor(i.frame.y + 0.5);
    float2 s = float2(1.0 / kImpAzimuths, 1.0 / kImpRows);
    if (impAlbedo.SampleGrad(cutout, float3(impostorUv(i.uv, az, row), i.frame.z), dx * s, dy * s).a < 0.5) discard;
  } else if (i.mat >= kPlantMaterial && plants > 0.5) {
    if (plantAlbedo.SampleGrad(cutout, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), dx, dy).a < 0.5) discard;
  }
  // (The alpha: leaves, or something solid: sky_columns_cs.)
  return float4(pow(saturate(i.col), 2.2), i.mat >= kPlantMaterial ? 1.0 : 0.5);
}

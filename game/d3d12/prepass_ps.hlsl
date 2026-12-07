// The depth pre-pass (Renderer::frame, before the lit scene): the world's
// depth alone, cut where world_ps cuts (the plants' leaves, the clear tube
// round the rider), so that world_ps then runs once per pixel rather than
// once per leaf card stacked over it. World_vs's output, as world_ps reads.
#include "world.hlsli"

SamplerState aniso : register(s0);

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float4 curClip : CURCLIP;
  float4 prevClip : PREVCLIP;
  float2 uv : TEXCOORD;
};

void main(VOut i) {
  // As world_ps: the line of sight to the rider kept clear.
  if (peek.w > 0.0 && i.col.a < 0.995) {
    float3 ray = peek.xyz - camPos;
    float len = length(ray);
    ray /= len;
    float along = dot(i.world - camPos, ray);
    if (along < len + 1.0) {
      float off = length(i.world - camPos - ray * along);
      float dither = fmod(floor(i.pos.x * 0.5) + floor(i.pos.y * 0.5), 2.0);
      if (off < peek.w * (0.8 + 0.2 * dither)) discard;
    }
  }
  // As world_ps: a plant's cut-out (the ghost, drawn after, isn't here).
  [branch] if (i.mat >= kPlantMaterial && plants > 0.5) {
    float a = plantAlbedo.SampleGrad(aniso, float3(i.uv, i.mat - kPlantMaterial), ddx(i.uv), ddy(i.uv)).a;
    if (a < 0.5) discard;
  }
}

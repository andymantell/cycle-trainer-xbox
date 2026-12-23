// The depth pre-pass (Renderer::frame, before the lit scene): the world's
// depth alone, cut where world_ps cuts (the plants' leaves), so that
// world_ps then runs once per pixel rather than once per leaf card stacked
// over it. Its input is prepass_vs's.
#include "world.hlsli"

Texture2DArray surfaceTex : register(t3);  // (world_ps's: the bark's height)
SamplerState aniso : register(s0);
#include "bark.hlsli"

struct POut {
  float4 pos : SV_Position;
  nointerpolation uint mat : MATERIAL;
  float2 uv : TEXCOORD;
  float3 world : WORLDPOS;
  float3 nrm : NORMAL;
  nointerpolation float lodAt : LODAT;  // (lodCut: an instanced model's distance)
};

void main(POut i) {
  // As world_ps: a level of detail cross-fading (the same pixels).
  if (lodCut(i.world, i.pos.xy, i.lodAt)) discard;
  // As world_ps: a plant's cut-out (the ghost, drawn after, isn't here).
  [branch] if (i.mat >= kPlantMaterial && plants > 0.5) {
    // (Times upscale.x, as world_ps: the same cut to the bit.)
    const float2 duvx = ddx(i.uv) * upscale.x, duvy = ddy(i.uv) * upscale.x;
    const float3 dx = ddx(i.world) * upscale.x, dy = ddy(i.world) * upscale.x;  // (taken before any branch on them)
    float a = plantAlbedo.SampleGrad(aniso, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), duvx, duvy).a;
    if (a < 0.5) discard;
    // The bark's silhouette (bark.hlsli barkMarch): cut where the view's ray
    // leaves the limb before it meets the bark, so the lit pass (depth
    // equal) leaves it to what's behind.
    float3 toCam = camPos - i.world;
    if (leafEdgeCut(i.mat - kPlantMaterial, i.uv, cross(dx, dy), toCam, i.pos.xy)) discard;
    float dist = length(toCam);
    [branch] if (dist < kPomFar && materials > 0.5) {
      int strip = barkStrip(i.mat - kPlantMaterial, i.uv);
      [branch] if (strip >= 0) {
        float3 n = normalize(i.nrm);
        BarkMap m = barkMap(strip, i.uv, duvx, duvy, dx, dy, n);
        if (!barkMarch(m, n, toCam, dist, true)) discard;
      }
    }
  }
}

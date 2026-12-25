// The shade's light at a point of the lit world, for world_ps and grass_ps
// (and any other pass that has the world's root signature): the sky as far
// as the point sees it and the light of what hides it (sky_field.hlsli),
// or, with that off, the sky with the canopy overhead as before.
// After canopyShade. Reads with SampleLevel only.
#include "sky_field.hlsli"
Texture3D<float4> skyVisTex : register(t16);     // the grid: visibility (skyUnpack)
Texture3D<float4> skyLitTex : register(t17);     // and the light of what hides it
Texture2D<float> skyLandTex : register(t18);     // the land under the grid, from straight above (depth)
Texture2D<float4> skyWideTex : register(t19);    // the stage's land alone (core/sky_map.h)

struct SkyAt {
  float4 v;      // visibility (sky_field.hlsli)
  float3 lit;    // the light of what hides it
  float field;   // 1: these; 0: the three below, as before
  float open;    // how open to the sky, 0..1
  float3 over;   // the mean light from above
  float3 ground;
};

// p: the point, geomN: its surface's own facing; canopy, canopyLight: canopyShade's.
SkyAt skyAt(float3 p, float3 geomN, float canopy, float3 canopyLight) {
  SkyAt s;
  s.v = kOpenSky, s.lit = 0, s.field = 0.0;
  s.open = 1.0 - canopy;
  s.over = lerp(skyColor, canopyLight, canopy);
  s.ground = groundColor * (1.0 - 0.5 * canopy);
  [branch] if (skyField.x > 0.5) {
    s.field = 1.0;
    s.ground = groundColor;
    const float2 wuv = (p.xz - skyWide.xy) * skyWide.zw;
    [flatten] if (all(wuv > 0.0) && all(wuv < 1.0)) s.v = skyWideTex.SampleLevel(linearWrap, wuv, 0);
    // (What hides it out there is land, in the light the ground here is.)
    s.lit = groundColor * (0.6 * max(0.5 - s.v.x, 0.0));
    // (Off the surface by half the grid's spacing: a wall's own inside
    // mustn't count, nor the far side of a thin one.)
    const float3 q = p + geomN * float3(1.0, 0.3, 1.0);
    const float2 uv = (q.xz - canopyAt.xy) * canopyAt.z;
    const float edge = saturate(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * 10.0 - 0.2);
    [branch] if (edge > 0.0) {
      const float land = skyField.y - skyLandTex.SampleLevel(linearWrap, uv, 0) * skyField.z;
      const float over = q.y - land;
      const float3 at = float3(uv, skyLayerAt(over));
      float4 v;
      float3 lit;
      skyUnpack(skyVisTex.SampleLevel(linearWrap, at, 0), skyLitTex.SampleLevel(linearWrap, at, 0), v, lit);
      const float in_ = edge * (1.0 - smoothstep(kSkyTop, kSkyTop * 1.25, over));
      s.v = lerp(s.v, v, in_);
      s.lit = lerp(s.lit, lit, in_);
    }
    s.open = skyOpen(s.v);
    s.over = skyColor * s.open + hiddenLight(s.v, s.lit) * (1.0 - s.open);
  }
  return s;
}

// The light into the shade on a surface facing n there.
float3 skyShade(SkyAt s, float3 n) {
  float3 l;
  [branch] if (s.field > 0.5) {
    const float along = dot(n.xz, sunDir.xz) * rsqrt(max(dot(sunDir.xz, sunDir.xz), 1e-6));
    l = fieldLight(s.v, s.lit, n, skyColor, s.ground, skySide.rgb, along);
  } else {
    l = shadeLight(n, s.over, s.ground, s.open);
  }
  return l;
}

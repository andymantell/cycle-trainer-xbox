// Shared by the sward's shaders (grass2_vs, grass_ps) and the land's
// (world_ps grassGround): the wind's gusts, how the leaves thin with
// distance, and what the vertex shader hands the pixel shader.
#ifndef GRASS_HLSLI
#define GRASS_HLSLI

static const float2 kWindDir = float2(0.8, 0.6);  // (with --wind old; else windNow.xy)

// The gusts: 0..1 at a point on the land at time t. Fronts tens of metres
// apart rolling down the wind at about its speed, their lines wandering,
// and a shorter, quicker ripple over them: what shows on a hay field or a
// hillside of long grass as waves of lighter colour running across it.
// (The one wind's, where it is on: the gusts that move the trees, less
// where the land or the woods shelter it. lee: wind.hlsli windShelter there.)
float grassGust(float2 xz, float t, float2 lee) {
  [branch] if (oneWind()) return saturate(windGust(xz, t) * lee.y * smoothstep(0.0, 4.0, windNow.z));
  float a = dot(xz, kWindDir), b = dot(xz, float2(-kWindDir.y, kWindDir.x));
  float g = sin(a * 0.085 - t * 1.1 + 1.7 * sin(b * 0.05 + t * 0.13));
  float h = sin(a * 0.23 - t * 2.3 + 1.3 * sin(b * 0.11 - t * 0.31) + 2.0);
  return saturate(0.5 + 0.32 * g + 0.22 * h);
}

// The share of a patch's leaves that stand at this distance (core/grass.h:
// kSwardNear 9, kSwardFar 22, kSwardLite 0.5, kSwardFarKeep 0.22; a level's
// mesh holds the leaves ranked under its share, so this is never over it
// for a square whose nearest point is at that level's distance or more).
float swardDensity(float d) {
  return d < 9.0 ? lerp(1.0, 0.5, saturate((d - 4.0) / 5.0)) : lerp(0.5, 0.15, saturate((d - 9.0) / 13.0));  // (full to 4 m, then falling all the way: no flat stretch)
}

// The share of the finer leaves close by that stand at this distance
// (core/grass.h fineShare: kFineFull 5, the last of kFineEnds 20).
float fineDensity(float d) { return saturate((20.0 - d) / 15.0); }

struct GrassOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;       // its colour (sRGB); a: how much of the sun comes through it
  float3 nrm : NORMAL;
  float3 gn : GROUNDNRM;    // the land's own normal under it (the shadow maps' bias)
  float4 par : PARAMS;      // x: how far along the leaf; y: how open to the sky; z: how glossy
  float3 prevClip : PREVCLIP;  // last frame's clip x, y, w
  float2 lee : SHELTER;     // how much of the wind gets to its foot (wind.hlsli windShelter)
};
#endif

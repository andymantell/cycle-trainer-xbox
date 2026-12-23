// The grass (core/grass.h): one clump of blades drawn once per instance,
// lit by world_ps as the rest of the world (a normal per vertex, as the
// smooth land: renderer.cpp sets smoothShade for it). Two vertex streams:
// the clump's blade vertices, and per instance where a clump stands, its
// turn, height, width, colour and rank, and the land's normal there.
// drawPad (the per-draw constants) is how far from the camera the last
// blades have sunk into the ground (kGrassReach).
#include "world.hlsli"

struct GIn {
  float3 pos : POSITION;    // the blade's centre line: x, z metres; y, of the clump's height
  float4 col : COLOR;       // r, g: its facing (x, z); b: how light; a: how dry
  float3 side : NORMAL;     // across to this edge: half the blade's width (metres)
  uint4 mat : MATERIAL;
  float2 uv : TEXCOORD;     // x: how far up the blade; y: its random number
  float3 at : POSITION1;    // where the clump stands
  float4 tint : COLOR1;     // its colour (sRGB); a: its rank, for thinning out with distance
  float3 shape : NORMAL1;   // x: turn (radians), y: height (metres), z: width (of 1)
  uint4 imat : MATERIAL1;
  float2 ground : TEXCOORD1;  // the land's normal there, x and z
};

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float3 prevClip : PREVCLIP;  // last frame's clip x, y, w
  float2 uv : TEXCOORD;
  nointerpolation float lodAt : LODAT;  // (lodCut: an instanced model's distance, detail_vs; 0 else)
  float2 lee : SHELTER;  // (world_ps: how much of the wind gets here)
};

// Where this vertex is at time t (the wind moves it), and how tall the
// clump stands at this distance (0: sunk away).
// push: the bike's wake there (world.hlsli wakePush): the blade leans away
// from it, from the foot, the tip most.
float3 bladeAt(GIn v, float t, float height, float widen, float3 push) {
  float c = cos(v.shape.x), s = sin(v.shape.x);
  float2 xz = v.pos.xz * v.shape.z;
  float2 sd = v.side.xz * v.shape.z * widen;
  float2 r = float2(c * xz.x - s * xz.y, s * xz.x + c * xz.y) + float2(c * sd.x - s * sd.y, s * sd.x + c * sd.y);
  // Standing on the slope: each blade's foot on the land's plane, not the clump's middle.
  float3 gn = float3(v.ground.x, sqrt(saturate(1.0 - dot(v.ground, v.ground))), v.ground.y);
  float footY = -(gn.x * r.x + gn.z * r.y) / max(gn.y, 0.5);
  // The wind: the tips sway, in slow gusts rolling across the field.
  float up = v.uv.x * v.uv.x;
  float phase = dot(v.at.xz, float2(0.23, 0.17)) + frac(v.uv.y) * 2.0;  // (a flower's stalk: 1 + its number, its head 2 +)
  float gust = 0.6 + 0.4 * sin(t * 0.7 + dot(v.at.xz, float2(0.05, 0.03)));
  float2 wind = float2(sin(t * 1.9 + phase), cos(t * 1.4 + phase * 1.3) * 0.5) * (0.1 * height * gust * up);
  float3 p = float3(r.x + wind.x, footY + v.pos.y * height, r.y + wind.y);
  // Brushed aside: turned about the foot away from the bike, by up to about
  // 70 degrees (the top half of the blade the most).
  float lean = length(push);
  if (lean > 0.0) {
    float a = lean * 1.2 * (0.6 + 0.4 * v.uv.x);
    float y = v.pos.y * height;
    float2 way = push.xz / lean;
    p.xz += way * (y * sin(a));
    p.y -= y * (1.0 - cos(a));
  }
  return v.at + p;
}

VOut main(GIn v) {
  VOut o;
  float reach = drawPad;
  float dist = length(camPos.xz - v.at.xz);
  // Out past half the reach the clumps thin out, by rank, each sinking
  // into the ground as it goes, none left by the reach itself.
  float thin = saturate((reach - dist) / (0.65 * reach));
  float stand = saturate((thin - v.tint.a) * 6.0);
  float height = v.shape.y * stand;
  // (Wider far off, so a blade still covers a pixel and doesn't shimmer.)
  float widen = clamp(1.0 + dist / 9.0, 1.0, 4.0);
  float3 push = wakePush(v.at, 0.85);  // (the bars, the legs: 0.85 m either side of the line)
  float3 p = bladeAt(v, time, height, widen, push);
  float3 q = bladeAt(v, prevTime, height, widen, push);

  // The blade's face, turned to whichever side the camera sees, then most
  // of the way to the land's own normal: a meadow is lit like the ground
  // it covers, the blades only roughening it.
  float c = cos(v.shape.x), s = sin(v.shape.x);
  float2 f = v.col.rg * 2.0 - 1.0;
  float3 face = normalize(float3(c * f.x - s * f.y, 0.25, s * f.x + c * f.y));
  if (dot(face, camPos - p) < 0.0) face = -face;
  float3 gn = float3(v.ground.x, sqrt(saturate(1.0 - dot(v.ground, v.ground))), v.ground.y);
  o.nrm = normalize(lerp(face, gn, 0.6));

  // Its colour: the clump's, a dry blade straw-pale, dark down in the tuft.
  // (Dry blades paler and greyer, not yellower; the land's own colour on
  // average, so the meadow meets the bare texture past the reach unseen.)
  float luma = dot(v.tint.rgb, float3(0.3, 0.55, 0.15));
  float3 dry = lerp(v.tint.rgb, luma.xxx, 0.45) * 1.06;
  o.col = float4(saturate(lerp(v.tint.rgb, dry, v.col.a) * (0.62 + 0.4 * v.col.b)), 0.99);
  // A wild flower (core/grass.cpp flowerSoup): its head in the instance's
  // colour, facing the sky; its stalk a leafy green.
  if (v.uv.y >= 2.0) {
    o.col = float4(v.tint.rgb, 0.99);
    o.nrm = normalize(lerp(gn, float3(0, 1, 0), 0.5));
  } else if (v.uv.y >= 1.0) {
    o.col = float4(float3(0.24, 0.32, 0.12) * (0.62 + 0.4 * v.col.b), 0.99);  // (srgb, as the tints)
  }
  o.world = p;
  o.mat = 0;
  o.matA = 0;
  o.matB = 0;
  o.uv = 0;
  o.pos = mul(viewProj, float4(p, 1.0));
  o.prevClip = mul(prevViewProj, float4(q, 1.0)).xyw;
  o.pos.xy += jitter * o.pos.w;
  o.lodAt = 0.0;
  o.lee = windShelter(o.world.xz);
  return o;
}

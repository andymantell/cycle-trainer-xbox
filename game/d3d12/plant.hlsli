// The instanced plants (core/detail.h: the trees and the woods' floor), lit
// once a pixel (core/detail.h gPlantLight). The graphics card shades in
// blocks of 2 x 2 pixels, so a leaf a pixel or two across runs its shader
// four times for the one or two pixels it covers, and world_ps is by far the
// longest there is. So the leaves only write down what they are, in two
// targets (plant_ps), and their light is worked out afterwards over the
// whole screen, once for each pixel a plant is left showing in
// (plant_light_ps), through world_ps's own lit().
//
// Here: what a plant is at a pixel, and how it is written down.
#define PLANT_PASS 1
#include "world_ps.hlsl"

// What lit() needs of a plant.
struct Plant {
  Surface surf;
  float3 geomN;
  float trans;
};

// As world_ps's main has it for a plant (its cut-out, its material, the wet).
Plant plantAt(VOut i, Grads g) {
  const float2 duvx = ddx(i.uv) * upscale.x, duvy = ddy(i.uv) * upscale.x;
  if (lodCut(i.world, i.pos.xy, i.lodAt)) discard;
  const float4 pa = plantAlbedo.SampleGrad(aniso, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), duvx, duvy);
  if (pa.a < 0.5) discard;
  const float3 toCam = camPos - i.world;
  Plant p;
  p.surf = plantMaterial(i, pa, g, toLinear(i.col.rgb), duvx, duvy, toCam, length(toCam), p.trans);
  p.surf.albedo *= 1.0 - 0.15 * weather.y;
  p.surf.rough *= 1.0 - 0.35 * weather.y;
  p.geomN = normalize(i.nrm);
  return p;
}
Grads gradsAt(VOut i) {
  Grads g;
  g.dx = ddx(i.world) * upscale.x;
  g.dy = ddy(i.world) * upscale.x;
  return g;
}
float2 motionAt(VOut i) {
  return (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
}

// A direction as two numbers, 0..1 (an octahedron unfolded).
float2 octOf(float3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  const float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return (n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * s) * 0.5 + 0.5;
}
float3 ofOct(float2 e) {
  e = e * 2.0 - 1.0;
  float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
  const float t = saturate(-n.z);
  n.x += n.x >= 0.0 ? -t : t;
  n.y += n.y >= 0.0 ? -t : t;
  return normalize(n);
}

// Written down, 16 bits a number. a: the colour (half floats, as the scene's
// target keeps it), occlusion and translucency (8 bits each); b: the bumpy
// normal, the plant's own (8 bits a side), and 0x8000 + how rough. b.w is 0
// where no plant is.
void writeDown(Plant p, out uint4 a, out uint4 b) {
  const uint3 colour = f32tof16(p.surf.albedo);
  const uint ao = uint(saturate(p.surf.ao) * 255.0 + 0.5), through = uint(saturate(p.trans) * 255.0 + 0.5);
  const uint2 n = uint2(octOf(p.surf.n) * 65535.0 + 0.5), gn = uint2(octOf(p.geomN) * 255.0 + 0.5);
  const uint rough = uint(saturate(p.surf.rough) * 32767.0 + 0.5);
  a = uint4(colour.x, colour.y, colour.z, ao | (through << 8));
  b = uint4(n.x, n.y, gn.x | (gn.y << 8), 0x8000 | rough);
}
Plant readBack(uint4 a, uint4 b) {
  Plant p;
  p.surf.albedo = f16tof32(a.xyz);
  p.surf.ao = (a.w & 255) / 255.0;
  p.trans = (a.w >> 8) / 255.0;
  p.surf.n = ofOct(b.xy / 65535.0);
  p.geomN = ofOct(float2(b.z & 255, b.z >> 8) / 255.0);
  p.surf.rough = (b.w & 0x7FFF) / 32767.0;
  p.surf.height = 0.0;
  return p;
}

// The one wind (core/wind.h; Frame windNow, windSpot, windMap), for anything
// with the frame's constants. Metres a second. All 0 with --wind old: then
// each thing moves as it did before there was one.
#ifndef WIND_HLSLI
#define WIND_HLSLI
#include "wind_field.hlsli"

// WIND_PARTS: which shaders have the one wind compiled in at all (1 the
// vertex shaders, 2 the pixel shaders, 4 the shelter map's reads), so a
// build without one of them can be timed against a build with it.
#ifndef WIND_PARTS
#define WIND_PARTS 2
#endif
#ifdef WIND_PIXEL
bool oneWind() { return (WIND_PARTS & 2) != 0 && windSpot.w > 0.5; }
#else
bool oneWind() { return (WIND_PARTS & 1) != 0 && windSpot.w > 0.5; }
#endif

float2 windCell(uint x, uint z) {
  const uint i = z * 16 + x;
  const uint two = windMap[i >> 3][(i >> 1) & 3];
  const uint v = (i & 1) ? two >> 16 : two & 0xffff;
  return float2(float(v & 255), float(v >> 8)) * (1.6 / 255.0);  // (core/wind.cpp kFull)
}
// How much of the wind gets here: x at the tree tops (hills shelter what is
// behind them, a ridge catches more), y near the ground (and the woods too).
#if WIND_PARTS & 4
float2 windShelter(float2 xz) {
  const float2 q = clamp((xz - windSpot.xy) * windSpot.z - 0.5, 0.0, 15.0);
  const uint2 c = min(uint2(q), 14);
  const float2 f = q - float2(c);
  return lerp(lerp(windCell(c.x, c.y), windCell(c.x + 1, c.y), f.x), lerp(windCell(c.x, c.y + 1), windCell(c.x + 1, c.y + 1), f.x), f.y);
}
#else
float2 windShelter(float2 xz) { return float2(1, 1); }
#endif
// The gust alone, 0..1.
float windGust(float2 xz, float t) {
  return windGustAt(dot(xz, windNow.xy), dot(xz, float2(-windNow.y, windNow.x)), t);
}
// The wind at the tree tops, and near the ground.
// lee: windShelter there, for who has it already (a pixel shader has its
// vertices' own, VOut.lee).
float windOver(float2 xz, float t, float2 lee) {
  return oneWind() ? windNow.z * lee.x * windFactor(windNow.w, windGust(xz, t)) : 0.0;
}
float windLow(float2 xz, float t, float2 lee) {
  return oneWind() ? windNow.z * lee.y * windFactor(windNow.w, windGust(xz, t)) : 0.0;
}
float windOver(float2 xz, float t) { return windOver(xz, t, windShelter(xz)); }

// How far a crown is carried (x, z; metres, times how much the vertex
// sways) in a wind of w m/s: leaning with the gust, rocking slowly about
// that, the boughs quicker and less. p: where in the world.
float2 crownSway(float3 p, float w, float t) {
  const float k = min(w / 8.0, 1.5);
  const float rock = sin(t * 1.5 + p.x * 0.31 + p.z * 0.17), over = cos(t * 1.2 + p.z * 0.27 + p.x * 0.11);
  const float bough = sin(t * 2.9 + p.x * 0.83 - p.z * 0.71 + p.y * 0.6);
  return windNow.xy * (0.3 * k * k + k * (0.2 * rock + 0.08 * bough)) + float2(-windNow.y, windNow.x) * (k * (0.13 * over + 0.05 * bough));
}
#endif

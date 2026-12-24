// The one wind (core/wind.h; Frame windNow, windSpot, windTops, windNear), for anything
// with the frame's constants. Metres a second. All 0 with --wind old: then
// each thing moves as it did before there was one.
#ifndef WIND_HLSLI
#define WIND_HLSLI
#include "wind_field.hlsli"

bool oneWind() { return windSpot.w > 0.5; }

// How much of the wind gets here: x at the tree tops (hills shelter what is
// behind them, a ridge catches more), y near the ground (and the woods too).
// Between the points round the camera; past them, as the nearest has it.
// Never look a map up in the constants by a vertex's own place here: a 16 x
// 16 one, read that way by the vertex shaders, took the woods from 14.5 to
// 90 ms of GPU time on the Xbox, with the wind off too (2026-12-23). These
// rows are all read, always, by numbers known when it is compiled.
float2 windShelter(float2 xz) {
  const float2 q = clamp((xz - windSpot.xy) * windSpot.z, 0.0, 3.0);
  const float4 at = float4(0, 1, 2, 3);
  const float4 i = saturate(1.0 - abs(q.x - at)), j = saturate(1.0 - abs(q.y - at));
  return float2(dot(j, float4(dot(windTops[0], i), dot(windTops[1], i), dot(windTops[2], i), dot(windTops[3], i))),
                dot(j, float4(dot(windNear[0], i), dot(windNear[1], i), dot(windNear[2], i), dot(windNear[3], i))));
}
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

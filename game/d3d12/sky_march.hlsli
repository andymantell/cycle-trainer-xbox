// What sky_sun_cs and sky_trace_cs share: the columns (sky_columns_cs) and
// the land under them, read in metres from the maps' top.
//   a: x the maps' span (m), y their near plane, z their depth (m), w the columns' texels a side
#ifndef SKY_MARCH_HLSLI
#define SKY_MARCH_HLSLI
#include "post_cs.hlsli"

// at: metres from the maps' corner. (The columns are kept times their cover,
// so that a crown's edge isn't mixed with the nothing beside it.)
float4 columnAt(float2 at) {
  float4 k = tex0.SampleLevel(linearClamp, at / a.x, 0);
  k.xyw /= max(k.z, 1e-3);
  return k;
}
float landAt(float2 at) { return -(a.y + tex2.SampleLevel(linearClamp, at / a.x, 0).r * a.z); }
// Less of what stands near the maps' edge, so that nothing comes into
// them all at once as they move along with the rider.
float inMap(float2 at) {
  const float2 e = min(at, a.x - at);
  return saturate(min(e.x, e.y) / 8.0);
}
// How much light a stretch of a column stops: solid all of it, leaves by
// the metres of them it passes through.
static const float kLeafStops = 0.16;  // per metre: 12 m of crown lets a seventh through
float stops(float4 column, float metres) { return column.z * lerp(1.0, 1.0 - exp(-kLeafStops * metres), column.w); }
#endif

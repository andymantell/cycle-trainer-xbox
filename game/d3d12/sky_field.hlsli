// How much of the sky each point round the rider can see, which way, and
// the light of what hides the rest: the walls of a gorge, a house, the
// side of a wood, a porch's roof. Worked out over the land and everything
// standing on it (sky_trace_cs) on a grid of points kept with the canopy
// map, and further off from the land alone (core/sky_map.h).
//
// A point holds the open sky's visibility over all directions as its mean
// and its first moments: v.x + dot(v.yzw, n) is the share of a surface
// facing n's light that open sky gives (0.5 + 0.5 n.y on a plain), and the
// light coming from what hides it, times how much it hides (the upper half
// only: below is the ground's bounce, as it was). On a plain it all comes
// out as shadeLight has it, so nothing in the open changes.
#ifndef SKY_FIELD_HLSLI
#define SKY_FIELD_HLSLI
static const float kSkyLayers = 14.0;  // (renderer.cpp kSkyLayers; sky_trace_cs)
static const float kSkyTop = 48.0;     // metres over the land the grid goes up to (renderer.cpp kSkyTop)
static const float kSkyDepth = 179.0;  // metres the land map's depth spans (renderer.cpp)
static const float4 kOpenSky = float4(0.5, 0.0, 0.5, 0.0);

// The layers bunch towards the ground: 0.06 m, 0.6, 1.5, 3 .. 45.
float skyLayerAt(float over) { return clamp(sqrt(saturate(over / kSkyTop)), 0.5 / kSkyLayers, 1.0 - 0.5 / kSkyLayers); }

// The grid's two textures as read, with the points inside solid things
// left out (they are stored weighted by almost nothing: t1.a).
void skyUnpack(float4 t0, float4 t1, out float4 v, out float3 lit) {
  const float k = 1.0 / max(t1.a, 1e-4);
  v = t0 * k;
  lit = t1.rgb * k;
}

// The share of the light on a surface facing n that open sky gives, and
// the share that what hides it gives.
float skyShare(float4 v, float3 n) { return clamp(v.x + dot(v.yzw, n), 0.0, 1.0); }
float hiddenShare(float4 v, float3 n) { return max(n.y * 0.5 + 0.5 - skyShare(v, n), 0.0); }
// The mean light of what hides the sky.
float3 hiddenLight(float4 v, float3 lit) { return lit / max(0.5 - v.x, 0.01); }
// How open to the sky a level surface there is, 0..1.
float skyOpen(float4 v) { return saturate(v.x + v.z); }

// The light into the shade on a surface facing n. (The ground's own bounce
// dims with the sky and sun that light it.)
float3 fieldLight(float4 v, float3 lit, float3 n, float3 sky, float3 ground, float3 side, float along) {
  const float open = skyOpen(v);
  return max(sky * skyShare(v, n) + side * (along * open) + hiddenLight(v, lit) * hiddenShare(v, n) +
                 ground * ((0.5 - n.y * 0.5) * (0.4 + 0.6 * open)),
             0.0);
}
#endif

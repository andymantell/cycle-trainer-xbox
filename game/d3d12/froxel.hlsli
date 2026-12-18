// The volumetric fog's grid (realism step 5): the view frustum cut into
// cells ("froxels"), kFroxW x kFroxH across the screen and kFroxD deep,
// out to the reach (world.hlsli fogVol.x, renderer.cpp kFroxReach). The
// slices are closer together near the camera (depth goes as the square of
// the slice), where the mist round the rider needs them.
//
// Both grids (the light and density put in each cell, froxel_ps; and that
// summed from the camera out, froxel_cs) are 2D pictures, the slices one
// under the other: kFroxW wide, kFroxH * kFroxD tall. (So they go through
// the same 2D slots as every other pass; resolve_cs reads the summed one.)
#ifndef FROXEL_HLSLI
#define FROXEL_HLSLI

static const int kFroxW = 240, kFroxH = 135, kFroxD = 64;

// The depth (m along the view ray) at slice coordinate s (0..kFroxD).
float froxDepth(float s, float reach) {
  float t = s / float(kFroxD);
  return reach * t * t;
}
// And back: the slice coordinate at depth d.
float froxSlice(float d, float reach) { return sqrt(saturate(d / reach)) * float(kFroxD); }

// The weather's mist at p (extinction per metre), for the fog's cells and
// the beams (shafts_ps): as thick as world_ps's at that height (mistAt,
// weather.w), times drifts: the broad ones world_ps has (hundreds of
// metres, slow) and, in 3D, banks tens of metres long lying flatter than
// they stand tall, wisps a few metres across at their edges, carried on
// the wind. (For the world's shaders: define FROXEL_MIST after world.hlsli.)
#ifdef FROXEL_MIST
float fhash(float3 p) {
  p = frac(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return frac((p.x + p.y) * p.z);
}
float fnoise(float3 p) {
  float3 i = floor(p), f = frac(p);
  float3 u = f * f * (3.0 - 2.0 * f);
  float lo = lerp(lerp(fhash(i), fhash(i + float3(1, 0, 0)), u.x), lerp(fhash(i + float3(0, 1, 0)), fhash(i + float3(1, 1, 0)), u.x), u.y);
  float hi = lerp(lerp(fhash(i + float3(0, 0, 1)), fhash(i + float3(1, 0, 1)), u.x),
                 lerp(fhash(i + float3(0, 1, 1)), fhash(i + float3(1, 1, 1)), u.x), u.y);
  return lerp(lo, hi, u.z);
}
float n2(float2 q) { return fnoise(float3(q, 0.5)); }

float mistDensity(float3 p) {
  float mist = 0.0;
  [branch] if (weather.w > 0.0) {
    float broad = 0.65 + 0.7 * n2(p.xz / 260.0 + time * 0.004);
    float3 w = p * float3(1.0 / 45.0, 1.0 / 14.0, 1.0 / 45.0) + float3(time * 0.02, time * 0.004, time * 0.012);
    float banks = fnoise(w) * 0.62 + fnoise(w * 2.9 + 5.1) * 0.26 + fnoise(p / 4.5 + float3(time * 0.09, 0.0, time * 0.05)) * 0.12;
    // (A thin mist stays between the banks (0.2: at 0.4 the banks faded,
    // Xbox 01ca0a0), or a misty wood came out dark
    // and clear: Xbox 82af736. Mean about 1, so the mist's amount over a
    // stretch stays the weather's.)
    float drift = 0.2 + 2.1 * saturate((banks - 0.4) * 3.2);
    mist = weather.w * broad * drift * min(1.0, exp(-(p.y - mistAt.x) / mistAt.y));
  }
  return mist;
}
#endif
#endif

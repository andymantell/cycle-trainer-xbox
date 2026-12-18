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

#endif

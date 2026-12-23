// Where the sun's shadow maps lie each frame. Plain maths, no GPU, so the
// tests can check that they hold still.
#pragma once
#include "rl.h"
#include "scene.h"

constexpr int kCascades = 3;  // shadow maps: near the rider, the middle distance, the whole block

// The sun's shadow maps. The last covers what the game asks for (the
// block round the rider, shadowCentre and shadowExtent) as the one map
// used to; the first two are slices of the camera's view, near then
// middle, each in a sphere so its size doesn't change as the camera turns,
// and moved in whole texels so its edges don't crawl. A slice as big as
// the whole map (the camera far off) isn't used.
struct Cascades {
  Matrix viewProj[kCascades];  // OpenGL clip space, as the culling wants
  float biasUnit[4] = {};
  float texel[4] = {};
  // The near slices' spheres: the centre, the radius the map was made for,
  // and the least radius that holds the slice (sphere: not snapped).
  Vector3 centre[kCascades]{};
  float radius[kCascades] = {}, tight[kCascades] = {};
};

// keep (gShadowFade): the near maps' radii as they were (keep[i], 0:
// none) unless the slice has outgrown them or shrunk well inside, and new
// ones a tenth over what the slice needs. Their scale then holds still
// (their texels changed size, and every shadow edge in them moved, each
// time the chase camera's distance from the rider crossed a whole metre),
// and a kept map still holds the slice as the camera moves on a little.
// anchor (gShadowSteady): a point of each map's texel grid, last frame's
// centre; the grid is laid from it, and it is moved on to this frame's. Laid
// from the world's origin, a kilometre or two off, the smallest turn of the
// sun (a morning's or evening's, every metre ridden) slid the whole grid by
// several texels and every shadow edge fell on new ones: all the shadows
// flickered as you rode. From a point close by, the same turn moves it by a
// centimetre or two. With the sun still, both hold the same grid from frame
// to frame.
Cascades cascadesFor(const Camera3D& cam, float aspect, float nearPlane, Vector3 dir, Vector3 centre, float extent,
                     int size, const float* keep = nullptr, Vector3* anchor = nullptr);

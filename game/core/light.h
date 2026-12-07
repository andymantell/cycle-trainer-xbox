// The scene's light and the lens it is seen through: what a biome or the
// time of day sets, and what the renderer reads. Plain data.
#pragma once
#include "camera.h"
#include "rl.h"

struct Light {
  Vector3 sunDir = {-0.55f, 0.62f, -0.56f};  // towards the sun: low, from the front left
  Vector3 sunColor = {1.55f, 1.32f, 1.05f};
  Vector3 skyColor = {0.42f, 0.52f, 0.68f};
  Vector3 groundColor = {0.30f, 0.26f, 0.20f};
  Color skyTop = {118, 170, 222, 255}, skyHorizon = {226, 236, 238, 255};
  float haze = 1;  // how thick the air is: 2 brings the distance haze in to half as far
  float glow = 0;  // night: this much of their own light from the brightest colours (signs, windows, lamps, road paint)
  float varnish = 0;  // desert varnish: dark streaks down steep rock faces, 0..1
};

struct Lens {
  float focusY = 0.5f;  // screen height of the sharp band, 0 top .. 1 bottom
  float bandHalf = 0.07f;
  float radius = 7.0f;  // blur radius in pixels at 1080p
  float fade = 0;       // white-out for stage changes
  // The clip planes and haze; fogEnd 0 takes them from how far the camera
  // is from its target (the overview's, see overviewDepth).
  DepthRange depth{1, 60000, 0, 0};
};

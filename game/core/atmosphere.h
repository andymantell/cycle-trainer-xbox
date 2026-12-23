// The sky as air scatters sunlight: Rayleigh (the blue) and Mie (the haze
// round the sun), single scattering through an Earth-sized atmosphere,
// after Hillaire's "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique" (2020); and the light scattered on again and again
// before it reaches the eye (his multiple-scattering term), which fills
// the sky away from a low sun and pales it towards the horizon.
//
// The renderer integrates this on the GPU (d3d12/atmosphere.hlsli, the
// same numbers) into a small sky-view table each frame; this copy is for
// the CPU: to scale the sky to each biome's look, and for the tests.
#pragma once
#include "rl.h"

namespace atmosphere {

// Radiance seen looking along dir (unit, y up) from a viewer near the
// ground, for a sun of unit illuminance towards sunDir (unit). Linear RGB.
Vector3 skyRadiance(Vector3 dir, Vector3 sunDir, int steps = 24);

// Whether the repeated scattering is in (--sky-bounce on; off, as
// before, until it has been compared: single only).
extern bool gSkyBounce;
// The light arriving at a height from everywhere but straight from the sun,
// scattered twice or more, over 4 pi: kBounceRows heights (bounceHeight),
// for a sun this far up (its direction's y). Off: all 0.
constexpr int kBounceRows = 8;
float bounceHeight(int row);  // km
void skyBounce(float sunUp, Vector3 out[kBounceRows]);

// What fraction of the sun's light gets through the air to a viewer near
// the ground, for a sun towards sunDir (unit): white overhead, reddened
// and dimmed low down, 0 below the horizon. Linear RGB.
Vector3 sunlight(Vector3 sunDir);

// What the renderer multiplies the sky by so it sits with a biome's
// colours: the horizon, looking across the sun, comes out as `horizon`
// (linear, before the tone curve), with half of the biome's tint kept.
Vector3 skyScale(Vector3 sunDir, Vector3 horizon);

}  // namespace atmosphere

// The sky's light into the shade, worked out from the sky that is drawn
// (atmosphere.h, scaled to the biome; the clouds in it) instead of set by
// hand: blue from the open sky, paler with the cumulus in it, warmer and
// brighter on the side the sun is.
//
// Kept to what the shaders can use for next to nothing: the light on a
// surface facing up (`up`), as Light::skyColor was, and how much more a
// wall facing the sun's side gets than one facing away (`side`, times the
// normal along the sun's bearing). The sky is the same either side of the
// sun, so those two and the ground's bounce are all of its first-order
// spherical harmonics. Linear light, as Light::sunColor.
#pragma once
#include "light.h"

struct SkyLight {
  Vector3 up{0, 0, 0}, side{0, 0, 0};
};

// By day only (Light::glow 0). About a tenth of a millisecond: work it out
// again when the light changes, not every frame.
SkyLight skyLight(const Light& l);

// How far the sky is closed over to an even deck, 0..1, by the weather's
// cloud: there its light is the weather's own (Light::skyColor, which the
// drawn deck is lit by too: clouds_cs).
float skyDeck(float cloud);

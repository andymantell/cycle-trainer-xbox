// The gusts of the one wind that moves everything (core/wind.h): the maths
// alone, in words HLSL and C++ both read, so the leaf the shader bends, the
// leaf core/particles.cpp blows along and the gust the rider hears are the
// same gust. Included by wind.hlsli and by core/wind.cpp.
#ifndef WIND_FIELD_HLSLI
#define WIND_FIELD_HLSLI

// How hard it is gusting, 0..1 (about 0.5 on average), at a point `along`
// metres down the wind and `across` metres to its side, at time t: fronts
// some 70 m apart rolling down the wind at 13 m/s, their lines wandering; a
// shorter, quicker ripple over them; and lulls and blows a few hundred
// metres long that come and go over most of a minute.
// The strength of the wind must never go into the phases (nor may the
// wind's way change during a stage): the fronts would race.
inline float windGustAt(float along, float across, float t) {
  float g = sin(along * 0.085f - t * 1.1f + 1.7f * sin(across * 0.05f + t * 0.13f));
  float h = sin(along * 0.23f - t * 2.3f + 1.3f * sin(across * 0.11f - t * 0.31f) + 2.0f);
  float blow = 0.5f + 0.5f * sin(along * 0.016f - t * 0.17f + 1.3f * sin(across * 0.009f + t * 0.05f));
  return saturate(0.2f + 0.6f * blow + (0.3f * g + 0.17f * h) * (0.45f + 0.75f * blow));
}

// The wind's speed there, of the mean: gusty 0 steady, 0.5: from half to
// half as much again.
inline float windFactor(float gusty, float gust) { return 1.0f + gusty * (2.0f * gust - 1.0f); }

#endif

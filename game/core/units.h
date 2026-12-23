// The units riders read: miles, miles an hour and, for short stretches,
// yards, as on British roads. Heights stay in metres. Only for words on a
// screen: rides, bests, the FIT file and the trainer all stay metric.
#pragma once
#include <cmath>
#include <cstdio>
#include <string>

inline constexpr float kMetresPerMile = 1609.344f, kMetresPerYard = 0.9144f;
inline float toMiles(float metres) { return metres / kMetresPerMile; }
inline float toMph(float metresPerSec) { return metresPerSec * 3600 / kMetresPerMile; }
inline float kmhToMph(float kmh) { return toMph(kmh / 3.6f); }

// "3.7 mi"
inline std::string milesText(float metres) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f mi", double(toMiles(metres)));
  return b;
}
// "870 yd", to the nearest ten.
inline std::string yardsText(float metres) {
  return std::to_string(int(std::lround(metres / kMetresPerYard / 10)) * 10) + " yd";
}
// How far is left of something: miles, then yards from half a mile.
inline std::string toGoText(float metres) {
  return toMiles(metres) < 0.55f ? yardsText(metres) : milesText(metres);
}
// A speed to reach, in whole mph: never rounded to below it, bar a hair.
inline int targetMph(float kmh) { return int(std::ceil(kmhToMph(kmh) - 0.15f)); }

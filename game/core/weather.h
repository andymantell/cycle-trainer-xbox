// Weather and the time of day. Each stage has a weather, picked to suit
// its place (a misty morning in the Autumn woods, a golden evening in the
// red rock, showers on the moor, never rain in the dunes) or chosen on the
// ride screen. The weather turns the biome's own light (tuned for a fair
// day) into that day's: where the sun stands and what colour it comes
// through the air, how much cloud, mist lying in the low ground, rain,
// and how wet the ground is. The renderer reads it all from Light.
#pragma once

#include <cmath>
#include <cstdint>

#include "course.h"
#include "light.h"

enum class WeatherKind : uint8_t { Fair, Morning, Evening, Overcast, Showers, AfterRain };
constexpr int kWeatherKinds = 6;

// The ride screen's Weather setting: 0 "As it comes" (each stage's weather
// picked to suit its place), then 1 + a WeatherKind.
constexpr int kWeatherSettings = kWeatherKinds + 1;
const char* weatherSettingName(int setting);  // "As it comes", "Fair", "Misty morning", ...
const char* weatherName(WeatherKind w);       // "Misty morning"
const char* weatherKey(WeatherKind w);        // "morning", for --weather
bool weatherFromKey(const char* key, WeatherKind* out);

// How likely a weather is in a biome, relative to the others there (0:
// never: no rain in the dunes, the canyon or the snow).
float weatherWeight(BiomeId b, WeatherKind w);

// Stage `index`'s weather: the setting's own where the biome can have it
// (else the nearest it can: showers become overcast, then fair), or with
// "As it comes", one picked by the biome's weights from the ride's seed.
WeatherKind stageWeather(int setting, BiomeId b, unsigned rideSeed, int index);

// The biome's light (`base`, a fair day's) under a weather. groundY: the
// height of the stage's low ground (world y, metres), where a morning's
// mist lies.
// ahead: the bearing (radians, atan2(z, x)) the stage's trail heads, if
// known: a morning's or evening's low sun is put ahead of the rider, a
// little to one side, rather than wherever the biome's fair-day sun is.
Light weatherLight(const Light& base, BiomeId b, WeatherKind w, float groundY, float ahead = NAN);

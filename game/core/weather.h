// Weather and the time of day. Each stage has a weather, picked to suit
// its place (a misty morning in the Autumn woods, a golden evening in the
// red rock, showers on the moor, never rain in the canyon) or chosen on the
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
// never: no rain in the canyon or the snow).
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
// along: how far along the stage the rider is (0 its start .. 1 its finish):
// the weather and the sun move on as they ride (the mist burning off, the
// sun going down, a shower passing over). NAN: held at its most typical.
Light weatherLight(const Light& base, BiomeId b, WeatherKind w, float groundY, float ahead = NAN, float along = NAN);

// The rain falling and how wet the ground is (both 0..1, as Light's), the
// part of weatherLight the sound follows: cheap enough for every frame.
// along: as weatherLight's.
struct RainNow {
  float rain = 0, wet = 0;
};
RainNow weatherRain(WeatherKind w, float along = NAN);
constexpr float kShowerRain = 0.75f;  // the rain at a shower's heaviest

// The volumetric clouds a light calls for (d3d12/cloud_shape.hlsli, which
// draws them; tools/clouds/preview.js to see them off the Xbox). From the
// weather's cloud and rain: a fair day's big, separate cumulus; morning,
// evening and after rain more of them; overcast a lower, closed deck
// (stratocumulus); showers towering, dark-based cumulonimbus with rain
// hanging under them, gaps between.
struct CloudLook {
  float cover = 0.55f;    // 0..1: how much of the sky the cells take
  float base = 1100;      // the cloud's flat base, metres above the camera
  float top = 3600;       // the tallest cells' tops
  float sigma = 0.05f;    // extinction per metre at full density
  float baseShade = 0.45f;  // the sky's light into the bases, against the tops'
  float rain = 0;         // rain curtains under the big cells, 0..1
  float sunKeep = 1;      // how much of the sun above the cloud the weather took off the land to give back to the tops
};
CloudLook cloudLook(const Light& l);

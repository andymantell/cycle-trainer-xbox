#include "lighting.h"

#include <algorithm>
#include <cmath>

bool gContactShadows = false;  // (off by default: barely visible on the Xbox for 0.1-0.7 ms, 16 Dec)
bool gToneFilm = true;
bool gFarCover = true;
bool gLodFade = true;
int gLodFadeParts = kFadeAll;
bool gShadowFade = true;
bool gShadowSteady = true;
float gSoftShadows = 1.0f;
float gCloudBeams = 1.0f;
float gRoughLight = 1.0f;
float gBedLight = 1.0f;
float gSnowSparkle = 1.0f;
float gMossShells = 1.0f;
bool gForestFloor = true;
bool gSkyLight = true;
bool gLeafLight = true;
bool gWetMirrors = true;
bool gLightMoves = true;
int gWeatherFronts = 1;
bool gWaterChop = true;
bool gRealWater = true;
bool gFarCrags = true;

namespace tone {
namespace {
constexpr float kKnee = 0.8f;
// (tone.hlsli's kFilm*.)
constexpr float kGain = 1.72f, kM = 0.22f, kLen = 0.4f, kToe = 1.33f;
constexpr float kL0 = (1 - kM) * kLen, kS0 = kM + kL0, kCP = -1 / (1 - kS0);
float smooth(float e0, float e1, float x) {
  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}
float filmCurve(float x) {
  x = std::max(x, 0.0f);
  const float w0 = 1 - smooth(0, kM, x), w2 = x >= kS0 ? 1.0f : 0.0f, w1 = 1 - w0 - w2;
  const float toe = kM * std::pow(x / kM, kToe);
  const float shoulder = 1 - (1 - kS0) * std::exp(kCP * (x - kS0));
  return toe * w0 + x * w1 + shoulder * w2;
}
}  // namespace

float old(float c) {
  c = std::max(c, 0.0f);
  float y = c / (c + 0.75f) * 1.6f;
  const float over = std::max(y - kKnee, 0.0f);
  return std::min(y, kKnee) + (1 - kKnee) * (1 - std::exp(-over / (1 - kKnee)));
}
float oldInverse(float y) {
  const float f = std::clamp(y, 0.0f, 0.99f);
  const float over = std::max(f - kKnee, 0.0f);
  const float v = std::min(std::min(f, kKnee) - (1 - kKnee) * std::log(1 - over / (1 - kKnee)), 1.55f);
  return 0.75f * v / (1.6f - v);
}
float film(float c) { return filmCurve(std::max(c, 0.0f) * kGain); }
float filmInverse(float y) {
  y = std::clamp(y, 0.0f, 0.999f);
  float x;
  if (y >= kS0) {
    x = kS0 + std::log((1 - y) / (1 - kS0)) / kCP;
  } else if (y >= kM) {
    x = y;
  } else {
    float lo = 0, hi = kM;
    for (int i = 0; i < 14; i++) {
      const float mid = 0.5f * (lo + hi);
      (filmCurve(mid) < y ? lo : hi) = mid;
    }
    x = 0.5f * (lo + hi);
  }
  return x / kGain;
}
float untone(unsigned char c) {
  const float y = std::pow(c / 255.0f, 2.2f);
  return gToneFilm ? filmInverse(y) : oldInverse(y);
}
}  // namespace tone

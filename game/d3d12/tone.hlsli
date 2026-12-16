// The tone curves: linear HDR in, display (sRGB) out, and their inverses.
// Shared by post.hlsli and world.hlsli (and renderer.cpp's untone, on the
// CPU, the same numbers).
#ifndef TONE_HLSLI
#define TONE_HLSLI

// As before: a Reinhard-like rise (1.6 c / (c + 0.75): the colours were
// tuned against it) that, past 0.8, rolls off smoothly towards white
// instead of clipping at c = 1.25, so bright skies and sunlit rock keep
// some shape (and highlights lose their colour as film does). untoned()
// takes a display colour back to the light that shows as it (for colours
// given as they should look).
static const float kToneKnee = 0.8;
float3 toned(float3 c) {
  float3 y = max(c, 0.0) / (max(c, 0.0) + 0.75) * 1.6;
  float3 over = max(y - kToneKnee, 0.0);
  y = min(y, kToneKnee) + (1.0 - kToneKnee) * (1.0 - exp(-over / (1.0 - kToneKnee)));
  return pow(y, 1.0 / 2.2);
}
float3 untoned(float3 linearDisplay) {
  float3 f = clamp(linearDisplay, 0.0, 0.99);
  float3 over = max(f - kToneKnee, 0.0);
  float3 y = min(min(f, kToneKnee) - (1.0 - kToneKnee) * log(1.0 - over / (1.0 - kToneKnee)), 1.55);
  return 0.75 * y / (1.6 - y);
}

// The filmic curve (core/lighting.h gToneFilm), after Uchimura's for Gran
// Turismo Sport ("HDR theory and practice", CEDEC 2017): a toe that sinks
// the darkest tones (power kFilmToe), so the shade under trees and in the
// folds of the land has depth instead of lifting to a flat grey; a straight
// middle; and a shoulder rolling off to white. Exposed by kFilmGain so
// mid grey (0.18) shows as bright as on the curve before: the overall
// brightness stays, the contrast in the shade grows.
static const float kFilmGain = 1.72, kFilmM = 0.22, kFilmLen = 0.4, kFilmToe = 1.33;
static const float kFilmL0 = (1.0 - kFilmM) * kFilmLen;  // the straight part's length (P = a = 1)
static const float kFilmS0 = kFilmM + kFilmL0;          // where the shoulder starts (in and out: slope 1)
static const float kFilmCP = -1.0 / (1.0 - kFilmS0);   // the shoulder's rate
float3 filmCurve(float3 x) {
  x = max(x, 0.0);
  const float3 w0 = 1.0 - smoothstep(0.0, kFilmM, x);
  const float3 w2 = step(kFilmS0, x);
  const float3 w1 = 1.0 - w0 - w2;
  const float3 toe = kFilmM * pow(x / kFilmM, kFilmToe);
  const float3 shoulder = 1.0 - (1.0 - kFilmS0) * exp(kFilmCP * (x - kFilmS0));
  return toe * w0 + x * w1 + shoulder * w2;
}
// Its inverse, display linear y (0..1) back to x: the straight middle and
// the shoulder in closed form; in the toe (where the two blend) by halving.
float filmInverse1(float y) {
  y = clamp(y, 0.0, 0.999);
  if (y >= kFilmS0) return kFilmS0 + log((1.0 - y) / (1.0 - kFilmS0)) / kFilmCP;
  if (y >= kFilmM) return y;
  float lo = 0.0, hi = kFilmM;
  [unroll] for (int i = 0; i < 14; i++) {
    const float mid = 0.5 * (lo + hi);
    if (filmCurve(mid.xxx).x < y) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}
float3 tonedFilm(float3 c) { return pow(filmCurve(max(c, 0.0) * kFilmGain), 1.0 / 2.2); }
float3 untonedFilm(float3 linearDisplay) {
  return float3(filmInverse1(linearDisplay.x), filmInverse1(linearDisplay.y), filmInverse1(linearDisplay.z)) / kFilmGain;
}

// Either, by film (> 0.5: the filmic curve).
float3 toneCurve(float3 c, float film) { return film > 0.5 ? tonedFilm(c) : toned(c); }
float3 untoneCurve(float3 linearDisplay, float film) { return film > 0.5 ? untonedFilm(linearDisplay) : untoned(linearDisplay); }
#endif

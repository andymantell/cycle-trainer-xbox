// Small deterministic 2D gradient noise and fractal sums of it.
#pragma once
#include <cmath>
#include <cstdint>

inline uint32_t hash2(int x, int y, uint32_t seed) {
  uint32_t h = seed * 0x9E3779B9u ^ uint32_t(x) * 0x85EBCA6Bu ^ uint32_t(y) * 0xC2B2AE35u;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

inline float hash01(int x, int y, uint32_t seed) { return float(hash2(x, y, seed) & 0xFFFFFF) / float(0xFFFFFF); }

// A lattice point's gradient: the unit vector at the angle its hash gives.
// Building a stage asks for hundreds of millions, mostly the same few over
// and over (a row of points a hand apart through noise metres across), and
// the cosine and sine were half the grass's time: so each thread keeps the
// last ones it worked out, by the hash they come from. The same to the bit.
struct NoiseGrad {
  uint32_t key;  // the hash's 24 bits, plus one (0: empty)
  float c, s;
};
inline const NoiseGrad& noiseGrad(uint32_t hash24) {
  static thread_local NoiseGrad kept[2048] = {};
  NoiseGrad& g = kept[hash24 & 2047];
  if (g.key != hash24 + 1) {
    const float a = float(hash24) / float(0xFFFFFF) * 6.2831853f;
    g.c = std::cos(a), g.s = std::sin(a), g.key = hash24 + 1;
  }
  return g;
}

// Perlin-style gradient noise, roughly in [-1, 1].
inline float noise2(float x, float y, uint32_t seed) {
  int xi = int(std::floor(x)), yi = int(std::floor(y));
  float xf = x - float(xi), yf = y - float(yi);
  auto grad = [&](int gx, int gy, float dx, float dy) {
    const NoiseGrad& g = noiseGrad(hash2(gx, gy, seed) & 0xFFFFFF);
    return g.c * dx + g.s * dy;
  };
  auto fade = [](float t) { return t * t * t * (t * (t * 6 - 15) + 10); };
  float u = fade(xf), v = fade(yf);
  float n00 = grad(xi, yi, xf, yf), n10 = grad(xi + 1, yi, xf - 1, yf);
  float n01 = grad(xi, yi + 1, xf, yf - 1), n11 = grad(xi + 1, yi + 1, xf - 1, yf - 1);
  float a = n00 + (n10 - n00) * u, b = n01 + (n11 - n01) * u;
  return (a + (b - a) * v) * 1.41f;
}

inline float fbm(float x, float y, uint32_t seed, int octaves = 4) {
  float sum = 0, amp = 0.5f, f = 1, norm = 0;
  for (int i = 0; i < octaves; i++) {
    sum += amp * noise2(x * f, y * f, seed + uint32_t(i) * 131u);
    norm += amp;
    amp *= 0.5f;
    f *= 2.03f;
  }
  return sum / norm;
}

// Ridged noise for mountain crests, in [0, 1].
inline float ridged(float x, float y, uint32_t seed, int octaves = 4) {
  float sum = 0, amp = 0.5f, f = 1, norm = 0;
  for (int i = 0; i < octaves; i++) {
    float n = 1.0f - std::fabs(noise2(x * f, y * f, seed + uint32_t(i) * 977u));
    sum += amp * n * n;
    norm += amp;
    amp *= 0.5f;
    f *= 2.1f;
  }
  return sum / norm;
}

inline float smoothstep(float a, float b, float x) {
  float t = std::fmin(std::fmax((x - a) / (b - a), 0.0f), 1.0f);
  return t * t * (3 - 2 * t);
}

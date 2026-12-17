#include "erosion.h"

#include <algorithm>
#include <cmath>

#include "noise.h"

bool gErosion = true;

namespace {

constexpr float kTau = 6.2831853f;

// How far the stripes are lifted back towards full strength where the cells'
// waves partly cancel (their blend is shorter than one): at most this many
// times. Without it the blend goes mushy between pivots; unlimited, it
// would make noise of near-cancelled spots.
constexpr float kRestore = 1.6f;

}  // namespace

Eroded erode(float x, float z, Vector2 grad, uint32_t seed, const ErosionParams& p) {
  Eroded out;
  out.grad = grad;
  float s = p.spacing;
  float octaveWeight = 1;
  // How deep is set by the land's own slope; the smaller gullies only take
  // their direction from the ones cut before them (their sides' slopes would
  // otherwise make each octave deeper than the last).
  const float m0 = std::sqrt(grad.x * grad.x + grad.y * grad.y);
  auto easeOut = [](float t) {
    t = 1 - std::clamp(t, 0.0f, 1.0f);
    return 1 - t * t;
  };
  // Where gullies may cut (0..1): none on the flat. Each octave then only
  // where the last one left a slope, i.e. on its gullies' sides and not on
  // their floors or along the crests between them, so the smaller gullies
  // run down into the bigger ones and never across their ridges: the
  // branching, and the sharp ridgelines. (After Johansen's mask.)
  float mask = easeOut(m0 / p.slopeFull);
  // What the land tends to where a gully can't cut (1: the old surface);
  // each octave's result is the next one's.
  float target = 1;
  float crease = 0;
  for (int o = 0; o < p.octaves; ++o, s *= 0.5f, octaveWeight *= p.gain) {
    Vector2 g = out.grad;
    float m = std::sqrt(g.x * g.x + g.y * g.y);
    if (m < 1e-4f || mask < 1e-3f) break;  // flat: no fall line to follow, nothing smaller either
    // Across the slope: the stripes vary this way, so their troughs run downhill.
    Vector2 across{-g.y / m, g.x / m};
    const float drawn = smoothstep(2.5f * p.sample, 5.0f * p.sample, s);
    float amp = s * p.depth * std::min(m0, 1.0f) * octaveWeight * drawn;
    if (amp < 0.01f) break;

    // Each cell of a grid the gullies' size has its own pivot; the stripes
    // through it are in phase there. The nearby cells' waves blend by
    // distance, so the pattern has no seams and no grid.
    float cx = std::floor(x / s), cz = std::floor(z / s);
    float sumC = 0, sumS = 0, sumW = 0;
    float dC = 0;  // d(blended cos) along `across`, per metre
    uint32_t octSeed = seed * 0x9E3779B9u + 0x85EBCA6Bu * uint32_t(o + 1);
    // Pivots sit in the first half of their cell, so the 4 x 4 cells round
    // the point hold every pivot near enough to count.
    for (int j = -1; j <= 2; ++j)
      for (int i = -1; i <= 2; ++i) {
        int gx = int(cx) + i, gz = int(cz) + j;
        float px = (gx + 0.5f * hash01(gx, gz, octSeed)) * s;
        float pz = (gz + 0.5f * hash01(gx, gz, octSeed ^ 0x5bd1e995u)) * s;
        float dx = x - px, dz = z - pz;
        float d2 = (dx * dx + dz * dz) / (s * s);
        float w = std::exp(-2.0f * d2);
        float phase = (dx * across.x + dz * across.y) / s * kTau;
        float c = std::cos(phase), sn = std::sin(phase);
        sumC += w * c;
        sumS += w * sn;
        sumW += w;
        dC += w * -sn;
      }
    sumC /= sumW;
    sumS /= sumW;
    dC /= sumW;
    float len = std::sqrt(sumC * sumC + sumS * sumS);
    float norm = 1.0f / std::max(len, 1.0f / kRestore);
    float wave = std::clamp(sumC * norm, -1.0f, 1.0f);  // 1 on a spur, -1 down a gully

    const float side = std::clamp(std::fabs(sumS * norm), 0.0f, 1.0f);  // 0 on a crest or a gully's floor, 1 on its side

    // Gullies cut down; the spurs between them are left standing at the
    // old surface (raising them made spiky crags along every ridge).
    const float v = target + (wave - target) * mask;
    out.dh += amp * 0.5f * (v - 1);
    // The stripes' own slope (across the fall line only; the blend's other
    // terms are small), so the next octave follows the gullies just cut.
    float k = amp * 0.5f * norm * dC * kTau / s * mask;
    out.grad.x += k * across.x;
    out.grad.y += k * across.y;

    if (o == 0) crease = -v;
    target = v;
    mask = (1 - std::pow(1 - std::clamp(mask, 0.0f, 1.0f), p.detail)) * easeOut(side * 1.5f);
  }
  out.crease = std::clamp(crease, -1.0f, 1.0f);
  return out;
}

// How worn a trail is at a point: bare earth under the tyres, the soil
// scuffed bare in drifts and islands beside it, thinning out into the
// land's own ground over a ragged edge that wanders at every scale, and
// the tyres' own grooves in it. Worked out per pixel on the GPU (world_ps
// trailWear, the same sums: keep the two the same), from how far the pixel
// is from the trail's centre line, which the trail's ribbon carries in its
// texture u (kTrailU + metres to the right), and where it is.
//
// Why per pixel: the trail used to be painted on its ribbon's vertices,
// a metre apart along it and a handful across, so however ragged the
// numbers, the edges between them ran as straight lines from one vertex
// to the next ("sharp edges", Andy, 2026-12-16). Now the ribbon's own
// vertices carry the land exactly as it is drawn (Terrain::landLookAt) and
// the wear is drawn over it here, so neither the ribbon's edge nor its
// vertices show.
//
// Here for the CPU: the grass (where its leaves stop), tests, and tools.
#pragma once
#include <algorithm>
#include <cmath>

// The ribbon's texture u: this + metres right of the centre line (world_ps
// tells a trail's ribbon by u over kTrailU - 8; the land's u is 2 + its
// height over the water, under 12).
constexpr float kTrailU = 20.0f;
// No wear past this far from the centre line, dry (wet: + kTrailWearWet * wet):
// the ribbon reaches further, so its edges are always the land's own.
constexpr float kTrailWearReach = 0.72f, kTrailWearWet = 0.75f;
// Old (ribbon vertex colours, as before 2026-12-16) or new (this): --trail.
extern bool gTrailNew;

namespace trailwear {
// world_ps hash21 / noise2: value noise in 0..1.
inline float frac(float v) { return v - std::floor(v); }
inline float hash21(float x, float y) {
  float p0 = frac(x * 0.1031f), p1 = frac(y * 0.1031f), p2 = frac(x * 0.1031f);
  const float d = p0 * (p1 + 33.33f) + p1 * (p2 + 33.33f) + p2 * (p0 + 33.33f);
  p0 += d, p1 += d, p2 += d;
  return frac((p0 + p1) * p2);
}
inline float noise2(float x, float y) {
  const float ix = std::floor(x), iy = std::floor(y), fx = x - ix, fy = y - iy;
  const float ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  const float a = hash21(ix, iy), b = hash21(ix + 1, iy), c = hash21(ix, iy + 1), d = hash21(ix + 1, iy + 1);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}
inline float sstep(float e0, float e1, float v) {
  const float t = std::clamp((v - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}
}  // namespace trailwear

// How bare (0..1) the ground is `off` metres right of the trail's centre
// line at (x, z), wet 0..1 (the mud: trodden wider), seen from `dist`
// metres (far off the finest raggedness evens out, as the GPU's would).
inline float trailBare(float off, float x, float z, float wet, float dist = 0) {
  using namespace trailwear;
  const float n1 = noise2(x * 0.37f + 3.1f, z * 0.37f + 7.7f);   // a few metres: the line's wander, how far the scuffs reach
  const float n2 = noise2(x * 1.3f + 11.3f, z * 1.3f + 2.9f);    // a stride
  const float n3 = noise2(x * 4.1f + 5.5f, z * 4.1f + 1.7f);     // a hand's breadth: the drifts and islands
  const float n4 = noise2(x * 13.0f + 9.1f, z * 13.0f + 4.4f);   // a few centimetres
  const float mid = 0.1f * (n1 - 0.5f) + 0.03f * (n2 - 0.5f);
  const float a = std::fabs(off - mid);
  const float core = 0.1f + 0.06f * n2 + 0.3f * wet;             // the worn line's half width
  const float reach = 0.06f + 0.36f * n1 * n1 + 0.4f * wet;      // the scuffed soil past it
  const float t = (a - core) / reach;                            // < 0 on the line, 1 at the scuffs' end
  float patch = 0.55f * n3 + 0.3f * n4 + 0.15f * n2;
  patch = patch + (0.5f - patch) * trailwear::sstep(30.0f, 120.0f, dist);
  // (And now and then a bare scrape further out, where a wheel or a foot
  // went off the line: never past kTrailWearReach.)
  const float scrape = trailwear::sstep(0.74f, 0.84f, n3 * 0.7f + n2 * 0.3f) * (1 - trailwear::sstep(0.42f, 0.6f, a)) * 0.8f;
  return std::max(trailwear::sstep(-0.13f, 0.13f, patch - t), scrape * (1 - trailwear::sstep(30.0f, 90.0f, dist)));
}

// The tyres' grooves (0..1, darkest in their bottoms), dry trail only.
inline float trailGroove(float off, float x, float z, float wet) {
  using namespace trailwear;
  float g = 0;
  for (int r = 0; r < 2; r++) {
    const float o = (r ? 0.05f : -0.04f) + 0.08f * (noise2(x * 0.21f + 20.5f + r, z * 0.21f + 3.0f) - 0.5f) +
                    0.1f * (noise2(x * 0.37f + 3.1f, z * 0.37f + 7.7f) - 0.5f);
    const float d = std::clamp((noise2(x * 0.16f + 24.5f + 3.0f * r, z * 0.16f + 1.0f) - 0.5f) * 3.2f + (r ? -0.1f : 0.15f), 0.0f, 1.0f);
    const float q = (off - o) / 0.028f;
    g = std::max(g, std::exp(-q * q) * d);
  }
  return g * std::clamp(1 - wet * 3, 0.0f, 1.0f);
}

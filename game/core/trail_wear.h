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

// A biome's trail (core/light.h TrailLook; world_ps the same): how wide
// its worn line is, how much that changes along the way, how often a
// second line splits off beside it. All 1, 0, 0: the singletrack as it was
// (2026-12-16). Reference photos (Geograph, 2026-12-17): a moor bridleway
// is a metre of pale grit in places and a boot's width in others, with a
// line worn round every wet patch; a woodland singletrack narrows to a
// tyre's width and splits round roots.
struct TrailShape {
  float width = 1, swell = 0, braid = 0;
};
// Old (the singletrack's one width, as before 2026-12-17) or new (TrailLook): --trail-look.
extern bool gTrailLook;
// A biome's shape (GroundLook trailWidth, trailSwell, trailBraid), or the old one with --trail-look off.
inline TrailShape trailShapeOf(float width, float swell, float braid) {
  return gTrailLook ? TrailShape{width, swell, braid} : TrailShape{};
}

namespace trailwear {
// How much wider than the 2026-12-16 singletrack the worn line is here
// (tens of metres: a stretch at a time, not wobbling).
inline float widthAt(const TrailShape& s, float x, float z) {
  const float n = noise2(x * 0.03f + 17.3f, z * 0.03f + 4.1f);
  return s.width * (1 + s.swell * (3.0f * n * n * n - 0.3f));
}
// Each side's second line: how much of one there is here (0..1, fading in
// and out over a few metres), and how far out from the main line it runs.
inline float braidAt(const TrailShape& s, float x, float z, int side) {
  const float n = noise2(x * 0.045f + (side > 0 ? 31.7f : 7.9f), z * 0.045f + (side > 0 ? 8.3f : 44.1f));
  return s.braid > 0 ? sstep(0.8f - 0.35f * s.braid, 0.9f - 0.35f * s.braid, n) : 0.0f;
}
inline float braidSep(float x, float z) { return 0.32f + 0.4f * noise2(x * 0.11f + 2.3f, z * 0.11f + 9.6f); }
}  // namespace trailwear

// How far from the centre line any wear can reach, for this shape (the
// ribbon is laid wider than this; dry, wet adds kTrailWearWet).
inline float trailReach(const TrailShape& s) {
  const float wide = s.width * (1 + std::max(0.0f, s.swell) * 2.7f);
  const float main = 0.065f + 0.16f * wide + 1.13f * 0.42f * std::sqrt(wide);
  const float braid = s.braid > 0 ? 0.065f + 0.16f * wide + 0.72f + 0.112f + 1.13f * 0.2f : 0.0f;
  return std::max({kTrailWearReach, main, braid}) + 0.02f;
}

// How bare (0..1) the ground is `off` metres right of the trail's centre
// line at (x, z), wet 0..1 (the mud: trodden wider), seen from `dist`
// metres (far off the finest raggedness evens out, as the GPU's would).
inline float trailBare(float off, float x, float z, float wet, float dist = 0, const TrailShape& shape = TrailShape{}) {
  using namespace trailwear;
  const float n1 = noise2(x * 0.37f + 3.1f, z * 0.37f + 7.7f);   // a few metres: the line's wander, how far the scuffs reach
  const float n2 = noise2(x * 1.3f + 11.3f, z * 1.3f + 2.9f);    // a stride
  const float n3 = noise2(x * 4.1f + 5.5f, z * 4.1f + 1.7f);     // a hand's breadth: the drifts and islands
  const float n4 = noise2(x * 13.0f + 9.1f, z * 13.0f + 4.4f);   // a few centimetres
  const float mid = 0.1f * (n1 - 0.5f) + 0.03f * (n2 - 0.5f);
  const float a = std::fabs(off - mid);
  const float wide = widthAt(shape, x, z);
  const float core = (0.1f + 0.06f * n2) * wide + 0.3f * wet;    // the worn line's half width
  const float reach = (0.06f + 0.36f * n1 * n1) * std::sqrt(wide) + 0.4f * wet;  // the scuffed soil past it
  const float t = (a - core) / reach;                            // < 0 on the line, 1 at the scuffs' end
  float patch = 0.55f * n3 + 0.3f * n4 + 0.15f * n2;
  patch = patch + (0.5f - patch) * trailwear::sstep(30.0f, 120.0f, dist);
  // (And now and then a bare scrape further out, where a wheel or a foot
  // went off the line: never past kTrailWearReach.)
  const float scrape = trailwear::sstep(0.74f, 0.84f, n3 * 0.7f + n2 * 0.3f) * (1 - trailwear::sstep(0.42f, 0.6f, a)) * 0.8f;
  float bare = std::max(trailwear::sstep(-0.13f, 0.13f, patch - t), scrape * (1 - trailwear::sstep(30.0f, 90.0f, dist)));
  // A second line beside it, a boot's width, where riders have gone round
  // something (a wet patch, a rock, a root) or just taken their own line.
  if (shape.braid > 0) {
    const float side = off > mid ? 1.0f : -1.0f;
    const float m = braidAt(shape, x, z, int(side));
    if (m > 0) {
      const float c2 = mid + side * (core + braidSep(x, z));
      const float t2 = (std::fabs(off - c2) - 0.08f * (0.6f + 0.8f * n2)) / (0.05f + 0.15f * n1 * n1);
      bare = std::max(bare, m * trailwear::sstep(-0.13f, 0.13f, patch - t2));
    }
  }
  return bare;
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

// Fallen leaves (or needles, or petals) lying over the worn line, 0..1:
// drifted over its edges and in patches right across it, the line where
// the wheels run kept clearest. world_ps takes this much of the bare earth
// back to the land's own look (the litter round it). `leaves` 0..1: how
// much of the year's fall there is (TrailLook::leaves).
inline float trailLeafCover(float off, float x, float z, float leaves) {
  using namespace trailwear;
  if (leaves <= 0) return 0;
  const float drift = 0.6f * noise2(x * 1.7f + 13.1f, z * 1.7f + 6.2f) + 0.4f * noise2(x * 5.3f + 2.2f, z * 5.3f + 19.4f);
  const float edge = sstep(0.08f, 0.4f, std::fabs(off));
  return leaves * sstep(0.62f - 0.35f * leaves, 0.8f - 0.35f * leaves, drift + 0.25f * edge);
}

// Stones the tyres have worn the soil off (grit, cobbles, a bedrock step):
// at (x, z) how much of a stone there is (0..1, round-shouldered), and its
// tilt (nx, nz: which way its top slopes) and shade (0..1, each its own).
// `amount` 0..1 (TrailLook::stones): how stony the ground is.
inline float trailStone(float x, float z, float amount, float* nx = nullptr, float* nz = nullptr, float* shade = nullptr) {
  using namespace trailwear;
  if (nx) *nx = 0;
  if (nz) *nz = 0;
  if (shade) *shade = 0.5f;
  if (amount <= 0) return 0;
  // Two sizes: a scatter of fist-sized cobbles, and grit between them.
  float best = 0;
  for (int scale = 0; scale < 2; scale++) {
    const float cellM = scale ? 0.07f : 0.2f;
    const float qx = x / cellM, qz = z / cellM;
    const float cx = std::floor(qx), cz = std::floor(qz);
    for (int j = -1; j <= 1; j++)
      for (int i = -1; i <= 1; i++) {
        const float gx = cx + float(i), gz = cz + float(j);
        const float h = hash21(gx + 0.5f + 37.0f * float(scale), gz + 0.5f);
        if (h > amount * (scale ? 0.5f : 0.55f)) continue;
        const float px = gx + 0.2f + 0.6f * hash21(gx + 3.7f, gz + 1.9f), pz = gz + 0.2f + 0.6f * hash21(gx + 8.1f, gz + 5.3f);
        const float r = 0.22f + 0.24f * hash21(gx + 4.4f, gz + 7.7f);
        const float dx = (qx - px) / r, dz = (qz - pz) / (r * (0.7f + 0.5f * hash21(gx + 9.9f, gz + 2.1f)));
        const float d = std::sqrt(dx * dx + dz * dz);
        const float s = (1 - sstep(0.7f, 1.0f, d)) * (scale ? 0.7f : 1.0f);
        if (s > best) {
          best = s;
          if (nx) *nx = dx * (scale ? 0.25f : 0.6f);
          if (nz) *nz = dz * (scale ? 0.25f : 0.6f);
          if (shade) *shade = hash21(gx + 1.3f, gz + 6.6f);
        }
      }
  }
  return best;
}

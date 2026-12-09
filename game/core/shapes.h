// The shapes particular biomes add to the land, each a height in metres at
// a point: terrain.cpp adds them to the block and to the land beyond it,
// so they run on across the seam.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "noise.h"
#include "rl.h"

// The Schoorl dunes: old coastal dunes heaped by the westerlies and long
// since grown over, not a sea of moving crests. A jumble of rounded ridges
// and knolls, 10 to 40-odd metres, the ridges running roughly along the
// coast (north-north-east), wavering and breaking into knolls; between
// them the low, flat slacks. Their size comes and goes over a few hundred
// metres. (The bare blowouts are the land's colour, not its shape.)
inline float duneHeight(float x, float z, uint32_t seed) {
  const float wx = 0.36f, wz = 0.93f;  // along the coast
  float along = x * wx + z * wz, across = -x * wz + z * wx;
  across += 45 * fbm(x * 0.004f, z * 0.004f, seed + 71, 2);
  along += 30 * fbm(x * 0.006f, z * 0.006f, seed + 72, 2);
  float size = std::clamp(0.5f + 0.9f * fbm(x * 0.0018f, z * 0.0018f, seed + 73, 2), 0.0f, 1.0f);
  // (Ridges three times as long as they are wide, broken into knolls.)
  float r = ridged(across / 170, along / 420, seed + 74, 3);
  float knoll = 0.5f + 0.5f * fbm(x * 0.012f, z * 0.012f, seed + 75, 2);
  // (Rounded over the crests, not knife-edged: r squared, eased.)
  float h = r * r * (3 - 2 * r) * (0.6f + 0.5f * knoll);
  return h * (7 + 26 * size);
}

// A fjord's far shore: a reach of water whose width wanders, then the
// land comes straight up out of it into mountains that run on to the
// horizon. d is the distance out from the block's edge; the height is
// above the sea bed.
inline float fjordWall(float x, float z, float d, uint32_t seed) {
  float width = 230 + 300 * std::clamp(0.5f + 0.9f * fbm(x * 0.0011f, z * 0.0011f, seed + 81, 2), 0.0f, 1.0f);
  if (d <= width) return 0;
  float top = 330 + 560 * ridged(x * 0.0013f, z * 0.0013f, seed + 83, 4);
  // Out of the water like a wall, easing off towards the tops; shoulders and gullies on the way up.
  float up = smoothstep(width, width + 380 + 0.5f * top, d);
  // (Broad enough for the far rings' points to follow: finer, it came out
  // as a saw of thin spikes along the tops.)
  float rough = 1 + 0.22f * fbm(x * 0.0025f, z * 0.0025f, seed + 85, 2);
  return 36 + up * top * rough;
}

// A volcano: a cone that steepens towards the top, a crater in it, gullies
// run down its flanks by the rain. r 0: there isn't one.
struct Cone {
  float x = 0, z = 0, r = 0, h = 0;  // centre, radius at the foot, height of the rim above the foot
  float foot = 0;                    // the height it stands on
  uint32_t seed = 0;

  // 0 at the foot .. 1 at the centre; < 0 outside.
  float in(float px, float pz) const { return r <= 0 ? -1.0f : 1 - std::hypot(px - x, pz - z) / r; }
  static constexpr float kCrater = 0.86f;  // `in` at the crater's rim
  // Metres above the foot.
  float height(float px, float pz) const {
    float t = in(px, pz);
    if (t <= 0) return 0;
    float a = std::atan2(pz - z, px - x);
    // Gullies: deeper down the middle of the flanks, none at the foot or the rim.
    float gully = 0.5f + 0.5f * std::sin(a * 9 + 2.5f * noise2(a * 1.3f, t * 2, seed + 81));
    float up = std::min(t, kCrater) / kCrater;
    float y = h * std::pow(up, 1.55f) * (1 - 0.1f * gully * std::sin(3.14159265f * up));
    if (t > kCrater) y -= 0.3f * h * smoothstep(kCrater, kCrater + 0.07f, t);  // down into the crater
    return y;
  }
  // The land's colour on the cone: what grows gives way to bare black
  // lava, streaked with rust, and molten rock glows in the crater and in a
  // few channels running down from the rim.
  Color colour(Color under, float px, float pz, float fine) const {
    float t = in(px, pz);
    if (t <= 0) return under;
    auto mixc = [](Color a, Color b, float f) {
      f = std::clamp(f, 0.0f, 1.0f);
      return Color{(unsigned char)(a.r + (b.r - a.r) * f), (unsigned char)(a.g + (b.g - a.g) * f),
                   (unsigned char)(a.b + (b.b - a.b) * f), 255};
    };
    float a = std::atan2(pz - z, px - x);
    const Color lava{50, 47, 52, 255}, rust{92, 60, 50, 255}, glow{255, 118, 30, 255}, hot{255, 208, 90, 255};
    float bare = smoothstep(0.3f, 0.52f, t + 0.1f * noise2(px * 0.02f, pz * 0.02f, seed + 83));
    Color c = mixc(under, mixc(lava, rust, 0.22f * fine + 0.25f * noise2(a * 4, t * 5, seed + 85)), bare);
    if (t > kCrater + 0.05f) return mixc(glow, hot, fine * 0.7f + smoothstep(kCrater + 0.07f, 1.0f, t) * 0.4f);
    // Lava running down: three or four narrow tongues, fading out below.
    float tongue = std::sin(a * 2 + 1.7f * noise2(t * 3, 0.5f, seed + 87) + float(seed % 7));
    if (t > 0.45f && std::fabs(tongue) < 0.05f + 0.05f * (t - 0.45f)) c = mixc(c, glow, smoothstep(0.45f, 0.62f, t) * (0.75f + 0.25f * fine));
    return c;
  }
};

// The patchwork of fields (biomes with `fields`): a grid turned to the
// land, in rows 68 m deep (a third of them split into two of 34 m), each
// row cut into fields 92 to 184 m long, its fences staggered against the
// next row's, as fields are where farms were divided and merged, not a
// chequerboard of one size. Which crop the field at a point grows, as an
// index into terrain.cpp's field colours (0 wheat, 1 green, 2 plough, 3
// sunflowers, 4 lavender, 5 stubble), or -1 where there's no field. edge
// is 0.5 minus the metres to the field's nearest boundary over 40 (so 0.5
// on it, 0.45 two metres in, 0.4 four metres in). id, if given, names the
// field (or the unfielded plot), the same at every point in it.
// Where `lavender`, most land is fields, and half of them lavender.
inline int fieldAt(float x, float z, uint32_t seed, bool lavender, float* edge = nullptr, uint32_t* id = nullptr) {
  float fu = x * 0.8f + z * 0.6f, fv = -x * 0.6f + z * 0.8f;
  int rv = int(std::floor(fv / 68));
  bool split = hash01(rv, 7, seed + 44) < 0.35f;
  float depth = split ? 34.0f : 68.0f;
  int cv = split ? int(std::floor(fv / 34)) : rv;
  int key = split ? cv * 2 + 1 : cv * 2;  // (rows and half rows told apart)
  float len = 46.0f * float(2 + int(hash01(key, 3, seed + 45) * 2.99f)), off = hash01(key, 5, seed + 46) * len;
  int cu = int(std::floor((fu + off) / len));
  if (edge) {
    float du = std::min(fu + off - float(cu) * len, float(cu + 1) * len - fu - off), dv = std::min(fv - float(cv) * depth, float(cv + 1) * depth - fv);
    *edge = 0.5f - std::max(0.0f, std::min(du, dv)) / 40.0f;
  }
  if (id) *id = uint32_t(cu) * 73856093u ^ uint32_t(key) * 19349663u;
  if (hash01(cu, key, seed + 41) <= (lavender ? 0.22f : 0.3f)) return -1;
  float pick = hash01(cu, key, seed + 43);
  if (lavender) return pick < 0.5f ? 4 : pick < 0.68f ? 1 : pick < 0.84f ? 0 : pick < 0.93f ? 3 : 2;
  // Mostly wheat, stubble, grass and plough; few sunflowers, a little lavender.
  return pick < 0.3f ? 0 : pick < 0.5f ? 1 : pick < 0.72f ? 2 : pick < 0.92f ? 5 : pick < 0.97f ? 3 : 4;
}

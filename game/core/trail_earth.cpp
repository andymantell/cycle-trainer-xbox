#include "trail_earth.h"
#include "trail_character.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "noise.h"
#include "obstacle.h"

namespace {
constexpr float kPi = 3.14159265f;
// Down from 1 to 0 as a runs from `in` to `out`, smooth at both ends.
float falling(float a, float in, float out) {
  return a <= in ? 1.0f : a >= out ? 0.0f : 0.5f + 0.5f * std::cos(kPi * (a - in) / (out - in));
}
// Half the width an obstacle is ridden at full height, and how far its
// sides run out past that where it's highest.
void footprint(const Obstacle& o, float* inner, float* skirt) {
  const float top = obstacleHeight(o);
  switch (o.kind) {
    case ObstacleKind::Tabletop: *inner = 0.75f, *skirt = 0.5f + 2.0f * top; break;
    case ObstacleKind::Drop: *inner = 0.8f, *skirt = 0.4f + 1.9f * top; break;
    case ObstacleKind::Slab: *inner = 0.9f, *skirt = 0.7f + 1.3f * top; break;
    case ObstacleKind::RockSteps: *inner = 0.8f, *skirt = 0.55f; break;
    default: *inner = 0.32f, *skirt = 1.3f + 2.2f * std::min(top, 0.6f) / 0.5f; break;
  }
}
}  // namespace

float earthLift(const Obstacle& o, float x) {
  if (o.kind != ObstacleKind::Rollers) return obstacleLift(o, x);
  // (Catmull-Rom: through every metre's height, so the bike rides on it.)
  const int i = int(std::floor(x));
  const float f = x - float(i);
  const float p0 = obstacleLift(o, float(i - 1)), p1 = obstacleLift(o, float(i)), p2 = obstacleLift(o, float(i + 1)), p3 = obstacleLift(o, float(i + 2));
  const float v = 0.5f * (2 * p1 + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f * f * f);
  return std::max(v, 0.0f);
}

float TrailEarth::heightOf(const EarthWork& w, float x, float off) {
  if (x <= 0 || x >= w.to - w.from) return 0;
  if (w.berm) {
    // Along: built up over the first few metres of the bend, highest past
    // its middle (where riders are pushed out widest), its crest lumpy.
    const float len = w.to - w.from, ease = std::min(5.0f, len * 0.4f);
    float h = w.height * smoothstep(0.0f, ease, x) * (1 - smoothstep(len - ease, len, x));
    h *= 0.9f + 0.1f * noise2(x / 2.6f, 3.5f, w.seed);
    const float z = off * float(w.side);
    if (z <= -kBermIn) return 0;
    const float crest = kBermCrest + 0.15f * noise2(x / 3.4f, 7.5f, w.seed);
    if (z < crest) {
      const float u = (z + kBermIn) / (crest + kBermIn);
      return h * u * u;
    }
    // Its back: a rounded top, then down as steep as earth lies (1 in 1.4).
    return h * falling(z, crest + 0.1f, crest + 0.35f + 1.5f * w.height + 0.25f * noise2(x / 2.1f, 11.5f, w.seed));
  }
  const float h = earthLift(w.o, x);
  if (h <= 0) return 0;
  float inner, skirt;
  footprint(w.o, &inner, &skirt);
  // (Wider where it's higher, wandering, each side its own.)
  const float share = std::min(1.0f, h / std::max(obstacleHeight(w.o), 0.05f) + 0.15f);
  const float wander = 0.8f + 0.4f * (noise2(x * 0.7f, off < 0 ? 1.5f : 4.5f, w.seed) * 0.5f + 0.5f);
  const float across = falling(std::fabs(off), inner, inner + 0.1f + skirt * share * wander);
  if (w.o.kind != ObstacleKind::Slab) return h * across;
  // Bedrock, not dug: uneven to either side of the line, in broad shallow steps.
  const float rough = smoothstep(0.3f, 0.9f, std::fabs(off)) * (0.22f * noise2(x * 0.8f, off * 1.1f + 5.5f, w.seed) + 0.1f * noise2(x * 2.3f, off * 2.1f + 9.5f, w.seed));
  return h * across * (1 + rough);
}

float TrailEarth::at(const Road& road, float x, float z) const {
  float best = 0;
  for (const EarthWork& w : works) {
    // The nearest point of its stretch of the trail.
    const int n = int(road.pts.size());
    const int a = std::clamp(int(std::floor(w.from + road.lead)), 0, n - 2), b = std::clamp(int(std::ceil(w.to + road.lead)), a + 1, n - 1);
    const float reach = std::max(w.reachL, w.reachR);
    const Vector3 mid = road.pts[size_t((a + b) / 2)].pos;
    const float far = reach + 0.55f * float(b - a) + 1;
    if ((x - mid.x) * (x - mid.x) + (z - mid.z) * (z - mid.z) > far * far) continue;
    float d2 = reach * reach, s = 0, off = 0;
    bool near = false;
    for (int i = a; i < b; i++) {
      const Vector3 &p = road.pts[size_t(i)].pos, &q = road.pts[size_t(i) + 1].pos;
      const float ex = q.x - p.x, ez = q.z - p.z, l2 = std::max(ex * ex + ez * ez, 1e-6f);
      const float u = std::clamp(((x - p.x) * ex + (z - p.z) * ez) / l2, 0.0f, 1.0f);
      const float dx = x - p.x - ex * u, dz = z - p.z - ez * u, d = dx * dx + dz * dz;
      if (d >= d2) continue;
      d2 = d, s = float(i) + u - road.lead, near = true;
      off = std::sqrt(d) * (dx * road.pts[size_t(i)].right.x + dz * road.pts[size_t(i)].right.z < 0 ? -1.0f : 1.0f);
    }
    if (near) best = std::max(best, heightOf(w, s - w.from, off));
  }
  return best;
}

float TrailEarth::lift(float s) const {
  float h = 0;
  for (const EarthWork& w : works)
    if (w.berm && s > w.from && s < w.to) h = std::max(h, heightOf(w, s - w.from, 0));
  return h;
}

float bermScale(BiomeId b) {
  switch (b) {
    // Trail centres and bike parks: dug and packed.
    case BiomeId::Autumn: case BiomeId::Spring: case BiomeId::Volcano: case BiomeId::Rainforest: case BiomeId::Neon: return 1.0f;
    case BiomeId::Alpine: case BiomeId::Sakura: return 0.9f;
    case BiomeId::Dunes: case BiomeId::Fjord: case BiomeId::Tuscany: case BiomeId::Provence: case BiomeId::Coast: return 0.7f;
    // Natural lines, pushed up by riders and little else.
    case BiomeId::Canyon: return 0.55f;
    case BiomeId::Moor: case BiomeId::Savanna: return 0.45f;
    default: return 0;  // a national trail's walkers, a groomed snow trail (its own lips)
  }
}

TrailEarth planEarth(const Course& c, const Road& road, const Landform& form) {
  TrailEarth e;
  if (c.bike != Bike::Mtb || biome(c.biome).snowy) return e;
  for (const Obstacle& o : c.obstacles) {
    if (!obstacleIsEarth(o.kind)) continue;
    EarthWork w;
    w.from = o.at, w.to = o.at + o.length, w.o = o;
    w.seed = uint32_t(o.at * 7.0f) + 913u;
    float inner, skirt;
    footprint(o, &inner, &skirt);
    w.reachL = w.reachR = inner + 0.1f + skirt * 1.2f;
    e.works.push_back(w);
  }
  const float scale = bermScale(c.biome);
  const float least = trailCharacter(c) == TrailCharacter::Flow ? 0.5f : 0.7f;  // (a flow trail's are on gentler bends too)
  if (scale > 0 && !c.surveyed()) {
    const int n = int(road.pts.size());
    // The bend at each metre, over the 4 m round it: radians a metre, + right.
    std::vector<float> k(size_t(n), 0.0f);
    for (int i = 2; i + 2 < n; i++) {
      const Vector3 a = road.pts[size_t(i - 2)].forward, b = road.pts[size_t(i + 2)].forward;
      k[size_t(i)] = std::atan2(a.x * b.z - a.z * b.x, a.x * b.x + a.z * b.z) / 4;
    }
    auto clear = [&](float s) {
      if (s < 25 || s > c.length - 15 || form.bridgeAt(s, 5) || obstacleAt(c, s, 1.5f)) return false;
      for (const Stretch& st : form.stretches)
        if (st.kind == Setting::Village && s > st.from - 30 && s < st.to + 30) return false;
      return true;
    };
    for (int i = 2; i + 2 < n;) {
      if (std::fabs(k[size_t(i)]) < 1.0f / 24) {
        i++;
        continue;
      }
      const float sign = k[size_t(i)] > 0 ? 1.0f : -1.0f;
      int j = i;
      float turn = 0, peak = 0;
      while (j + 2 < n && k[size_t(j)] * sign >= 1.0f / 24) turn += std::fabs(k[size_t(j)]), peak = std::max(peak, std::fabs(k[size_t(j)])), j++;
      // From about 40 degrees, and a couple of metres on out of the bend.
      float from = float(i) - road.lead - 1.5f, to = float(j) - road.lead + 2.5f;
      i = std::max(j, i + 1);
      if (turn < least) continue;
      const float mid = (from + to) / 2;
      if (!clear(mid)) continue;
      float a = mid, b = mid;
      while (a > from && clear(a - 1)) a -= 1;
      while (b < to && clear(b + 1)) b += 1;
      if (b - a < 6) continue;
      EarthWork w;
      w.berm = true, w.from = a, w.to = b;
      w.side = sign > 0 ? -1 : 1;  // (outside the bend)
      w.seed = uint32_t(int(a) * 31 + int(c.seed) * 7) + 5077u;
      // 0.4 m on a quick corner to a metre round a hairpin, each its own.
      const float want = 0.42f + 0.3f * smoothstep(0.9f, 2.8f, turn) + 0.25f * smoothstep(1.0f / 14, 1.0f / 6, peak);
      w.height = scale * want * (0.85f + 0.3f * hash01(int(w.seed), 1, 77u));
      const float back = kBermCrest + 0.15f + 0.35f + 1.5f * w.height + 0.25f;
      w.reachL = w.side < 0 ? back : kBermIn, w.reachR = w.side > 0 ? back : kBermIn;
      e.works.push_back(w);
    }
  }
  std::sort(e.works.begin(), e.works.end(), [](const EarthWork& a, const EarthWork& b) { return a.from < b.from; });
  return e;
}

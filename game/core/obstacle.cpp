#include "obstacle.h"
#include "trail_character.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#include "noise.h"

namespace {
struct Shape {
  const char* name;
  const char* model;
  float bump;
  std::vector<float> lift;  // the riding line's height at each metre
};

// The same numbers as blender/biomes.py's obstacle models (PROFILES there).
const Shape& shape(ObstacleKind k) {
  static const Shape kShapes[kObstacleKinds] = {
      {"Roots", "obst_roots", 3.0f, {0, 0.06f, 0.03f, 0.08f, 0.03f, 0.06f, 0}},
      {"Log pile", "obst_logs", 4.5f, {0, 0.14f, 0.32f, 0.46f, 0.32f, 0.14f, 0}},
      {"Rock roll", "obst_rock", 5.0f, {0, 0.22f, 0.48f, 0.60f, 0.48f, 0.22f, 0}},
      {"Timber ramp", "obst_ladder", 5.5f, {0, 0.28f, 0.56f, 0.75f, 0.75f, 0.75f, 0.56f, 0.28f, 0}},
      {"Rollers", "", 4.0f, {0, 0.14f, 0.41f, 0.55f, 0.41f, 0.14f, 0, 0.14f, 0.41f, 0.55f, 0.41f, 0.14f, 0}},
      // (Those below: featureProfile's; the lift here is only a stand-in for variant 0's length.)
      {"Rock garden", "", 3.0f, {0}},
      {"Rock steps", "", 4.0f, {0}},
      {"Drop", "", 0.0f, {0}},
      {"North shore", "", 2.0f, {0}},
      {"Whoops", "", 2.0f, {0}},
      {"Tabletop", "", 0.0f, {0}},
      {"Slab", "", 0.0f, {0}},
  };
  return kShapes[std::clamp(int(k), 0, kObstacleKinds - 1)];
}
}  // namespace

const char* obstacleName(ObstacleKind k) { return shape(k).name; }
const char* obstacleModel(ObstacleKind k) { return shape(k).model; }
bool obstacleIsEarth(ObstacleKind k) {
  return k == ObstacleKind::Rollers || k == ObstacleKind::Whoops || k == ObstacleKind::Tabletop || k == ObstacleKind::Drop || k == ObstacleKind::RockSteps || k == ObstacleKind::Slab;
}
bool obstacleThumps(ObstacleKind k) { return k != ObstacleKind::Rollers && k != ObstacleKind::Whoops && k != ObstacleKind::Tabletop && k != ObstacleKind::Slab; }
ObstacleGround obstacleGround(ObstacleKind k) {
  switch (k) {
    case ObstacleKind::Ladder: case ObstacleKind::NorthShore: return ObstacleGround::Wood;
    case ObstacleKind::RockRoll: case ObstacleKind::RockGarden: case ObstacleKind::RockSteps: case ObstacleKind::Slab: return ObstacleGround::Rock;
    case ObstacleKind::Roots: return ObstacleGround::Roots;
    default: return ObstacleGround::Trail;
  }
}
namespace { bool isFeature(ObstacleKind k) { return int(k) > int(ObstacleKind::Rollers); } }

float obstacleLength(ObstacleKind k) {
  if (isFeature(k)) return float(featureProfile(k, 0).size() - 1) * kFeatureStep;
  return float(shape(k).lift.size() - 1);
}
float obstacleBump(ObstacleKind k) { return shape(k).bump; }
float obstacleHeight(ObstacleKind k) {
  const auto& l = isFeature(k) ? featureProfile(k, 0) : shape(k).lift;
  return *std::max_element(l.begin(), l.end());
}

static float featureLift(ObstacleKind k, int variant, float x) {
  const auto& l = featureProfile(k, variant);
  const float g = x / kFeatureStep;
  if (g <= 0 || g >= float(l.size() - 1)) return 0;
  const size_t i = size_t(g);
  return l[i] + (l[i + 1] - l[i]) * (g - float(i));
}

float obstacleLift(ObstacleKind k, float x) {
  if (isFeature(k)) return featureLift(k, 0, x);
  const auto& l = shape(k).lift;
  if (x <= 0 || x >= float(l.size() - 1)) return 0;
  size_t i = size_t(x);
  float f = x - float(i);
  return l[i] * (1 - f) + l[i + 1] * f;
}

// Rollers come in many shapes (Andy, 2026-12-16: "that exact bump appears
// everywhere in every biome"): a single hump, a double, a run of whoops,
// a long low rise, a small one then a big one; each its own heights,
// widths and gaps. Built from humps of a raised cosine sampled each metre
// (the road is laid a metre at a time), none steeper than a rider can
// roll (0.34 m in a metre, as the models).
const std::vector<float>& rollerProfile(int variant) {
  static const std::vector<float> kPair = shape(ObstacleKind::Rollers).lift;
  if (variant <= 0) return kPair;
  static std::mutex m;
  static std::map<int, std::vector<float>> made;
  std::lock_guard<std::mutex> lock(m);
  auto it = made.find(variant);
  if (it != made.end()) return it->second;
  auto r = [&](int k) { return hash01(variant, k, 7351u); };
  struct Hump {
    int w;
    float h, peak;  // width (m), height, where its top is (0..1 along)
  };
  std::vector<Hump> humps;
  std::vector<int> gaps;
  switch (variant % 5) {
    case 0:  // a single roller
      humps.push_back({6 + int(r(1) * 3), 0.36f + 0.2f * r(2), 0.5f});
      break;
    case 1: {  // a double, the second its own height
      const float h = 0.32f + 0.2f * r(1);
      humps.push_back({5 + int(r(2) * 2), h, 0.5f});
      gaps.push_back(int(r(3) * 2));
      humps.push_back({5 + int(r(4) * 2), h * (0.8f + 0.35f * r(5)), 0.5f});
      break;
    }
    case 2: {  // a run of whoops
      const int n = 3 + int(r(1) * 2);
      for (int i = 0; i < n; i++) humps.push_back({4, 0.2f + 0.12f * r(10 + i), 0.5f}), gaps.push_back(0);
      gaps.pop_back();
      break;
    }
    case 3:  // a long, low rise, steeper on the way up
      humps.push_back({9 + int(r(1) * 3), 0.3f + 0.12f * r(2), 0.35f + 0.1f * r(3)});
      break;
    default:  // a step pair: a small one, then a big one
      humps.push_back({4 + int(r(1) * 2), 0.2f + 0.1f * r(2), 0.5f});
      gaps.push_back(1 + int(r(3) * 2));
      humps.push_back({6 + int(r(4) * 2), 0.42f + 0.14f * r(5), 0.45f});
      break;
  }
  std::vector<float> lift{0};
  for (size_t i = 0; i < humps.size(); i++) {
    const Hump& hp = humps[i];
    // (Never steeper than a rider can roll: a raised cosine's steepest is
    // pi h / 2 over its shorter side's width.)
    const float side = std::min(hp.peak, 1 - hp.peak) * float(hp.w);
    const float h = std::min(hp.h, 0.33f * 2 * side / 3.14159f);
    for (int x = 1; x <= hp.w; x++) {
      const float u = float(x) / float(hp.w);
      const float v = u < hp.peak ? u / hp.peak * 0.5f : 0.5f + (u - hp.peak) / (1 - hp.peak) * 0.5f;
      lift.push_back(x == hp.w ? 0.0f : h * 0.5f * (1 - std::cos(6.2831853f * v)));
    }
    if (i < gaps.size())
      for (int g = 0; g < gaps[i]; g++) lift.push_back(0.0f);
  }
  return made[variant] = lift;
}

// Sizes from New Zealand's trail design guidelines (Recreation Aotearoa,
// grade 4, "advanced"): drops to 0.4 m with a sloping landing, steps up to
// 0.2 m, jumps 1 to 7 m long off ramps of 10 to 30 degrees.
const std::vector<float>& featureProfile(ObstacleKind k, int variant) {
  static std::mutex m;
  static std::map<std::pair<int, int>, std::vector<float>> made;
  std::lock_guard<std::mutex> lock(m);
  auto it = made.find({int(k), variant});
  if (it != made.end()) return it->second;
  auto r = [&](int j) { return hash01(variant, j, 7351u + 131u * uint32_t(k)); };
  // Corners of the line, x and height, straight between them.
  std::vector<std::pair<float, float>> at{{0.0f, 0.0f}};
  auto to = [&](float dx, float h) { at.push_back({at.back().first + dx, h}); };
  bool round = false;  // each corner to corner eased (a hump) rather than straight
  switch (k) {
    case ObstacleKind::RockGarden:
      to(11 + std::floor(11 * r(1)), 0);
      break;
    case ObstacleKind::RockSteps: {
      const int n = 2 + int(r(1) * 2.99f);
      for (int i = 0; i < n; i++) {
        const float h = 0.14f + 0.07f * r(10 + i), tread = 1.75f + 0.25f * std::floor(5 * r(20 + i));
        if (variant % 2) to(kFeatureStep, h), to(tread, 0);
        else to(tread, h), to(kFeatureStep, 0);
      }
      break;
    }
    case ObstacleKind::Drop: {
      const float h = 0.32f + 0.16f * r(1), land = 0.09f;
      to(7 + std::floor(3 * r(2)), h), to(0.75f, h);  // up onto it (level, where the trail falls), its lip,
      to(kFeatureStep, land), to(2.5f, 0);             // off, and a sloping landing
      break;
    }
    case ObstacleKind::NorthShore: {
      const float h = 0.45f + 0.4f * r(1), ramp = std::ceil(h / 0.24f * 4) / 4;
      to(ramp, h);
      const int n = 2 + int(r(2) * 3.99f);
      for (int i = 0; i < n; i++) to(4 + std::floor(4 * r(10 + i)), i + 1 == n ? h : std::max(0.35f, h + 0.3f * (r(20 + i) - 0.5f)));
      to(ramp, 0);
      break;
    }
    case ObstacleKind::Whoops: {
      round = true;
      const int n = 5 + int(r(1) * 4.99f);
      for (int i = 0; i < n; i++) {
        const float ends = i == 0 || i == n - 1 ? 0.7f : 1.0f, w = r(30 + i) < 0.5f ? 1.5f : 1.75f;
        to(w, ends * (0.21f + 0.1f * r(10 + i))), to(w, i == n - 1 ? 0.0f : 0.02f);
      }
      break;
    }
    case ObstacleKind::Slab: {
      // (Down its face no steeper than 1 in 2.6: with the trail's own fall, about 25 degrees.)
      round = true;
      const float h = 0.45f + 0.3f * r(1), brow = 3.0f + 0.5f * std::floor(5 * r(2));
      to(brow, 0.75f * h), to(1.5f + 0.5f * std::floor(4 * r(3)), h), to(std::ceil(h / 0.38f * 4) / 4 + 0.25f, 0);
      break;
    }
    default: {  // Tabletop
      round = true;
      const float h = 0.45f + 0.25f * r(1);
      to(std::ceil(h / 0.21f * 4) / 4, h), to(1.5f + 0.5f * std::floor(4 * r(2)), h), to(std::ceil(h / 0.19f * 4) / 4, 0);
      break;
    }
  }
  // (Whole metres long: a little of the trail itself at the end.)
  const float len = std::ceil(at.back().first - 1e-3f);
  std::vector<float> l;
  size_t c = 0;
  for (int i = 0; i <= int(std::lround(len / kFeatureStep)); i++) {
    const float x = float(i) * kFeatureStep;
    while (c + 1 < at.size() && at[c + 1].first <= x + 1e-4f) c++;
    if (c + 1 >= at.size()) {
      l.push_back(at.back().second);
      continue;
    }
    const float u = (x - at[c].first) / (at[c + 1].first - at[c].first);
    const float e = round ? 0.6f * u + 0.4f * (0.5f - 0.5f * std::cos(3.14159265f * u)) : u;
    l.push_back(at[c].second + (at[c + 1].second - at[c].second) * e);
  }
  l.front() = l.back() = 0;
  return made[{int(k), variant}] = l;
}

float obstacleLift(const Obstacle& o, float x) {
  if (isFeature(o.kind)) return featureLift(o.kind, o.variant, x);
  if (o.kind != ObstacleKind::Rollers || o.variant <= 0) return obstacleLift(o.kind, x);
  const auto& l = rollerProfile(o.variant);
  if (x <= 0 || x >= float(l.size() - 1)) return 0;
  size_t i = size_t(x);
  float f = x - float(i);
  return l[i] * (1 - f) + l[i + 1] * f;
}
float obstacleLength(const Obstacle& o) {
  if (isFeature(o.kind)) return float(featureProfile(o.kind, o.variant).size() - 1) * kFeatureStep;
  return o.kind == ObstacleKind::Rollers && o.variant > 0 ? float(rollerProfile(o.variant).size() - 1) : obstacleLength(o.kind);
}
float obstacleHeight(const Obstacle& o) {
  if (isFeature(o.kind)) {
    const auto& l = featureProfile(o.kind, o.variant);
    return *std::max_element(l.begin(), l.end());
  }
  if (o.kind != ObstacleKind::Rollers || o.variant <= 0) return obstacleHeight(o.kind);
  const auto& l = rollerProfile(o.variant);
  return *std::max_element(l.begin(), l.end());
}

float obstacleWeight(BiomeId biome, ObstacleKind k) {
  // (Alpine: the even mix.)
  // Roots and logs where there are trees to drop them; rock where the land
  // is bare. Timber ramps and rollers are built, so they're everywhere.
  // A biome without a line here gets an even mix: add one for a new biome
  // only if some kinds don't belong there (0 leaves a kind out).
  struct Mix {
    float w[kObstacleKinds];  // roots, logs, rock roll, timber ramp, rollers; rock garden, rock steps, drop, north shore, whoops, tabletop, slab
  };
  static const Mix kEven{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
  const Mix* m = &kEven;
  switch (biome) {
    case BiomeId::Autumn: { static const Mix x{{1.6f, 1.6f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.6f, 1.4f, 1.4f, 0.4f}}; m = &x; break; }
    case BiomeId::Canyon: { static const Mix x{{0.0f, 0.2f, 2.2f, 0.8f, 1.2f, 1.4f, 2.4f, 2.0f, 0.0f, 1.0f, 0.8f, 2.4f}}; m = &x; break; }
    case BiomeId::Winter: { static const Mix x{{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}}; m = &x; break; }  // a groomed winter trail: only its snow's own humps (roots, rock and logs are under the snow or cleared)
    case BiomeId::Coast: { static const Mix x{{0.3f, 0.5f, 1.4f, 1.2f, 1.2f, 1.0f, 1.2f, 0.6f, 0.3f, 0.8f, 0.6f, 0.8f}}; m = &x; break; }
    case BiomeId::Tuscany: { static const Mix x{{0.8f, 0.8f, 1.0f, 1.0f, 1.2f, 1.0f, 1.0f, 0.8f, 0.3f, 1.0f, 0.8f, 0.5f}}; m = &x; break; }
    case BiomeId::Moor: { static const Mix x{{0.3f, 0.4f, 1.6f, 1.2f, 1.0f, 2.2f, 1.8f, 0.7f, 0.2f, 0.6f, 0.2f, 1.6f}}; m = &x; break; }
    case BiomeId::Dunes: { static const Mix x{{1.6f, 1.2f, 0.0f, 1.0f, 1.2f, 0.0f, 0.0f, 0.0f, 0.8f, 1.8f, 1.2f, 0.0f}}; m = &x; break; }  // Schoorl: pine roots and fallen pines; no rock in the sand
    case BiomeId::Volcano: { static const Mix x{{1.8f, 1.3f, 0.3f, 1.0f, 1.2f, 0.2f, 0.3f, 0.9f, 1.4f, 1.8f, 1.6f, 0.3f}}; m = &x; break; }  // Rotorua: redwood and pine roots, fallen limbs, built features; little rock in the pumice
    case BiomeId::Rainforest: { static const Mix x{{1.8f, 1.6f, 0.5f, 1.0f, 1.0f, 0.8f, 0.9f, 0.7f, 1.8f, 0.8f, 0.6f, 0.5f}}; m = &x; break; }  // roots and fallen trees
    case BiomeId::Savanna: { static const Mix x{{0.3f, 0.4f, 1.4f, 1.2f, 1.2f, 1.2f, 1.0f, 0.5f, 0.0f, 1.0f, 0.4f, 1.4f}}; m = &x; break; }  // few trees to drop anything
    case BiomeId::Fjord: { static const Mix x{{0.8f, 0.8f, 1.6f, 1.2f, 1.0f, 2.0f, 1.8f, 1.0f, 0.9f, 0.7f, 0.6f, 2.0f}}; m = &x; break; }  // rock everywhere
    case BiomeId::Provence: { static const Mix x{{0.6f, 0.5f, 1.3f, 1.0f, 1.3f, 1.8f, 1.6f, 1.0f, 0.2f, 1.0f, 0.7f, 1.4f}}; m = &x; break; }  // dry limestone, few trees
    case BiomeId::Sakura: { static const Mix x{{1.5f, 1.0f, 0.8f, 1.2f, 1.0f, 0.9f, 1.4f, 0.6f, 1.0f, 1.0f, 0.7f, 0.6f}}; m = &x; break; }  // roots under the cherries
    case BiomeId::CoastPath: { static const Mix x{{0.3f, 0.4f, 1.7f, 1.2f, 1.0f, 1.2f, 2.0f, 0.3f, 0.0f, 0.2f, 0.0f, 1.4f}}; m = &x; break; }  // rock steps, few trees
    case BiomeId::Spring: { static const Mix x{{1.6f, 1.6f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.6f, 1.4f, 1.4f, 0.4f}}; m = &x; break; }  // as Autumn
    case BiomeId::Neon: { static const Mix x{{0.3f, 0.3f, 0.6f, 1.6f, 1.6f, 0.2f, 0.3f, 1.0f, 1.6f, 1.6f, 1.6f, 0.0f}}; m = &x; break; }  // a city park: built features
    default: break;
  }
  return m->w[std::clamp(int(k), 0, kObstacleKinds - 1)];
}

float obstacleGrade(const Obstacle& o, float s) {
  float end = o.at + o.length;
  // Up as the rider comes to it, held to its far side.
  float push = smoothstep(o.at - kObstacleLead, o.at - 3, s) * (1 - smoothstep(end - 1, end + 3, s));
  // Then the roll-off.
  float roll = smoothstep(end, end + 4, s) * (1 - smoothstep(end + kObstacleRunOut - 4, end + kObstacleRunOut, s));
  return o.bump * (push - kObstacleRollOff * roll);
}

std::vector<Obstacle> planObstacles(const Course& c, const Road& road, const Landform& form) {
  std::vector<Obstacle> out;
  if (c.bike != Bike::Mtb || c.obstacleLevel <= kObstaclesOff) return out;
  const float scale = c.obstacleLevel >= kObstaclesFull ? 1.0f : 0.5f;

  // Where the gantries stand (an effort starting or ending), and which
  // metres of the course are free riding.
  std::vector<float> gantries;
  {
    float a = 0;
    bool prev = false;
    for (auto& seg : c.segments) {
      if (seg.effort != prev) gantries.push_back(a);
      prev = seg.effort;
      a += seg.length;
    }
  }
  const float summit = c.isClimb() ? c.summitAt() : -1e9f;
  auto freeAt = [&](float s) {
    const Segment* seg = c.segmentAt(s);
    return seg && seg->target == 0;
  };
  auto fits = [&](ObstacleKind k, float at, int variant = 0, bool asked = false) {
    Obstacle probe;
    probe.kind = k, probe.variant = variant;
    const float len = obstacleLength(probe), from = at - kObstacleLead - 2, to = at + len + kObstacleRunOut + 1;
    if (from < 90 || to > c.length - 80) return false;
    if (std::fabs(at + len / 2 - summit) < 70) return false;
    for (float g : gantries)
      if (g > from - 25 && g < to + 25) return false;
    // How steep it may be: the ones that push back, not where it's steep
    // already; the others anywhere a trail would have them.
    const bool pushes = obstacleBump(k) > 0 && k != ObstacleKind::RockGarden && k != ObstacleKind::RockSteps;
    // (An invented place's map puts them where its hills are: steeper is allowed.)
    const float lo = asked && c.place ? -12.0f : pushes ? -3.0f : -9.0f, hi = asked && c.place && k != ObstacleKind::Tabletop && k != ObstacleKind::Drop && k != ObstacleKind::Slab ? 12.0f : k == ObstacleKind::Tabletop ? 3.0f : k == ObstacleKind::Whoops ? 4.5f : k == ObstacleKind::Drop ? 0.5f : k == ObstacleKind::Slab ? -0.5f : 8.5f;
    for (float s = from; s <= to; s += 1) {
      float grade = c.gradeAt(s);
      if (grade < lo || grade > hi) return false;
      if (road.at(s).hairpin > 0.02f || form.bridgeAt(s, 10)) return false;
    }
    // Not in a village, nor near its ends, where the trail meets the
    // village's lane at a junction (scenery.cpp villageSpurs).
    for (const Stretch& st : form.stretches)
      if (st.kind == Setting::Village && to > st.from - 40 && from < st.to + 40) return false;
    // Rock steps go the way the trail does.
    if (k == ObstacleKind::RockSteps && (c.gradeAt(at + len / 2) > 0.5f) != (variant % 2 != 0)) return false;
    const bool rigid = int(k) < int(ObstacleKind::Rollers);
    if (!rigid) {
      // Made to the trail's own line: any but its tight bends (nor, over a
      // jump or off a drop, much of a bend at all).
      const bool flies = k == ObstacleKind::Tabletop || k == ObstacleKind::Drop || k == ObstacleKind::Slab || k == ObstacleKind::Rollers;
      for (float x = -3; x <= len; x += 2)
        if (Vector3DotProduct(road.at(at + x).forward, road.at(at + x + 4).forward) < (flies ? 0.985f : 0.93f)) return false;
      return true;
    }
    // Straight enough to lay a rigid thing along: the trail stays within a
    // tyre's width of the line from its start to its end, and doesn't
    // turn much coming on to it or going off.
    Vector3 p0 = road.at(at).pos, p1 = road.at(at + len).pos;
    float dx = p1.x - p0.x, dz = p1.z - p0.z, span = std::sqrt(dx * dx + dz * dz);
    if (span < len * 0.9f) return false;
    for (float x = 1; x < len; x += 1) {
      Vector3 p = road.at(at + x).pos;
      if (std::fabs((p.x - p0.x) * dz - (p.z - p0.z) * dx) / span > 0.12f) return false;
    }
    return Vector3DotProduct(road.at(at - 3).forward, road.at(at + len + 3).forward) > 0.97f;
  };
  // The effort it asks for there: none where there's a power to hold (the
  // rider on screen rolls over it all the same), nor from rocks and ledges
  // going down.
  auto effort = [&](const Obstacle& o) {
    const float mid = o.at + o.length / 2;
    if ((o.kind == ObstacleKind::RockGarden || o.kind == ObstacleKind::RockSteps) && c.gradeAt(mid) < -1.5f) return 0.0f;
    for (float s = o.at - kObstacleLead - 2; s <= o.at + o.length + kObstacleRunOut + 1; s += 1)
      if (!freeAt(s)) return 0.0f;
    return obstacleBump(o.kind) * scale;
  };

  // A named route's own: each at the first place from where it was asked
  // for that takes it.
  if (c.plan.on && !c.plan.obstacles.empty()) {
    for (const PlannedObstacle& po : c.plan.obstacles) {
      const float first = out.empty() ? 0.0f : out.back().at + out.back().length + 60;
      float at = std::ceil(std::max(po.at, first));
      const float asked = at, stop = at + 200;
      // (Steps up or down, whichever the trail does there.)
      auto variant = [&](float s) { return po.kind == ObstacleKind::RockSteps && c.gradeAt(s + 1) > 0.5f ? 1 : 0; };
      while (at < stop && !fits(po.kind, at, variant(at), true)) at += 1;
      if (c.place)  // (or as near before it)
        for (float back = 1; back < std::min(at - asked, 120.0f); back += 1)
          if (asked - back >= first && fits(po.kind, asked - back, variant(asked - back), true)) {
            at = asked - back;
            break;
          }
      if (at >= stop) continue;
      Obstacle o;
      o.kind = po.kind, o.variant = variant(at), o.at = at, o.length = obstacleLength(o.kind), o.bump = effort(o);
      out.push_back(o);
    }
    return out;
  }
  // The characters a set can have, and the kinds each is made of.
  static const std::vector<ObstacleKind> kSets[3] = {
      {ObstacleKind::Rollers, ObstacleKind::Whoops, ObstacleKind::Tabletop},
      {ObstacleKind::Roots, ObstacleKind::Logs, ObstacleKind::RockRoll, ObstacleKind::RockGarden, ObstacleKind::RockSteps, ObstacleKind::Drop, ObstacleKind::Slab},
      {ObstacleKind::Ladder, ObstacleKind::NorthShore}};
  // (Each where the ground would have it: roots, fallen trunks and timber
  // under the trees; bare rock on the ridges, the hillsides and the steep
  // pitches; dug humps where the going is easy.)
  auto weight = [&](ObstacleKind k, float s) {
    // (A real trail only gets what the land gives it, roots and rock: a
    // ladder, rollers or a log ride on a Dartmoor bridleway would be made up.)
    if (c.surveyed() && k != ObstacleKind::Roots && k != ObstacleKind::RockRoll && k != ObstacleKind::RockGarden) return 0.0f;
    const Stretch* st = form.at(s);
    const bool woods = st && st->kind == Setting::Woods, heights = st && (st->kind == Setting::Ridge || st->kind == Setting::Balcony);
    const bool steep = std::fabs(c.gradeAt(s)) > 4;
    float here = 1;
    switch (k) {
      case ObstacleKind::Roots: case ObstacleKind::Logs: here = woods ? 2.2f : heights ? 0.4f : 0.8f; break;
      case ObstacleKind::NorthShore: case ObstacleKind::Ladder: here = woods ? 1.8f : heights ? 0.2f : 0.8f; break;
      case ObstacleKind::RockRoll: case ObstacleKind::RockGarden: case ObstacleKind::RockSteps: case ObstacleKind::Drop: case ObstacleKind::Slab:
        here = (heights ? 2.2f : woods ? 0.8f : 1.0f) * (steep ? 1.6f : 1.0f); break;
      default: here = (heights ? 0.4f : 1.0f) * (steep ? 0.5f : 1.0f); break;
    }
    // (Less of what has just been: a trail isn't one trick over and over.)
    for (size_t i = out.size(); i > 0 && i + 5 > out.size(); i--)
      if (out[i - 1].kind == k) here *= 0.35f;
    return here * obstacleWeight(c.biome, k);
  };
  // (Drawn by hash, not a generator: the same on every standard library.)
  int draw = 0;
  auto r01 = [&] { return hash01(int(c.seed), draw++, 7349u + 97u * uint32_t(c.biome)); };
  auto pickOf = [&](const std::vector<float>& w) {
    float total = 0;
    for (float v : w) total += v;
    if (total <= 0) return -1;
    float p = r01() * total;
    int last = -1;
    for (size_t i = 0; i < w.size(); i++) {
      if (w[i] <= 0) continue;
      last = int(i);
      if ((p -= w[i]) < 0) break;
    }
    return last;
  };
  const CharacterMix mix = characterMix(trailCharacter(c));
  float want = 110 + 70 * r01();
  int lastKind = -1, lastSet = -1;
  while (want < c.length) {
    std::vector<float> sets;
    for (int k = 0; k < 3; k++) {
      float w = 0;
      for (ObstacleKind q : kSets[k]) w += weight(q, want);
      sets.push_back(w * mix.set[k] * (k == lastSet && mix.set[k] <= 1 ? 0.35f : 1.0f));
    }
    const int set = pickOf(sets);
    if (set < 0) break;
    lastSet = set;
    const int count = 2 + int(r01() * (set == 2 ? 1.0f : 2.99f + float(mix.most)));
    for (int n = 0; n < count && want < c.length; n++) {
      // A few goes at finding something that sits somewhere near here (never
      // the same thing twice running, unless the land gives only the one).
      bool done = false;
      for (int go = 0; go < 6 && !done; go++) {
        std::vector<float> w;
        float all = 0;
        for (ObstacleKind q : kSets[set]) w.push_back(int(q) == lastKind ? 0.0f : weight(q, want)), all += w.back();
        if (all <= 0) {
          float any = 0;  // (nothing else in this set: only again if there's nothing else at all)
          for (int k = 0; k < kObstacleKinds; k++) any += k == lastKind ? 0.0f : weight(ObstacleKind(k), want);
          if (any > 0) break;
          w.assign(w.size(), 0.0f);
          for (size_t i = 0; i < w.size(); i++) w[i] = weight(kSets[set][i], want);
        }
        const int q = pickOf(w);
        if (q < 0) break;
        const ObstacleKind kind = kSets[set][size_t(q)];
        int variant = kind >= ObstacleKind::Rollers ? 1 + int(r01() * 4000) : 0;
        const float from = std::ceil(want);
        for (float at = from; at < from + 45 && !done; at += 1) {
          if (kind == ObstacleKind::RockSteps) variant = variant / 2 * 2 + (c.gradeAt(at + 4) > 0.5f ? 1 : 2);
          if (!fits(kind, at, variant)) continue;
          Obstacle o;
          o.kind = kind, o.at = at, o.variant = variant;
          o.length = obstacleLength(o);
          o.bump = effort(o);
          out.push_back(o);
          lastKind = int(kind), done = true;
          want = at + o.length + 27 + 20 * r01();
        }
      }
      if (!done) want += 30;
    }
    // (A breath before the next set.)
    want += mix.gap * (45 + 85 * r01());
  }
  return out;
}

void addObstacles(Course& c, std::vector<Obstacle> obstacles) {
  c.obstacles = std::move(obstacles);
  for (const Obstacle& o : c.obstacles) {
    long a = std::max(0L, long(o.at - kObstacleLead) - 1);
    long b = std::min(long(c.grade.size()) - 1, long(o.at + o.length + kObstacleRunOut) + 1);
    for (long i = a; i <= b; i++) c.grade[size_t(i)] += obstacleGrade(o, float(i));
  }
}

float trailRough(const Course& c, float s, const Landform* form) {
  if (c.bike != Bike::Mtb) return 0;
  // Away from the obstacles and the bridges, easing in over a few metres.
  float clear = 1e9f;
  for (const Obstacle& o : c.obstacles) clear = std::min(clear, std::max({o.at - s, s - o.at - o.length, 0.0f}));
  if (form)
    for (const Bridge& b : form->bridges) clear = std::min(clear, std::max({b.from - s, s - b.to, 0.0f}));
  const float ease = std::clamp((clear - 1.5f) / 4.0f, 0.0f, 1.0f);
  if (ease <= 0) return 0;
  // Rolling a little, with a stone or a root standing up now and then, and
  // rougher stretches and smoother ones.
  const float rough = 0.6f + 0.4f * noise2(s / 40.0f, 3.5f, 401);
  float h = 0.025f * noise2(s / 2.3f, 1.5f, 402) + 0.018f * noise2(s / 1.1f, 2.5f, 403);
  h += 0.05f * std::max(0.0f, noise2(s / 1.4f, 4.5f, 404) - 0.45f) / 0.55f;
  // (Never dipping below the land beside it: the trail sits kTrailSink
  // above the ground at its centre, so a hollow can't go deeper than that.)
  return std::max(h * rough, -0.025f) * ease;
}

void liftRoad(Road& road, const Course& c, const Landform* form) {
  if (c.bike == Bike::Mtb)
    for (size_t i = 0; i < road.pts.size(); i++) road.pts[i].pos.y += trailRough(c, float(i) - road.lead, form);
  for (const Obstacle& o : c.obstacles) {
    if (isFeature(o.kind)) {
      // (Its edges are sharper than the road's points: over them.)
      Road::Over v;
      v.from = o.at, v.step = 0.125f;
      for (int i = 0; i <= int(std::lround(o.length / v.step)); i++) v.y.push_back(obstacleLift(o, float(i) * v.step));
      road.over.push_back(std::move(v));
      continue;
    }
    for (float x = 1; x < o.length; x += 1) {
      long i = std::lround(o.at + x + road.lead);
      if (i >= 0 && i < long(road.pts.size())) road.pts[size_t(i)].pos.y += obstacleLift(o, x);
    }
  }
}

const Obstacle* obstacleAt(const Course& c, float s, float pad) {
  for (const Obstacle& o : c.obstacles)
    if (!o.missed && s >= o.at - pad && s <= o.at + o.length + pad) return &o;
  return nullptr;
}

const Obstacle* ObstacleWatch::update(const Course& c, float s) {
  const Obstacle* hit = nullptr;
  // (A ride that starts part way along a stage has passed the ones behind.)
  const bool first = last < -1e8f;
  while (next < c.obstacles.size() && c.obstacles[next].at <= s) {
    if (!first && !c.obstacles[next].missed) hit = &c.obstacles[next];
    next++;
  }
  last = s;
  return hit;
}

#include "soundscape.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "biome.h"
#include "noise.h"
#include "obstacle.h"
#include "road.h"
#include "scenery.h"
#include "terrain.h"

const char* surfaceName(Surface s) {
  static const char* const kNames[kSurfaces] = {"tarmac", "dirt", "gravel", "mud", "leaves", "sand", "snow", "rock", "wood", "ford"};
  int i = int(s);
  return i >= 0 && i < kSurfaces ? kNames[i] : "?";
}

PlaceSound Soundscape::at(float s) const {
  if (pts.empty()) return {};
  float f = (s - first) / step;
  if (f <= 0) return pts.front();
  if (f >= float(pts.size() - 1)) return pts.back();
  size_t i = size_t(f);
  float a = f - float(i);
  const PlaceSound &p = pts[i], &q = pts[i + 1];
  PlaceSound o;
  auto mix = [a](float x, float y) { return x + (y - x) * a; };
  o.woods = mix(p.woods, q.woods), o.open = mix(p.open, q.open);
  o.brook = mix(p.brook, q.brook), o.brookPan = mix(p.brookPan, q.brookPan);
  o.river = mix(p.river, q.river), o.riverPan = mix(p.riverPan, q.riverPan);
  o.falls = mix(p.falls, q.falls), o.fallsPan = mix(p.fallsPan, q.fallsPan);
  o.surf = mix(p.surf, q.surf), o.surfPan = mix(p.surfPan, q.surfPan);
  o.lake = mix(p.lake, q.lake), o.lakePan = mix(p.lakePan, q.lakePan);
  o.surface = a < 0.5f ? p.surface : q.surface;
  return o;
}

namespace {

// Points bucketed on a coarse grid, to find those near a place quickly.
struct Buckets {
  float cell;
  std::unordered_map<int64_t, std::vector<Vector3>> m;
  explicit Buckets(float c) : cell(c) {}
  static int64_t key(int x, int z) { return (int64_t(x) << 32) ^ int64_t(uint32_t(z)); }
  void add(Vector3 p) { m[key(int(std::floor(p.x / cell)), int(std::floor(p.z / cell)))].push_back(p); }
  template <class F>
  void near(float x, float z, float r, F&& f) const {
    int x0 = int(std::floor((x - r) / cell)), x1 = int(std::floor((x + r) / cell));
    int z0 = int(std::floor((z - r) / cell)), z1 = int(std::floor((z + r) / cell));
    for (int gz = z0; gz <= z1; gz++)
      for (int gx = x0; gx <= x1; gx++) {
        auto it = m.find(key(gx, gz));
        if (it != m.end())
          for (const Vector3& p : it->second) f(p);
      }
  }
};

// The nearest point of a set of sources, for one kind of water.
struct Nearest {
  float d = 1e9f;
  Vector3 at{};
  void offer(Vector3 p, float x, float z) {
    float dd = std::hypot(p.x - x, p.z - z);
    if (dd < d) d = dd, at = p;
  }
};

// Which side a source is on as the rider faces (-1 left, 1 right), centred
// when it's close by (a brook underfoot is all round).
float panTo(const RoadPoint& rp, Vector3 src, float d) {
  float dx = src.x - rp.pos.x, dz = src.z - rp.pos.z;
  float len = std::max(1e-3f, std::hypot(dx, dz));
  float side = (dx * rp.right.x + dz * rp.right.z) / len;
  return std::clamp(side * std::min(1.0f, d / 6.0f), -1.0f, 1.0f);
}

// How much of a source's sound gets over the land between: 1 in the open,
// down to 0.35 with a rise in the way (a hill hides a waterfall, a bank the sea).
float overLand(const Terrain& t, Vector3 from, Vector3 to) {
  float worst = 0;
  for (int i = 1; i < 8; i++) {
    float a = float(i) / 8;
    float x = from.x + (to.x - from.x) * a, z = from.z + (to.z - from.z) * a;
    if (!t.inside(x, z)) continue;
    float line = from.y + 1.5f + (to.y - from.y - 1.5f) * a;
    worst = std::max(worst, t.heightAt(x, z) - line);
  }
  return 1 - 0.65f * smoothstep(0.0f, 12.0f, worst);
}

// A line of water (a brook, a river, a shore) falls off more slowly than a
// point (a waterfall): roughly 3 dB per doubling of distance against 6,
// with the air and the ground taking a little more the further it is.
float lineLevel(float d, float near, float fade) { return std::min(1.0f, std::sqrt(near / std::max(d, 0.1f))) * std::exp(-d / fade); }
float pointLevel(float d, float near, float fade) { return std::min(1.0f, near / std::max(d, 0.1f)) * std::exp(-d / fade); }

// What a biome's trail is mostly made of, and what it turns to in patches.
struct Ground {
  Surface main, patch;
  float patchShare;  // how much of the trail is the patch kind
  bool soft;         // turns to mud where it's wet
};
Ground groundOf(BiomeId b) {
  switch (b) {
    case BiomeId::Alpine: return {Surface::Gravel, Surface::Rock, 0.25f, true};
    case BiomeId::Autumn: return {Surface::Dirt, Surface::Leaves, 0.3f, true};  // (and leaves wherever the woods are thick)
    case BiomeId::Canyon: return {Surface::Rock, Surface::Sand, 0.35f, false};
    case BiomeId::Winter: return {Surface::Snow, Surface::Snow, 0, false};
    case BiomeId::Coast: return {Surface::Dirt, Surface::Gravel, 0.3f, true};
    case BiomeId::Tuscany: return {Surface::Gravel, Surface::Dirt, 0.2f, false};  // the white strade bianche
    case BiomeId::Moor: return {Surface::Gravel, Surface::Mud, 0.25f, true};      // granite grit, peaty hollows
    case BiomeId::Dunes: return {Surface::Sand, Surface::Leaves, 0.3f, false};  // Schoorl: sand, needles under the pines (drains: no mud)
    case BiomeId::Volcano: return {Surface::Dirt, Surface::Leaves, 0.3f, false};  // pumice loam, needles under the groves (drains: no mud)
    case BiomeId::Rainforest: return {Surface::Mud, Surface::Leaves, 0.3f, true};
    case BiomeId::Savanna: return {Surface::Dirt, Surface::Gravel, 0.2f, false};
    case BiomeId::Fjord: return {Surface::Gravel, Surface::Rock, 0.3f, true};
    case BiomeId::Provence: return {Surface::Gravel, Surface::Rock, 0.3f, false};
    case BiomeId::Sakura: return {Surface::Dirt, Surface::Gravel, 0.2f, true};
    case BiomeId::CoastPath: return {Surface::Dirt, Surface::Rock, 0.25f, true};
    case BiomeId::Spring: return {Surface::Dirt, Surface::Leaves, 0.2f, true};
    case BiomeId::Neon: return {Surface::Tarmac, Surface::Tarmac, 0, false};
  }
  return {Surface::Dirt, Surface::Dirt, 0, true};
}

}  // namespace

Soundscape buildSoundscape(const Course& c, const Road& road, const Terrain& t, const Scenery& sc) {
  const Biome& B = biome(c.biome);
  const bool trail = c.bike == Bike::Mtb;
  Soundscape out;
  out.step = 4;
  out.first = std::floor(road.first() / out.step) * out.step + out.step;
  const float last = road.last() - 1;
  if (last <= out.first) return out;

  // The sources, bucketed.
  Buckets trees(12), brooks(16), rivers(24);
  for (const Vector2& p : sc.treeSpots) trees.add({p.x, 0, p.y});
  // A channel is a brook (a gully's stream, a fall's run-off); its pool
  // too, where the water is wide. (y: the water's surface.)
  for (const Terrain::Channel& ch : t.channels())
    for (size_t i = 0; i < ch.pts.size(); i += 2) brooks.add(ch.pts[i]);
  for (const River& rv : t.form.rivers)
    for (const Vector3& p : rv.path) rivers.add(p);
  const bool stillWater = !t.frozen && !B.dunes;
  const bool sea = B.sea && !B.fjord;  // (a fjord's reach is still water)

  // The trail's boards (boardwalks), for the tyres.
  std::vector<uint8_t> boarded;
  if (trail) {
    boarded.assign(size_t((last - out.first) / out.step) + 2, 0);
    for (float s : sc.boards) {
      long i = std::lround((s - out.first) / out.step);
      if (i >= 0 && size_t(i) < boarded.size()) boarded[size_t(i)] = 1;
    }
  }
  const Ground G = groundOf(c.biome);

  for (float s = out.first; s <= last; s += out.step) {
    const RoadPoint rp = road.at(s);
    const float x = rp.pos.x, z = rp.pos.z;
    const Vector3 ear{x, rp.pos.y + 1.4f, z};
    PlaceSound p;

    // Trees within 30 m, the nearer counting more: a closed wood is about 1.
    float wsum = 0;
    trees.near(x, z, 30, [&](Vector3 q) {
      float d = std::hypot(q.x - x, q.z - z);
      if (d < 30) wsum += 1 - d / 30;
    });
    p.woods = 1 - std::exp(-wsum / 7);

    // Open: standing above the land round about, and out of the trees.
    if (t.inside(x, z)) {
      float ring = 0;
      int n = 0;
      for (float r : {70.0f, 150.0f})
        for (int k = 0; k < 12; k++) {
          float a = float(k) * 0.5236f;
          float qx = x + r * std::cos(a), qz = z + r * std::sin(a);
          if (!t.inside(qx, qz)) continue;
          ring += std::max(t.heightAt(qx, qz), t.waterY), n++;
        }
      float rel = n ? rp.pos.y - ring / float(n) : 0;
      p.open = std::clamp(0.3f + rel / 45, 0.0f, 1.0f) * (1 - 0.85f * p.woods);
    }

    // Brooks: the nearest bit of channel within 70 m.
    Nearest nb;
    brooks.near(x, z, 70, [&](Vector3 q) { nb.offer(q, x, z); });
    if (nb.d < 70) {
      p.brook = lineLevel(nb.d, 2.5f, 35) * (1 - smoothstep(55.0f, 70.0f, nb.d));
      p.brookPan = panTo(rp, nb.at, nb.d);
    }
    Nearest nr;
    rivers.near(x, z, 220, [&](Vector3 q) { nr.offer(q, x, z); });
    if (nr.d < 220) {
      p.river = lineLevel(nr.d, 9, 120) * (1 - smoothstep(170.0f, 220.0f, nr.d));
      p.riverPan = panTo(rp, nr.at, nr.d);
    }
    // Waterfalls: the nearest point of each one's drop, heard round a hill
    // less well.
    for (const Scenery::Fall& f : sc.falls) {
      Vector3 a = f.top, b = f.foot;
      float abx = b.x - a.x, abz = b.z - a.z, ab2 = abx * abx + abz * abz;
      float u = ab2 > 0 ? std::clamp(((x - a.x) * abx + (z - a.z) * abz) / ab2, 0.0f, 1.0f) : 0.0f;
      Vector3 q{a.x + abx * u, a.y + (b.y - a.y) * u, a.z + abz * u};
      float d = std::hypot(q.x - x, q.z - z);
      if (d > 450) continue;
      float lv = pointLevel(d, 18, 350) * overLand(t, ear, q) * (1 - smoothstep(380.0f, 450.0f, d));
      if (lv > p.falls) p.falls = lv, p.fallsPan = panTo(rp, q, d);
    }
    // The sea or a lake: the nearest open water on rings round about.
    if (stillWater && t.waterY > -1e8f) {
      float best = 1e9f;
      Vector3 at{};
      for (float r : {4.0f, 9.0f, 18.0f, 35.0f, 70.0f, 140.0f, 280.0f, 500.0f}) {
        if (r > best) break;
        for (int k = 0; k < 24; k++) {
          float a = float(k) * 0.2618f;
          float qx = x + r * std::cos(a), qz = z + r * std::sin(a);
          if (t.inside(qx, qz) ? t.heightAt(qx, qz) < t.waterY - 0.2f : sea) {
            if (r < best) best = r, at = {qx, t.waterY, qz};
          }
        }
      }
      if (best < 1e8f) {
        if (sea) {
          p.surf = lineLevel(best, 45, 500) * overLand(t, ear, at);
          p.surfPan = panTo(rp, at, best);
        } else {
          p.lake = lineLevel(best, 2.5f, 25) * (1 - smoothstep(60.0f, 90.0f, best));
          p.lakePan = panTo(rp, at, best);
        }
      }
    }

    // Under the tyres.
    if (!trail) p.surface = Surface::Tarmac;
    else {
      const Obstacle* ob = obstacleAt(c, s);
      float wy = -1e9f;
      float inWater = t.channelAt(x, z, &wy);
      size_t bi = size_t(std::lround((s - out.first) / out.step));
      const Stretch* st = t.form.at(s);
      if (inWater > 0.9f && wy > rp.pos.y - 0.04f) p.surface = Surface::Ford;
      else if (t.form.bridgeAt(s) || (bi < boarded.size() && boarded[bi]) || (ob && obstacleGround(ob->kind) == ObstacleGround::Wood))
        p.surface = Surface::Wood;
      else if (ob && obstacleGround(ob->kind) == ObstacleGround::Rock) p.surface = Surface::Rock;
      else if (st && st->kind == Setting::Village && t.form.weight(Setting::Village, s) > 0.6f) p.surface = Surface::Tarmac;
      else {
        // Patches a few tens of metres long, along the trail.
        float n = 0.5f + 0.5f * noise2(s / 45, 0.37f, c.seed + 911);
        Surface su = n < G.patchShare ? G.patch : G.main;
        bool wet = p.brook > 0.55f || p.river > 0.45f || p.lake > 0.5f ||
                   (stillWater && rp.pos.y < t.waterY + 0.8f && t.waterY > -1e8f);
        // (The mud that shows, core/mud.h, and the damp by the water.)
        if (t.mudAt(s) > 0.35f || (G.soft && wet)) su = Surface::Mud;
        else if (englishWoods(c.biome) && p.woods > 0.55f && n > 0.6f) su = Surface::Leaves;
        p.surface = su;
      }
    }
    out.pts.push_back(p);
  }
  return out;
}

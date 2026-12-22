#include "line_choice.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "noise.h"
#include "obstacle.h"
#include "scenery.h"
#include "terrain.h"

namespace {
// How far to the side the way round has to go to clear it (0: no way round:
// one that is no trouble to ride, or fills the trail from side to side).
float clearOf(ObstacleKind k) {
  switch (k) {
    case ObstacleKind::Logs: case ObstacleKind::RockRoll: return 1.7f;
    case ObstacleKind::Ladder: return 1.8f;
    case ObstacleKind::NorthShore: return 1.7f;
    case ObstacleKind::RockGarden: return 2.2f;
    case ObstacleKind::RockSteps: return 2.4f;
    case ObstacleKind::Drop: return 2.7f;
    case ObstacleKind::Tabletop: case ObstacleKind::Slab: return 3.0f;
    default: return 0;
  }
}
}  // namespace

void planWays(const Course& c, Road& road, const Terrain& t) {
  road.ways.clear();
  if (c.bike != Bike::Mtb || c.surveyed() || biome(c.biome).snowy) return;
  float last = -1e9f;
  for (size_t i = 0; i < c.obstacles.size(); i++) {
    const Obstacle& o = c.obstacles[i];
    const float wide = clearOf(o.kind);
    // (Not every one, and never two choices in quick succession.)
    if (wide <= 0 || o.at - last < 110 || (!c.place && hash01(int(o.at), int(c.seed), 8101u) > 0.75f)) continue;
    Road::Way w;
    w.from = o.at - kWayLead, w.to = o.at + o.length + kWayLead;
    w.obstacle = int(i);
    if (i > 0 && c.obstacles[i - 1].at + c.obstacles[i - 1].length > w.from - 2) continue;
    if (i + 1 < c.obstacles.size() && c.obstacles[i + 1].at < w.to + 2) continue;
    bool berm = false;
    for (const EarthWork& e : t.earth().works) berm = berm || (e.berm && e.to > w.from - 1 && e.from < w.to + 1);
    if (berm) continue;
    const float len = w.to - w.from, ease = std::min(kWayLead - 1, len * 0.4f);
    float best = 1e9f;
    for (int side : {-1, 1}) {
      // Wandering a little, as a path that nobody laid out does.
      const int n = int(std::ceil(len / Road::Way::step));
      std::vector<float> off(size_t(n) + 1), y(size_t(n) + 1);
      float cost = 0;
      bool ok = true;
      for (int k = 0; k <= n && ok; k++) {
        const float x = std::min(float(k) * Road::Way::step, len), s = w.from + x;
        const float out = smoothstep(0.0f, ease, std::min(x, len - x));
        const float z = float(side) * out * (wide + 0.35f * (0.5f + 0.5f * noise2(x / 5.0f, 3.5f + float(side), uint32_t(o.at))));
        const RoadPoint rp = road.at(s);
        const Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, z));
        off[size_t(k)] = z;
        y[size_t(k)] = t.heightAt(p.x, p.z) + kTrailFlush;
        // Level enough to walk: no bank of more than about 1 in 3 across to
        // it, no step up or down along it that the trail doesn't have, and
        // dry; not onto another part of the trail, nor off a bridge.
        const float across = y[size_t(k)] - (t.heightAt(rp.pos.x, rp.pos.z) + kTrailFlush);
        ok = t.inside(p.x, p.z, 4) && std::fabs(across) < 0.15f + 0.33f * std::fabs(z) && !t.form.bridgeAt(s, 6) && !t.onChannel(p.x, p.z) &&
             t.surfaceAt(p.x, p.z) > t.waterY + 0.5f;
        if (k > 0) ok = ok && std::fabs(y[size_t(k)] - y[size_t(k - 1)]) < 0.3f * Road::Way::step;
        for (long q = 0; q < long(road.pts.size()) && ok; q += 3) {
          const float at = float(q) - road.lead;
          if (at > w.from - 25 && at < w.to + 25) continue;
          ok = std::hypot(road.pts[size_t(q)].pos.x - p.x, road.pts[size_t(q)].pos.z - p.z) > 3.5f;
        }
        cost += std::fabs(across);
      }
      if (!ok || cost >= best) continue;
      best = cost;
      w.side = side, w.off = off, w.y = y;
    }
    if (best > 1e8f) continue;
    road.ways.push_back(w);
    last = o.at;
  }
}

int wayAhead(const Road& road, float s) {
  for (size_t i = 0; i < road.ways.size(); i++)
    if (s > road.ways[i].from - kWayNotice && s < road.ways[i].from - kWayLast) return int(i);
  return -1;
}

void takeWay(Course& c, Road& road, int i, bool round) {
  if (i < 0 || i >= int(road.ways.size())) return;
  Road::Way& w = road.ways[size_t(i)];
  if (w.taken == round || w.obstacle < 0 || w.obstacle >= int(c.obstacles.size())) return;
  w.taken = round;
  Obstacle& o = c.obstacles[size_t(w.obstacle)];
  o.missed = round;
  const int a = std::max(0, int(o.at - kObstacleLead) - 1), b = std::min(int(c.grade.size()) - 1, int(o.at + o.length + kObstacleRunOut) + 1);
  for (int k = a; k <= b; k++) c.grade[size_t(k)] += (round ? -1.0f : 1.0f) * obstacleGrade(o, float(k));
}

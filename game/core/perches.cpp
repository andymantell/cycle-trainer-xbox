#include "perches.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

#include "course.h"
#include "detail.h"
#include "meshes.h"
#include "raymath.h"
#include "road.h"
#include "terrain.h"

namespace {
constexpr float kGravity = 9.81f;
constexpr float kHop = 0.12f;     // m, how far over the higher end a jump goes
constexpr float kCell = 0.07f;    // m, the map of a thing's top
constexpr int kHalf = 34;         // cells either side of its middle (2.4 m)
constexpr float kNearest = 1.25f, kFurthest = 4.3f;  // m from the line
constexpr float kLeastUp = 0.28f, kMostUp = 1.5f;    // m over the ground
constexpr float kApart = 5;       // m along the trail between two on a side
constexpr float kBody = 0.17f;    // m, the room it needs to sit
constexpr float kUneven = 0.1f;   // m, across that

struct Solid {
  const Soup* soup;
  const DetailPiece* piece;  // instanced, or null: placed by m
  Matrix m;
  Vector3 at;
  float reach;
  bool wall;
  Vector3 point(Vector3 v) const { return piece ? detailPoint(*piece, v) : Vector3Transform(v, m); }
};

// (x, z) by the trail, near course distance `about`.
bool byTrail(const Road& road, float x, float z, float about, Perch::Spot* out) {
  float best = 1e9f;
  const int from = std::max(0, int(about + road.lead) - 8), to = std::min(int(road.pts.size()) - 2, int(about + road.lead) + 8);
  for (int i = from; i <= to; i++) {
    const Vector3 a = road.pts[size_t(i)].pos, b = road.pts[size_t(i) + 1].pos;
    const float ex = b.x - a.x, ez = b.z - a.z;
    const float f = std::clamp(((x - a.x) * ex + (z - a.z) * ez) / std::max(1e-6f, ex * ex + ez * ez), 0.0f, 1.0f);
    const float d = std::hypot(x - a.x - ex * f, z - a.z - ez * f);
    if (d < best) best = d, out->s = float(i) + f - road.lead;
  }
  if (best > 50) return false;
  const RoadPoint rp = road.at(out->s);
  out->off = (x - rp.pos.x) * rp.right.x + (z - rp.pos.z) * rp.right.z;
  // (On the inside of a tight bend there's no telling: leave it.)
  return std::hypot(rp.pos.x + rp.right.x * out->off - x, rp.pos.z + rp.right.z * out->off - z) < 0.12f;
}

// How high things stand, round one of them.
struct Tops {
  float x0, z0;
  std::vector<float> h = std::vector<float>(size_t((2 * kHalf + 1) * (2 * kHalf + 1)), -1e9f);
  static constexpr int n = 2 * kHalf + 1;
  void around(float x, float z) {
    x0 = x - kHalf * kCell, z0 = z - kHalf * kCell;
    std::fill(h.begin(), h.end(), -1e9f);
  }
  float at(float x, float z) const {
    const int i = int(std::lround((x - x0) / kCell)), j = int(std::lround((z - z0) / kCell));
    return i < 0 || j < 0 || i >= n || j >= n ? -1e9f : h[size_t(j * n + i)];
  }
  // The highest within r of (x, z).
  float most(float x, float z, float r) const {
    float top = -1e9f;
    for (float dz = -r; dz <= r + 1e-3f; dz += kCell)
      for (float dx = -r; dx <= r + 1e-3f; dx += kCell) top = std::max(top, at(x + dx, z + dz));
    return top;
  }
  void add(const Solid& s) {
    for (size_t k = 0; k + 2 < s.soup->pos.size(); k += 3) {
      const Vector3 a = s.point(s.soup->pos[k]), b = s.point(s.soup->pos[k + 1]), c = s.point(s.soup->pos[k + 2]);
      const int i0 = std::max(0, int(std::ceil((std::min({a.x, b.x, c.x}) - x0) / kCell))), i1 = std::min(n - 1, int(std::floor((std::max({a.x, b.x, c.x}) - x0) / kCell)));
      const int j0 = std::max(0, int(std::ceil((std::min({a.z, b.z, c.z}) - z0) / kCell))), j1 = std::min(n - 1, int(std::floor((std::max({a.z, b.z, c.z}) - z0) / kCell)));
      const float den = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
      if (std::fabs(den) < 1e-9f) continue;
      for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
          const float x = x0 + float(i) * kCell, z = z0 + float(j) * kCell;
          const float u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / den, v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / den;
          if (u < -1e-4f || v < -1e-4f || u + v > 1.0001f) continue;
          float& top = h[size_t(j * n + i)];
          top = std::max(top, u * a.y + v * b.y + (1 - u - v) * c.y);
        }
    }
  }
};

int64_t square(float x, float z) { return (int64_t(std::floor(x / 4)) << 32) ^ int64_t(uint32_t(int32_t(std::floor(z / 4)))); }

bool dry(const Terrain& t, float x, float z) { return t.riverAt(x, z) < 0.3f && t.channelAt(x, z) < 0.3f && t.surfaceAt(x, z) > t.waterY + 0.05f; }
}  // namespace

bool climbable(const std::string& p) {
  if (p.size() > 4 && (p.compare(p.size() - 4, 4, "_far") == 0 || p.compare(p.size() - 4, 4, "_mid") == 0)) return false;
  for (const char* k : {"rock_", "mossrock_", "redrock_", "sandrock_", "lavarock_", "stump", "snowstumpgeo_", "deadlog_", "fallen_", "oldstump_", "rflog_", "haybale_", "wallstone_"})
    if (p.rfind(k, 0) == 0) return true;
  return p == "log";
}

float leapTime(Vector3 from, Vector3 to) {
  const float top = std::max(from.y, to.y) + kHop;
  return std::sqrt(2 * (top - from.y) / kGravity) + std::sqrt(2 * (top - to.y) / kGravity);
}

Vector3 leapAt(Vector3 from, Vector3 to, float time, Vector3* velocity) {
  const float all = leapTime(from, to), t = std::clamp(time, 0.0f, all), f = t / all;
  const float vy = std::sqrt(2 * kGravity * (std::max(from.y, to.y) + kHop - from.y));
  if (velocity) *velocity = {(to.x - from.x) / all, vy - kGravity * t, (to.z - from.z) / all};
  return {from.x + (to.x - from.x) * f, from.y + vy * t - kGravity * t * t / 2, from.z + (to.z - from.z) * f};
}

std::vector<Perch> findPerches(const Course& course, const Road& road, const Terrain& t, const Detail& detail, const std::vector<LyingThing>& lying,
                               const std::vector<Vector2>& trunks) {
  std::vector<Solid> solids;
  auto near = [&](Vector3 at, float reach) { return t.roadDistAt(at.x, at.z) < kFurthest + std::min(reach, 2.0f) + 1; };
  for (const DetailPiece& p : detail.pieces) {
    const std::string& name = detail.kinds[size_t(p.kind)].part;
    if (!climbable(name) || p.scale < 0.05f) continue;
    const float reach = partSize(name) * p.scale / 2 + 0.2f;
    if (near(p.at, reach)) solids.push_back({&part(name), &p, {}, p.at, reach, name.rfind("wallstone_", 0) == 0});
  }
  for (const LyingThing& l : lying) {
    const Vector3 at{l.m.m12, l.m.m13, l.m.m14};
    const float scale = std::sqrt(l.m.m0 * l.m.m0 + l.m.m1 * l.m.m1 + l.m.m2 * l.m.m2), reach = partSize(l.part) * scale / 2 + 0.4f;
    if (near(at, reach)) solids.push_back({&part(l.part), nullptr, l.m, at, reach, false});
  }
  std::unordered_map<int64_t, std::vector<int>> squares;
  for (size_t i = 0; i < solids.size(); i++) squares[square(solids[i].at.x, solids[i].at.z)].push_back(int(i));
  std::unordered_map<int64_t, std::vector<Vector2>> trees;
  for (const Vector2& p : trunks)
    if (t.roadDistAt(p.x, p.y) < 7) trees[square(p.x, p.y)].push_back(p);
  auto treeNear = [&](float x, float z, float r) {
    for (int dz = -1; dz <= 1; dz++)
      for (int dx = -1; dx <= 1; dx++)
        if (auto it = trees.find(square(x + float(dx) * 4, z + float(dz) * 4)); it != trees.end())
          for (const Vector2& p : it->second)
            if (std::hypot(p.x - x, p.y - z) < r) return true;
    return false;
  };

  struct Found {
    Perch perch;
    float score;
  };
  std::vector<Found> found;
  std::unordered_map<int, bool> walled;  // (a wall's stones are many: one try every few metres of it)
  Tops tops;
  for (const Solid& mid : solids) {
    const float about = t.roadSAt(mid.at.x, mid.at.z);
    if (about < 15 || about > course.length - 15) continue;
    if (mid.wall && !walled.emplace(int(about / 4) * 2 + int(t.surfaceAt(mid.at.x, mid.at.z) > road.at(about).pos.y), true).second) continue;
    bool built = false;
    for (const Obstacle& o : course.obstacles) built = built || (about > o.at - 4 && about < o.at + o.length + 4);
    if (built) continue;
    tops.around(mid.at.x, mid.at.z);
    for (int dz = -2; dz <= 2; dz++)
      for (int dx = -2; dx <= 2; dx++)
        if (auto it = squares.find(square(mid.at.x + float(dx) * 4, mid.at.z + float(dz) * 4)); it != squares.end())
          for (int i : it->second) {
            const Solid& s = solids[size_t(i)];
            if (std::max(std::fabs(s.at.x - mid.at.x), std::fabs(s.at.z - mid.at.z)) < s.reach + kHalf * kCell) tops.add(s);
          }

    struct Seat {
      float x, y, z, score;
    };
    std::vector<Seat> seats;
    const int body = int(kBody / kCell);
    for (int j = body; j < Tops::n - body; j++)
      for (int i = body; i < Tops::n - body; i++) {
        if (tops.h[size_t(j * Tops::n + i)] < -1e8f) continue;
        float low = 1e9f, high = -1e9f, sum = 0;
        int count = 0;
        for (int b = -body; b <= body; b++)
          for (int a = -body; a <= body; a++) {
            const float h = tops.h[size_t((j + b) * Tops::n + i + a)];
            low = std::min(low, h), high = std::max(high, h), sum += h, count++;
          }
        if (low < -1e8f || high - low > kUneven) continue;
        const float x = tops.x0 + float(i) * kCell, z = tops.z0 + float(j) * kCell, y = sum / float(count);
        const float up = y - t.surfaceAt(x, z);
        if (up < kLeastUp || up > kMostUp) continue;
        const float off = t.roadDistAt(x, z);
        seats.push_back({x, y + 0.25f * (high - y), z, std::min(up, 0.9f) - 3 * (high - low) - 0.2f * std::fabs(off - 2.1f)});
      }
    std::sort(seats.begin(), seats.end(), [](const Seat& a, const Seat& b) { return a.score > b.score; });
    int tries = 0;
    for (const Seat& seat : seats) {
      if (++tries > 40) break;
      Perch p;
      p.p = {seat.x, seat.y, seat.z};
      p.height = seat.y - t.surfaceAt(seat.x, seat.z);
      if (!byTrail(road, seat.x, seat.z, about, &p.at)) continue;
      const float off = std::fabs(p.at.off), side = p.at.off < 0 ? -1.0f : 1.0f;
      if (off < kNearest || off > kFurthest || road.wayDist(seat.x, seat.z) < 1 || treeNear(seat.x, seat.z, 0.6f)) continue;
      // The jump: from (or to) clear ground towards the trail, `along` it.
      auto jump = [&](float along, Perch::Spot* spot) {
        const RoadPoint to = road.at(p.at.s + along);
        const float dx = to.pos.x + to.right.x * side * 0.6f - seat.x, dz = to.pos.z + to.right.z * side * 0.6f - seat.z, far = std::hypot(dx, dz);
        for (float d = 0.5f; d < std::min(2.0f, far); d += 0.1f) {
          const Vector3 q{seat.x + dx / far * d, 0, seat.z + dz / far * d};
          const Vector3 foot{q.x, t.surfaceAt(q.x, q.z), q.z};
          if (tops.most(foot.x, foot.z, 0.2f) > foot.y + 0.06f) continue;
          if (!dry(t, foot.x, foot.z) || treeNear(foot.x, foot.z, 0.55f)) return false;
          const Vector3 a = along < 0 ? foot : p.p, b = along < 0 ? p.p : foot;
          const float all = leapTime(a, b);
          bool clear = true;
          for (int k = 1; k < 16 && clear; k++) {
            const Vector3 w = leapAt(a, b, all * float(k) / 16);
            const float home = std::hypot(w.x - seat.x, w.z - seat.z);  // (over the top it leaves or lands on, its feet are close to it)
            clear = tops.most(w.x, w.z, 0.07f) < w.y + (home < 0.3f ? 0.06f : 0.0f);
          }
          if (!clear) continue;
          // On foot between there and the trail: nothing in the way, no steep bank.
          float was = foot.y;
          for (float e = d; e < far; e += 0.2f) {
            const float x = seat.x + dx / far * e, z = seat.z + dz / far * e, y = t.surfaceAt(x, z);
            if (std::fabs(y - was) > 0.18f || tops.most(x, z, 0.14f) > y + 0.1f || treeNear(x, z, 0.5f)) return false;
            was = y;
          }
          return byTrail(road, foot.x, foot.z, p.at.s, spot) && std::fabs(spot->s - p.at.s) < 3;
        }
        return false;
      };
      if (!jump(-1.3f, &p.up) || !jump(1.3f, &p.down)) continue;
      found.push_back({p, seat.score});
      break;
    }
  }
  std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.score > b.score; });
  std::vector<Perch> out;
  for (const Found& f : found) {
    bool taken = false;
    for (const Perch& p : out) taken = taken || (std::fabs(p.at.s - f.perch.at.s) < kApart && (p.at.off < 0) == (f.perch.at.off < 0));
    if (!taken) out.push_back(f.perch);
  }
  std::sort(out.begin(), out.end(), [](const Perch& a, const Perch& b) { return a.at.s < b.at.s; });
  return out;
}

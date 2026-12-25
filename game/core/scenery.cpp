#include "scenery.h"
#include "stream_sim.h"
#include "rut.h"
#include "threads.h"
#include "lighting.h"

#include "place.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>

#include "biome.h"
#include "mapped.h"
#include "material.h"
#include "noise.h"
#include "obstacle.h"
#include "shapes.h"
#include "trail_wear.h"
#include "walls.h"

bool gTrailNew = true;
bool gTrailLook = true;
bool gNaturalPlace = true;
bool gDeadwood = true;

namespace {

// How far from the road's edge the full models reach, in metres. The
// riding camera's sharp band is about 30 m deep around the rider.
const float kFullDetail = 35;

Color hex(unsigned v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }
Color mix3(Color a, Color b, float t) {
  auto m = [t](unsigned char x, unsigned char y) { return (unsigned char)std::lround(x + (y - x) * t); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}

// Model transform: scale, turn about Y, then place.
Matrix place(Vector3 p, float yaw, float scale = 1) {
  return MatrixMultiply(MatrixMultiply(MatrixScale(scale, scale, scale), MatrixRotateY(yaw)), MatrixTranslate(p.x, p.y, p.z));
}
// Put a model in its tile: in full, and as its far stand-in unless it's
// too small to see from where the far layer is drawn. Swaying models are
// the trees and bushes, which get the cheaper foliage stand-in (see
// foliageStandIn in meshes.h).
// Where buildScenery is counting what it places (a stage is built on one thread).
thread_local std::map<std::string, int>* gPlaced = nullptr;
thread_local std::vector<Scenery::Wading>* gWading = nullptr;  // (Scenery::wading, while the scenery is built)
thread_local std::vector<Scenery::House>* gHouses = nullptr;
thread_local std::vector<Scenery::House>* gThings = nullptr;
thread_local std::vector<LyingThing>* gLying = nullptr;  // what could be climbed, for findPerches
constexpr float kThingReach = 25;
// A building people live or work in (not a landmark, a hut or a shed): --look house.
bool isHouse(const std::string& n) {
  for (const char* h : {"chalet", "adobe", "cabin", "cottage", "croft", "farmhouse", "fjordhouse", "mas", "minka", "longhouse", "rondavel",
                        "kasbah", "villa", "dunehouse", "barn"})
    if (n.rfind(h, 0) == 0 && n.find("_far") == std::string::npos) return true;
  return false;
}
// Provence's windmills and dry-stone huts, seen from across the fields.
bool isStoneHut(const std::string& n) { return n == "moulin" || n == "borie"; }
// The named routes' landmarks (tools/buildings/build_churches.py, build_ruins.py), seen from as far off as the houses.
bool isLandmark(const std::string& n) {
  for (const char* p : {"church_0", "church_1", "church_2", "chapel", "chapel_1", "chapel_2", "stavechurch", "abbey", "chateau", "town_gate", "town_tower", "refuge",
                        "castle_ruin", "inn", "stone_circle", "lost_temple", "natural_arch"})
    if (n == p) return true;
  return false;
}
// The bigger things by the road (tools/buildings/build_roadside.py): a stall, a parked camper, a village fountain.
bool isRoadside(const std::string& n) {
  for (const char* p : {"stall_0", "stall_1", "camper", "fountain", "well", "lookout", "fishingboat_0", "fishingboat_1"})
    if (n == p) return true;
  return false;
}
// What has levels of its own ("_mid" twins) and isn't a house: with these, the start sign, the shrine's lanterns, foxes and gates.
bool isProp(const std::string& n) {
  return n == "trailhead" || n == "torii" || n == "torii_1" || n == "lantern" || n == "lantern_1" || n == "lantern_2" || n == "fox" || isStoneHut(n) || isLandmark(n) || isRoadside(n);
}
// A house's plan: where the model has numbered plans beside it ("cottage",
// "cottage_1" ... "cottage_3": the same paint on a long low cottage, a pair,
// a two-storey one; tools/buildings/build_buildings.py), one of them, by where
// it stands, so a village's row is not one house over and over.
std::string housePlan(const std::string& n, Vector3 at) {
  if (!hasPart(n + "_1")) return n;
  int count = 1;
  while (hasPart(n + "_" + std::to_string(count))) count++;
  const int k = int(hash01(int(std::floor(at.x * 3.1f)), int(std::floor(at.z * 3.1f)), 0x9e3779b9u) * float(count)) % count;
  return k == 0 ? n : n + "_" + std::to_string(k);
}
// How far a model reaches either side of its door (along its x), metres.
float houseHalfWidth(const std::string& n) {
  float w = 0;
  for (const Vector3& v : part(n).pos) w = std::max(w, std::fabs(v.x));
  return w;
}
// And the line the wheels run on: the plants, rocks and logs scattered
// about (not the trail's own obstacles) keep their feet off it, however
// they were placed. `clear`: how far either side of the centre line.
struct RidingLine {
  const Terrain* t = nullptr;
  const Road* road = nullptr;
  float clear = 0;
  std::vector<Vector4>* kept = nullptr;  // what passed: x, z, footprint radius, (unused)
  const WallMap* walls = nullptr;        // the dry-stone walls: nothing grows or lies in them
  // A trail village's lane (village()): points down its middle, and its
  // bounds; nothing grows or lies on it either.
  std::vector<Vector3> lane;
  float laneX0 = 0, laneX1 = 0, laneZ0 = 0, laneZ1 = 0;
  // The ground a named route's landmarks stand on, each a box turned with it: nothing grows or lies in them either.
  struct Stand {
    float x, z, sinYaw, cosYaw, x0, x1, z0, z1;
  };
  std::vector<Stand> stands;
  // (Nor on the ways round a trail's obstacles: line_choice.h.)
  bool onLane(float x, float z, float r) const {
    for (const Stand& s : stands) {
      const float dx = x - s.x, dz = z - s.z, u = dx * s.cosYaw - dz * s.sinYaw, v = dx * s.sinYaw + dz * s.cosYaw;
      if (u > s.x0 - r && u < s.x1 + r && v > s.z0 - r && v < s.z1 + r) return true;
    }
    if (road && (!road->ways.empty() || !road->paths.empty()) && road->wayDist(x, z) < 0.35f + std::min(r, 1.2f)) return true;
    if (lane.empty() || x < laneX0 - r || x > laneX1 + r || z < laneZ0 - r || z > laneZ1 + r) return false;
    for (const Vector3& q : lane)
      if ((q.x - x) * (q.x - x) + (q.z - z) * (q.z - z) < (2.3f + r) * (2.3f + r)) return true;
    return false;
  }
};
thread_local RidingLine gLine;
// Where a named route's landmark stands beside the road (not one astride it), and which way it's turned.
float faceYaw(Vector3 dir);
struct LandmarkSpot {
  Vector3 p;
  float yaw;
};
LandmarkSpot landmarkSpot(const Road& road, float hw, const Landmark& lm) {
  const RoadPoint rp = road.at(lm.at);
  return {Vector3Add(rp.pos, Vector3Scale(rp.right, float(lm.side) * (hw + lm.off))), faceYaw(Vector3Scale(rp.right, -float(lm.side))) + lm.turn * DEG2RAD};
}
// The wall round a walled town (build_churches.py's town_wall_*, town_tower): from the gate at one end of a village's
// street, out on both sides behind its houses and gardens, to the gate at its other end. A road course's plan says
// where the gates stand; two of them with a village between are one town's. The corners of its panels, each side in order.
// It keeps to the level ground the houses stand on, drawn in to the brow where the hill falls away from them.
constexpr float kTownWallOut = 45, kTownWallIn = 22, kTownFall = 4.5f;  // from the road's middle to the wall, at most and least; how far above or below the road
constexpr float kTownPanel = 6, kTownGateEnd = 9.35f;                   // the models' lengths
struct TownWall {
  std::vector<Vector3> line[2];  // the left and the right side, from the first gate to the second, on the ground
  std::vector<size_t> towers[2];  // the corners of it that carry a tower
};
std::vector<TownWall> townWalls(const Course& c, const Road& road, const Terrain& t) {
  std::vector<TownWall> out;
  std::vector<float> gates;
  for (const Landmark& lm : c.plan.landmarks)
    if (lm.over && lm.model == "town_gate") gates.push_back(lm.at);
  std::sort(gates.begin(), gates.end());
  for (size_t g = 0; g + 1 < gates.size(); g++) {
    const float a = gates[g], b = gates[g + 1];
    bool village = false;
    for (const Stretch& st : c.plan.stretches) village |= st.kind == Setting::Village && st.from < b && st.to > a;
    if (!village) continue;
    TownWall w;
    for (int k = 0; k < 2; k++) {
      const float side = k ? 1.0f : -1.0f;
      auto off = [&](float s, float o) {
        const RoadPoint rp = road.at(s);
        return Vector3Add(rp.pos, Vector3Scale(rp.right, side * o));
      };
      // Out from the first gate, along behind the houses, back in to the second; a panel apart, near enough.
      std::vector<float> room, wide;  // every 2 m: how far out the ground is good, then evened out along the street
      for (float s = a; s < b + 2; s += 2) {
        const float y = road.at(s).pos.y;
        float o = kTownWallIn;
        for (; o < kTownWallOut; o += 1) {
          const Vector3 q = off(s, o + 1);
          if (!t.inside(q.x, q.z, 6) || std::fabs(t.heightAt(q.x, q.z) - y) > kTownFall || t.roadDistAt(q.x, q.z) < o - 6) break;
        }
        room.push_back(o);
      }
      for (int pass = 0; pass < 2; pass++) {
        wide = room;
        for (int i = 0; i < int(room.size()); i++) {
          float sum = 0;
          for (int j = -6; j <= 6; j++) {
            const float o = room[size_t(std::clamp(i + j, 0, int(room.size()) - 1))];
            sum += o / 13, wide[size_t(i)] = std::min(wide[size_t(i)], o);
          }
          if (pass) wide[size_t(i)] = sum;
        }
        room = wide;
      }
      std::vector<Vector3>& line = w.line[k];
      const Vector3 start = off(a, kTownGateEnd), end = off(b, kTownGateEnd);
      auto run = [&](const std::vector<Vector3>& way, bool tower) {
        float len = 0;
        for (size_t i = 0; i + 1 < way.size(); i++) len += std::hypot(way[i + 1].x - way[i].x, way[i + 1].z - way[i].z);
        const int n = std::max(1, int(std::lround(len / kTownPanel)));
        size_t i = 0;
        float at = 0;
        for (int j = 1; j <= n; j++) {
          const float want = len * float(j) / float(n);
          float d = std::hypot(way[i + 1].x - way[i].x, way[i + 1].z - way[i].z);
          while (i + 2 < way.size() && at + d < want) at += d, i++, d = std::hypot(way[i + 1].x - way[i].x, way[i + 1].z - way[i].z);
          line.push_back(Vector3Lerp(way[i], way[i + 1], std::clamp((want - at) / std::max(d, 0.01f), 0.0f, 1.0f)));
          if (j == n ? tower : tower && j % 6 == 0 && n - j >= 4) w.towers[k].push_back(line.size() - 1);
        }
      };
      line.push_back(start);
      run({start, off(a, wide.front())}, true);
      std::vector<Vector3> flank;
      for (size_t i = 0; i < wide.size(); i++) flank.push_back(off(std::min(a + 2 * float(i), b), wide[i]));
      run(flank, true);
      run({flank.back(), end}, false);
      // On the ground, its bumps ridden over; at the gates, on the street's own level.
      std::vector<float> y(line.size());
      for (size_t i = 0; i < line.size(); i++) y[i] = t.inside(line[i].x, line[i].z, 2) ? t.heightAt(line[i].x, line[i].z) : line[i].y;
      for (size_t i = 0; i < line.size(); i++) line[i].y = i == 0 || i + 1 == line.size() ? line[i].y : (y[i - 1] + 2 * y[i] + y[i + 1]) / 4;
    }
    out.push_back(std::move(w));
  }
  return out;
}
// How far a point is outside the towns' walls: below 0 within them.
float townDist(const std::vector<TownWall>& towns, float x, float z) {
  float best = 1e9f;
  for (const TownWall& w : towns) {
    std::vector<Vector3> loop = w.line[1];
    loop.insert(loop.end(), w.line[0].rbegin(), w.line[0].rend());
    float d = 1e9f;
    bool in = false;
    for (size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++) {
      const Vector3 a = loop[j], b = loop[i];
      const float ex = b.x - a.x, ez = b.z - a.z, f = std::clamp(((x - a.x) * ex + (z - a.z) * ez) / std::max(ex * ex + ez * ez, 1e-6f), 0.0f, 1.0f);
      d = std::min(d, std::hypot(x - a.x - ex * f, z - a.z - ez * f));
      if ((a.z > z) != (b.z > z) && x < a.x + ex * (z - a.z) / ez) in = !in;
    }
    best = std::min(best, in ? -d : d);
  }
  return best;
}
void boundary(TiledSoup& soup, const Terrain& t, Vector3 a, Vector3 b, float h, bool fence, Color k, bool cope = false);
float trailDist(const Road& road, const Terrain& t, float x, float z);
// Lapland's lean-tos (laavu) beside the winter trail: where, which way
// their open fronts face (to the trail), and the trail's s at the turn-off.
struct Laavu {
  Vector3 p;
  float yaw, s, side;
};
std::vector<Laavu> laavuSites(const Course& c, const Road& road, const Terrain& t, uint32_t seed);
bool scatter(const std::string& name, bool sway) {
  for (const char* p : {"obst_", "mist", "cloud_", "plume", "vines"})  // (vapour, and planted rows)
    if (name.rfind(p, 0) == 0) return false;
  if (sway || isRockPart(name.c_str()) || isWoodScan(name.c_str())) return true;
  for (const char* p : {"stump", "log", "rflog_", "deadlog_", "branch_", "litter_", "fungi_", "toadstool", "haybale_", "termite", "sledge", "cow_", "sheep_", "blackface_", "deer_", "sika_", "marmot_", "camel_",
                        "zebra_", "gazelle_", "giraffe_", "elephant_", "reindeer_", "twigs_", "buried_", "buriedgeo_", "woodpile_", "trailpole_", "trailsign_"})
    if (name.rfind(p, 0) == 0) return true;
  return false;
}

// Nothing the size of a bush or more stands within `r` of here (of what's been placed so far): people clear the
// ground where they work.
bool cleared(float x, float z, float r) {
  if (!gLine.kept) return true;
  for (const Vector4& v : *gLine.kept)
    if (v.z > 0.7f && std::hypot(v.x - x, v.y - z) < r + std::min(v.z, 2.0f)) return false;
  return true;
}

// How far the highest of a model's feet (partBase) is over the land, where `m` has it.
float hanging(const Terrain& t, const std::string& name, const Matrix& m) {
  float hang = 0;
  for (const Vector3& b : partBase(name)) {
    Vector3 w = Vector3Transform(b, m);
    hang = std::max(hang, w.y - t.surfaceAt(w.x, w.z));
  }
  return hang;
}

// Set a model down on the land: if any of its feet (partBase) would be in
// the air, lower it till none is. A rock leans with the slope first.
// false: it would have to sink more than half its height (a rock, three
// quarters) for that, as on a cliff's face or lip, so leave it out.
bool settle(const Terrain& t, const std::string& name, Matrix& m) {
  const bool rock = isRockPart(name.c_str()) || isWoodScan(name.c_str());  // (a fallen trunk lies as a stone does)
  if (rock) {
    // A stone on a slope lies with it, bedded into the hillside, not level
    // on a pin at its middle.
    Vector3 n = t.normalAt(m.m12, m.m14);
    Vector3 axis = {n.z, 0, -n.x};  // up x n
    float len = std::hypot(axis.x, axis.z);
    if (len > 0.05f) {
      Vector3 at = {m.m12, m.m13, m.m14};
      m.m12 = m.m13 = m.m14 = 0;
      m = MatrixMultiply(m, MatrixRotate(Vector3Scale(axis, 1 / len), 0.8f * std::acos(std::clamp(n.y, -1.0f, 1.0f))));
      m.m12 = at.x, m.m13 = at.y, m.m14 = at.z;
    }
  }
  const float hang = hanging(t, name, m);
  if (hang <= 0) return true;
  float scale = std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
  if (hang > (rock ? 0.75f : 0.5f) * partHeight(name) * scale + 0.05f) return false;
  m.m13 -= hang + 0.02f;
  return true;
}

// The pieces that lie on the ground rather than stand on it (build_woodfloor2.py):
// laid along the slope (putDetail).
// The levels' distances for the flowers in drifts (putDetail).
constexpr float kDriftNear = 4, kDriftLite = 9;
// ... and sink away by 38 m, where the land's own colour carries the drift on (springFloor).
constexpr float kDriftReach = 38;
bool liesFlat(const std::string& name) {
  return name.rfind("leafgeo_", 0) == 0 || name.rfind("twiggeo_", 0) == 0 || name.rfind("mossgeo_", 0) == 0 ||
         name.rfind("conegeo_", 0) == 0 || name.rfind("screegeo_", 0) == 0 || name.rfind("limbgeo_", 0) == 0 || name.rfind("dryasgeo_", 0) == 0 ||
         name.rfind("cobblegeo_", 0) == 0 || name.rfind("sphagnumgeo_", 0) == 0 || name.rfind("tormentilgeo_", 0) == 0 ||
         name.rfind("crowberrygeo_", 0) == 0 || name.rfind("cladoniageo_", 0) == 0 || name == "clovergeo_0" ||
         name.rfind("crustgeo_", 0) == 0 || name.rfind("slabgeo_", 0) == 0 || name.rfind("snaggeo_", 0) == 0 ||
         name == "clodgeo_0" || name == "limestonegeo_1" || name.rfind("petalgeo_", 0) == 0 || name == "cedarlittergeo_0" || name.rfind("tropleafgeo_", 0) == 0 || name == "selaginellageo_0" ||
         name.rfind("thornlittergeo_", 0) == 0 || name.rfind("dunggeo_", 0) == 0 || name == "tribulusgeo_0" ||
         name.rfind("sprucesnowgeo_", 0) == 0 || name == "hooftrackgeo_0" || name == "feedcratergeo_0" ||
         name.rfind("redwoodlittergeo_", 0) == 0 || name == "radiatalittergeo_0" || name.rfind("sintergeo_", 0) == 0 ||
         name.rfind("pinelittergeo_", 0) == 0 || name.rfind("dunemossgeo_", 0) == 0 || name == "blowoutgeo_0";
}
// levels: a boulder's (rocksToDetail) level distances, of kRockNear and kRockLite.
void putDetail(Detail& d, const std::string& name, Vector3 p, float yaw, float sc, float tint, float rank, float reach, bool sway = false,
               bool shadow = false, float levels = 0);
// Where the stage being built keeps its instanced detail: the boulders go
// there (rocksToDetail).
thread_local Detail* gRocks = nullptr;
// The houses with levels of their own ("_mid" twins, tools/buildings) go
// in with the instanced trees (Scenery::treeLayer): the full model close
// to, its mid twin further off, its far twin in the tile's far layer.
thread_local Detail* gHouseLayer = nullptr;
// A boulder with levels of its own (tools/rocks/build_boulders.py: rock_N,
// its "_mid" and "_far" twins) is ~2,600 triangles close up: too many to
// copy into the soup thousands of times, so near the road it's drawn
// instanced instead (detail.h), its levels chosen by distance, out to
// kRockReach. Further from the road, its far twin in the soup as before.
// Only a model placed as place() places it (a turn and one size): a rock
// stretched into a ledge stays in the soup.
constexpr float kRockReach = 300;
constexpr float kRockBand = 90;  // how far from the road boulders are drawn instanced
// Far from the road, a boulder in the soup is its far twin cut down again
// to about a third (~18 triangles, as the old far rocks): there are tens
// of thousands of them on a stage (lod_test, route_test budgets).
const Soup& rockStandIn(const std::string& base) {
  static std::mutex lock;
  static std::map<std::string, Soup> made;
  std::lock_guard<std::mutex> g(lock);
  auto it = made.find(base);
  if (it == made.end()) it = made.emplace(base, simplify(part(base + "_far"), 0.33f)).first;
  return it->second;
}
// A stone at the trail's edge, a few tens of centimetres across, needs its
// full shape only a few metres off, and casts no shadow worth the pass; a
// boulder holds its levels further out. (In steps: a kind each.)
struct RockLevels {
  float levels, reach;
  bool shadow;
  // (They thin out by rank only at the very end of their reach.)
  float rank(const Matrix& m) const { return hash01(int(m.m12 * 3), int(m.m14 * 3), 917); }
};
RockLevels rockLevels(const std::string& base, float sc) {
  const float size = partSize(base) * sc;
  if (size < 0.6f) return {0.25f, 60, false};
  if (size < 1.4f) return {0.5f, 150, true};
  return {1, kRockReach, true};
}
// Which of the scanned trunks (tools/plants/build_deadwood.py) lies here, r from 0 to 1, mostly the
// twisted one with its broken limb; and its scale to come out so many metres long.
std::string fallenTrunk(float r) { return r * 13 - std::floor(r * 13) < 0.65f ? "fallen_0" : "fallen_1"; }
float fallenScale(const std::string& name, float metres) { return metres / partSize(name); }
// Only a turn and one size, as place() makes (a rock stretched into a ledge isn't).
bool placedPlainly(const Matrix& m, float* scale) {
  const float sc = std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
  *scale = sc;
  return sc > 1e-4f && std::fabs(m.m5 - sc) <= 1e-3f * sc && std::fabs(m.m1) + std::fabs(m.m4) + std::fabs(m.m6) + std::fabs(m.m9) <= 1e-3f * sc;
}
void noteThing(const std::string& name, const Matrix& m) {
  // (The few big things stand further back, and are looked at from there.)
  bool landmark = isProp(name);
  for (const char* p : {"hives", "fishrack", "windpump", "naust", "haybale_"}) landmark = landmark || name.rfind(p, 0) == 0;
  if (gThings && gLine.t && gLine.t->roadDistAt(m.m12, m.m14) < (landmark ? 150.0f : kThingReach)) gThings->push_back({name, {m.m12, m.m13, m.m14}, std::atan2(m.m8, m.m10)});
}

bool rocksToDetail(TiledSoup& soup, const std::string& name, const Matrix& m, Vector3 p, float tint) {
  if (!gRocks || !gLine.t) return false;
  const bool wood = isWoodScan(name.c_str());
  if (!wood && !isRockPart(name.c_str())) return false;
  const uint8_t material = wood ? 0 : mat(Material::Rock);
  const bool farName = name.size() > 4 && name.compare(name.size() - 4, 4, "_far") == 0;
  const std::string base = farName ? name.substr(0, name.size() - 4) : name;
  if (!hasPart(base + "_mid")) return false;
  float sc;
  if (!placedPlainly(m, &sc)) return false;
  const float hw = gLine.road ? gLine.road->width / 2 : 0;
  // (Instanced out to kRockBand from the road, whatever lod() made of it:
  // a few-triangle stand-in in the soup showed as a faceted green lump in
  // the woods, 10-20 m from the camera where the trail turns.)
  // (And one sunk under a lake stays there in the soup, as it always was.)
  if (gLine.t->roadDistAt(m.m12, m.m14) > hw + kRockBand || m.m13 < gLine.t->waterY - 0.15f) {
    // (Far from the road: in the soup, as any far rock, settled and kept out of the water.)
    Matrix q = m;
    if (!settle(*gLine.t, base + "_far", q) || gLine.t->riverAt(q.m12, q.m14) > 0.85f || gLine.t->channelAt(q.m12, q.m14) > 0.45f) return true;
    if (gPlaced) (*gPlaced)[base + "_far"]++;
    soup.at(p).append(wood ? part(base + "_far") : rockStandIn(base), q, tint, false, material);
    if (partSize(base + "_far") * sc >= kFarMinSize) soup.farAt(p).append(partFar(base + "_far", false), q, tint, false, material);
    return true;
  }
  const RockLevels L = rockLevels(base, sc);
  const size_t had = gRocks->pieces.size();
  putDetail(*gRocks, base, {m.m12, m.m13, m.m14}, std::atan2(m.m8, m.m0), sc, tint, L.rank(m), L.reach, false, L.shadow, L.levels);
  // (Settled down a bank and under the lake: not there.)
  if (gRocks->pieces.size() > had && gRocks->pieces.back().at.y < gLine.t->waterY - 0.15f) {
    gRocks->pieces.pop_back();
    return true;
  }
  if (gRocks->pieces.size() > had) noteThing(base, m);
  // (A big one close beside the way: somewhere to look at them, --look boulder.)
  const float size = partSize(base) * sc, rd = gLine.t->roadDistAt(m.m12, m.m14);
  if (gRocks->pieces.size() > had && !wood && size > 1.8f && rd > 2.5f && rd < 9) {
    const Vector3 at = gRocks->pieces.back().at;
    gRocks->boulders.push_back({at.x, at.y, at.z, size});
  }
  return true;
}

void putModel(TiledSoup& soup, const std::string& name, Matrix m, Vector3 p, float tint = 1, bool sway = false) {
  stopIfCalledOff();
  if (rocksToDetail(soup, name, m, p, tint)) return;
  // (Whatever stands on the land stands on it, not over it.)
  if (gLine.t && scatter(name, sway) && !settle(*gLine.t, name, m)) return;
  // (Nothing grows or lies in a river.)
  if (gLine.t && scatter(name, sway) && gLine.t->riverAt(m.m12, m.m14) > 0.85f) return;
  // (Nor in a stream's channel, or on its cut banks.)
  if (gLine.t && scatter(name, sway) && gLine.t->channelAt(m.m12, m.m14) > 0.45f) return;
  if (gLine.t && scatter(name, sway)) {
    float scale = std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
    const float r = partReach(name) * scale;
    // (The land's map of the distance is coarse: close to, measure it exactly.)
    float d = gLine.t->roadDistAt(m.m12, m.m14);
    if (d - r < gLine.clear + 2 * gLine.t->cell()) d = trailDist(*gLine.road, *gLine.t, m.m12, m.m14);
    if (d - r < gLine.clear) return;
    if (gLine.onLane(m.m12, m.m14, r)) return;
    if (gLine.walls && gLine.walls->on(m.m12, m.m14, std::min(r, 1.5f))) return;
    if (gLine.kept) gLine.kept->push_back({m.m12, m.m14, r, 0});
  }
  if (gPlaced) (*gPlaced)[name]++;
  noteThing(name, m);
  if (gLying && gLine.t && climbable(name) && gLine.t->roadDistAt(m.m12, m.m14) < 8) gLying->push_back({name, m});
  if (gHouses && isHouse(name)) gHouses->push_back({name, {m.m12, m.m13, m.m14}, std::atan2(m.m8, m.m10)});
  if (gHouseLayer && isHouse(name) && hasPart(name + "_mid")) {
    float sc;
    if (placedPlainly(m, &sc)) {
      DetailPiece pc;
      pc.kind = gHouseLayer->kind(name, false, true, 0, kHouseNear, kHouseLite);
      pc.at = {m.m12, m.m13, m.m14};
      pc.yaw = std::atan2(m.m8, m.m10), pc.scale = sc, pc.tint = tint, pc.rank = 0, pc.reach = 1e5f, pc.whole = true;
      gHouseLayer->add(pc);
      soup.farAt(p).append(partFar(name, false), m, tint, false, 0);
      return;
    }
  }
  // The worked-stone and timber props with levels of their own (tools/buildings/build_trailprops.py): instanced
  // likewise, full only close to.
  if (gHouseLayer && isProp(name) && hasPart(name + "_mid")) {
    float sc;
    if (placedPlainly(m, &sc)) {
      DetailPiece pc;
      const bool asHouse = isStoneHut(name) || isLandmark(name);
      const float near = asHouse ? kHouseNear : isRoadside(name) ? kRoadsideNear : kPropNear, lite = asHouse ? kHouseLite : isRoadside(name) ? kRoadsideLite : kPropLite;
      pc.kind = gHouseLayer->kind(name, false, true, 0, near, lite);
      pc.at = {m.m12, m.m13, m.m14};
      pc.yaw = std::atan2(m.m8, m.m10), pc.scale = sc, pc.tint = tint, pc.rank = 0, pc.reach = 1e5f, pc.whole = true;
      gHouseLayer->add(pc);
      soup.farAt(p).append(partFar(name, false), m, tint, false, 0);
      return;
    }
  }
  // (Rock is rock. The houses bring their own textures: tools/buildings.)
  const uint8_t material = isRockPart(name.c_str()) ? mat(Material::Rock) : 0;
  soup.at(p).append(part(name), m, tint, sway, material);
  float scale = std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
  // Vines don't sway, but they're plants too: rows of green from far off.
  bool plant = sway || name == "vines" || name.rfind("lavender", 0) == 0;
  if (partSize(name) * scale < kFarMinSize) return;
  // A tree far off: its impostor (a picture of it, 2 triangles), where there is one.
  if (plant)
    if (const Impostor* imp = impostorFor(name)) return appendImpostor(soup.impAt(p), *imp, m, tint);
  // (A rock's far copy under the rock photo too: in plain colours it was a
  // flat green lump where a tile shows its far layer close by.)
  soup.farAt(p).append(partFar(name, plant), m, tint, false, material);
}
// A small thing on the ground (detail.h): placed and checked exactly as
// putModel places a model in the soup (settled on the land, out of the
// water, clear of the trail's line and the lanes, kept from under the
// grass), then drawn instanced, out to `reach` metres from the camera.
// rank (0..1): the order in which they thin out towards the reach.
void putDetail(Detail& d, const std::string& name, Vector3 p, float yaw, float sc, float tint, float rank, float reach, bool sway,
               bool shadow, float levels) {
  Matrix m = place(p, yaw, sc);
  DetailPiece pc;
  if (gLine.t) {
    const Terrain& t = *gLine.t;
    if (isRockPart(name.c_str()) || isWoodScan(name.c_str())) {
      // (The lean settle() gives a rock: the same, as the instance's own.)
      const Vector3 n = t.normalAt(m.m12, m.m14);
      const float len = std::hypot(n.z, n.x);
      if (len > 0.05f) pc.tiltAxis = {n.z / len, 0, -n.x / len}, pc.tilt = 0.8f * std::acos(std::clamp(n.y, -1.0f, 1.0f));
    }
    if (liesFlat(name)) {
      // A patch that lies on the ground (fallen leaves, twigs, a moss
      // cushion): laid along the slope, not level with one edge buried,
      // then let down till none of its feet is in the air.
      const Vector3 n = t.normalAt(m.m12, m.m14);
      const float len = std::hypot(n.z, n.x);
      if (len > 0.05f) pc.tiltAxis = {n.z / len, 0, -n.x / len}, pc.tilt = std::acos(std::clamp(n.y, -1.0f, 1.0f));
      pc.at = {m.m12, m.m13, m.m14}, pc.yaw = yaw, pc.scale = sc;
      float hang = -1e9f, least = 1e9f, sum = 0;
      for (const Vector3& b : partBase(name)) {
        const Vector3 w = detailPoint(pc, b);
        const float h = w.y - t.surfaceAt(w.x, w.z);
        hang = std::max(hang, h), least = std::min(least, h), sum += h;
      }
      if (hang > 0.12f * sc + 0.03f) return;  // (on a bump's top, a lip: leave it out)
      if (name.rfind("crustgeo_", 0) == 0) {
        // A soil crust is a skin 3 cm thick, its edge drawn out to nothing
        // on the sand: let down like the rest, all of it was under the
        // ground but its knobs' tips (dark shards on the sand). Only where
        // the land is even under it, then, on the middle of its feet and a
        // few millimetres up (no foot of it 3 cm in the air).
        if (partBase(name).empty()) return;
        const float mid = sum / float(partBase(name).size());
        if (hang - mid > 0.02f || mid - least > 0.03f) return;
        m.m13 -= mid - 0.005f * sc;
      } else if (hang > 0) m.m13 -= hang + 0.01f;
    } else if (!settle(t, name, m)) return;
    if (t.riverAt(m.m12, m.m14) > 0.85f || t.channelAt(m.m12, m.m14) > 0.45f) return;
    const float r = partReach(name) * sc;
    float dd = t.roadDistAt(m.m12, m.m14);
    if (dd - r < gLine.clear + 2 * t.cell()) dd = trailDist(*gLine.road, t, m.m12, m.m14);
    if (dd - r < gLine.clear) return;
    if (gLine.onLane(m.m12, m.m14, r)) return;
    if (gLine.walls && gLine.walls->on(m.m12, m.m14, std::min(r, 1.5f))) return;
    if (gLine.kept) gLine.kept->push_back({m.m12, m.m14, r, 0});
  }
  if (gPlaced) (*gPlaced)[name]++;
  // (Bluebells and ramsons stand in drifts of hundreds: the many past a few
  // metres take their lighter levels sooner, as small as they are.)
  const bool drift = name.rfind("bluebellgeo_", 0) == 0 || name.rfind("ramsonsgeo_", 0) == 0;
  pc.kind = d.kind(name, sway, shadow, isRockPart(name.c_str()) ? mat(Material::Rock) : 0, drift ? kDriftNear : kRockNear * levels,
                   drift ? kDriftLite : kRockLite * levels);
  pc.at = {m.m12, m.m13, m.m14};
  pc.yaw = yaw, pc.scale = sc, pc.tint = tint, pc.rank = rank, pc.reach = reach;
  d.add(pc);
}
// A model with levels of its own into the standing layer where `m` has set it (settled, clear of the way: putTree,
// putBigLeaf), and its far twin or impostor for past the layer's reach.
void standTree(Detail& d, TiledSoup& soup, const std::string& name, Vector3 p, float yaw, float sc, float tint, const Matrix& m, float near,
               float lite) {
  if (gPlaced) (*gPlaced)[name]++;
  noteThing(name, m);
  DetailPiece pc;
  // (A spruce under its load of snow stands like a rock: tools/plants/build_tykky.py.)
  const bool stiff = name.rfind("tykkygeo_", 0) == 0 || name.rfind("buriedgeo_", 0) == 0;
  pc.kind = d.kind(name, !stiff, true, 0, near, lite);
  pc.at = {m.m12, m.m13, m.m14};
  pc.yaw = yaw, pc.scale = sc, pc.tint = tint, pc.rank = 0, pc.reach = 1e5f, pc.whole = true;
  d.add(pc);
  d.spots.push_back({pc.at.x, pc.at.y, pc.at.z, partSize(name) * sc});
  // Its bole, if it has one (tools/plants/build_boles.py: "oak_1" stands in "oakbole_1"). Its roots spread wider than
  // the tree's own foot: on a bank too steep for them to reach the ground, the plain trunk stands as it did.
  if (const size_t cut = name.rfind('_'); cut != std::string::npos) {
    const std::string bole = name.substr(0, cut) + "bole" + name.substr(cut);
    if (hasPart(bole) && (!gLine.t || hanging(*gLine.t, bole, m) <= 0)) {
      pc.kind = d.kind(bole, false, true, 0, kBoleNear, kBoleLite);
      d.kinds[size_t(pc.kind)].bole = true;
      pc.reach = kBoleReach;
      noteThing(bole, m);
      d.add(pc);
    }
  }
  if (partSize(name) * sc < kFarMinSize) return;
  if (const Impostor* imp = impostorFor(name)) appendImpostor(soup.impAt(p), *imp, m, tint);
  else soup.farAt(p).append(partFar(name, true), m, tint, false, 0);
}
// A tree drawn instanced (the "trees" layer, detail.h) rather than copied
// into its tile's soup: placed and checked as putModel would, drawn whole
// with its own levels (the full model, its "_mid" and "_far" twins by
// distance from the camera) out to where the far layer takes over, where
// its impostor (appended to the tile's far layer here, as putModel would)
// stands in for it. (Real-height models only: an instance can't stretch.)

void putTree(Detail& d, TiledSoup& soup, const std::string& name, Vector3 p, float yaw, float sc, float tint, float near = kTreeNear, float lite = kTreeLite) {
  Matrix m = place(p, yaw, sc);
  if (gLine.t) {
    const Terrain& t = *gLine.t;
    if (!settle(t, name, m)) return;
    if (t.riverAt(m.m12, m.m14) > 0.85f || t.channelAt(m.m12, m.m14) > 0.45f) return;
    const float r = partReach(name) * sc;
    float dd = t.roadDistAt(m.m12, m.m14);
    if (dd - r < gLine.clear + 2 * t.cell()) dd = trailDist(*gLine.road, t, m.m12, m.m14);
    if (dd - r < gLine.clear) return;
    if (gLine.onLane(m.m12, m.m14, r)) return;
    if (gLine.walls && gLine.walls->on(m.m12, m.m14, std::min(r, 1.5f))) return;
    if (gLine.kept) gLine.kept->push_back({m.m12, m.m14, r, 0});
  }
  standTree(d, soup, name, p, yaw, sc, tint, m, near, lite);
}
// What a rider brushes past beside the trail, in real geometry with levels of its own where the old cards were asked
// for: the rainforest's big-leaved herbs ("heliconia_", "bigleaf_": a leaf a metre long was two or four flat triangles,
// its painted veins 3 mm a texel; tools/plants/build_rforestbig.py, build_rforestgeo.py), Lapland's buried young spruces
// and twigs ("buried_", "twigs_"; build_tykky.py, build_wintergeo.py). The caller has kept the way clear. False past
// kBigLeafReach of the way, or if it's none of them (then the card goes in as before).
constexpr float kBigLeafReach = 45, kBigLeafNear = 8, kBigLeafLite = 20;
bool putBigLeaf(Detail& layer, TiledSoup& soup, const Terrain& t, const std::string& old, Vector3 p, float yaw, float sc, float tint, float r) {
  std::string name;
  if (old == "heliconia_0" || old == "heliconia_1") name = "heliconiageo_" + old.substr(10);
  else if (old == "bigleaf_0") name = "earleafgeo_0";
  else if (old == "bigleaf_1") name = std::fmod(r * 13.7f, 1.0f) < 0.6f ? "calatheageo_0" : "dieffengeo_0", sc *= 1.1f;
  else if (old == "buried_0" || old == "buried_1") name = "buriedgeo_" + old.substr(7);  // (Lapland's young spruces under the snow)
  else if (old == "twigs_0") name = "birchsnowgeo_0", sc *= 1.35f;  // (and the twigs out of it: build_wintergeo.py's)
  else if (old == "twigs_1") name = "willowsnowgeo_0", sc *= 1.05f;
  if (name.empty() || !hasPart(name) || t.roadDistAt(p.x, p.z) > kBigLeafReach) return false;
  Matrix m = place(p, yaw, sc);
  if (!settle(t, name, m)) return true;  // (no footing for it: nor for the card)
  standTree(layer, soup, name, p, yaw, sc, tint, m, kBigLeafNear, kBigLeafLite);
  return true;
}
// The shrubs (tools/plants/build_shrubs.py): what grows at a spot is what would there, by the stage's country, the
// wet, the shade and the height, where one round bush stood for them all.
//   Britain: bramble in the light (wood edges, banks, the trail's side), holly in the woods' shade, grey willow with
//   its feet wet; the open moor's top has none (it's heather's). The fjords: grey willow. The Alps: green alder on the
//   steep, wet and north sides, dwarf mountain pine above it to the tree line, none on the grazed valley floor.
//   The Mediterranean: mastic, and grey willow by the water. Japan: camellia. Rotorua: manuka. Costa Rica: miconia.
// "" where no shrub belongs.
enum class ShrubSpot { Open, Edge, Bank };  // out in the land, a wood's edge or the trail's side, a river's bank
std::string shrubAt(const Terrain& t, const Biome& B, Vector3 p, float forest, ShrubSpot spot, float r) {
  const std::string v = std::to_string(int(std::fmod(r * 977.0f, 1.0f) * 2) % 2);
  const float ny = t.normalAt(p.x, p.z).y;
  const bool wet = spot == ShrubSpot::Bank || p.y < t.waterY + 2.0f || t.gullyAt(p.x, p.z) > 0.2f;
  const float pickOne = std::fmod(r * 71.3f, 1.0f);
  switch (B.id) {
    case BiomeId::Autumn:
    case BiomeId::Spring:
      if (wet) return "greywillow_" + v;
      return (forest > 0.65f ? pickOne < 0.4f : pickOne < 0.1f) ? "hollybush_" + v : "bramble_" + v;
    case BiomeId::Coast:
    case BiomeId::CoastPath:
      return wet && B.id == BiomeId::Coast ? "greywillow_" + v : "bramble_" + v;
    case BiomeId::Moor:
      if (wet) return "greywillow_" + v;
      return forest > 0.18f ? "bramble_" + v : "";
    case BiomeId::Fjord:
      return "greywillow_" + v;
    case BiomeId::Alpine: {
      if (spot == ShrubSpot::Bank) return pickOne < 0.5f ? "greywillow_" + v : "greenalder_" + v;
      const float high = t.treeLine - p.y;  // metres below the tree line
      // (Never a clump alone in the valley's hay: up by the last trees, or on ground too steep to mow.)
      if ((high < 40 || (high < 90 && ny < 0.9f)) && ny > 0.6f && pickOne < 0.75f) return "mugo_" + v;
      const bool north = t.normalAt(p.x, p.z).z > 0.12f;
      if (wet || ny < 0.9f || north || forest > 0.4f) return "greenalder_" + v;
      return "";
    }
    case BiomeId::Tuscany:
    case BiomeId::Provence:
      return spot == ShrubSpot::Bank ? "greywillow_" + v : "mastic_" + v;
    case BiomeId::Sakura: return "camellia_" + v;
    case BiomeId::Volcano: return "manuka_" + v;
    case BiomeId::Rainforest: return "miconia_" + v;
    case BiomeId::Savanna: return "thornbush_" + v;
    case BiomeId::Canyon: return "rabbitbrush_0";
    case BiomeId::Dunes: return "creepwillow_0";
    case BiomeId::Winter: return "twigs_" + v;
    default: return "";
  }
}
// Its levels: a shrub is a fifth of a tree's height, so it takes the lighter ones sooner; and it's drawn instanced
// out to kShrubReach from the way, its far twin in the tile's layer past that.
constexpr float kShrubReach = 60;
constexpr float kSnowTreeNear = 16, kSnowTreeLite = 50;  // (a snow-loaded spruce's levels, 4-7 m tall)
// A temple's gates stand over the trail from kGateFirst short of its turning, back another kGateRun at most. Along
// them the cherries keep their crowns (some 6 m) clear of the gates' beams.
constexpr float kGateFirst = 34, kGateStep = 3.2f, kGateRun = 20 * kGateStep, kGateCrown = 6;
constexpr float kGateTrunk = 4.2f;  // how near the way a cedar may stand there: past the beams' ends (3.1 m) and its own root flare
bool underGates(const Terrain& t, const std::vector<Scenery::Shrine>& shrines, float s, float along) {
  for (const Scenery::Shrine& sh : shrines) {
    if (sh.pagoda) continue;
    const float first = t.roadSAt(sh.pos.x, sh.pos.z) - kGateFirst;
    if (s > first - kGateRun - along && s < first + along) return true;
  }
  return false;
}
// One set in the land (or two or three together, as brambles come), stood back from the riding line by its own spread.
// The new shrubs are modelled at their real size: sc about 1.
void putShrub(Detail& layer, TiledSoup& soup, const Terrain& t, const Biome& B, Vector3 p, float forest, ShrubSpot spot, float r, float sc) {
  const std::string name = shrubAt(t, B, p, forest, spot, r);
  if (name.empty() || !hasPart(name)) return;
  const bool leveled = hasPart(name + "_mid");
  const int n = name.rfind("bramble_", 0) == 0 && spot != ShrubSpot::Open ? 1 + int(std::fmod(r * 13.7f, 1.0f) * 2.4f) : 1;
  for (int j = 0; j < n; j++) {
    const float k = std::fmod(r * 53.1f + 0.37f * float(j), 1.0f), a = r * 70 + 2.4f * float(j);
    const float x = p.x + (j ? 1.7f * std::cos(a) : 0.0f), z = p.z + (j ? 1.7f * std::sin(a) : 0.0f);
    if (j && !t.inside(x, z, 2)) continue;
    const Vector3 q{x, t.surfaceAt(x, z) - 0.05f, z};
    const float size = sc * (0.85f + 0.3f * k), yaw = r * 40 + 2.1f * float(j), tint = 0.9f + 0.18f * k;
    if (q.y < t.waterY + 0.2f) continue;
    const float d = t.roadDistAt(x, z);
    if (leveled && d < kShrubReach) putTree(layer, soup, name, q, yaw, size, tint, kShrubNear, kShrubLite);
    else putModel(soup, d > kFullDetail && hasPart(name + "_far") ? name + "_far" : name, place(q, yaw, size), q, tint, true);
  }
}
// Tuscany's and Provence's new trees (tools/plants/build_med_trees.py, --trees new) where the old ones are set out
// one by one (the avenues and crest clumps of cypress, the olive groves' rows, the farm drives): the olive_ and
// cypress_ asked for become olivetree_ (5.4-6.9 m, crowns 4.4-6.3 m: a little smaller in the groves' 6 m rows) and
// ccypress_ (15-21 m columns), instanced within `reach` of the way and their far twins in the soup beyond. False
// where there's nothing new to plant (then the old model goes in as before).
bool medTree(Detail& layer, TiledSoup& soup, const std::string& old, Vector3 p, float yaw, float roadDist, float hw, uint32_t h) {
  if (!gTreesNew) return false;
  const bool olive = old.rfind("olive_", 0) == 0;
  const char* sp = olive ? "olivetree_" : old.rfind("cypress_", 0) == 0 ? "ccypress_" : nullptr;
  if (!sp || !hasPart(std::string(sp) + "0")) return false;
  const float k = float(h % 1000) / 1000, k2 = float((h / 1000) % 1000) / 1000;
  const std::string name = sp + std::to_string(int(k * 2.99f));
  const float sc = olive ? 0.78f + 0.2f * k2 : 0.8f + 0.2f * k2, reach = olive ? 60.0f : 100.0f;
  const float tint = 0.92f + 0.16f * k2;
  if (roadDist < hw + reach) putTree(layer, soup, name, p, yaw, sc, tint);
  else putModel(soup, name + "_far", place(p, yaw, sc), p, tint, true);
  return true;
}
// A clump of one of the woods' plants in real geometry (tools/plants/
// build_woodgeo.py: "bluebellgeo_", "ramsonsgeo_", "cowparsleygeo_",
// "maleferngeo_"), n of them spread within `spread` metres of p, each its
// own variant, turn and size: drawn instanced (detail.h), the full model
// only within a few metres of the camera.
void putGeoClump(Detail& d, const Terrain& t, const std::string& base, Vector3 p, int n, float spread, float sc, float tint, float reach,
                 bool shadow) {
  const int s = int(std::floor(p.x * 7.0f)) * 73 + int(std::floor(p.z * 7.0f)) * 1009;
  for (int j = 0; j < n; j++) {
    const float a = hash01(j, s, 4111) * 6.2831853f, r = j ? spread * std::sqrt(0.15f + 0.85f * hash01(j, s, 4112)) : 0.0f;
    const float x = p.x + std::cos(a) * r, z = p.z + std::sin(a) * r;
    const Vector3 q{x, t.surfaceAt(x, z) - 0.02f, z};
    const float k = hash01(j, s, 4113);
    putDetail(d, base + std::to_string(int(k * 97) % 2), q, k * 40 + float(j), sc * (0.8f + 0.4f * hash01(j, s, 4114)), tint * (0.94f + 0.12f * k),
              hash01(j, s, 4115), reach, true, shadow);
  }
}
// A piece of road or trail surface: the same in both layers.
void putBoth(TiledSoup& soup, Vector3 p, const Soup& piece) {
  soup.at(p).append(piece, MatrixIdentity());
  soup.farAt(p).append(piece, MatrixIdentity());
}

// The same, with a plainer piece for the far tiles.
void putBothLevels(TiledSoup& soup, Vector3 p, const Soup& piece, const Soup& far) {
  soup.at(p).append(piece, MatrixIdentity());
  if (!far.pos.empty()) soup.farAt(p).append(far, MatrixIdentity());
}

// The yaw that turns a model's +Z towards dir.
float faceYaw(Vector3 dir) { return std::atan2(dir.x, dir.z); }
// The yaw that turns a model's +X along dir.
// Whether the unfielded plot `id` (see fieldAt) is an olive grove (Tuscany).
bool oliveGrove(uint32_t id, uint32_t seed) { return hash01(int(id & 0xffff), int(id >> 16), seed + 47) < 0.45f; }
float alongYaw(Vector3 dir) { return std::atan2(-dir.z, dir.x); }

// How far (x, z) is from the trail's centre line, exactly: the land's own
// figure is read off its grid, which is too coarse within a few metres of
// a line a foot wide.
float trailDist(const Road& road, const Terrain& t, float x, float z) {
  float best = 1e9f;
  const float e = t.cell() * 0.5f;
  const int n = int(road.pts.size());
  for (float dx : {-e, e})
    for (float dz : {-e, e}) {
      int mid = int(std::lround(t.roadSAt(x + dx, z + dz) + road.lead));
      for (int i = std::max(0, mid - 14); i < std::min(n - 1, mid + 14); i++) {
        Vector3 a = road.pts[size_t(i)].pos, b = road.pts[size_t(i) + 1].pos;
        float abx = b.x - a.x, abz = b.z - a.z;
        float f = std::clamp(((x - a.x) * abx + (z - a.z) * abz) / std::max(1e-6f, abx * abx + abz * abz), 0.0f, 1.0f);
        best = std::min(best, std::hypot(x - a.x - abx * f, z - a.z - abz * f));
      }
    }
  // (And off the ways round its obstacles.)
  return (road.ways.empty() && road.paths.empty()) || best > 8 ? best : std::min(best, road.wayDist(x, z));
}

// How tall a model is (its highest point above its foot), unscaled.
float topOf(const std::string& name) {
  float y = 0;
  for (const Vector3& v : part(name).pos) y = std::max(y, v.y);
  return y;
}

// How far out from its foot a model reaches below head height at this
// scale: a broadleaf's trunk, but a pine's lowest boughs.
float girth(const std::string& name, float scale, float stretch = 1) {
  float r = 0;
  for (const Vector3& v : part(name).pos)
    if (v.y * scale * stretch < 2.2f) r = std::max(r, std::hypot(v.x, v.z) * scale);
  return r;
}


// A trail's bare earth (each biome has its own: biome.h).
Color trailDirt(const Biome& b) { return b.trailDirt; }

// One section of the trail's boardwalk: centred at course distance s, laid `lap` over its neighbour (up to a bridge).
struct Boards {
  float s, lap;
  bool bog;  // over a bog (not the water's edge)
};

// Boardwalk where the trail passes low, wet ground: by the water's edge,
// and on the moor and in the woods over the ground that would otherwise be
// its worst mud (core/mud.h: the hollows and level peat where water
// gathers), from firm ground to firm ground.
// (Not on a real trail: its boardwalks would be made up. Where it really
// crosses wet ground, the map has a stream, and it fords it.)
std::vector<Boards> planBoards(const Course& c, const Road& road, const Terrain& t, const Biome& B) {
  std::vector<Boards> out;
  const float hw = road.width / 2;
  const bool boggy = (B.id == BiomeId::Moor || englishWoods(B.id)) && !c.real();
  std::vector<Vector2> planked;  // from, to
  if (boggy) {
    // The muddiest stretches, worst first, a few to a stage and well apart.
    struct Bog {
      float from, to, worst;
    };
    std::vector<Bog> bogs;
    for (float s = 40; s < c.length - 40; s += 2) {
      if (t.mudAt(s) < 0.3f) continue;
      Bog b{s, s, 0};
      for (float last = s; s < c.length - 40 && s - last < 10; s += 2)
        if (const float m = t.mudAt(s); m >= 0.3f) last = b.to = s, b.worst += m;
      if (b.to - b.from >= 8) bogs.push_back(b);
    }
    std::sort(bogs.begin(), bogs.end(), [](const Bog& a, const Bog& b) { return a.worst > b.worst; });
    for (const Bog& b : bogs) {
      const float from = b.from - 4, to = std::min(b.to + 4, b.from + 60);
      bool ok = planked.size() < 1 + size_t(c.length / 900);
      for (const Vector2& q : planked) ok &= to < q.x - 150 || from > q.y + 150;
      for (float s = from; s <= to && ok; s += 2) ok = road.at(s).hairpin < 0.15f && !obstacleAt(c, s, 3) && t.earthAt(road.at(s).pos.x, road.at(s).pos.z) < 0.02f;
      if (ok) planked.push_back({from, to});
    }
  }
  for (float s = 0; s < c.length; s += 2) {
    RoadPoint rp = road.at(s);
    float l = t.heightAt(rp.pos.x - rp.right.x * (hw + 2), rp.pos.z - rp.right.z * (hw + 2));
    float r = t.heightAt(rp.pos.x + rp.right.x * (hw + 2), rp.pos.z + rp.right.z * (hw + 2));
    bool wet = std::min(l, r) < t.waterY + 0.4f;
    bool bog = false;
    for (const Vector2& q : planked) bog |= s >= q.x && s <= q.y;
    if ((!wet && !bog) || t.form.bridgeAt(s, 1) || obstacleAt(c, s, 3)) continue;
    // (Nor over a berm or a jump: it's dug earth there, and dry.)
    if (t.earthAt(rp.pos.x, rp.pos.z) > 0.02f || t.earthAt(rp.pos.x - rp.right.x * hw, rp.pos.z - rp.right.z * hw) > 0.02f || t.earthAt(rp.pos.x + rp.right.x * hw, rp.pos.z + rp.right.z * hw) > 0.02f) continue;
    if (!t.inside(rp.pos.x, rp.pos.z, hw + 1)) continue;
    // None by a village: the trail meets its lane there (villageSpurs), on
    // dry ground by the houses.
    bool nearVillage = false;
    for (float pad : {-40.0f, 0.0f, 40.0f}) {
      const Stretch* st = t.form.at(s + pad);
      nearVillage = nearVillage || (st && st->kind == Setting::Village);
    }
    if (nearVillage) continue;
    // (Up to a bridge and on from it without a gap: a section lapped over its neighbour, butted to the deck.)
    if (const Bridge* b = t.form.bridgeAt(s, 3)) {
      const float butt = s < b->at ? b->from - 1 : b->to + 1;
      if (std::fabs(butt - s) > 0.15f && std::fabs(butt - s) < 2) out.push_back({butt, 0.025f, bog});
    }
    out.push_back({s, 0, bog});
  }
  std::sort(out.begin(), out.end(), [](const Boards& a, const Boards& b) { return a.s < b.s; });
  return out;
}

// How far the trail at s is under the boards: 1 under them, 0 from a stride away.
float underBoards(const std::vector<Boards>& boards, float s) {
  float d = 1e9f;
  for (const Boards& b : boards) d = std::min(d, std::fabs(s - b.s) - 1);
  return 1 - smoothstep(0.25f, 1.1f, d);
}

// Singletrack: the land itself, bared about a foot wide by the tyres (the
// dirt texture under the wheels, the land's own colour) with ruts pressed
// into it, worn a
// little into the ground, which comes right up to it. It is its own ribbon
// laid on the land (the land's triangles are metres across, far too big to
// draw it): its edges stand a few centimetres proud of the ground
// (Terrain keeps the ground kTrailSink under the centre line) and its
// shoulders dip just under the turf, so it neither floats nor stands up
// like a bank. Across a hillside it leans with the land (Terrain::crossFall).
// The outside of each switchback is banked up into a berm. Over a bridge
// the deck's planks are the trail.
void trailSurface(const Course& c, const Road& road, const Terrain& t, const Biome& b, const std::vector<Boards>& boards, TiledSoup& out, Soup& puddles) {
  // Not a line drawn on the ground (Andy: "the trail should be defined by
  // the things that go over it"): the land's own colour all the way across,
  // its texture bared to dirt under the wheels, and tyre ruts.
  const Color dirt = trailDirt(b);
  // (On snow, a winter trail groomed by snowmobile: packed snow, a metre
  // and more wide, a few centimetres down in the soft snow either side,
  // which the groomer's drag leaves in a low lip along each edge.)
  const bool groomed = b.snowy;
  // (New, trail_wear.h; a groomed snow trail's lips and packed snow stay as they were.)
  const bool fresh = gTrailNew && !groomed;
  const uint8_t soil = mat(groomed ? Material::Snow : Material::Dirt);
  // (Its shape, trail_wear.h: the ribbon is laid out past the widest wear.)
  const TrailShape shape = trailShapeOf(b.light.ground.trailWidth, b.light.ground.trailSwell, b.light.ground.trailBraid);
  // Mud (core/mud.h: where water gathers along the line, Terrain::mudAt):
  // the line churned into one deep rut where the wheels go, the mud
  // squeezed up into ridges either side of it and trodden out over the
  // edges, wider where riders have skirted round the worst; water lying
  // in the ruts and the hollows. Its colour is the biome's own earth,
  // dark where it's wet, paler where the ridges' tops are drying.
  const Color mudWet = mix3(shade(dirt, 0.55f), hex(0x3a2616), 0.45f), mudDry = mix3(dirt, hex(0x6b5a48), 0.35f);
  const Color mud = mix3(mudWet, mudDry, 0.5f);
  // The rut's profile between the worn line's edges (columns 3 and 4):
  // shoulder, rut's lip, bottom, bottom, lip, shoulder.
  static constexpr int kRut = 6;
  // The cross-section at a road point, by offsets to the right of the centre line.
  struct Section {
    Vector3 p[8];  // left foot, left crest (a berm's), soil, worn | worn, soil, right crest, right foot
    Color k[8];
    uint8_t m[8];
    float wet[8];  // how wet the surface is (world_ps: the trail's texture coordinates)
    Vector3 r[kRut];  // the rut, left to right (mud only)
    Color rk[kRut];
    float rw[kRut];
    float berm;    // how much of a berm (0..1), and on which side
    int outside;
    float mud;     // 0..1 (Terrain::mudAt)
    float pool;    // the level of the water standing here, or -1e9
    // Each column's normal, smooth across and along (filled in below): a
    // trail of flat facets caught the light at every crease, which the
    // wet's gloss showed up as hard edges round the ruts and along the
    // line's sides (Andy, 2026-12-08); and the feet take the land's own,
    // so the trail's edges are lit as the ground they sink into.
    Vector3 n[8], rn[kRut];
    // (New: gTrailNew.) Each column's offset right of the centre line
    // (world_ps draws the wear by it), and the land's second material and
    // its share there (Soup::blend), as the land itself is drawn.
    float off[8], roff[kRut];
    uint16_t bl[8], rbl[kRut];
    uint8_t rm[kRut];
    bool made = false;
  };
  auto section = [&](size_t k) {
    const RoadPoint& rp = road.pts[k];
    const float s = float(k) - road.lead;
    const float fall = t.crossFall(s);
    auto at = [&](float off, float y) {
      Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
      p.y += y + fall * off;
      return p;
    };
    float f = float(k);
    // The worn line stays under the wheels, narrowing and widening a little;
    // the loose soil either side of it comes and goes, wider in places.
    // Ragged: a long wander and a short jitter in each, so no edge runs
    // true for more than a stride or two.
    const float wetness = t.mudAt(s);
    float mid = 0.05f * noise2(f / 9.0f, 0.5f, 77) + 0.015f * noise2(f / 2.2f, 1.5f, 83);
    float w = kTrailLine / 2 + 0.06f * noise2(f / 6.0f, 2.5f, 78) + 0.025f * noise2(f / 1.6f, 3.5f, 84) + 0.3f * wetness;
    if (groomed) w = 0.5f + 0.05f * noise2(f / 7.0f, 2.5f, 78) + 0.02f * noise2(f / 1.9f, 3.5f, 84);
    // (Often next to nothing: the loose soil comes and goes on each side
    // on its own, so the edges never run as matching bands. In mud it's
    // trodden wide: riders and walkers going round the worst.)
    float sl = std::max(0.02f, 0.09f + 0.18f * noise2(f / 3.7f, 4.5f, 79) + 0.07f * noise2(f / 1.3f, 5.5f, 85)) + 0.4f * wetness;
    float sr = std::max(0.02f, 0.09f + 0.18f * noise2(f / 3.7f, 6.5f, 80) + 0.07f * noise2(f / 1.3f, 7.5f, 86)) + 0.4f * wetness;
    Section sec;
    sec.mud = wetness;
    sec.pool = t.poolLevelAt(s);
    // (A bare trail's berms are earthworks laid over this: trail_earth.h.)
    sec.berm = rp.outside != 0 && !(fresh && !c.real()) ? rp.hairpin : 0.0f;
    sec.outside = rp.outside;
    float bl = sec.outside < 0 ? sec.berm : 0.0f, br = sec.outside > 0 ? sec.berm : 0.0f;
    // (The groomed trail's lips: as a little berm each side, 8-14 cm up.)
    if (groomed) {
      bl = std::max(bl, groomedLip(t, s, road.lead, false)), br = std::max(br, groomedLip(t, s, road.lead, true));  // (rut.h: the pressed snow carries them too)
    }
    const float foot = -kTrailSink - 0.06f;  // just under the turf
    // The fringe (column 1, a berm's crest): where the ground beside the
    // trail is the land's own again, a ragged half metre or so out past
    // the scuffed soil, so the bare earth thins into it over a stride's
    // width rather than stopping at a line (Andy, 2026-12-08: "it still
    // looks like it is somehow drawn or cut into the terrain"). Each side
    // its own, wandering.
    float fl = groomed ? 0.1f : 0.3f + 0.16f * noise2(f / 2.3f, 40.5f, 101) + 0.08f * noise2(f / 0.8f, 41.5f, 102) + 0.2f * wetness;
    float fr = groomed ? 0.1f : 0.3f + 0.16f * noise2(f / 2.3f, 42.5f, 101) + 0.08f * noise2(f / 0.8f, 43.5f, 102) + 0.2f * wetness;
    // (New: the wear is drawn per pixel out to kTrailWearReach, so the
    // crests stand past it on the land's own look, and the feet further.)
    const float sc0 = groomed ? 0.0f : 0.12f;
    if (fresh && !groomed) {
      const float need = trailReach(shape) + kTrailWearWet * wetness + 0.06f;
      fl = std::max(fl, need - (mid + w + sc0 + sl)) + 0.08f * std::fabs(noise2(f / 1.9f, 44.5f, 103));
      fr = std::max(fr, need - (mid + w + sc0 + sr)) + 0.08f * std::fabs(noise2(f / 1.9f, 45.5f, 103));
    }
    const float sc = sc0;  // (the scuffed soil's least reach)
    sec.off[0] = -(mid + w + sc + sl + fl + 0.2f + 0.95f * bl);
    sec.off[1] = -(mid + w + sc + sl + fl + 0.6f * bl);
    sec.off[2] = mid - w - sc - sl * 0.6f, sec.off[3] = mid - w, sec.off[4] = mid + w, sec.off[5] = mid + w + sc + sr * 0.6f;
    sec.off[6] = mid + w + sc + sr + fr + 0.6f * br, sec.off[7] = mid + w + sc + sr + fr + 0.2f + 0.95f * br;
    sec.p[0] = at(sec.off[0], foot);
    sec.p[1] = at(sec.off[1], foot + 0.03f + 0.5f * bl);
    sec.p[2] = at(mid - w - sc - sl * 0.6f, 0.012f);
    sec.p[3] = at(mid - w, 0.0f);
    sec.p[4] = at(mid + w, 0.0f);
    sec.p[5] = at(mid + w + sc + sr * 0.6f, 0.012f);
    sec.p[6] = at(sec.off[6], foot + 0.03f + 0.5f * br);
    sec.p[7] = at(sec.off[7], foot);
    // Flush with the land, not a strip laid on it (no raised top, no
    // shoulders to catch the light): every column just over the ground
    // under it, the feet just under it; only a berm stands up.
    for (int j = 0; j < 8; j++) {
      // (New: the crests and feet on the land as it is drawn, so the
      // ribbon meets it to the centimetre where it sinks into it.)
      const bool outer = j <= 1 || j >= 6;
      const float g = fresh && outer ? t.landAt(sec.p[j].x, sec.p[j].z) : t.heightAt(sec.p[j].x, sec.p[j].z);
      const float lift = j == 0 || j == 7 ? -0.015f : kTrailFlush + (j == 1 ? 0.5f * bl : j == 6 ? 0.5f * br : 0.0f);
      sec.p[j].y = j == 0 || j == 7 ? std::min(sec.p[j].y, g + lift) : g + lift;
    }
    // The raw ground's lumps under the wheels (the bike rides over them:
    // liftRoad), spreading out a little either side.
    const float rough = trailRough(c, s, &t.form);
    sec.p[3].y += rough, sec.p[4].y += rough, sec.p[2].y += 0.5f * rough, sec.p[5].y += 0.5f * rough;
    // Mud: the rut down the middle where the wheels run (the riding line,
    // its bottom the trail's surface: Terrain/wake see it there), the mud
    // pushed up beside it into lumpy shoulders, the worn line's edges
    // churned up too, and the soil at the edges lipped up over any water
    // lying in it, so a puddle has a shore.
    for (int j = 0; j < 8; j++) sec.wet[j] = 0;
    if (wetness > 0) {
      // (Under boards nobody rides through it: it lies as it was.)
      const float depth = (0.015f + 0.075f * wetness) * (1 - underBoards(boards, s));
      // (The rut's width and the shoulders' reach wander, and the shoulders
      // are lumpy along the way, each side its own, and the bottom too:
      // churned, not extruded.)
      const float R = (0.06f + 0.05f * wetness) * (0.85f + 0.3f * noise2(f / 3.1f, 35.5f, 99));
      const float SL = (0.12f + 0.08f * wetness) * (0.75f + 0.5f * noise2(f / 2.7f, 36.5f, 99));
      const float SR = (0.12f + 0.08f * wetness) * (0.75f + 0.5f * noise2(f / 2.7f, 37.5f, 99));
      const float lo = mid - w + 0.012f, hi = mid + w - 0.012f;
      const float off[kRut] = {-R - SL, -R, -0.3f * R, 0.3f * R, R, R + SR};
      const float lumpL = 0.8f + 0.35f * noise2(f / 1.8f, 31.5f, 97) + 0.12f * noise2(f / 0.6f, 32.5f, 98);
      const float lumpR = 0.8f + 0.35f * noise2(f / 1.8f, 33.5f, 97) + 0.12f * noise2(f / 0.6f, 34.5f, 98);
      const float bed = 0.12f * noise2(f / 0.7f, 38.5f, 99);
      // (Where water stands the mud is slumped and spread: low humps the
      // water closes over in places, not a channel with a thread of water
      // down its bottom.)
      const float sunk = sec.pool > -1e8f ? 0.35f : 1.0f;
      const float up[kRut] = {lumpL * sunk, (0.55f + 0.2f * lumpL) * sunk, bed, -bed, (0.55f + 0.2f * lumpR) * sunk, lumpR * sunk};
      for (int q = 0; q < kRut; q++) {
        const float o = std::clamp<float>(off[q], lo + 0.01f * float(q), hi - 0.01f * float(kRut - 1 - q));
        sec.r[q] = at(o, 0.0f);
        sec.roff[q] = o;
        sec.r[q].y = t.heightAt(sec.r[q].x, sec.r[q].z) + kTrailFlush + rough + depth * up[q];
      }
      sec.p[3].y += 0.4f * depth * lumpL * sunk, sec.p[4].y += 0.4f * depth * lumpR * sunk;
      sec.p[2].y += 0.25f * depth, sec.p[5].y += 0.25f * depth;
      if (sec.pool > -1e8f) {
        sec.p[2].y = std::max(sec.p[2].y, sec.pool + 0.015f);
        sec.p[5].y = std::max(sec.p[5].y, sec.pool + 0.015f);
      }
    }
    // Colours: the land's own, all the way across. A trail isn't a line
    // drawn on the ground: it's the same ground, bared and packed by the
    // tyres (the dirt photo material under the wheels, the land's own at
    // the edges, the colour only nudged towards bare earth), and the ruts
    // the tyres leave in it (drawn below).
    for (int side = 0; side < 2; side++) {
      const int fo = side ? 7 : 0, cr = side ? 6 : 1, so = side ? 5 : 2, wo = side ? 4 : 3;
      const float berm = side ? br : bl;
      for (int j : {fo, cr, so, wo}) {
        uint8_t gm = 0;
        Color g = t.groundAt(sec.p[j].x, sec.p[j].z, &gm);
        if (!gm || isPlantMaterial(gm)) gm = mat(groundMaterial(b.id));
        sec.k[j] = g, sec.m[j] = gm;
      }
      float wear = std::clamp(0.45f + 0.4f * noise2(f / 5.0f, side ? 9.5f : 3.5f, 81) + 0.25f * noise2(f / 1.7f, side ? 10.5f : 4.5f, 92), 0.0f, 1.0f);
      wear = std::clamp(wear + berm * 1.5f, 0.0f, 1.0f);
      // How green the land is here: its colour is the plants' on it, not
      // the soil's, so where the tyres have worn them off the earth comes
      // through much more (the dirt photo takes this colour: over green
      // land it read as a bright green moss runner down the line, Spring
      // woods on the Xbox, 2026-12-09).
      auto green = [](Color q) { return std::clamp((float(q.g) - 0.5f * (float(q.r) + float(q.b))) / 45.0f, 0.0f, 1.0f); };
      // Under the wheels: bare (the dirt texture), a little darker where packed.
      const float bareW = (groomed ? 0.45f : 0.2f) + 0.2f * wear;
      sec.k[wo] = shade(mix3(sec.k[wo], dirt, bareW + (1 - bareW) * 0.7f * green(sec.k[wo])), 0.93f + 0.1f * hash01(int(k), wo, 88)), sec.m[wo] = soil;
      // Either side: the land, scuffed bare in places (a berm's face is dug earth).
      // (Bared more often than not, so the earth thins out across the
      // fringe, the wider of the two, rather than at the worn line's edge.)
      sec.k[so] = shade(mix3(sec.k[so], dirt, (0.18f + 0.4f * green(sec.k[so])) * wear + 0.5f * berm), 0.95f + 0.1f * hash01(int(k), so, 89));
      sec.m[so] = wear > 0.45f || berm > 0.3f ? soil : sec.m[so];
      if (berm > 0.3f) sec.k[cr] = mix3(sec.k[cr], dirt, 0.4f * berm), sec.m[cr] = soil;
      if (wetness > 0) {
        // Churned: the worn line's edges mud, the soil beside it trodden
        // into it, the turf at the edge muddied and dark with wet.
        const float e = smoothstep(0.0f, 0.35f, wetness);
        sec.k[wo] = mix3(sec.k[wo], mix3(mud, mudWet, hash01(int(k), wo, 91)), e);
        sec.k[so] = mix3(sec.k[so], mix3(mud, mudDry, hash01(int(k), so, 93)), 0.75f * e), sec.m[so] = soil;
        // (Out at the edge the ground's own, dry as the ground beside it:
        // the trail sinks into the land between its foot and the column
        // in from it, and any difference there is a hard line where the
        // two meet. A berm's crest stands up, its own dug earth.)
        if (berm > 0.02f) sec.k[cr] = shade(mix3(sec.k[cr], mud, 0.3f * e), 1 - 0.12f * e), sec.wet[cr] = 0.3f * wetness;
        sec.wet[wo] = 0.75f * wetness, sec.wet[so] = 0.45f * wetness;
      }
    }
    if (wetness > 0) {
      // The rut: wet and darkest in the bottom; its shoulders' tops drying paler.
      for (int q = 0; q < kRut; q++) {
        const bool bottom = q == 2 || q == 3, top = q == 0 || q == kRut - 1;
        const Color base = bottom ? mudWet : top ? mix3(mud, mudDry, 0.35f + 0.5f * hash01(int(k), q, 94)) : mix3(mudWet, mud, 0.5f);
        sec.rk[q] = shade(base, 0.92f + 0.12f * hash01(int(k), q, 95));
        sec.rw[q] = wetness * (bottom ? 1.0f : top ? 0.45f : 0.8f);
      }
    }
    for (int j = 0; j < 8; j++) sec.bl[j] = 0;
    for (int q = 0; q < kRut; q++) sec.rbl[q] = 0;
    if (fresh) {
      // New: every vertex the land exactly as it is drawn there (its
      // colour, its two materials and their shares): world_ps draws the
      // bare earth, the scuffs and the tyres' grooves over it per pixel
      // (trail_wear.h), so neither the ribbon's edges nor its vertices
      // show. Only a berm's dug face is painted here, and its feet are
      // still the land's.
      auto look = [&](Vector3 p, Color* k, uint8_t* m, uint16_t* bw) {
        const Terrain::LandLook L = t.landLookAt(p.x, p.z);
        *k = L.col;
        *m = L.m0 && !isPlantMaterial(L.m0) ? L.m0 : mat(groundMaterial(b.id));
        *bw = L.m1 && !isPlantMaterial(L.m1) && L.w1 > 0.004f ? uint16_t(L.m1 | (uint16_t(std::lround(L.w1 * 255)) << 8)) : uint16_t(0);
      };
      for (int j = 0; j < 8; j++) look(sec.p[j], &sec.k[j], &sec.m[j], &sec.bl[j]);
      if (wetness > 0)
        for (int q = 0; q < kRut; q++) look(sec.r[q], &sec.rk[q], &sec.rm[q], &sec.rbl[q]);
      for (int side = 0; side < 2; side++) {
        const float berm = side ? br : bl;
        const int cr = side ? 6 : 1;
        if (!groomed && berm > 0.3f) {
          // (Its crest dug earth, by its own share of the soil.)
          sec.k[cr] = mix3(sec.k[cr], dirt, 0.4f * berm);
          sec.bl[cr] = uint16_t(soil | (uint16_t(std::lround(std::min(1.0f, 0.8f * berm) * 255)) << 8));
        }
      }
    }
    return sec;
  };
  // (world_ps: a trail's texture coordinates are 0 and 1 + how wet it is;
  // all of a muddy stretch 1 and over, dry ends at 1 exactly, which
  // world_ps draws as dry: 0 at one end of a triangle and 1 at the other
  // switched the mud on in a hard line across the trail.)
  auto wetUv = [](float w, bool muddy) { return Vector2{0.0f, muddy ? 1.0f + std::clamp(w, 0.0f, 1.0f) : 0.0f}; };
  const size_t np = road.pts.size();
  std::vector<Section> secs(np);
  for (size_t k = 0; k < np; k++)
    if (t.inside(road.pts[k].pos.x, road.pts[k].pos.z, 2.5f)) secs[k] = section(k), secs[k].made = true;
  // A column across, in order: foot, crest, soil, worn edge, the rut's six
  // (a dry section's lie flat between the worn edges), worn edge, soil,
  // crest, foot.
  auto colPt = [&](const Section& S, int c) {
    if (c < 4) return S.p[c];
    if (c >= 4 + kRut) return S.p[c - kRut];
    const int q = c - 4;
    return S.mud > 0 ? S.r[q] : Vector3Lerp(S.p[3], S.p[4], (q + 1.0f) / (kRut + 1.0f));
  };
  for (size_t k = 0; k < np; k++) {
    Section& S = secs[k];
    if (!S.made) continue;
    const Section& P = k > 0 && secs[k - 1].made ? secs[k - 1] : S;
    const Section& N = k + 1 < np && secs[k + 1].made ? secs[k + 1] : S;
    // (The columns the surface runs through: a crest only on a berm.)
    int row[8 + kRut], nr = 0;
    const bool bl = groomed || (S.outside < 0 && S.berm > 0.02f), br = groomed || (S.outside > 0 && S.berm > 0.02f);
    row[nr++] = 0;
    if (bl) row[nr++] = 1;
    row[nr++] = 2, row[nr++] = 3;
    if (S.mud > 0)
      for (int q = 0; q < kRut; q++) row[nr++] = 4 + q;
    row[nr++] = 4 + kRut, row[nr++] = 5 + kRut;
    if (br) row[nr++] = 6 + kRut;
    row[nr++] = 7 + kRut;
    auto normalOf = [&](int c, int before, int after) {
      Vector3 across = Vector3Subtract(colPt(S, after), colPt(S, before));
      Vector3 along = Vector3Subtract(colPt(N, c), colPt(P, c));
      if (Vector3LengthSqr(along) < 1e-6f) along = road.pts[k].forward;
      Vector3 n = Vector3Normalize(Vector3CrossProduct(along, across));
      return n.y < 0 ? Vector3Negate(n) : n;
    };
    Vector3 cn[8 + kRut];
    for (int i = 0; i < nr; i++) cn[row[i]] = normalOf(row[i], row[std::max(0, i - 1)], row[std::min(nr - 1, i + 1)]);
    // (A crest off a berm lies on the line from foot to soil: lit between them.)
    if (!bl) cn[1] = normalOf(1, 0, 2);
    if (!br) cn[6 + kRut] = normalOf(6 + kRut, 5 + kRut, 7 + kRut);
    // The feet as the land's own; the column in from them mostly so.
    const Vector3 landL = t.normalAt(S.p[0].x, S.p[0].z), landR = t.normalAt(S.p[7].x, S.p[7].z);
    cn[0] = landL, cn[7 + kRut] = landR;
    if (!bl) cn[1] = Vector3Normalize(Vector3Lerp(landL, cn[1], 0.35f));
    if (!br) cn[6 + kRut] = Vector3Normalize(Vector3Lerp(landR, cn[6 + kRut], 0.35f));
    if (fresh) {
      // (New: the feet and the crests lit exactly as the land is there,
      // its smooth normal, not its facets'.)
      cn[0] = t.landLookAt(S.p[0].x, S.p[0].z).n, cn[7 + kRut] = t.landLookAt(S.p[7].x, S.p[7].z).n;
      if (!bl) cn[1] = t.landLookAt(S.p[1].x, S.p[1].z).n;
      if (!br) cn[6 + kRut] = t.landLookAt(S.p[6].x, S.p[6].z).n;
    }
    for (int j = 0; j < 4; j++) S.n[j] = cn[j], S.n[4 + j] = cn[4 + kRut + j];
    for (int q = 0; q < kRut; q++) S.rn[q] = S.mud > 0 ? cn[4 + q] : Vector3Normalize(Vector3Lerp(S.n[3], S.n[4], (q + 1.0f) / (kRut + 1.0f)));
  }
  for (size_t i = 0; i + 1 < np; i++) {
    const RoadPoint& a = road.pts[i];
    if (!secs[i].made || !secs[i + 1].made) continue;
    if (t.form.bridgeAt(float(i) - road.lead + 0.5f)) continue;
    const Section &A = secs[i], &C = secs[i + 1];
    float var = 0.92f + 0.14f * hash01(int(i), 9, 5);
    const bool muddy = A.mud > 0 || C.mud > 0;
    Soup s;
    // A triangle with a normal and a wetness at each corner (and, new, its
    // offset from the centre line and the land's second material).
    auto wtri = [&](Vector3 p0, Vector3 p1, Vector3 p2, Vector3 n0, Vector3 n1, Vector3 n2, const Color k[3], const uint8_t m[3], float w0, float w1, float w2,
                    const float* off = nullptr, const uint16_t* bw = nullptr) {
      s.tri(p0, p1, p2, k, m);
      const size_t n = s.pos.size();
      s.uv.resize(n, Vector2{0, 0}), s.nrm.resize(n, Vector3{0, 0, 0});
      s.uv[n - 3] = wetUv(w0, muddy), s.uv[n - 2] = wetUv(w1, muddy), s.uv[n - 1] = wetUv(w2, muddy);
      s.nrm[n - 3] = n0, s.nrm[n - 2] = n1, s.nrm[n - 1] = n2;
      if (fresh && off) {
        for (int v = 0; v < 3; v++) s.uv[n - 3 + size_t(v)].x = kTrailU + off[v];
        s.blend.resize(n, 0);
        for (int v = 0; v < 3; v++) s.blend[n - 3 + size_t(v)] = bw[v];
      }
    };
    auto strip = [&](int j0, int j1) {  // the quad between columns j0 and j1
      // (New: the land's own colours, unshaded: they must be the land's to the bit.)
      const float vr = fresh ? 1.0f : var;
      Color k0[3] = {shade(A.k[j0], vr), shade(C.k[j0], vr), shade(C.k[j1], vr)};
      uint8_t m0[3] = {A.m[j0], C.m[j0], C.m[j1]};
      const float o0[3] = {A.off[j0], C.off[j0], C.off[j1]};
      const uint16_t b0[3] = {A.bl[j0], C.bl[j0], C.bl[j1]};
      wtri(A.p[j0], C.p[j0], C.p[j1], A.n[j0], C.n[j0], C.n[j1], k0, m0, A.wet[j0], C.wet[j0], C.wet[j1], o0, b0);
      Color k1[3] = {shade(A.k[j0], vr), shade(C.k[j1], vr), shade(A.k[j1], vr)};
      uint8_t m1[3] = {A.m[j0], C.m[j1], A.m[j1]};
      const float o1[3] = {A.off[j0], C.off[j1], A.off[j1]};
      const uint16_t b1[3] = {A.bl[j0], C.bl[j1], A.bl[j1]};
      wtri(A.p[j0], C.p[j1], A.p[j1], A.n[j0], C.n[j1], A.n[j1], k1, m1, A.wet[j0], C.wet[j1], A.wet[j1], o1, b1);
    };
    // (Foot to fringe in the ground's own colour and photo, just over the
    // ground, so the trail meets the land in the land's own look; the
    // bare earth comes in from the fringe.)
    strip(0, 1), strip(1, 2);
    strip(2, 3);
    if (muddy) {
      // Across the rut: worn edge, its profile, worn edge. (A dry end's
      // profile lies flat: the mud fades in over the metre.)
      auto rutPt = [&](const Section& S, int q) { return colPt(S, q + 4); };
      auto rutN = [&](const Section& S, int q) { return q < 0 ? S.n[3] : q >= kRut ? S.n[4] : S.rn[q]; };
      auto rutK = [&](const Section& S, int q) { return q < 0 ? S.k[3] : q >= kRut ? S.k[4] : S.mud > 0 ? S.rk[q] : mix3(S.k[3], S.k[4], (q + 1.0f) / (kRut + 1.0f)); };
      auto rutW = [&](const Section& S, int q) { return q < 0 ? S.wet[3] : q >= kRut ? S.wet[4] : S.mud > 0 ? S.rw[q] : 0.0f; };
      auto rutO = [&](const Section& S, int q) {
        return q < 0 ? S.off[3] : q >= kRut ? S.off[4] : S.mud > 0 ? S.roff[q] : S.off[3] + (S.off[4] - S.off[3]) * (q + 1.0f) / (kRut + 1.0f);
      };
      auto rutM = [&](const Section& S, int q) { return !fresh ? soil : q < 0 ? S.m[3] : q >= kRut ? S.m[4] : S.mud > 0 ? S.rm[q] : S.m[3]; };
      auto rutB = [&](const Section& S, int q) { return q < 0 ? S.bl[3] : q >= kRut ? S.bl[4] : S.mud > 0 ? S.rbl[q] : S.bl[3]; };
      for (int q = -1; q < kRut; q++) {
        const float vr = fresh ? 1.0f : var;
        Color k0[3] = {shade(rutK(A, q), vr), shade(rutK(C, q), vr), shade(rutK(C, q + 1), vr)};
        Color k1[3] = {shade(rutK(A, q), vr), shade(rutK(C, q + 1), vr), shade(rutK(A, q + 1), vr)};
        const uint8_t m0[3] = {rutM(A, q), rutM(C, q), rutM(C, q + 1)}, m1[3] = {rutM(A, q), rutM(C, q + 1), rutM(A, q + 1)};
        const float o0[3] = {rutO(A, q), rutO(C, q), rutO(C, q + 1)}, o1[3] = {rutO(A, q), rutO(C, q + 1), rutO(A, q + 1)};
        const uint16_t b0[3] = {rutB(A, q), rutB(C, q), rutB(C, q + 1)}, b1[3] = {rutB(A, q), rutB(C, q + 1), rutB(A, q + 1)};
        wtri(rutPt(A, q), rutPt(C, q), rutPt(C, q + 1), rutN(A, q), rutN(C, q), rutN(C, q + 1), k0, m0, rutW(A, q), rutW(C, q), rutW(C, q + 1), o0, b0);
        wtri(rutPt(A, q), rutPt(C, q + 1), rutPt(A, q + 1), rutN(A, q), rutN(C, q + 1), rutN(A, q + 1), k1, m1, rutW(A, q), rutW(C, q + 1), rutW(A, q + 1), o1, b1);
      }
    } else {
      strip(3, 4);
    }
    strip(4, 5);
    strip(5, 6), strip(6, 7);
    // Water standing in it: a level sheet between the soil's lips at the
    // puddle's level, under the ruts' shoulders where they stand out of it
    // and under the trail where it climbs out (the depth test draws the shore).
    if (A.pool > -1e8f || C.pool > -1e8f) {
      const float L = std::max(A.pool, C.pool);
      auto lvl = [&](Vector3 p) { return Vector3{p.x, L, p.z}; };
      const Color brown = mix3(mudWet, hex(0x6a5a44), 0.5f);
      puddles.quad(lvl(A.p[2]), lvl(C.p[2]), lvl(C.p[5]), lvl(A.p[5]), brown);
    }
    // Tyre ruts: a narrow groove or two pressed into the bare line, darker
    // in the bottom and soft at the sides, wandering across it and fading
    // in and out (a line of tyre marks, not a painted one). (Not in the
    // mud, whose rut is the line's own.)
    // (New: the grooves are world_ps's, per pixel: trail_wear.h trailGroove.)
    if (std::max(A.mud, C.mud) > 0.3f || fresh) {
      putBoth(out, a.pos, s);
      continue;
    }
    const float fadeMud = 1.0f - std::max(A.mud, C.mud) / 0.3f;
    for (int r = 0; r < 2; r++) {
      auto rutAt = [&](size_t k, float* off, float* depth) {
        const float f = float(k);
        *off = (r ? 0.07f : -0.05f) * noise2(f / 7.0f, 20.5f + r, 94) + 0.05f * noise2(f / 2.5f, 22.5f + r, 95);
        *depth = std::clamp(noise2(f / 6.0f, 24.5f + r, 96) * 1.6f + (r ? -0.2f : 0.3f), 0.0f, 1.0f) * fadeMud;
      };
      float oa, da, oc, dc;
      rutAt(i, &oa, &da), rutAt(i + 1, &oc, &dc);
      if (da <= 0 && dc <= 0) continue;
      // Across the rut: its edges on the trail's surface, its bottom a little in.
      const float half = 0.035f;
      Vector3 P[2][3];
      Color K[2][3];
      for (int e = 0; e < 2; e++) {
        const size_t k = e ? i + 1 : i;
        const RoadPoint& rp = road.pts[k];
        const float o = e ? oc : oa, d = e ? dc : da;
        const Section& S = e ? C : A;
        // (On the land, as the trail is.)
        for (int j = 0; j < 3; j++) {
          float x = o + (j - 1) * half;
          P[e][j] = Vector3Add(rp.pos, Vector3Scale(rp.right, x));
          P[e][j].y = t.heightAt(P[e][j].x, P[e][j].z) + kTrailFlush + 0.005f + trailRough(c, float(k) - road.lead, &t.form);
          K[e][j] = j == 1 ? shade(S.k[x < 0 ? 3 : 4], 1 - 0.22f * d) : shade(S.k[x < 0 ? 3 : 4], var);
        }
      }
      for (int j = 0; j < 2; j++) {
        Color k0[3] = {K[0][j], K[1][j], K[1][j + 1]}, k1[3] = {K[0][j], K[1][j + 1], K[0][j + 1]};
        uint8_t m0[3] = {soil, soil, soil};
        s.tri(P[0][j], P[1][j], P[1][j + 1], k0, m0);
        s.tri(P[0][j], P[1][j + 1], P[0][j + 1], k1, m0);
      }
    }
    putBoth(out, a.pos, s);
  }
}

// The road: asphalt with its edge lines and a dashed centre line, and a
// gravel verge either side laid from the asphalt's edge down onto the land
// (its own strip, so the verge has a clean edge rather than following the
// land's triangles).
constexpr float kVerge = 1.6f;  // metres of gravel beyond the asphalt
void roadSurface(const Road& road, const Terrain& t, Color verge, bool us, TiledSoup& out) {
  const float hw = road.width / 2;
  // (American: a double solid yellow line down the middle, and the white
  // edge lines nearer the edge with a strip of shoulder beyond them.)
  const Color asphalt = hex(0x55585e), paint = hex(0xf3f1ea), yellow = hex(0xe0ac2c);
  auto lift = [](Vector3 p, float y) { return Vector3{p.x, p.y + y, p.z}; };
  for (size_t i = 0; i + 2 < road.pts.size(); i += 2) {
    const RoadPoint &a = road.pts[i], &b = road.pts[i + 2];
    if (!t.inside(a.pos.x, a.pos.z, hw + 0.5f) || !t.inside(b.pos.x, b.pos.z, hw + 0.5f)) continue;
    auto edge = [&](const RoadPoint& p, float off, float y) { return lift(Vector3Add(p.pos, Vector3Scale(p.right, off)), y); };
    float var = 0.96f + 0.08f * hash01(int(i), 7, 3);
    Soup s;
    // The paint is asphalt too, tinted white: the texture shows through it.
    const uint8_t tar = mat(Material::Asphalt);
    s.quad(edge(a, -hw, 0.03f), edge(b, -hw, 0.03f), edge(b, hw, 0.03f), edge(a, hw, 0.03f), shade(asphalt, var), tar);
    for (float side : {-1.0f, 1.0f}) {
      float o0 = side * (hw - (us ? 0.45f : 0.25f)), o1 = side * (hw - (us ? 0.6f : 0.4f));
      s.quad(edge(a, o0, 0.05f), edge(b, o0, 0.05f), edge(b, o1, 0.05f), edge(a, o1, 0.05f), paint, tar);
    }
    const uint8_t soil = mat(Material::Dirt);
    // (No verge over a bridge: the deck has its own edge, and a verge laid
    // "down onto the land" from it hung as a wall of gravel to the gully floor.)
    const float sa = float(i) - road.lead, sb = float(i + 2) - road.lead;
    const bool onBridge = t.form.bridgeAt(sa, 0.5f) || t.form.bridgeAt(sb, 0.5f);
    for (float side : {-1.0f, 1.0f}) {
      if (onBridge) break;
      auto ground = [&](const RoadPoint& p) {
        Vector3 q = Vector3Add(p.pos, Vector3Scale(p.right, side * (hw + kVerge)));
        q.y = std::min(p.pos.y + 0.03f, t.heightAt(q.x, q.z) + 0.04f);
        return q;
      };
      Vector3 a0 = edge(a, side * hw, 0.03f), b0 = edge(b, side * hw, 0.03f), a1 = ground(a), b1 = ground(b);
      if (side < 0) s.quad(a1, b1, b0, a0, shade(verge, var), soil);
      else s.quad(a0, b0, b1, a1, shade(verge, var), soil);
    }
    if (us)
      for (float side : {-1.0f, 1.0f})
        s.quad(edge(a, side * 0.06f, 0.05f), edge(b, side * 0.06f, 0.05f), edge(b, side * 0.18f, 0.05f), edge(a, side * 0.18f, 0.05f),
               yellow, tar);
    else if ((i / 2) % 4 == 0)  // dashed centre line: 2 m on, 6 m off
      s.quad(edge(a, -0.08f, 0.05f), edge(b, -0.08f, 0.05f), edge(b, 0.08f, 0.05f), edge(a, 0.08f, 0.05f), paint, tar);
    putBoth(out, a.pos, s);
  }
}


// Where the temples and the pagoda of a cherry blossom valley stand:
// temples on level ground back from the road, the pagoda on a rise. Chosen
// before the trees are planted, so that the trees can keep clear of them.
std::vector<Scenery::Shrine> shrineSites(const Course& c, const Road& road, const Terrain& t, uint32_t seed) {
  std::vector<Scenery::Shrine> out;
  std::mt19937 rng(seed + 1201);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  int temples = 0;
  for (int k = 0; k < 4000 && temples < 2; k++) {
    float s = 80 + (c.length - 160) * u(rng), side = u(rng) < 0.5f ? -1.0f : 1.0f;
    RoadPoint rp = road.at(s);
    Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + 19 + 9 * u(rng))));
    // (Back from the road wherever it is nearest, not only at s: a bend can bring it closer.)
    if (!t.inside(q.x, q.z, 14) || t.roadDistAt(q.x, q.z) < std::max(hw + 16, 19.0f) || t.form.bridgeAt(s, 20)) continue;
    if (!out.empty() && Vector3Distance(out[0].pos, {q.x, out[0].pos.y, q.z}) < 200) continue;
    bool level = true;
    float h = t.heightAt(q.x, q.z);
    for (int j = 0; j < 8 && level; j++) {
      float x = q.x + 8 * std::cos(j * 0.785f), z = q.z + 8 * std::sin(j * 0.785f);
      level = std::fabs(t.heightAt(x, z) - h) < 1.2f && t.roadDistAt(x, z) > hw + 8;
    }
    if (!level || h < t.waterY + 1.5f) continue;
    out.push_back({{q.x, h, q.z}, Vector3Scale(rp.right, -side), false});
    if (std::getenv("TRAINER_LAND")) std::printf("  temple by %.0f m, side %+.0f\n", s, side);
    temples++;
  }
  for (int k = 0; k < 4000; k++) {
    float x = t.minX + 25 + (t.maxX - t.minX - 50) * u(rng), z = t.minZ + 25 + (t.maxZ - t.minZ - 50) * u(rng);
    float rd = t.roadDistAt(x, z);
    if (rd < 30 || rd > 150 || t.normalAt(x, z).y < 0.93f) continue;
    // On a rise, if there is one: higher than the land round it.
    float h = t.heightAt(x, z), round = 0;
    for (int j = 0; j < 8; j++) round += t.heightAt(x + 45 * std::cos(j * 0.785f), z + 45 * std::sin(j * 0.785f)) / 8;
    if ((k < 3000 && h < round + 2.5f) || h < t.waterY + 3) continue;
    Vector3 to = Vector3Subtract(road.at(t.roadSAt(x, z)).pos, {x, h, z});
    to.y = 0;
    out.push_back({{x, h, z}, Vector3Normalize(to), true});
    if (std::getenv("TRAINER_LAND")) std::printf("  pagoda by %.0f m, %.0f m off the road\n", t.roadSAt(x, z), rd);
    break;
  }
  return out;
}

// The things that make each biome itself, beyond its trees and houses.
void biomeExtras(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, uint32_t seed,
                 std::vector<Vector3>& herds, const std::vector<Scenery::Shrine>& shrines, std::vector<Scenery::Steam>& steam, Detail& treeLayer, std::vector<Scenery::Mill>& millsOut, std::vector<Scenery::Beast>& beasts) {
  std::mt19937 rng(seed + 977);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  auto put = [&](const std::string& name, Matrix m, Vector3 p, bool sway = false) { putModel(soup, name, m, p, 1, sway); };
  auto ground = [&](float x, float z) { return Vector3{x, t.surfaceAt(x, z), z}; };
  auto clear = [&](float x, float z, float m) { return t.roadDistAt(x, z) > hw + m; };
  auto flat = [&](float x, float z, float ny) { return t.normalAt(x, z).y > ny; };
  // A point beside the road at distance s, `off` metres out on `side`.
  auto beside = [&](float s, float side, float off) {
    RoadPoint rp = road.at(s);
    return Vector3Add(rp.pos, Vector3Scale(rp.right, side * off));
  };
  auto randomPoint = [&](float margin) {
    return Vector3{t.minX + margin + (t.maxX - t.minX - 2 * margin) * u(rng), 0,
                   t.minZ + margin + (t.maxZ - t.minZ - 2 * margin) * u(rng)};
  };

  switch (B.id) {
    case BiomeId::Alpine: break;
    case BiomeId::Autumn:
    case BiomeId::Spring: {
      // Fallen logs and toadstool rings in the woods by the road.
      for (float s = 60 + 80 * u(rng); s < c.length; s += 90 + 120 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        Vector3 q = beside(s, side, hw + 4 + 10 * u(rng));
        if (!t.inside(q.x, q.z, 4) || !clear(q.x, q.z, 3) || !flat(q.x, q.z, 0.8f)) continue;
        Vector3 p = ground(q.x, q.z);
        if (p.y < t.waterY + 1) continue;
        const float yaw = u(rng) * 6.283f, sc = 0.8f + 0.4f * u(rng);
        const std::string log = gDeadwood ? fallenTrunk(yaw * 0.159f) : "log";
        put(log, place({p.x, p.y - (gDeadwood ? 0.05f : 0.1f), p.z}, yaw, gDeadwood ? fallenScale(log, 5.5f * sc) : sc), p);
      }
      break;
    }
    case BiomeId::Canyon: {
      // Hoodoos: they weather out of the slopes below a cliff, so they stand
      // in clusters of two to five at a cliff's foot, one tall and the rest
      // smaller, not one by one out on the flat.
      auto belowCliff = [&](float x, float z) {
        float h = t.heightAt(x, z);
        for (int a = 0; a < 8; a++) {
          float dx = std::cos(a * 0.785f), dz = std::sin(a * 0.785f);
          if (t.heightAt(x + dx * 16, z + dz * 16) > h + 7 && t.normalAt(x + dx * 12, z + dz * 12).y < 0.6f) return true;
        }
        return false;
      };
      int clusters = 0;
      for (int k = 0; k < 900 && clusters < 40; k++) {
        Vector3 q = randomPoint(10);
        float ny = t.normalAt(q.x, q.z).y;
        if (ny < 0.7f || ny > 0.97f || !clear(q.x, q.z, 18) || !belowCliff(q.x, q.z)) continue;
        if (ground(q.x, q.z).y < t.waterY + 1) continue;
        clusters++;
        int n = 2 + int(u(rng) * 4);
        for (int j = 0; j < n; j++) {
          float a = u(rng) * 6.283f, d = j == 0 ? 0 : 2.5f + 5 * u(rng);
          float x = q.x + std::cos(a) * d, z = q.z + std::sin(a) * d;
          if (!t.inside(x, z, 3) || !clear(x, z, 6) || t.normalAt(x, z).y < 0.65f) continue;
          Vector3 p = ground(x, z);
          float sc = j == 0 ? 1.6f + 0.8f * u(rng) : 0.6f + 0.9f * u(rng);
          put("hoodoo_" + std::to_string(int(u(rng) * 2) % 2), place({p.x, p.y - 0.4f, p.z}, u(rng) * 6.283f, sc), p);
        }
      }
      for (float s = 300 + 400 * u(rng); s < c.length; s += 1400 + 800 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        Vector3 q = beside(s, side, hw + 14);
        // (Out in the open, where the wind gets to it: on along the way to the next such place.)
        for (int k = 0; k < 12 && !cleared(q.x, q.z, 5) && s + 15 < c.length; k++) s += 15, q = beside(s, side, hw + 14);
        if (!t.inside(q.x, q.z, 5) || !clear(q.x, q.z, 8) || !flat(q.x, q.z, 0.85f) || !cleared(q.x, q.z, 5)) continue;
        Vector3 p = ground(q.x, q.z);
        put("windpump", place({p.x, p.y - 0.1f, p.z}, u(rng) * 6.283f), p);
      }
      // Flowers of the washes and slopes: rabbitbrush thick along the dry
      // stream beds, a yucca now and then on the stony slopes.
      for (int k = 0; k < 9000; k++) {
        Vector3 q = randomPoint(4);
        if (!clear(q.x, q.z, 1.5f) || t.roadDistAt(q.x, q.z) > 350) continue;
        float gully = t.gullyAt(q.x, q.z), ny = t.normalAt(q.x, q.z).y;
        Vector3 p = ground(q.x, q.z);
        if (p.y < t.waterY + 0.6f || ny < 0.6f) continue;
        float r = u(rng);
        if (gully > 0.08f && gully < 0.7f && r < 0.5f)
          put("rabbitbrush_0", place(p, u(rng) * 6.283f, 0.7f + 0.6f * u(rng)), p, true);
        else if (gully < 0.05f && ny < 0.93f && r < 0.07f)
          put("yucca_" + std::to_string(u(rng) < 0.75f ? 0 : 1), place(p, u(rng) * 6.283f, 0.8f + 0.4f * u(rng)), p);
      }
      // The American road's furniture. White reflector posts along both
      // edges (MUTCD 3F: 200 to 528 ft apart), a green mile marker each
      // mile on the right, "falling rock" signs where a cliff stands over
      // the road, and a range fence or two crossing it on a cattle guard.
      // (Only by a road: none of it belongs on singletrack.)
      const bool roadside = c.bike != Bike::Mtb;
      for (float s = 30; roadside && s < c.length - 5; s += 120)
        for (float side : {-1.0f, 1.0f}) {
          if (t.form.bridgeAt(s, 3)) continue;
          Vector3 q = beside(s, side, hw + 0.9f);
          if (!t.inside(q.x, q.z, 1)) continue;
          Vector3 p = ground(q.x, q.z);
          put("delineator", place(p, faceYaw(road.at(s).forward)), p);
        }
      for (float s = 1609.34f * (1 + std::floor(u(rng) * 0.6f)) - 400 * u(rng); roadside && s < c.length - 5; s += 1609.34f) {
        if (s < 5 || t.form.bridgeAt(s, 3)) continue;
        Vector3 q = beside(s, 1, hw + 1.4f);
        if (!t.inside(q.x, q.z, 1)) continue;
        Vector3 p = ground(q.x, q.z);
        put("milemarker", place(p, faceYaw(Vector3Negate(road.at(s).forward))), p);
      }
      int signs = 0;
      for (float s = 200 + 200 * u(rng); roadside && s < c.length - 200 && signs < 3; s += 150) {
        float side = 0;
        for (float sd : {-1.0f, 1.0f})
          for (float off : {hw + 15, hw + 30, hw + 50}) {
            Vector3 q = beside(s + 120, sd, off);
            if (t.inside(q.x, q.z, 2) && t.normalAt(q.x, q.z).y < 0.5f && t.heightAt(q.x, q.z) > road.at(s + 120).pos.y + 8) side = sd;
          }
        if (side == 0 || t.form.bridgeAt(s, 3)) continue;
        Vector3 q = beside(s, side, hw + 1.4f);
        Vector3 p = ground(q.x, q.z);
        put("sign_fall", place(p, faceYaw(Vector3Negate(road.at(s).forward))), p);
        signs++, s += 900;
      }
      int guards = 0;
      for (float s = 500 + 600 * u(rng); roadside && s < c.length - 300 && guards < 2; s += 60) {
        RoadPoint rp = road.at(s);
        Vector3 f0 = road.at(s - 30).forward, f1 = road.at(s + 30).forward;
        if (Vector3DotProduct(f0, f1) < 0.995f || std::fabs(road.at(s + 15).pos.y - road.at(s - 15).pos.y) > 1.0f || t.form.bridgeAt(s, 20)) continue;
        // A fence needs open ground to run across, both sides.
        bool open = true;
        for (float sd : {-1.0f, 1.0f})
          for (float off = hw + 4; off < hw + 100; off += 12) {
            Vector3 q = beside(s, sd, off);
            open = open && t.inside(q.x, q.z, 3) && t.normalAt(q.x, q.z).y > 0.85f && t.gullyAt(q.x, q.z) < 0.3f;
          }
        if (!open) continue;
        // The guard's rails span the road (its X across it), level with the asphalt.
        Vector3 r = rp.right;
        // (Its frame and rails stand a few centimetres proud of the asphalt,
        // as a real one's do, rather than in the same plane, where the two
        // would flicker through each other.)
        put("cattleguard", place({rp.pos.x, rp.pos.y + 0.03f, rp.pos.z}, std::atan2(-r.z, r.x)), rp.pos);
        for (float sd : {-1.0f, 1.0f}) {
          Vector3 dir = Vector3Scale(r, sd);
          float yaw = std::atan2(-dir.z, dir.x);  // a panel runs 4 m along its X
          for (float off = 3.68f; off < 100; off += 4) {
            Vector3 q = Vector3Add(rp.pos, Vector3Scale(dir, off));
            Vector3 p = ground(q.x, q.z);
            put("fencepost", place({p.x, p.y - 0.05f, p.z}, yaw), p);
          }
        }
        guards++, s += 1500;
      }
      break;
    }
    case BiomeId::Winter: {
      // Lapland (biome.cpp). (No snowmen: out here there's nobody to build
      // them.) The winter bike route's marking (yllas.fi: blue signs with a
      // cyclist at the junctions, smaller blue poles along the way): a pole
      // every 50-90 m, now one side, now the other, a metre or so off the
      // groomed snow.
      const bool mtb = c.bike == Bike::Mtb;
      if (mtb && hasPart("trailpole_0"))
        for (float s = 30 + 40 * u(rng); s < c.length - 10; s += 50 + 40 * u(rng)) {
          if (t.form.bridgeAt(s, 4) || t.form.weight(Setting::Village, s) > 0) continue;
          float side = u(rng) < 0.5f ? -1.0f : 1.0f;
          RoadPoint rp = road.at(s);
          Vector3 q = beside(s, side, hw + 1.1f + 0.6f * u(rng));
          if (!t.inside(q.x, q.z, 2) || trailDist(road, t, q.x, q.z) < 1.0f) continue;
          Vector3 p = ground(q.x, q.z);
          put("trailpole_0", place({p.x, p.y - 0.12f, p.z}, std::atan2(-rp.forward.z, rp.forward.x) + 0.15f * (u(rng) - 0.5f)), p);
        }
      // Lean-tos, and a signpost where the way to one leaves the trail.
      if (hasPart("laavu_0"))
        for (const Laavu& l : laavuSites(c, road, t, seed)) {
          put("laavu_0", place({l.p.x, l.p.y - 0.12f, l.p.z}, l.yaw), l.p);
          if (!mtb || !hasPart("trailsign_0")) continue;
          RoadPoint rp = road.at(l.s - 6);
          Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, l.side * (hw + 1.4f)));
          if (trailDist(road, t, q.x, q.z) < 1.1f) continue;
          Vector3 p = ground(q.x, q.z);
          put("trailsign_0", place({p.x, p.y - 0.12f, p.z}, std::atan2(-rp.forward.z, rp.forward.x)), p);
        }
      break;
    }
    case BiomeId::Coast: {
      // Boats on the sea and a lighthouse on a headland. (No parasols: a
      // British beach, Andy's choice; windbreaks, if anything.)
      int boats = 0, parasols = 24;
      bool light = false;
      for (int k = 0; k < 3000 && (boats < 9 || parasols < 24 || !light); k++) {
        Vector3 q = randomPoint(4);
        float h = t.heightAt(q.x, q.z);
        if (h < t.waterY - 4 && boats < 9) {
          // Only where the water's open: no land close by.
          bool open = true;
          for (float a = 0; a < 6.28f && open; a += 1.05f) open = t.heightAt(q.x + 9 * std::cos(a), q.z + 9 * std::sin(a)) < t.waterY - 1;
          if (!open) continue;
          Vector3 p{q.x, t.waterY - 0.15f, q.z};
          // A rowing boat within a pull of the shore; out on the open water, a working boat with its wheelhouse.
          bool near = false;
          for (float a = 0; a < 6.28f && !near; a += 0.52f)
            for (float d : {18.0f, 32.0f, 46.0f}) near = near || (t.inside(q.x + d * std::cos(a), q.z + d * std::sin(a), 1) && t.heightAt(q.x + d * std::cos(a), q.z + d * std::sin(a)) > t.waterY + 0.2f);
          put((near ? "boat_" : "fishingboat_") + std::to_string(boats % 2), place(p, u(rng) * 6.283f, near ? 1.1f : 1.0f), p);
          boats++;
        } else if (h > t.waterY + 0.4f && h < t.waterY + 2.3f && parasols < 24 && clear(q.x, q.z, 3) && flat(q.x, q.z, 0.9f)) {
          Vector3 p{q.x, h - 0.05f, q.z};
          put("parasol_" + std::to_string(parasols % 2), place(p, u(rng) * 6.283f), p);
          parasols++;
        } else if (!light && h > t.waterY + 5 && h < t.waterY + 30 && clear(q.x, q.z, 20) && flat(q.x, q.z, 0.8f)) {
          // A headland: the sea close by on at least one side.
          bool sea = false;
          for (float a = 0; a < 6.28f && !sea; a += 0.785f) sea = t.heightAt(q.x + 28 * std::cos(a), q.z + 28 * std::sin(a)) < t.waterY - 1;
          if (!sea) continue;
          Vector3 p{q.x, h - 0.3f, q.z};
          put("lighthouse", place(p, u(rng) * 6.283f, 1.3f), p);
          light = true;
        }
      }
      // Beach huts: on the beach, in a row along the back of it, their
      // doors to the sea (the village's houses are ordinary houses).
      int rows = 0;
      for (int k = 0; k < 4000 && rows < 3; k++) {
        Vector3 q = randomPoint(10);
        float h = t.heightAt(q.x, q.z);
        if (h < t.waterY + 1.0f || h > t.waterY + 2.4f || !clear(q.x, q.z, 6) || !flat(q.x, q.z, 0.9f)) continue;
        // Which way the sea is: the lowest ground round about.
        Vector3 sea{};
        float low = 1e9f;
        for (float a = 0; a < 6.28f; a += 0.26f) {
          float y = t.heightAt(q.x + 14 * std::cos(a), q.z + 14 * std::sin(a));
          if (y < low) low = y, sea = {std::cos(a), 0, std::sin(a)};
        }
        if (low > t.waterY - 0.3f) continue;  // not by the sea
        const Vector3 along{-sea.z, 0, sea.x};
        const int n = 5 + int(u(rng) * 6);
        std::vector<Vector3> spots;
        for (int i = 0; i < n; i++) {
          Vector3 c = Vector3Add(q, Vector3Scale(along, (float(i) - float(n - 1) / 2) * 2.9f));
          float y = t.surfaceAt(c.x, c.z);
          if (y < t.waterY + 0.8f || y > t.waterY + 3.0f || !clear(c.x, c.z, 4) || !t.inside(c.x, c.z, 4)) break;
          spots.push_back({c.x, y, c.z});
        }
        if (spots.size() < 4) continue;
        for (size_t i = 0; i < spots.size(); i++)
          put("beachhut_" + std::to_string(int(u(rng) * 4) % 4), place({spots[i].x, spots[i].y - 0.1f, spots[i].z}, faceYaw(sea)), spots[i]);
        rows++;
      }
      break;
    }
    case BiomeId::CoastPath: {
      // Which side of the trail the sea is at s: the side whose ground
      // is nearer the cliff edge.
      auto seaSide = [&](float s) {
        Vector3 a = beside(s, 1, 8), b = beside(s, -1, 8);
        return t.coast.past(a.x, a.z) > t.coast.past(b.x, b.z) ? 1.0f : -1.0f;
      };
      // The field boundary on the landward side: a Cornish hedge (a bank
      // faced with stone, grass on its top) in long runs, broken at gates
      // and where the trail turns away, a few metres off the trail. The
      // path runs between it and the cliff edge.
      const Color stone = mix3(B.rockA, hex(0x9a9286), 0.45f);
      for (float s = 30 * u(rng); s < c.length; s += 180 + 260 * u(rng)) {
        float len = 90 + 220 * u(rng), off = hw + 4.5f + 3 * u(rng);
        bool have = false;
        Vector3 prev{};
        for (float a = s; a < std::min(s + len, c.length); a += 4) {
          float side = -seaSide(a);
          RoadPoint rp = road.at(a);
          Vector3 q = beside(a, side, off);
          if (!t.inside(q.x, q.z, 3) || !clear(q.x, q.z, 3) || rp.hairpin > 0.1f || t.form.bridgeAt(a, 6) ||
              t.form.weight(Setting::Village, a) > 0 || t.coastAt(q.x, q.z) >= 0 || !flat(q.x, q.z, 0.8f) ||
              t.surfaceAt(q.x, q.z) < t.waterY + 2) {
            have = false;
            continue;
          }
          if (have && Vector3Distance(prev, q) < 7) {
            // A length of the hedge model (4 m, cut square at its ends so
            // the lengths run on), stretched to the gap and laid with the
            // land; gorse grown up out of its top here and there.
            const Vector3 d = Vector3Subtract(q, prev), m = Vector3Lerp(prev, q, 0.5f);
            const float len = std::sqrt(d.x * d.x + d.z * d.z);
            const Vector3 dir{d.x / len, 0, d.z / len};
            const float hh = 0.85f + 0.2f * u(rng);
            Matrix lm = layAlong(t, {m.x, t.surfaceAt(m.x, m.z) - 0.12f, m.z}, dir, len / 2, 0.7f);
            put("cornish_hedge", MatrixMultiply(MatrixScale((len + 0.15f) / 4, hh, 1), lm), m);
            if (u(rng) < 0.3f) {
              Vector3 g = Vector3Lerp(prev, q, 0.3f + 0.4f * u(rng));
              g.y = std::max(t.surfaceAt(prev.x, prev.z), t.surfaceAt(q.x, q.z)) + hh * 0.85f;
              put("gorse_" + std::to_string(int(u(rng) * 2)), place(g, u(rng) * 6.283f, 0.45f + 0.25f * u(rng)), g);
            }
          }
          prev = q, have = true;
        }
      }
      // Bracken down the steep slopes to the cliffs, in drifts.
      int bracken = 0;
      for (float s = 0; s < c.length && bracken < 3000; s += 1.2f) {
        Vector3 q = beside(s, seaSide(s), hw + 3 + 70 * u(rng));
        if (!t.inside(q.x, q.z, 3)) continue;
        float cz = t.coastAt(q.x, q.z);
        if (cz < 0.05f || cz > 0.97f || !clear(q.x, q.z, 1.5f) || t.roadDistAt(q.x, q.z) > 220) continue;
        float ny = t.normalAt(q.x, q.z).y;
        float drift = smoothstep(-0.05f, 0.3f, fbm(q.x * 0.03f, q.z * 0.03f, seed + 301, 2));
        if (ny < 0.55f || u(rng) > drift * (ny > 0.95f ? 0.5f : 1.0f)) continue;
        Vector3 p = ground(q.x, q.z);
        // (The green summer fronds: the bracken models are autumn's rust.)
        put("fern_" + std::to_string(int(u(rng) * 2)), place({p.x, p.y - 0.05f, p.z}, u(rng) * 6.283f, 1.0f + 0.5f * u(rng)), p, true);
        bracken++;
      }
      // Gorse in clumps over the cliff tops and the slopes down to them,
      // thicker on the steep ground the sheep leave alone; and inland a
      // little along the field edges.
      int gorse = 0;
      for (int k = 0; k < 9000 && gorse < 900; k++) {
        Vector3 q = randomPoint(4);
        float cz = t.coastAt(q.x, q.z), ny = t.normalAt(q.x, q.z).y;
        bool cliffTop = cz > 0.02f && cz < 0.97f, verge = cz < 0 && t.roadDistAt(q.x, q.z) < 60;
        if ((!cliffTop && !verge) || ny < 0.5f || !clear(q.x, q.z, 2.5f)) continue;
        float patch = smoothstep(0.0f, 0.35f, fbm(q.x * 0.02f, q.z * 0.02f, seed + 317, 2));
        if (u(rng) > patch * (cliffTop ? 1.0f : 0.25f)) continue;
        for (int j = 0; j < 1 + int(u(rng) * 4); j++) {
          float a = u(rng) * 6.283f, r = j ? 1.4f + 1.6f * u(rng) : 0;
          float x = q.x + r * std::cos(a), z = q.z + r * std::sin(a);
          if (j && (!clear(x, z, 2.5f) || t.coastAt(x, z) > 0.97f)) continue;
          Vector3 p = ground(x, z);
          put("gorse_" + std::to_string(int(u(rng) * 2)), place({p.x, p.y - 0.1f, p.z}, u(rng) * 6.283f, 0.7f + 0.5f * u(rng)), p, true);
          gorse++;
        }
      }
      // Thrift (sea pinks) in cushions along the cliff edge and out on the
      // brink's turf, where nothing taller grows.
      int thrift = 0;
      for (int k = 0; k < 20000 && thrift < 2500; k++) {
        Vector3 q = randomPoint(4);
        float cz = t.coastAt(q.x, q.z);
        if (cz < 0.7f || cz > 1.0f || !clear(q.x, q.z, 1.2f) || t.normalAt(q.x, q.z).y < 0.6f) continue;
        for (int j = 0; j < 3 + int(u(rng) * 6); j++) {
          float a = u(rng) * 6.283f, r = j ? 0.3f + 1.4f * u(rng) : 0;
          float x = q.x + r * std::cos(a), z = q.z + r * std::sin(a);
          if (t.coastAt(x, z) > 1.0f || t.coastAt(x, z) < 0.6f) continue;
          Vector3 p = ground(x, z);
          put("thrift_" + std::to_string(int(u(rng) * 2)), place({p.x, p.y - 0.03f, p.z}, u(rng) * 6.283f, 0.8f + 0.6f * u(rng)), p, true);
          thrift++;
        }
      }
      // An old mine's engine house, roofless, its stack standing: out on
      // the cliff top as at Botallack or Wheal Coates, or back inland.
      int engines = 0;
      for (int k = 0; k < 3000 && engines < 2; k++) {
        Vector3 q = randomPoint(20);
        float cz = t.coastAt(q.x, q.z);
        bool onCliff = cz > 0.35f && cz < 0.85f, inland = cz < 0 && t.roadDistAt(q.x, q.z) < 260;
        if ((!onCliff && !(inland && engines == 1)) || !clear(q.x, q.z, 16) || t.form.weight(Setting::Village, t.roadSAt(q.x, q.z)) > 0) continue;
        float lo = 1e9f, hi = -1e9f;
        for (float dx : {-4.5f, 4.5f})
          for (float dz : {-6.5f, 4.5f}) {
            float h = t.surfaceAt(q.x + dx, q.z + dz);
            lo = std::min(lo, h), hi = std::max(hi, h);
          }
        if (hi - lo > 2.5f || lo < t.waterY + 4) continue;
        // Its bob wall (the arched side) toward the sea, where the shaft is.
        float at, qq;
        t.coast.locate(q.x, q.z, &at, &qq);
        const Vector3 o = t.coast.out[std::min(size_t(at), t.coast.out.size() - 1)];
        put("enginehouse", place({q.x, lo - 0.4f, q.z}, faceYaw(o) + (u(rng) - 0.5f) * 0.6f), q);
        engines++;
      }
      // Fishing boats out on the sea, a lighthouse on a headland.
      int boats = 0;
      bool light = false;
      for (int k = 0; k < 4000 && (boats < 4 || !light); k++) {
        Vector3 q = randomPoint(4);
        float h = t.heightAt(q.x, q.z);
        if (h < t.waterY - 8 && boats < 4) {
          bool open = true;
          for (float a = 0; a < 6.28f && open; a += 1.05f) open = t.heightAt(q.x + 14 * std::cos(a), q.z + 14 * std::sin(a)) < t.waterY - 2;
          if (!open) continue;
          Vector3 p{q.x, t.waterY, q.z};
          put("fishingboat_0", place(p, u(rng) * 6.283f), p);
          boats++;
        } else if (!light && clear(q.x, q.z, 25) && flat(q.x, q.z, 0.85f)) {
          // Out on the point, near the edge: where the sea is close on most sides.
          float cz = t.coastAt(q.x, q.z);
          if (cz < 0.6f || cz > 1) continue;
          int sea = 0;
          for (float a = 0; a < 6.28f; a += 0.785f) sea += t.heightAt(q.x + 45 * std::cos(a), q.z + 45 * std::sin(a)) < t.waterY;
          if (sea < 3) continue;
          Vector3 p = ground(q.x, q.z);
          put("lighthouse", place({p.x, p.y - 0.3f, p.z}, u(rng) * 6.283f, 1.2f), p);
          light = true;
        }
      }
      // Sheep grazing the cliff-top turf.
      for (int f = 0, tries = 0; f < 3 && tries < 400; tries++) {
        Vector3 q = randomPoint(10);
        float cz = t.coastAt(q.x, q.z);
        if (cz < 0.1f || cz > 0.9f || !clear(q.x, q.z, 6) || !flat(q.x, q.z, 0.9f)) continue;
        // (Mostly heads down and drifting the same way, a few standing or lying: as the pastures' flocks.)
        const float heading = u(rng) * 6.283f;
        for (int k = 0; k < 6 + int(u(rng) * 6); k++) {
          float a = u(rng) * 6.283f, r = 3 + 14 * u(rng);
          float x = q.x + r * std::cos(a), z = q.z + r * std::sin(a);
          if (!clear(x, z, 3) || !flat(x, z, 0.85f) || t.coastAt(x, z) > 0.95f) continue;
          Vector3 p = ground(x, z);
          float pose = u(rng);
          put("sheep_" + std::to_string(pose < 0.6f ? 0 : pose < 0.8f ? 1 : 2), place(p, heading + (u(rng) - 0.5f) * 1.4f, 0.88f + 0.2f * u(rng)), p);
        }
        herds.push_back(ground(q.x, q.z));
        f++;
      }
      break;
    }
    case BiomeId::Tuscany: {
      // The Val d'Orcia, after photos of it: wide bare fields over the
      // hills (see fieldAt), cypresses not as a wall along every road but
      // a short avenue here and there, often on one side, and in clumps
      // on the crests; olives planted in rows in their groves on the
      // gentler slopes, and vines in rows on some of the green fields.
      for (float s = 100 + 300 * u(rng); s < c.length - 60; s += 700 + 900 * u(rng)) {
        float len = 60 + 90 * u(rng);
        int sides = u(rng) < 0.6f ? (u(rng) < 0.5f ? -1 : 1) : 0;  // one side or (0) both
        for (float a = s; a < std::min(s + len, c.length); a += 9 + 3 * u(rng))
          for (float side : {-1.0f, 1.0f}) {
            if (sides && side != float(sides)) continue;
            Vector3 q = beside(a, side, hw + 3.2f);
            if (!t.inside(q.x, q.z, 2) || !clear(q.x, q.z, 2.5f)) continue;
            Vector3 p = ground(q.x, q.z);
            if (p.y < t.waterY + 0.5f) continue;
            const std::string old = "cypress_" + std::to_string(int(u(rng) * 2) % 2);
            const float yaw = u(rng) * 6.283f, k = u(rng);
            if (!medTree(treeLayer, soup, old, {p.x, p.y - 0.1f, p.z}, yaw, hw + 3.2f, hw, uint32_t(k * 999983)))
              put(old, place({p.x, p.y - 0.1f, p.z}, yaw, 0.9f + 0.2f * k), p, true);
          }
      }
      // Clumps of cypresses on the crests, a dozen or so close together.
      for (int k = 0, clumps = 0; k < 3000 && clumps < 3; k++) {
        Vector3 q = randomPoint(20);
        float rd = t.roadDistAt(q.x, q.z);
        if (rd < hw + 30 || rd > 260 || !flat(q.x, q.z, 0.9f)) continue;
        float h = t.heightAt(q.x, q.z), round = 0;
        for (int j = 0; j < 8; j++) round += t.heightAt(q.x + 40 * std::cos(j * 0.785f), q.z + 40 * std::sin(j * 0.785f)) / 8;
        if (h < round + 2 || h < t.waterY + 3) continue;
        std::vector<Vector3> got;
        int n = 8 + int(u(rng) * 10);
        for (int j = 0; j < n * 6 && int(got.size()) < n; j++) {
          float a = u(rng) * 6.283f, r = 7 * std::sqrt(u(rng));
          float x = q.x + r * std::cos(a), z = q.z + r * std::sin(a);
          bool near = false;
          for (const Vector3& g : got) near = near || (g.x - x) * (g.x - x) + (g.z - z) * (g.z - z) < 2.2f * 2.2f;
          if (near || !clear(x, z, 4)) continue;
          Vector3 p = ground(x, z);
          got.push_back(p);
          bool farOff = rd > hw + kFullDetail;
          std::string m = "cypress_" + std::to_string(j % 2);
          const float yaw = u(rng) * 6.283f, k = u(rng);
          if (!medTree(treeLayer, soup, m, {p.x, p.y - 0.1f, p.z}, yaw, rd, hw, uint32_t(k * 999983) + j))
            put(farOff ? m + "_far" : m, place({p.x, p.y - 0.1f, p.z}, yaw, 0.8f + 0.35f * k), p, true);
        }
        clumps++;
      }
      // Olive groves: rows 7 m apart, the trees 6 m apart along them.
      const Vector3 rowDir{0.8f, 0, 0.6f};
      float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
      for (float x : {t.minX, t.maxX})
        for (float z : {t.minZ, t.maxZ}) {
          u0 = std::min(u0, x * 0.8f + z * 0.6f), u1 = std::max(u1, x * 0.8f + z * 0.6f);
          v0 = std::min(v0, -x * 0.6f + z * 0.8f), v1 = std::max(v1, -x * 0.6f + z * 0.8f);
        }
      for (float fv = std::floor(v0 / 7) * 7 + 3.5f; fv < v1; fv += 7)
        for (float fu = std::floor(u0 / 6) * 6; fu < u1; fu += 6) {
          float px = fu * 0.8f - fv * 0.6f, pz = fu * 0.6f + fv * 0.8f, edge;
          uint32_t id;
          if (fieldAt(px, pz, c.seed, false, &edge, &id) >= 0 || !oliveGrove(id, c.seed) || edge > 0.42f) continue;
          if (!t.inside(px, pz, 4) || !clear(px, pz, 4) || t.roadDistAt(px, pz) > 260 || !flat(px, pz, 0.85f)) continue;
          Vector3 p = ground(px, pz);
          if (p.y < t.waterY + 1) continue;
          int ix = int(std::lround(fu)), iz = int(std::lround(fv));
          if (hash01(ix, iz, c.seed + 48) < 0.08f) continue;  // (one died and wasn't replaced)
          std::string m = "olive_" + std::to_string(int(hash01(ix, iz, c.seed + 49) * 2));
          bool farOff = t.roadDistAt(px, pz) > hw + kFullDetail;
          if (!medTree(treeLayer, soup, m, {p.x, p.y - 0.1f, p.z}, hash01(ix, iz, c.seed + 50) * 6.283f, t.roadDistAt(px, pz), hw,
                       uint32_t(hash01(ix, iz, c.seed + 53) * 999983)))
            put(farOff ? m + "_far" : m, place({p.x, p.y - 0.1f, p.z}, hash01(ix, iz, c.seed + 50) * 6.283f, 0.8f + 0.3f * hash01(ix, iz, c.seed + 51)), p, true);
        }
      // Vineyards: rows across a third of the green fields near the road.
      for (float fv = std::floor(v0 / 3.2f) * 3.2f; fv < v1; fv += 3.2f)
        for (float fu = std::floor(u0 / 6.4f) * 6.4f; fu < u1; fu += 6.4f) {
          float px = fu * 0.8f - fv * 0.6f, pz = fu * 0.6f + fv * 0.8f, edge;
          uint32_t id;
          if (fieldAt(px, pz, c.seed, false, &edge, &id) != 1 || hash01(int(id & 0xffff), int(id >> 16), c.seed + 52) > 0.35f || edge > 0.4f) continue;
          if (!t.inside(px, pz, 4) || !clear(px, pz, 4) || t.roadDistAt(px, pz) > 110 || !flat(px, pz, 0.9f)) continue;
          Vector3 p = ground(px, pz);
          if (p.y < t.waterY + 1) continue;
          put("vines", place({p.x, p.y - 0.05f, p.z}, alongYaw(rowDir)), p);
        }
      break;
    }
    case BiomeId::Provence: {
      // Lavender in rows on the lavender fields, vines on the green ones,
      // following the field grid (see fieldAt): only near the road, where
      // you can see they're rows; further off the land's colour does it.
      const Vector3 rowDir{0.8f, 0, 0.6f};
      float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
      for (float x : {t.minX, t.maxX})
        for (float z : {t.minZ, t.maxZ}) {
          u0 = std::min(u0, x * 0.8f + z * 0.6f), u1 = std::max(u1, x * 0.8f + z * 0.6f);
          v0 = std::min(v0, -x * 0.6f + z * 0.8f), v1 = std::max(v1, -x * 0.6f + z * 0.8f);
        }
      auto rows = [&](const char* model, int crop, float gap, float reach) {
        auto inRow = [&](float fu, float fv) {
          float px = fu * 0.8f - fv * 0.6f, pz = fu * 0.6f + fv * 0.8f, edge;
          return fieldAt(px, pz, c.seed, true, &edge) == crop && edge <= 0.4f && t.inside(px, pz, 4) && clear(px, pz, 4) &&
                 t.roadDistAt(px, pz) <= reach && flat(px, pz, 0.9f) && t.surfaceAt(px, pz) >= t.waterY + 1 &&
                 t.gullyAt(px, pz) <= 0.05f && t.riverAt(px, pz) <= 0 && t.channelAt(px, pz) <= 0;  // (not down by a stream)
        };
        // A lavender row ends in a last rounded bush, not cut off square.
        const std::string end = std::string(model) + "_end";
        const bool ends = hasPart(end);
        for (float fv = std::floor(v0 / gap) * gap; fv < v1; fv += gap)
          for (float fu = std::floor(u0 / 6.4f) * 6.4f; fu < u1; fu += 6.4f) {
            if (!inRow(fu, fv)) continue;
            float px = fu * 0.8f - fv * 0.6f, pz = fu * 0.6f + fv * 0.8f;
            Vector3 p = ground(px, pz);
            // (Lavender bush by bush only close by: there's a lot of it.)
            bool plain = crop == 4 && t.roadDistAt(px, pz) > hw + 16;
            const bool next = inRow(fu + 6.4f, fv), prev = inRow(fu - 6.4f, fv);
            if (ends && !plain && !(next && prev)) {
              if (!next && !prev) continue;  // (a lone stub)
              put(end, layAlong(t, {p.x, p.y - 0.05f, p.z}, next ? Vector3Negate(rowDir) : rowDir, 3.2f, 0.5f), p);
              continue;
            }
            put(plain ? std::string(model) + "_far" : model, layAlong(t, {p.x, p.y - 0.05f, p.z}, rowDir, 3.2f, 0.5f), p);
          }
      };
      // (Rows a metre and three quarters apart, as in the Valensole's fields:
      // a narrow strip of bare earth between them, not a lawn.)
      rows("lavender", 4, 1.75f, 80);
      rows("vines", 1, 3.2f, 70);
      // Beehives at the edge of the lavender, a shepherd's stone hut here
      // and there, a windmill on a rise.
      int hives = 0, huts = 0, mills = 0;
      for (int k = 0; k < 4000 && (hives < 5 || huts < 5); k++) {
        Vector3 q = randomPoint(10);
        float rd = t.roadDistAt(q.x, q.z), edge;
        if (rd > 60 || !clear(q.x, q.z, 5) || !flat(q.x, q.z, 0.93f) || t.heightAt(q.x, q.z) < t.waterY + 1) continue;
        int crop = fieldAt(q.x, q.z, c.seed, true, &edge);
        Vector3 p = ground(q.x, q.z);
        if (hives < 5 && crop == 4 && edge > 0.44f && edge < 0.48f) put("hives", place(p, alongYaw(rowDir)), p), hives++;
        else if (huts < 5 && crop < 0 && rd > 14) put("borie", place({p.x, p.y - 0.1f, p.z}, faceYaw({0.35f, 0, 0.94f}) + 0.6f * (u(rng) - 0.5f)), p), huts++;  // (its door out of the wind, to the south)
      }
      for (int k = 0; k < 3000 && mills < 2; k++) {
        Vector3 q = randomPoint(25);
        float rd = t.roadDistAt(q.x, q.z);
        if (rd < 25 || rd > 130 || !flat(q.x, q.z, 0.95f)) continue;
        // On a rise: higher than the land round it.
        float h = t.heightAt(q.x, q.z), round = 0;
        for (int j = 0; j < 8; j++) round += t.heightAt(q.x + 45 * std::cos(j * 0.785f), q.z + 45 * std::sin(j * 0.785f)) / 8;
        if (h < round + 2.5f || h < t.waterY + 3 || fieldAt(q.x, q.z, c.seed, true) == 4) continue;
        Vector3 p = ground(q.x, q.z);
        // Its sails to the mistral, out of the north-west (as every mill's here are), and turning (fauna.h).
        const float yaw = faceYaw({-0.7071f, 0, -0.7071f});
        const Matrix m = place({p.x, p.y - 0.2f, p.z}, yaw);
        put("moulin", m, p);
        millsOut.push_back({Vector3Transform({0, 6.5f, 3.0f}, m), yaw, 1});
        mills++;
      }
      break;
    }
    case BiomeId::Sakura: {
      const bool path = c.bike == Bike::Mtb;  // a trail: the gates stand over it at their own size
      // Avenues of cherry trees along the road, (the lanterns and gates are the shrines', below).
      for (float s = 60 + 200 * u(rng); s < c.length - 60; s += 380 + 420 * u(rng)) {
        float len = 140 + 160 * u(rng);
        int k = 0;
        for (float a = s; a < std::min(s + len, c.length); a += 9, k++)
          for (float side : {-1.0f, 1.0f}) {
            if (t.form.bridgeAt(a, 5)) continue;
            // (The new cherries' crowns are 8-12 m across and hang low: stood back further, so they arch over the
            // way above the rider's head instead of filling the chase camera's view.)
            const bool wide = gTreesNew && hasPart("yoshino_0");
            Vector3 q = beside(a, side, hw + (wide ? (path ? 5.0f : 6.0f) : path ? 2.6f : 4.0f) + (path && underGates(t, shrines, a, kGateCrown) ? 4.5f : 0.0f));
            if (!t.inside(q.x, q.z, 2) || !flat(q.x, q.z, 0.7f)) continue;
            Vector3 p = ground(q.x, q.z);
            if (p.y < t.waterY + 0.5f) continue;
            // (--trees new: Somei-yoshino at its real size, tools/plants/build_sakura_trees.py, 9-11 m and wider
            // than tall: an avenue's crowns meet over the way, as in the photos. Instanced, as the woods' trees.)
            if (gTreesNew && hasPart("yoshino_0")) {
              const int v = int(u(rng) * 3) % 3;
              const float yaw = u(rng) * 6.283f, sc = 0.72f + 0.16f * u(rng);
              putTree(treeLayer, soup, "yoshino_" + std::to_string(v), {p.x, p.y - 0.1f, p.z}, yaw, sc, 0.8f + 0.1f * u(rng));  // (in the sun the blossom read overexposed white: toned to the photos' pale pink)
            } else
              put("sakura_" + std::to_string(int(u(rng) * 3) % 3), place({p.x, p.y - 0.1f, p.z}, u(rng) * 6.283f, 0.9f + 0.25f * u(rng)), p, true);
          }
      }
      // A shrine's approach (its sando): coming to each temple the trail goes
      // under a run of vermilion gates, close together as people gave them,
      // then between stone lanterns up to the turning; past it, a last pair or
      // two. Nowhere else: a gate says there's a shrine here. (On the road one
      // great gate over it, before the turning.)
      auto gate = [&](float a, float sc) {
        const RoadPoint rp = road.at(a);
        if (a < 30 || a > c.length - 40 || rp.hairpin > 0.15f || t.form.bridgeAt(a, 8) || (path && obstacleAt(c, a, 2))) return false;
        // (Nor with a foot buried in a berm.)
        for (float side : {-1.6f, 0.0f, 1.6f})
          if (t.earthAt(rp.pos.x + rp.right.x * side * sc, rp.pos.z + rp.right.z * side * sc) > 0.12f) return false;
        // (Each was given by somebody, in their own year: one in three is due for its new coat of paint.)
        const float year = std::fmod(std::fabs(std::sin(a * 12.9898f)) * 437.585f, 1.0f);
        put(year < 0.35f && hasPart("torii_1") ? "torii_1" : "torii", place({rp.pos.x, rp.pos.y - 0.15f, rp.pos.z}, alongYaw(rp.right), sc), rp.pos);
        return true;
      };
      auto lanterns = [&](float a) {
        if (a < 30 || a > c.length - 30 || t.form.bridgeAt(a, 5)) return;
        for (float side : {-1.0f, 1.0f}) {
          float out = hw + (path ? 1.3f : 1.6f);
          Vector3 l = beside(a, side, out);
          for (; out < hw + 4 && t.inside(l.x, l.z, 2) && t.earthAt(l.x, l.z) > 0.02f; out += 0.4f) l = beside(a, side, out);  // (behind a berm, not in it)
          if (!t.inside(l.x, l.z, 2)) continue;
          const Vector3 lp = ground(l.x, l.z);
          if (lp.y < t.waterY + 0.5f) continue;
          // (Given over centuries: tall ones, squat ones, older and mossier ones.)
          const float k = u(rng);
          const std::string kind = k < 0.55f || !hasPart("lantern_1") ? "lantern" : k < 0.72f ? "lantern_1" : "lantern_2";
          put(kind, place({lp.x, lp.y - 0.04f, lp.z}, faceYaw(Vector3Scale(road.at(a).right, -side))), lp);
        }
      };
      const float gateSc = path ? 1.0f : (hw + 1.1f) / 1.6f;
      int gates = 0;
      for (const Scenery::Shrine& sh : shrines) {
        if (sh.pagoda) continue;
        const float turn = t.roadSAt(sh.pos.x, sh.pos.z);
        // (Where a gate can't stand, on a berm or by a jump, the run goes on further back.)
        const int run = path ? 9 + int(u(rng) * 5) : 1;
        for (int k = 0, stood = 0; stood < run && float(k) * kGateStep < (path ? kGateRun : 1); k++) {
          const bool up = gate(turn - kGateFirst - kGateStep * float(k), gateSc);
          stood += up, gates += up;
        }
        for (float a = turn - 28; a < turn - 2; a += 6.5f) lanterns(a);
        lanterns(turn + 5), lanterns(turn + 13);
      }
      // (A stage with no level ground for a temple: one gate, to a shrine up in the trees.)
      for (float s = c.length * 0.35f; !gates && s < c.length - 60; s += 25)
        for (int k = 0; k < (path ? 5 : 1); k++) gates += gate(s + kGateStep * float(k), gateSc);
      // Bamboo groves near the road.
      for (int g = 0, tries = 0; g < 10 && tries < 600; tries++) {
        Vector3 q = randomPoint(20);
        float rd = t.roadDistAt(q.x, q.z);
        if (rd < hw + 8 || rd > 70 || !flat(q.x, q.z, 0.85f) || t.heightAt(q.x, q.z) < t.waterY + 1) continue;
        for (int k = 0; k < 26; k++) {
          float a = u(rng) * 6.283f, r = 11 * std::sqrt(u(rng));
          float x = q.x + r * std::cos(a), z = q.z + r * std::sin(a);
          if (!t.inside(x, z, 2) || !clear(x, z, 2.5f)) continue;
          Vector3 p = ground(x, z);
          if (p.y < t.waterY + 0.5f) continue;
          bool near = t.roadDistAt(x, z) < hw + kFullDetail;
          put("bamboo_" + std::to_string(k % 2) + (near ? "" : "_far"), place({p.x, p.y - 0.1f, p.z}, u(rng) * 6.283f, 0.85f + 0.4f * u(rng)), p, true);
        }
        g++;
      }
      // The temples, each facing the road, a gate and lanterns before
      // its steps; and the pagoda on its rise.
      for (const Scenery::Shrine& sh : shrines) {
        Vector3 p = sh.pos;
        if (sh.pagoda) {
          put("pagoda", place({p.x, p.y - 0.3f, p.z}, faceYaw(sh.toRoad)), p);
          continue;
        }
        Vector3 along{-sh.toRoad.z, 0, sh.toRoad.x};
        put("temple", place({p.x, p.y - 0.4f, p.z}, faceYaw(sh.toRoad)), p);
        Vector3 gq = Vector3Add(p, Vector3Scale(sh.toRoad, 13));
        Vector3 gp = ground(gq.x, gq.z);
        put("torii", place({gp.x, gp.y - 0.15f, gp.z}, alongYaw(along)), gp);
        gates++;
        for (float off : {-2.6f, 2.6f}) {
          Vector3 lq = Vector3Add(Vector3Add(p, Vector3Scale(sh.toRoad, 8.5f)), Vector3Scale(along, off));
          Vector3 lp = ground(lq.x, lq.z);
          put("lantern", place(lp, faceYaw(sh.toRoad)), lp);
        }
      }
      (void)gates;
      break;
    }
    case BiomeId::Neon: {
      const bool path = c.bike == Bike::Mtb;
      const Landform& F = t.form;
      // Street lamps, on one side and then the other, their arms out over the way.
      int k = 0;
      for (float s = 8; s < c.length; s += path ? 24 : 30, k++) {
        float side = k % 2 ? 1.0f : -1.0f;
        if (F.bridgeAt(s, 3)) continue;
        Vector3 q = beside(s, side, hw + (path ? 0.7f : 1.1f));
        Vector3 p = ground(q.x, q.z);
        put("streetlamp", place({p.x, p.y - 0.1f, p.z}, alongYaw(Vector3Scale(road.at(s).right, -side)), path ? 0.6f : 1.0f), p);
      }
      // The city: shops on the street, then blocks of flats and towers,
      // each row taller and further back. Nothing's roof stands higher
      // than 0.6 of its distance from the road (a mast or a set-back top
      // storey may), so the camera always sees over the near rows to the
      // rider, and the far ones make the skyline.
      struct Row {
        float off, gap, tall;
        const char* model;
        int variants;
      };
      const Row rows[] = {{13, 11, 10.9f, "shop", 3}, {31, 19, 19, "tower_0", 0}, {54, 23, 30, "tower_1", 0},
                          {88, 29, 47, "tower_2", 0}, {122, 38, 68, "tower_3", 0}};
      std::set<std::pair<int, int>> taken;
      for (const Row& row : rows)
        for (float side : {-1.0f, 1.0f})
          for (float s = row.gap * u(rng); s < c.length; s += row.gap * (0.9f + 0.5f * u(rng))) {
            RoadPoint rp = road.at(s);
            float off = hw + row.off + 5 * (u(rng) - 0.5f), sc = 0.88f + 0.24f * u(rng), turn = (u(rng) - 0.5f) * 0.12f;
            // (A village builds its own street of shops.)
            if (row.off < 20 && F.weight(Setting::Village, s) > 0) continue;
            if (F.bridgeAt(s, 12) || F.weight(Setting::Woods, s) > 0) continue;  // (a park)
            Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * off));
            float rd = t.roadDistAt(q.x, q.z);
            if (!t.inside(q.x, q.z, 12) || rd < off - 4 || row.tall * sc > 0.6f * rd + 2 || !flat(q.x, q.z, 0.96f)) continue;
            Vector3 p = ground(q.x, q.z);
            if (p.y < t.waterY + 1 || std::fabs(p.y - rp.pos.y) > 0.12f * off + 3) continue;
            std::pair<int, int> cell{int(std::floor(q.x / 13)), int(std::floor(q.z / 13))};
            if (!taken.insert(cell).second) continue;
            std::string name = row.variants ? std::string(row.model) + "_" + std::to_string(int(u(rng) * row.variants) % row.variants) : row.model;
            // (Sunk to where the slope leaves its lowest corner.)
            float ny = t.normalAt(q.x, q.z).y, sink = 0.3f + (row.off < 20 ? 5.0f : 9.0f) * std::sqrt(1 - ny * ny) / ny;
            put(name, place({p.x, p.y - sink, p.z}, faceYaw(Vector3Scale(rp.right, -side)) + turn, sc), p);
          }
      // A screen over the street now and then, turned to who's coming;
      // vending machines glowing by the kerb.
      for (float s = 200 + 300 * u(rng); s < c.length - 60; s += 450 + 400 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        RoadPoint rp = road.at(s);
        if (F.bridgeAt(s, 10) || rp.hairpin > 0.2f) continue;
        Vector3 q = beside(s, side, hw + 6.5f);
        if (!t.inside(q.x, q.z, 6) || !clear(q.x, q.z, 5)) continue;
        Vector3 p = ground(q.x, q.z);
        Vector3 to = Vector3Normalize(Vector3Add(Vector3Negate(rp.forward), Vector3Scale(rp.right, -side * 0.5f)));
        if (p.y > t.waterY + 0.5f) put("billboard", place({p.x, p.y - 0.2f, p.z}, faceYaw(to), 0.5f), p);
      }
      for (float s = 60 + 100 * u(rng); s < c.length - 30; s += 140 + 200 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        if (F.bridgeAt(s, 4)) continue;
        Vector3 q = beside(s, side, hw + (path ? 1.8f : 2.6f));
        Vector3 p = ground(q.x, q.z);
        if (p.y > t.waterY + 0.5f) put("vending", place(p, faceYaw(Vector3Scale(road.at(s).right, -side))), p);
      }
      break;
    }
    case BiomeId::Moor: {
      // (Its dry-stone walls: buildScenery, stoneWalls.)
      // A stone circle somewhere level, away from the road.
      for (int k = 0; k < 300; k++) {
        Vector3 q = randomPoint(20);
        if (!clear(q.x, q.z, 25) || !flat(q.x, q.z, 0.93f) || t.heightAt(q.x, q.z) < t.waterY + 2) continue;
        for (int j = 0; j < 9; j++) {
          float a = j * 6.283f / 9;
          Vector3 p = ground(q.x + 9 * std::cos(a), q.z + 9 * std::sin(a));
          put("standing_stone_" + std::to_string(j % 2), place({p.x, p.y, p.z}, -a, 0.8f + 0.3f * u(rng)), p);
        }
        break;
      }
      break;
    }
    case BiomeId::Volcano: {
      // Rotorua's steaming ground (rotoruaGeo: the land is grey mud and
      // white sinter there, after photos of Kuirau Park, Tikitere and the
      // Whakarewarewa thermal area): in its heart mud pools and steaming
      // vents, steam drifting off the bare ground between them; round its
      // edge stunted, sprawling kanuka, the only thing that takes the heat.
      // Near the trail only, where it can be seen; all of it rising and
      // drifting with one wind for the stage, in the water's pass.
      const float windA = float(seed % 628) / 100.0f;
      const Vector3 wind{std::cos(windA), 0, std::sin(windA)};
      auto steamAt = [&](Vector3 p, float r, float h) { steam.push_back({p, r, h, Vector3Scale(wind, h * 0.45f)}); };
      const bool trail = c.bike == Bike::Mtb;
      int vents = 0, pools = 0, wisps = 0;
      std::vector<Vector3> taken;  // (mud pools and vents: x, z and the radius in y)
      auto room = [&](float x, float z, float r) {
        for (const Vector3& o : taken)
          if (std::hypot(x - o.x, z - o.z) < r + o.y) return false;
        return true;
      };
      for (float z = t.minZ + 4; z < t.maxZ - 4; z += 3.0f)
        for (float x = t.minX + 4; x < t.maxX - 4; x += 3.0f) {
          int ix = int(std::lround(x)), iz = int(std::lround(z));
          float px = x + (hash01(ix, iz, seed + 171) - 0.5f) * 2.6f, pz = z + (hash01(ix, iz, seed + 172) - 0.5f) * 2.6f;
          const float rd = t.roadDistAt(px, pz);
          if (rd > hw + 160 || rd < hw + 1.2f) continue;
          const float geo = rotoruaGeo(px, pz, c.seed);
          if (geo <= 0.08f || !t.inside(px, pz, 3)) continue;
          Vector3 g = ground(px, pz);
          if (g.y < t.waterY + 0.8f || !flat(px, pz, 0.75f)) continue;
          const float r = hash01(ix, iz, seed + 173), r2 = hash01(ix, iz, seed + 174);
          const bool near = rd < hw + kFullDetail;
          if (geo > 0.6f) {
            // The heart: a mud pool now and then, vents, steam off the ground.
            if (r < 0.035f && pools < 24 && rd > hw + 5 && flat(px, pz, 0.93f) && room(px, pz, 5)) {
              const int v = r2 < 0.6f ? 0 : 1;
              const float sc = 0.8f + 0.4f * r2, rad = (v ? 3.0f : 1.75f) * sc;
              put("mudpot_" + std::to_string(v), place({g.x, g.y - 0.03f, g.z}, r2 * 40, sc), g);
              taken.push_back({px, rad + 1.5f, pz});
              if (wisps < 110) steamAt({g.x, g.y + 0.1f, g.z}, 0.45f * rad, 2.5f + 2 * r2), wisps++;
              pools++;
            } else if (r < 0.06f && vents < 36 && rd > hw + 3 && room(px, pz, 1.5f)) {
              const float sc = 0.7f + 0.6f * r2;
              put("vent", place({g.x, g.y - 0.15f, g.z}, r2 * 40, sc), g);
              taken.push_back({px, 1.2f * sc, pz});
              steamAt({g.x, g.y + 0.45f * sc, g.z}, 0.3f * sc, 4.5f * sc);
              vents++;
            } else if (r < 0.1f && wisps < 110) {
              steamAt({g.x, g.y, g.z}, 0.6f + 0.6f * r2, 1.5f + 2.5f * r2);  // (steam off the warm ground itself)
              wisps++;
            }
          } else if (geo < 0.62f && r < 0.5f * smoothstep(0.08f, 0.3f, geo) * (1 - smoothstep(0.45f, 0.62f, geo)) && hasPart("geokanuka_0") &&
                     (!trail || rd > hw + 9 || trailDist(road, t, px, pz) > kTrailClear + 0.8f)) {
            // The edge: stunted kanuka, lower and sparser towards the heat.
            const std::string k = "geokanuka_" + std::to_string(geo > 0.35f || r2 < 0.4f ? 0 : 1);
            put(near ? k : k + "_far", place({g.x, g.y - 0.05f, g.z}, r2 * 40, 0.7f + 0.6f * r2), g, true);
          }
        }
      break;
    }
    case BiomeId::Rainforest: {
      // Fallen trunks on the forest floor, mossy and half sunk in the
      // litter, lying down the slope the way they fell: big ones, as the
      // canopy's trees are. (Not across the road or trail: those are
      // obstacles, cut through where they fell over it.)
      for (float s = 20 + 40 * u(rng); s < c.length - 10; s += 35 + 60 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f, len = 0.9f + 0.6f * u(rng);
        Vector3 q = beside(s, side, hw + 3 + 2.4f * len + 14 * u(rng));
        if (!t.inside(q.x, q.z, 5) || !clear(q.x, q.z, 1.5f + 2 * len) || !flat(q.x, q.z, 0.94f)) continue;
        Vector3 p = ground(q.x, q.z);
        if (p.y < t.waterY + 1 || t.gullyAt(q.x, q.z) > 0.3f) continue;
        Vector3 n = t.normalAt(q.x, q.z);
        float yaw = std::atan2(n.x, n.z) + (u(rng) - 0.5f) * 0.9f;  // (along the fall line, near enough)
        if (hasPart("rflog_0")) put("rflog_" + std::to_string(int(u(rng) * 97) % 2), place({p.x, p.y + 0.02f, p.z}, yaw, 0.7f + 0.3f * (len - 0.9f) / 0.6f), p);
        else put("log", place({p.x, p.y - 0.3f * len, p.z}, yaw, len), p);
      }
      // (The macaws are up in the canopy and over it, in flight: fauna.cpp. None sits on a stump by the trail.)
      break;
    }
    case BiomeId::Fjord: {
      // Boats out on the water; boathouses where the land meets it, their
      // doors to the fjord; racks of fish drying in the wind.
      int boats = 0, sheds = 0, racks = 0;
      for (int k = 0; k < 5000 && (boats < 7 || sheds < 6 || racks < 8); k++) {
        Vector3 q = randomPoint(6);
        float h = t.heightAt(q.x, q.z);
        if (h < t.waterY - 4 && boats < 7) {
          bool open = true;
          for (float a = 0; a < 6.28f && open; a += 1.05f) open = t.heightAt(q.x + 9 * std::cos(a), q.z + 9 * std::sin(a)) < t.waterY - 1;
          if (!open) continue;
          Vector3 p{q.x, t.waterY - 0.15f, q.z};
          // A rowing boat within a pull of the shore; out on the open water, a working boat with its wheelhouse.
          bool near = false;
          for (float a = 0; a < 6.28f && !near; a += 0.52f)
            for (float d : {18.0f, 32.0f, 46.0f}) near = near || (t.inside(q.x + d * std::cos(a), q.z + d * std::sin(a), 1) && t.heightAt(q.x + d * std::cos(a), q.z + d * std::sin(a)) > t.waterY + 0.2f);
          put((near ? "boat_" : "fishingboat_") + std::to_string(boats % 2), place(p, u(rng) * 6.283f, near ? 1.1f : 1.0f), p);
          boats++;
        } else if (h > t.waterY + 0.5f && h < t.waterY + 2.6f && sheds < 6 && clear(q.x, q.z, 7) && flat(q.x, q.z, 0.86f)) {
          // The water has to be right there, and that's the way the doors face.
          float toSea = -1;
          for (float a = 0; a < 6.28f && toSea < 0; a += 0.524f)
            if (t.heightAt(q.x + 9 * std::cos(a), q.z + 9 * std::sin(a)) < t.waterY - 0.5f) toSea = a;
          if (toSea < 0) continue;
          float y = 1e9f;
          for (float dx : {-2.5f, 2.5f})
            for (float dz : {-2.5f, 2.5f}) y = std::min(y, t.heightAt(q.x + dx, q.z + dz));
          Vector3 p{q.x, std::max(y, t.waterY + 0.25f) - 0.1f, q.z};
          put("naust", place(p, alongYaw({std::cos(toSea), 0, std::sin(toSea)})), p);
          sheds++;
        } else if (h > t.waterY + 1.2f && h < t.waterY + 14 && racks < 8 && clear(q.x, q.z, 5) && flat(q.x, q.z, 0.93f) &&
                   t.roadDistAt(q.x, q.z) < 90) {
          // Three or four together on one airy patch by the shore, side by side, end on to the wind off the water.
          if (h > t.waterY + 9) continue;
          const float yaw = u(rng) * 6.283f;
          const Vector3 across{std::sin(yaw), 0, std::cos(yaw)};
          for (int j = 0, n = 3 + int(u(rng) * 2); j < n; j++) {
            const float x = q.x + across.x * 5.5f * float(j), z = q.z + across.z * 5.5f * float(j);
            if (!t.inside(x, z, 4) || !clear(x, z, 5) || !flat(x, z, 0.9f) || t.heightAt(x, z) < t.waterY + 1 || !cleared(x, z, 3)) continue;
            const Vector3 p{x, t.heightAt(x, z) - 0.05f, z};
            put("fishrack", place(p, yaw + 0.08f * (u(rng) - 0.5f)), p);
            racks++;
          }
        }
      }
      break;
    }
    case BiomeId::Savanna: {
      // Herds grazing well back from the road: zebra and gazelle in
      // numbers, a few giraffes, a family of elephants.
      struct Kind {
        const char* name;
        int least, most;
        float spread;
      };
      const Kind kinds[] = {{"zebra", 5, 9, 11}, {"gazelle", 6, 11, 12}, {"giraffe", 2, 4, 14},
                            {"zebra", 4, 8, 10}, {"elephant", 2, 5, 13}, {"gazelle", 5, 9, 12}};
      int which = int(u(rng) * 6);
      for (float s = 120 + 200 * u(rng); s < c.length - 60; s += 260 + 320 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        for (int tries = 0; tries < 5; tries++) {
          Vector3 q = beside(s + 30 * float(tries), side, hw + 34 + 105 * u(rng));
          if (!t.inside(q.x, q.z, 20) || !clear(q.x, q.z, 30) || !flat(q.x, q.z, 0.93f)) continue;
          if (t.heightAt(q.x, q.z) < t.waterY + 0.8f) continue;
          const Kind& kd = kinds[which++ % 6];
          int n = kd.least + int(u(rng) * float(kd.most - kd.least + 1)), made = 0;
          float heading = u(rng) * 6.283f;
          for (int k = 0; k < n; k++) {
            float a = u(rng) * 6.283f, r = kd.spread * std::sqrt(u(rng));
            Vector3 g = ground(q.x + r * std::cos(a), q.z + r * std::sin(a));
            if (!t.inside(g.x, g.z, 3) || !clear(g.x, g.z, 20) || !flat(g.x, g.z, 0.9f) || g.y < t.waterY + 0.5f) continue;
            // The young ones are smaller.
            float sc = u(rng) < 0.22f ? 0.62f : 0.92f + 0.16f * u(rng);
            // Mostly grazing (zebra, gazelle), or the giraffes browsing and the elephants on the move.
            std::string pose = std::string(kd.name) + (u(rng) < 0.6f ? "_0" : "_1");
            const float yaw = heading + (u(rng) - 0.5f) * 1.6f + (u(rng) < 0.2f ? 3.14f : 0.0f);
            beasts.push_back({kd.name, pose.back() == '1', g, yaw, sc, int(herds.size())});  // (live: fauna.h)
            if (gPlaced) (*gPlaced)[pose]++;
            made++;
          }
          if (made) herds.push_back(ground(q.x, q.z));
          break;
        }
      }
      // Termite mounds in the grass by the road, and now and then a baobab.
      for (float s = 50 + 90 * u(rng); s < c.length - 20; s += 110 + 170 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        Vector3 q = beside(s, side, hw + 4 + 14 * u(rng));
        if (!t.inside(q.x, q.z, 3) || !clear(q.x, q.z, 3) || !flat(q.x, q.z, 0.85f) || t.form.bridgeAt(s, 8)) continue;
        Vector3 p = ground(q.x, q.z);
        if (p.y < t.waterY + 0.6f) continue;
        if (!hasPart("termite_1")) {
          put("termite", place({p.x, p.y - 0.1f, p.z}, u(rng) * 6.283f, 0.7f + 0.7f * u(rng)), p);
          continue;
        }
        // Macrotermes: lumpy red earth, a bush often growing out of it (the
        // mound's soil holds water) and the grass grazed off round it.
        const bool big = u(rng) < 0.45f;
        put(big ? "termite_2" : "termite_1", place({p.x, p.y - 0.12f, p.z}, u(rng) * 6.283f, 0.75f + 0.5f * u(rng)), p);
        if (!big && u(rng) < 0.4f) {
          float a = u(rng) * 6.283f;
          Vector3 b = ground(p.x + 1.6f * std::cos(a), p.z + 1.6f * std::sin(a));
          if (clear(b.x, b.z, 2)) put("thornbush_" + std::to_string(int(u(rng) * 2)), place({b.x, b.y - 0.1f, b.z}, a, 0.6f + 0.4f * u(rng)), b, true);
        }
      }
      // Out on the plain, mounds scattered as far as the eye can see.
      if (hasPart("termite_1"))
        for (int k = 0; k < int(c.length / 25); k++) {
          Vector3 q = randomPoint(5);
          if (!clear(q.x, q.z, 25) || !flat(q.x, q.z, 0.88f)) continue;
          Vector3 p = ground(q.x, q.z);
          if (p.y < t.waterY + 0.8f) continue;
          const bool big = u(rng) < 0.4f;
          put(big ? "termite_2" : "termite_1", place({p.x, p.y - 0.12f, p.z}, u(rng) * 6.283f, 0.7f + 0.6f * u(rng)), p);
        }
      for (float s = 200 + 400 * u(rng); s < c.length - 40; s += 550 + 600 * u(rng)) {
        float side = u(rng) < 0.5f ? -1.0f : 1.0f;
        Vector3 q = beside(s, side, hw + 14 + 22 * u(rng));
        if (!t.inside(q.x, q.z, 8) || !clear(q.x, q.z, 9) || !flat(q.x, q.z, 0.9f) || t.form.bridgeAt(s, 15)) continue;
        Vector3 p = ground(q.x, q.z);
        if (p.y < t.waterY + 1) continue;
        put("baobab", place({p.x, p.y - 0.2f, p.z}, u(rng) * 6.283f, 0.85f + 0.4f * u(rng)), p);
      }
      break;
    }
    case BiomeId::Dunes: {
      if (!hasPart("rootplate_0")) break;
      // The Schoorl dunes' blowouts (reference photos): round the edge of
      // the bare sand, where the wind has cut back into the grown-over
      // dune, the roots of the pines that stood there hang out of the bank,
      // grey and weathered; dead pines stand on the rim, bleached, and
      // their fallen trunks lie in the sand below. Near the trail, where
      // they're seen.
      const bool trail = c.bike == Bike::Mtb;
      int roots = 0, snags = 0, logs = 0;
      std::vector<Vector3> taken;
      auto room = [&](float x, float z, float r) {
        for (const Vector3& o : taken)
          if (std::hypot(x - o.x, z - o.z) < r + o.y) return false;
        return true;
      };
      for (float z = t.minZ + 4; z < t.maxZ - 4; z += 3.5f)
        for (float x = t.minX + 4; x < t.maxX - 4; x += 3.5f) {
          int ix = int(std::lround(x)), iz = int(std::lround(z));
          float px = x + (hash01(ix, iz, seed + 201) - 0.5f) * 3, pz = z + (hash01(ix, iz, seed + 202) - 0.5f) * 3;
          const float rd = t.roadDistAt(px, pz);
          if (rd > hw + 120 || rd < hw + 2 || !t.inside(px, pz, 4)) continue;
          if (trail && rd < hw + 9 && trailDist(road, t, px, pz) < kTrailClear + 2) continue;
          const float wood = smoothstep(0.35f, 0.75f, schoorlWoods(px, pz, c.seed));
          const float blow = schoorlBlowout(px, pz, c.seed) * (1 - 0.75f * wood);
          if (blow < 0.15f || blow > 0.75f) continue;  // (the rim, not the middle)
          Vector3 g = ground(px, pz);
          if (g.y < t.waterY + 1 || !clear(px, pz, 2.5f)) continue;
          // Which way the blowout lies: up the blowout's own gradient.
          const float e = 2.0f;
          float gx = schoorlBlowout(px + e, pz, c.seed) - schoorlBlowout(px - e, pz, c.seed);
          float gz = schoorlBlowout(px, pz + e, c.seed) - schoorlBlowout(px, pz - e, c.seed);
          if (std::hypot(gx, gz) < 1e-4f) continue;
          const float r = hash01(ix, iz, seed + 203), r2 = hash01(ix, iz, seed + 204);
          const float near = 1 - smoothstep(hw + 25, hw + 110, rd);
          // (A model's +Z is the open side: turn it to face into the blowout.)
          const float yaw = std::atan2(gx, gz);
          if (r < 0.1f * near && roots < 40 && blow > 0.25f && blow < 0.6f && room(px, pz, 2.5f)) {
            const int v = r2 < 0.55f ? 0 : 1;
            put("rootplate_" + std::to_string(v) + (rd > hw + kFullDetail ? "_far" : ""), place({g.x, g.y - 0.12f, g.z}, yaw + (r2 - 0.5f) * 0.6f, 0.85f + 0.35f * r2), g);
            taken.push_back({px, 2.2f, pz});
            roots++;
          } else if (r > 0.97f - 0.04f * near && snags < 30 && blow < 0.4f && room(px, pz, 3)) {
            put("deadpine_" + std::to_string(int(r2 * 97) % 2), place({g.x, g.y - 0.2f, g.z}, r2 * 40, 0.8f + 0.35f * r2), g, true);
            taken.push_back({px, 2.5f, pz});
            snags++;
          } else if (r > 0.5f && r < 0.5f + 0.03f * near && logs < 24 && blow > 0.3f && flat(px, pz, 0.85f) && hasPart("deadlog_0") && room(px, pz, 4)) {
            // A fallen pine in the sand, lying down the slope it came off.
            const std::string log = gDeadwood ? fallenTrunk(r2) : "deadlog_" + std::to_string(int(r2 * 97) % 2);
            put(log, place({g.x, g.y - (gDeadwood ? 0.05f : 0.15f), g.z}, yaw + 1.3f * (r2 - 0.5f), gDeadwood ? fallenScale(log, 7 + 2.5f * r2) : 0.9f + 0.3f * r2), g);
            taken.push_back({px, 3.5f, pz});
            logs++;
          }
        }
      break;
    }
  }
}

// A rock set exactly where it's put (no settling, no keeping off the
// line): the waterfalls' own ledges and the boulders lining their chutes.
// The lowest of the ground under a stone r across: on a steep face a
// stone set at its middle's height stands off the slope's downhill side.
float lowGround(const Terrain& t, Vector3 b, float r) {
  float y = t.surfaceAt(b.x, b.z);
  for (int k = 0; k < 6; k++) {
    const float a = float(k) * 1.0472f;
    y = std::min(y, t.surfaceAt(b.x + r * std::cos(a), b.z + r * std::sin(a)));
  }
  return y;
}

// A rock set down in a stream, or at its edge: noted for the water to run round.
void noteWading(const std::string& name, const Matrix& m) {
  if (!gWading || !gLine.t) return;
  const float reach = partSize(name) * std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
  float e = 1e9f;
  if (gLine.t->waterEdge(m.m12, m.m14, &e) && e < reach) gWading->push_back({name, m, reach});
}

// asPut: not let down onto the land under its edges (a stone set in a stream's bed).
void putRockAsIs(TiledSoup& soup, const std::string& name, Matrix m, Vector3 p) {
  if (gPlaced) (*gPlaced)[name]++;
  // A scanned boulder (tools/rocks/build_boulders.py) drawn instanced, as
  // rocksToDetail, but exactly where it's put; one stretched into a ledge
  // can't be, so it's its mid level in the soup (a few to a waterfall).
  float sc;
  if (gRocks && hasPart(name + "_mid") && placedPlainly(m, &sc)) {
    // (No foot left hanging where the bank falls away under it: let down onto the land.)
    if (gLine.t) {
      float hang = 0;
      for (const Vector3& f : partBase(name)) {
        const Vector3 w = Vector3Transform(f, m);
        hang = std::max(hang, w.y - gLine.t->surfaceAt(w.x, w.z));
      }
      m.m13 -= hang;
    }
    // (Lost under a lake, as a stream's bed is where it runs out into one.)
    if (gLine.t && m.m13 < gLine.t->waterY - 0.15f) return;
    noteWading(name, m);
    const RockLevels L = rockLevels(name, sc);
    DetailPiece pc;
    pc.kind = gRocks->kind(name, false, L.shadow, mat(Material::Rock), kRockNear * L.levels, kRockLite * L.levels);
    pc.at = {m.m12, m.m13, m.m14}, pc.yaw = std::atan2(m.m8, m.m0), pc.scale = sc;
    // (Whole from close to: the last sixth in rank are never drawn full size (detail.hlsli
    // detailStand), and the water ran round a stone bigger than the one seen, or one not there.)
    pc.rank = 0.8f * L.rank(m), pc.reach = L.reach;
    gRocks->add(pc);
    return;
  }
  noteWading(name, m);
  soup.at(p).append(part(hasPart(name + "_mid") ? name + "_mid" : name), m, 1, false, mat(Material::Rock));
  float scale = std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2);
  // (The far copy under the rock photo too: with its plain colours alone, seen
  // where a tile changes to its far layer, a mossy stone was a flat green lump.)
  if (partSize(name) * scale >= kFarMinSize) soup.farAt(p).append(partFar(name), m, 1, false, mat(Material::Rock));
}

// A culvert's head: a masonry wall across a brook where it goes under the
// road, with the round black mouth of the pipe at the water. mouth is
// where the water meets the wall, out the way it faces (away from the road).
void culvertHead(Vector3 mouth, Vector3 out, float roadY, const Biome& B, TiledSoup& soup) {
  const int atlas = plantAtlas("masonry");
  const uint8_t M = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : 0;
  Color stone = mix3(B.rockA, hex(0xcfc6b4), 0.35f);
  Soup& sp = soup.at(mouth);
  const Vector3 across{-out.z, 0, out.x};
  const float half = 1.3f, thick = 0.35f;
  // Low: the pipe half under the water, the wall only a course or two of
  // stone above it, its top well under the road's (not a gatepost).
  const float pipeY = mouth.y - 0.02f, pipeR = 0.34f;
  const float y0 = mouth.y - 0.6f;
  const float y1 = std::max(pipeY + pipeR + 0.12f, std::min(pipeY + pipeR + 0.28f, roadY - 0.15f));
  auto P = [&](float a, float y, float back) {
    Vector3 v = Vector3Add(mouth, Vector3Add(Vector3Scale(across, a), Vector3Scale(out, -back)));
    v.y = y;
    return v;
  };
  // A face in metres over the photo (3 m across it), normal towards `n`.
  auto face = [&](Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector2 ua, Vector2 ub, Vector2 uc, Vector2 ud, Vector3 n, Color k) {
    if (!M) {
      sp.quad(a, b, c, d, k);
      return;
    }
    const float sc = 1.0f / 3.0f;
    const Vector3 ns[3] = {n, n, n};
    const Vector3 p0[3] = {a, b, c}, p1[3] = {a, c, d};
    const Vector2 t0[3] = {Vector2Scale(ua, sc), Vector2Scale(ub, sc), Vector2Scale(uc, sc)};
    const Vector2 t1[3] = {Vector2Scale(ua, sc), Vector2Scale(uc, sc), Vector2Scale(ud, sc)};
    sp.tri(p0, ns, t0, k, M);
    sp.tri(p1, ns, t1, k, M);
  };
  const float h = y1 - y0;
  face(P(-half, y0, 0), P(half, y0, 0), P(half, y1, 0), P(-half, y1, 0), {0, h}, {2 * half, h}, {2 * half, 0}, {0, 0}, out, stone);
  face(P(-half, y1, 0), P(half, y1, 0), P(half, y1, thick), P(-half, y1, thick), {0, 0}, {2 * half, 0}, {2 * half, thick}, {0, thick},
       {0, 1, 0}, shade(stone, 1.1f));
  for (float e : {-1.0f, 1.0f})
    face(P(e * half, y0, 0), P(e * half, y0, thick), P(e * half, y1, thick), P(e * half, y1, 0), {0, h}, {thick, h}, {thick, 0}, {0, 0},
         Vector3Scale(across, e), shade(stone, 0.85f));
  // The pipe's mouth: dark inside, a lighter lip round it, just proud of the wall.
  constexpr int kSides = 14;
  const Vector3 c = Vector3Add(P(0, pipeY, 0), Vector3Scale(out, 0.02f));
  const Color hole = hex(0x0d0c0b), lip = shade(stone, 0.8f);
  for (int k = 0; k < kSides; k++) {
    float a0 = float(k) * 6.2831853f / kSides, a1 = float(k + 1) * 6.2831853f / kSides;
    auto ring = [&](float a, float r, float f) {
      Vector3 v = Vector3Add(c, Vector3Add(Vector3Scale(across, r * std::cos(a)), Vector3Scale(out, f)));
      v.y += r * std::sin(a);
      return v;
    };
    sp.tri(c, ring(a1, pipeR, 0), ring(a0, pipeR, 0), hole);
    sp.quad(ring(a0, pipeR, 0), ring(a1, pipeR, 0), ring(a1, pipeR + 0.09f, 0.01f), ring(a0, pipeR + 0.09f, 0.01f), lip);
  }
}

// Waterfalls: wherever the ground by the road is steep and high enough,
// water comes down it. Planned with the land, before anything is put on
// it, so its water can cut its way: a pool where it lands (a round basin,
// level, the fall's slope rising behind it as a rock wall), out through
// a gap in the pool's rim into a brook in a channel of its own down to
// the road, under it through a culvert (over a trail, a ford across it),
// and on down the far side till it meets a lake, a river or the land's edge.
}  // namespace

void dipFords(Road& road, const Terrain& t) {
  for (const Terrain::FallPlan& f : t.fallPlans) {
    if (f.culvert || !f.crosses) continue;
    // (Far enough each way to take in the banks' ramps.)
    const long i0 = std::max(0L, std::lround(f.roadS - 18 + road.lead)), i1 = std::min(long(road.pts.size()) - 1, std::lround(f.roadS + 18 + road.lead));
    for (long i = i0; i <= i1; i++) {
      Vector3& p = road.pts[size_t(i)].pos;
      if (!t.onChannel(p.x, p.z)) continue;
      p.y = std::min(p.y, t.heightAt(p.x, p.z) + 0.02f);
    }
  }
}

void planFalls(const Course& c, const Road& road, Terrain& t) {
  const Biome& B = biome(c.biome);
  if (!B.falls || c.real()) return;  // (a real place's waterfalls are on its map, or nowhere)
  const uint32_t seed = c.seed + 101;
  std::mt19937 rng(seed + 631);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  const bool trail = c.bike == Bike::Mtb;
  for (float s = 60 + 80 * u(rng); s < c.length - 30; s += 22) {
    RoadPoint rp = road.at(s);
    if (t.form.bridgeAt(s, 25)) continue;
    bool done = false;
    for (float side : {-1.0f, 1.0f}) {
      for (float off = hw + 9; off < hw + 75 && !done; off += 5) {
        Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * off));
        if (!t.inside(q.x, q.z, 8) || t.normalAt(q.x, q.z).y > 0.74f || t.gullyAt(q.x, q.z) > 0.05f || t.channelAt(q.x, q.z) > 0) continue;
        // Up to the top of the steep ground, then down it.
        Vector3 p{q.x, 0, q.z};
        for (int k = 0; k < 24; k++) {
          Vector3 n = t.normalAt(p.x, p.z);
          float len = std::hypot(n.x, n.z);
          if (n.y > 0.8f || len < 1e-4f || !t.inside(p.x - 1.5f * n.x / len, p.z - 1.5f * n.z / len, 6)) break;
          p.x -= 1.5f * n.x / len, p.z -= 1.5f * n.z / len;
        }
        std::vector<Vector3> path;
        Vector3 dir0{};
        for (int k = 0; k < 70; k++) {
          Vector3 n = t.normalAt(p.x, p.z);
          float len = std::hypot(n.x, n.z);
          p.y = t.heightAt(p.x, p.z);
          path.push_back(p);
          if (k == 2) dir0 = {n.x / std::max(len, 1e-4f), 0, n.z / std::max(len, 1e-4f)};
          // (Its pool clear of the verge, with room for the pool and its banks.)
          if ((k > 2 && n.y > 0.93f) || len < 1e-4f || p.y < t.waterY + 0.4f || t.roadDistAt(p.x, p.z) < hw + 9.5f) break;
          p.x += 1.5f * n.x / len, p.z += 1.5f * n.z / len;
          if (!t.inside(p.x, p.z, 4)) break;
        }
        if (path.size() < 6 || path.front().y - path.back().y < 9) continue;
        Terrain::FallPlan f;
        f.path = path;
        f.dir = dir0;
        f.foot = path.back();
        f.poolR = 2.0f + 1.0f * u(rng);
        // Where the water goes: the road nearest the pool.
        // (Over the whole stage: on a switchback the leg the fall is by
        // may be far along it from the one it was found from.)
        float bs = t.roadSAt(f.foot.x, f.foot.z), bd = 1e9f;
        for (float qs = bs - 30; qs <= bs + 30; qs += 1) {
          RoadPoint r = road.at(qs);
          float d = std::hypot(r.pos.x - f.foot.x, r.pos.z - f.foot.z);
          if (d < bd) bd = d, bs = qs;
        }
        if (bd > 80 || t.form.bridgeAt(bs, 25)) continue;
        const RoadPoint rr = road.at(bs);
        f.roadS = bs;
        f.side = Vector3DotProduct(Vector3Subtract(f.foot, rr.pos), rr.right) > 0 ? 1.0f : -1.0f;
        // Over a trail, a ford: the trail dips down through the water and
        // up the far bank (dipFords). Unless the water lies too far under
        // the trail for that (its pool below the trail's line): then a
        // pipe under it, as under a road.
        const float drop = rr.pos.y - (f.foot.y - 0.55f);  // (about how far under the trail its water lies, at most)
        // (A fall well below the road drains away from it, down the land:
        // no water climbs to a road.)
        const bool crosses = drop < 3.0f;
        f.crosses = crosses;
        const bool ford = crosses && trail && drop < 1.6f && !obstacleAt(c, bs, 25);
        // (The ramps down to it no steeper than about 1 in 7.)
        const float ramp = std::clamp(drop / 0.15f, 2.5f, 9.0f);
        f.culvert = crosses && !ford;
        // (A culvert's mouth is in the head wall at the verge; the brook
        // runs on a metre into it, under the road's edge.)
        // (A trail's culvert is a short pipe: its heads close by the trail's edge.)
        const float verge = ford ? hw + 0.15f : trail ? hw + 1.0f : hw + 1.5f;
        const float into = ford ? 0.0f : trail ? 0.6f : 1.0f;
        const Vector3 nearEnd = Vector3Add(rr.pos, Vector3Scale(rr.right, f.side * (verge - into)));
        const Vector3 farEnd = Vector3Add(rr.pos, Vector3Scale(rr.right, -f.side * (verge - into)));
        // The pool and the brook out of it, one line: in through the pool
        // along the fall's own way, then off toward the road, wandering a little.
        Terrain::ChannelSpec brook;
        brook.water = B.waterTop;
        brook.ford = ford;
        const float R = f.poolR, Hb = 0.55f + 0.2f * u(rng);
        auto put = [&](Terrain::ChannelSpec& sp, Vector3 at, float half, float cut, float depth, float bank, float flow, int group) {
          sp.line.push_back(at), sp.half.push_back(half), sp.cut.push_back(cut), sp.depth.push_back(depth), sp.bank.push_back(bank),
              sp.flow.push_back(flow), sp.group.push_back(group);
        };
        // (Across the pool its half width traces the circle; where the fall
        // comes in, the water is churned white.)
        for (float d = -R * 0.92f; d < R; d += 0.5f) {
          float half = std::max(std::sqrt(std::max(0.0f, R * R - d * d)), Hb);
          // (Churned where the fall comes in, calming toward the outlet: water_ps
          // draws foam by the flow, so it streams off across the pool.)
          const float churn = 2.6f - 1.9f * std::clamp((d + R) / (2 * R), 0.0f, 1.0f);
          put(brook, Vector3Add(f.foot, Vector3Scale(dir0, d)), half, 0.55f, 0.9f, 1.4f, churn, 1);
        }
        if (crosses) {
          const Vector3 from = Vector3Add(f.foot, Vector3Scale(dir0, R));
          Vector3 to{nearEnd.x - from.x, 0, nearEnd.z - from.z};
          const float len = Vector3Length(to);
          const int nseg = std::max(2, int(len / 0.9f));
          const Vector3 sd{-to.z / std::max(len, 0.01f), 0, to.x / std::max(len, 0.01f)};
          const float wander = (u(rng) - 0.5f) * 2.4f;
          for (int k = 0; k <= nseg; k++) {
            float fk = float(k) / float(nseg);
            Vector3 qk = Vector3Add(from, Vector3Scale(to, fk));
            qk = Vector3Add(qk, Vector3Scale(sd, wander * std::sin(fk * 3.14159f)));
            // (A trail's ford: the water spreads out wide and shallow as
            // it crosses, barely under the trail's line, and its banks lie
            // back into long ramps the trail runs down and up.)
            const float rd = t.roadDistAt(qk.x, qk.z);
            const float fd = ford ? 1 - smoothstep(hw + 1.0f, hw + 2.0f + ramp, rd) : 0.0f;
            put(brook, qk, Hb + 0.5f * fd, 0.45f - 0.33f * fd, 0.3f - 0.16f * fd, 0.7f + ramp * fd, 0, 0);
          }
        }
        // Then on, the far side of the road (over a trail, the same line
        // on across it), down the slope.
        Terrain::ChannelSpec far;
        far.water = B.waterTop;
        Terrain::ChannelSpec& on = ford || !crosses ? brook : far;
        {
          Vector3 qk = crosses ? farEnd : Vector3Add(f.foot, Vector3Scale(dir0, R + 0.5f));
          Vector3 dir = crosses ? Vector3Scale(rr.right, -f.side) : dir0;
          for (int k = 0; k < 130; k++) {
            const float rd = t.roadDistAt(qk.x, qk.z);
            const float fd = ford ? 1 - smoothstep(hw + 1.0f, hw + 2.0f + ramp, rd) : 0.0f;
            put(on, qk, Hb + 0.5f * fd, 0.45f - 0.33f * fd, 0.3f - 0.16f * fd, 0.7f + ramp * fd, 0, 0);
            Vector3 n = t.normalAt(qk.x, qk.z);
            float len = std::hypot(n.x, n.z);
            Vector3 down = len > 0.03f ? Vector3{n.x / len, 0, n.z / len} : dir;
            // (Turning gently: a brook doesn't zigzag.)
            dir = Vector3Normalize(Vector3Add(Vector3Scale(dir, 0.85f), Vector3Scale(down, 0.15f)));
            Vector3 next = Vector3Add(qk, Vector3Scale(dir, 0.9f));
            // (Never back towards the road.)
            if (t.roadDistAt(next.x, next.z) < t.roadDistAt(qk.x, qk.z) - 0.05f) {
              dir = Vector3Normalize(Vector3Add(dir, Vector3Scale(rr.right, (crosses ? -f.side : f.side) * 0.6f)));
              next = Vector3Add(qk, Vector3Scale(dir, 0.9f));
            }
            if (!t.inside(next.x, next.z, 3)) break;
            qk = next;
            if (t.surfaceAt(qk.x, qk.z) < t.waterY + 0.1f || t.riverAt(qk.x, qk.z) > 0.5f) {
              put(on, qk, Hb, 0.45f, 0.3f, 0.7f, 0, 0);
              break;
            }
          }
        }
        t.addChannel(brook);
        if (on.line.data() == far.line.data()) t.addChannel(far);
        // (The lines as smoothed and cut, for the stones along them.)
        f.streams.push_back(brook.line);
        if (!far.line.empty()) f.streams.push_back(far.line);
        t.fallPlans.push_back(std::move(f));
        done = true;
      }
      if (done) break;
    }
    if (done) s += 140 + 160 * u(rng);
  }
}

namespace {

// A waterfall as planned (planFalls), dressed: a chute of tumbling white
// water (drawn by the water pass, see Terrain::addFall) that steps down
// over rock ledges every few metres, pouring off each lip in a short
// curtain, with boulders along both sides; spray where it lands; boulders
// round its pool, a culvert's head walls each side of the road, and
// stones along its brook's banks.
// A river over its face, top to pool: calls row(out, y, half, face) for each
// level down it. `out` is how far out of the pool's middle the water is at
// least (metres down the river; negative, behind it), `face(side)` how far
// out the rock comes at that level, `side` metres across. The face is
// found on the land as it is drawn, looking in at it level from in front:
// it overhangs in places, where the height of the ground at a point can't
// say what stands before the water.
void riverFall(const Terrain& t, const Terrain::FallPlan& plan, float poolY,
               const std::function<void(float, float, float, const std::function<float(float)>&)>& row) {
  const Vector3 d = plan.dir, ac{-d.z, 0, d.x}, foot = plan.foot;
  const float top = plan.path.front().y, reach = Vector3Distance({plan.path.front().x, 0, plan.path.front().z}, {foot.x, 0, foot.z});
  // The land's triangles near it, in the fall's own frame: across, up, out.
  std::vector<Vector3> tris;
  for (const Soup* s : t.blockSoup().soups())
    for (size_t i = 0; i + 2 < s->pos.size(); i += 3) {
      Vector3 v[3];
      bool near = true;
      for (int k = 0; k < 3; k++) {
        const Vector3 q = Vector3Subtract(s->pos[i + size_t(k)], foot);
        v[k] = {q.x * ac.x + q.z * ac.z, s->pos[i + size_t(k)].y, q.x * d.x + q.z * d.z};
        near = near && std::fabs(v[k].x) < plan.half * 1.4f + 12 && v[k].z > -reach - 12 && v[k].z < plan.poolR + 6;
      }
      if (near) tris.insert(tris.end(), v, v + 3);
    }
  auto faceAt = [&](float side, float y) {
    float out = -1e9f;
    for (size_t i = 0; i < tris.size(); i += 3) {
      const Vector3 &a = tris[i], &b = tris[i + 1], &e = tris[i + 2];
      const float den = (b.y - e.y) * (a.x - e.x) + (e.x - b.x) * (a.y - e.y);
      if (std::fabs(den) < 1e-7f) continue;
      const float u = ((b.y - e.y) * (side - e.x) + (e.x - b.x) * (y - e.y)) / den, v = ((e.y - a.y) * (side - e.x) + (a.x - e.x) * (y - e.y)) / den;
      if (u < 0 || v < 0 || u + v > 1) continue;
      out = std::max(out, u * a.z + v * b.z + (1 - u - v) * e.z);
    }
    return out;
  };
  const float widen = 1.1f, half = plan.half * widen;
  // Out over the lip, then down it a metre and a bit at a time.
  row(-reach, top + 0.35f, half, [](float) { return -1e9f; });
  for (float y = top + 0.2f; y > poolY + 0.4f; y -= 1.2f)
    row(-reach, y, half, [&](float side) {
      // (The furthest out of the rock just round it, and a hand's breadth clear.)
      float f = -1e9f;
      for (float ds : {-0.35f, 0.0f, 0.35f})
        for (float dy : {-0.6f, 0.0f, 0.6f})
          if (y + dy > poolY + 0.3f) f = std::max(f, faceAt(side + ds, y + dy));
      return std::max(f, -reach) + 0.2f;
    });
  row(-plan.poolR * 0.9f, poolY + 0.06f, half, [](float) { return -1e9f; });
}
std::vector<Scenery::Fall> waterfalls(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, uint32_t seed) {
  std::mt19937 rng(seed + 632);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  // (The scanned rock_ boulders take their moss from the shader, per biome: the old mossrock_
  // models, flat lime-green facets, read as gems. The rainforest keeps its own.)
  const bool jungle = B.id == BiomeId::Rainforest;
  const char* rockName = jungle ? "mossrock_" : "rock_";
  auto rockOf = [&]() { return std::string(rockName) + char('0' + int(u(rng) * 15) % (jungle ? 3 : 5)); };
  std::vector<Scenery::Fall> made;
  for (const Terrain::FallPlan& plan : t.fallPlans) {
    const bool river = plan.half > 0;
    const std::vector<Vector3>& path = plan.path;
    const Vector3 dir0 = plan.dir;
    const Vector3 across{-dir0.z, 0, dir0.x};
    const float yaw = alongYaw(across);
    float poolY = -FLT_MAX;
    t.channelAt(plan.foot.x, plan.foot.z, &poolY);
    const float half0 = river ? plan.half : 1.2f + 1.0f * u(rng);  // half the water's width at the top
    auto halfAt = [&](size_t i) { return half0 * (1.0f + (river ? 0.35f : 0.6f) * float(i) / float(path.size())); };
    // The water's surface over the ground at a point (clear of its bumps;
    // never under the pool's).
    auto ground = [&](Vector3 v) {
      // (On the drawn triangles: the grid's guess is metres out on ground this steep.)
      float y = t.surfaceAt(v.x, v.z);
      for (float d : {-0.4f, 0.4f}) y = std::max({y, t.surfaceAt(v.x + d, v.z), t.surfaceAt(v.x, v.z + d)});
      return std::max(y, poolY + 0.05f);
    };
    // Not one sheet: a few strands of different widths side by side
    // across the chute, each wandering a little as it comes down, some
    // standing a little proud of the others (so they overlap in depth),
    // with gaps of wet rock between.
    struct Strand {
      float at, half, lift, phase;
    };
    std::vector<Strand> strandSet;
    {
      // (Each in its own slot across the chute, narrower than the slot,
      // so there's always rock between: one or two main ones, the rest
      // thin threads.)
      const int count = (river ? 6 : 3) + int(u(rng) * 2.99f);  // (a river's: more of them, not wider)
      const float slot = 1.8f / float(count);
      for (int k = 0; k < count; k++) {
        const bool main = k == count / 2 || u(rng) < (river ? 0.6f : 0.25f);
        // (A river's fill their slots and lap over one another, each its own
        // width: from down the valley, even gaps between them read as stripes.)
        const float w = slot * (river ? (main ? 0.5f + 0.4f * u(rng) : 0.2f + 0.2f * u(rng)) : main ? 0.3f + 0.1f * u(rng) : 0.12f + 0.12f * u(rng));
        float at = -0.9f + slot * (float(k) + 0.5f) + (river ? 0.35f * slot : slot * 0.5f - w) * (u(rng) - 0.5f) * 2.0f;
        strandSet.push_back({at, w, 0.05f + (river ? 0.45f : 0.15f) * u(rng), u(rng) * 6.28f});
      }
    }
    std::vector<std::vector<Vector3>> strands(strandSet.size());
    size_t rowN = 0;
    auto row = [&](Vector3 c0, float half, float lift, float fixedY) {
      for (size_t k = 0; k < strandSet.size(); k++) {
        const Strand& st = strandSet[k];
        const float wander = 0.05f * std::sin(float(rowN) * 0.55f + st.phase);
        const float mid = (st.at + wander) * half, sh = st.half * half * (0.85f + 0.3f * u(rng));
        for (float o : {-1.0f, -0.4f, 0.4f, 1.0f}) {
          Vector3 v = Vector3Add(c0, Vector3Scale(across, mid + o * sh));
          v.y = std::isnan(fixedY) ? ground(v) + lift + st.lift : fixedY + st.lift * 0.5f;
          strands[k].push_back(v);
        }
      }
      rowN++;
    };
    // Down the path: every few metres of drop, a ledge of rock across
    // the chute standing proud of the slope; the water runs out over
    // its lip and drops off it. It ends where it falls into the pool.
    float sinceLedge = 0, nextLedge = 6.0f + 5.0f * u(rng);
    std::vector<Vector3> lips;  // where a curtain lands, for its spray
    if (river) riverFall(t, plan, poolY, [&](float out, float y, float half, const std::function<float(float)>& face) {
      // A level of the face: every strand's points across it, each clear of the rock there.
      for (size_t k = 0; k < strandSet.size(); k++)
        for (float o : {-1.0f, -0.4f, 0.4f, 1.0f}) {
          const float side = strandSet[k].at * half + o * strandSet[k].half * half * (1.0f + 0.15f * std::sin(y * 0.4f + 2 * strandSet[k].phase));
          Vector3 v = Vector3Add(plan.foot, Vector3Add(Vector3Scale(across, side), Vector3Scale(dir0, std::max(out, face(side) + strandSet[k].lift))));
          // (Falling, it never goes back in.)
          if (strands[k].size() >= 4) {
            const Vector3 up = strands[k][strands[k].size() - 4];
            const float back = Vector3DotProduct(Vector3Subtract(up, v), dir0);
            if (back > 0) v = Vector3Add(v, Vector3Scale(dir0, back));
          }
          v.y = y + strandSet[k].lift * 0.3f;
          strands[k].push_back(v);
        }
    });
    for (size_t i = 0; i < path.size() && !river; i++) {
      Vector3 c0 = path[i];
      if (Vector3Distance({c0.x, 0, c0.z}, {plan.foot.x, 0, plan.foot.z}) < plan.poolR * 0.75f && i > 0) {
        // (Into the pool: the last of it plunges in, white, at the water.)
        row(c0, halfAt(i), 0.0f, poolY + 0.06f);
        break;
      }
      if (i) sinceLedge += path[i - 1].y - path[i].y;
      const bool ledge = i > 0 && i + 3 < path.size() && sinceLedge >= nextLedge;
      if (!ledge) {
        row(c0, halfAt(i), 0.1f, NAN);  // (close over the rock: it pours down it, not down a slide)
        continue;
      }
      sinceLedge = 0, nextLedge = 6.0f + 6.0f * u(rng);
      // How far its lip stands out of the slope: no higher than the
      // water coming down to it, so it's a step, not a dam.
      const float stand = std::min(1.1f + 0.9f * u(rng), path[i - 1].y - path[i].y + 0.15f);
      const float topY = t.surfaceAt(c0.x, c0.z) + stand;
      const float half = halfAt(i);
      // The ledge: a rock stretched across, wider than the water, sunk into the slope.
      std::string name = rockOf();
      float size = std::max(partSize(name), 0.1f);
      float sx = (2 * half + 1.6f) / size, sy = (stand + 0.8f) / size, sz = 2.2f / size;
      // (Set back up the slope, so its face stands behind the lip and
      // the curtain falls clear of the rock, not through it.)
      Vector3 at = Vector3Subtract(c0, Vector3Scale(dir0, 0.55f));
      at.y = t.surfaceAt(c0.x, c0.z) - 0.8f;
      Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(sx, sy, sz), MatrixRotateY(yaw + (u(rng) - 0.5f) * 0.2f)),
                                MatrixTranslate(at.x, at.y, at.z));
      putRockAsIs(soup, name, m, at);
      // Over its top to the lip, then straight down off it to the slope below.
      row({c0.x, topY, c0.z}, half, 0.0f, topY + 0.2f);
      Vector3 lip = Vector3Add(c0, Vector3Scale(dir0, 0.9f));
      row(lip, half, 0.0f, topY + 0.05f);
      Vector3 land = Vector3Add(c0, Vector3Scale(dir0, 1.4f));
      land.y = ground(land);
      row(land, half * 1.08f, 0.0f, land.y + 0.3f);
      lips.push_back(land);
    }
    // Boulders along both sides of the chute, sunk in, mossy where it's wet.
    for (size_t i = 1; i + 1 < path.size(); i += river ? 1 : 2) {
      if (Vector3Distance({path[i].x, 0, path[i].z}, {plan.foot.x, 0, plan.foot.z}) < plan.poolR + 0.5f) break;
      for (float sd : {-1.0f, 1.0f}) {
        if (u(rng) < 0.25f) continue;
        std::string name = rockOf();
        float want = 0.7f + 0.9f * u(rng);
        float k = want / std::max(partSize(name), 0.1f);
        Vector3 b = Vector3Add(path[i], Vector3Scale(across, sd * (halfAt(i) + 0.3f + 0.4f * u(rng))));
        b.y = lowGround(t, b, 0.45f * want) - (0.35f) * want;
        putRockAsIs(soup, name, place(b, u(rng) * 6.283f, k), b);
      }
    }
    // Boulders round the pool's rim, big at the back under the fall,
    // leaving the gap the brook goes out by.
    for (int k = 0; k < 11; k++) {
      const float ang = float(k) / 11 * 6.2832f + 0.25f * (u(rng) - 0.5f);
      const Vector3 out{std::cos(ang), 0, std::sin(ang)};
      const float toward = Vector3DotProduct(out, dir0);  // 1: the outlet side
      if (toward > 0.55f || u(rng) < 0.2f) continue;
      std::string name = rockOf();
      const float want = (0.6f + 0.7f * u(rng)) * (1.2f - 0.4f * toward);
      const float kk = want / std::max(partSize(name), 0.1f);
      Vector3 b = Vector3Add(plan.foot, Vector3Scale(out, plan.poolR + 0.15f + 0.35f * u(rng)));
      b.y = std::max(lowGround(t, b, 0.45f * want), poolY) - 0.4f * want;
      putRockAsIs(soup, name, place(b, u(rng) * 6.283f, kk), b);
    }
    // Under the road through a culvert, its mouth in a stone head each side.
    if (plan.culvert) {
      const RoadPoint rr = road.at(plan.roadS);
      for (float sd : {plan.side, -plan.side}) {
        Vector3 m0 = Vector3Add(rr.pos, Vector3Scale(rr.right, sd * (hw + (c.bike == Bike::Mtb ? 1.0f : 1.5f))));
        float wy = -FLT_MAX;
        t.channelAt(m0.x, m0.z, &wy);
        m0.y = wy > -FLT_MAX ? wy - 0.25f : t.surfaceAt(m0.x, m0.z) + 0.1f;
        culvertHead(m0, Vector3Scale(rr.right, sd), rr.pos.y, B, soup);
      }
    }
    Scenery::Fall f{path.front(), {plan.foot.x, poolY, plan.foot.z}, std::move(strands), std::move(lips), dir0, plan.streams};
    made.push_back(std::move(f));
  }
  (void)c;
  return made;
}

// How high a rock stands for its largest dimension, and where its foot is (its own space, metres).
struct RockTall {
  float lo, hi;
};
RockTall rockTall(const std::string& name) {
  static thread_local std::map<std::string, RockTall> kept;
  auto it = kept.find(name);
  if (it != kept.end()) return it->second;
  RockTall r{1e9f, -1e9f};
  for (const Vector3& p : part(name).pos) r.lo = std::min(r.lo, p.y), r.hi = std::max(r.hi, p.y);
  return kept[name] = r;
}

// The stones a stream breaks on (stream_sim.h). channelStones' own nearly
// all lie drowned: the scanned rocks are flat, and sunk in the bed only 1
// in 30 reached the surface, so the water had nothing to run round. These
// are set by where their tops come, a few centimetres to a foot out of the
// water, and gathered as a stream gathers them: in riffles five to seven
// widths apart, with a slack pool between that has only the odd one.
// The channels, the wide rivers' after the rest. (Each stone is a throw of
// the same dice: so the streams' lie as they would without a river.)
std::vector<const Terrain::Channel*> riversLast(const Terrain& t) {
  std::vector<const Terrain::Channel*> all;
  for (const bool river : {false, true})
    for (const Terrain::Channel& ch : t.channels())
      if (ch.river == river) all.push_back(&ch);
  return all;
}

void riffleStones(const Road& road, const Terrain& t, bool jungle, TiledSoup& soup, uint32_t seed) {
  std::mt19937 rng(seed + 977);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  for (const Terrain::Channel* c : riversLast(t)) {
    const Terrain::Channel& ch = *c;
    const size_t n = ch.pts.size();
    float next = 2 + 6 * u(rng), along = 0, long_ = 3;  // the next riffle's middle, and its length
    std::vector<Vector2> last;  // the ones just set: where along, and how wide (they never dam it)
    for (size_t i = 1; i + 1 < n; i++) {
      const float step = std::hypot(ch.pts[i].x - ch.pts[i - 1].x, ch.pts[i].z - ch.pts[i - 1].z), H = ch.half[i];
      along += step;
      if (along > next + long_) next = along + 2 * H * (5 + 2 * u(rng)) - long_, long_ = 2 * H * (0.8f + 0.9f * u(rng));
      if (ch.group[i] > 0 || H < 0.3f) continue;
      const float off = t.roadDistAt(ch.pts[i].x, ch.pts[i].z);
      if (off > 45) continue;
      const Vector3 d = Vector3Normalize({ch.pts[i + 1].x - ch.pts[i - 1].x, 0, ch.pts[i + 1].z - ch.pts[i - 1].z}), side{-d.z, 0, d.x};
      const float in = 1 - smoothstep(0.5f, 1.0f, std::fabs(along - next) / std::max(long_, 0.5f));
      // Stones along this bit. (A river's lie where its rapids are,
      // landform.cpp shapeRiver: big ones, with water between them.)
      const float fast = ch.rapid.empty() ? 0.0f : ch.rapid[i];
      float want = ch.river ? step * H * (0.02f + 0.36f * fast) : step * H * (0.3f + 2.4f * in);
      for (; want > 0; want -= 1) {
        if (u(rng) > want) continue;
        // (A few places tried for each: where the bed falls away steeply, even a big one would sit too low.)
        for (int go = 0; go < 6; go++) {
          const float across = (2 * u(rng) - 1) * 0.95f, a = u(rng);
          const Vector3 b0 = Vector3Add(ch.pts[i], Vector3Add(Vector3Scale(side, across * H), Vector3Scale(d, (a - 0.5f) * step)));
          // (Clear of the trail, but for a bridge well over the water.)
          const float rd = t.roadDistAt(b0.x, b0.z), s = t.roadSAt(b0.x, b0.z);
          if (rd < hw + 1.3f && road.at(s).pos.y - b0.y < 2.5f) continue;
          const std::string name = std::string(jungle ? "mossrock_" : "rock_") + char('0' + int(u(rng) * 15) % (jungle ? 3 : 5));
          const RockTall r = rockTall(name);
          const float size = std::max(partSize(name), 0.1f), tall = std::max(r.hi - r.lo, 0.05f) / size;
          const float r0 = u(rng), out = ch.river ? 0.08f + 0.75f * r0 * r0 : 0.07f + 0.3f * r0 * r0;  // its top over the water
          // (Its foot all on the bed, none of it hanging, and as wide as it takes to stand that far out from there.)
          const float yaw = u(rng) * 6.283f, most = std::min(ch.river ? 3.0f : 1.4f, 0.75f * H + 0.2f);
          float wide = std::min((std::max(0.0f, b0.y - lowGround(t, b0, 0.1f)) + out + 0.05f) / tall * (1 + 0.3f * u(rng)), most), top = 0;
          for (int k = 0; k < 5; k++) {
            const Matrix m = place({b0.x, b0.y, b0.z}, yaw, wide / size);
            float hang = -1e9f;
            for (const Vector3& f : partBase(name)) {
              const Vector3 w = Vector3Transform(f, m);
              hang = std::max(hang, w.y - t.surfaceAt(w.x, w.z));
            }
            top = std::min(b0.y + out, b0.y + r.hi * wide / size - hang);
            if (top > b0.y + 0.7f * out || wide >= most) break;
            wide = std::min(wide * 1.25f, most);
          }
          if (wide < 0.18f || (go < 5 && top < b0.y + 0.05f)) continue;
          float dam = wide;
          for (const Vector2& l : last)
            if (along - l.x < 1.1f) dam += l.y;
          if (dam > 1.35f * H) continue;
          last.push_back({along, wide});
          const float k = wide / size;
          // (One too small to reach that high stands on the bed, awash.)
          Vector3 b = b0;
          b.y = top - r.hi * k;
          putRockAsIs(soup, name, place(b, yaw, k), b);
          break;
        }
      }
    }
  }
}

// Every stream's channel strewn the way water leaves one: cobbles and
// stones along the water's edge and at the foot of its banks, gathered
// thicker on the inside of each bend; boulders out in the water, the
// bigger ones standing up out of it with the water breaking round them
// (water_ps's foam round anything shallow); none on the road or its verge.
void channelStones(const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, uint32_t seed) {
  std::mt19937 rng(seed + 641);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  // (Only the rainforest's are the old mossrock_ models: elsewhere the scanned rock_ boulders,
  // mossed by the shader. Flat lime-green facets read as gems beside the trail.)
  const bool jungle = B.id == BiomeId::Rainforest;
  const char* rockName = jungle ? "mossrock_" : "rock_";
  auto rockOf = [&]() { return std::string(rockName) + char('0' + int(u(rng) * 15) % (jungle ? 3 : 5)); };
  for (const Terrain::Channel* c : riversLast(t)) {
    const Terrain::Channel& ch = *c;
    const size_t n = ch.pts.size();
    for (size_t i = 1; i + 1 < n; i++) {
      if (ch.group[i] > 0) continue;  // (a fall's pool has its own boulders)
      // (Only where a rider could see them: far off, the stones are
      // under a pixel, and the stage's vertices are better spent nearer.)
      const float off = t.roadDistAt(ch.pts[i].x, ch.pts[i].z);
      if (off > 70.0f) continue;
      const float most = off < 35.0f ? 1.0f : 0.5f;
      Vector3 d = Vector3Normalize({ch.pts[i + 1].x - ch.pts[i - 1].x, 0, ch.pts[i + 1].z - ch.pts[i - 1].z});
      Vector3 sideV{-d.z, 0, d.x};
      // Which way it bends here: the inside of a bend gathers stones.
      float bend = 0;
      if (i >= 3 && i + 3 < n) {
        Vector3 d0 = Vector3Normalize({ch.pts[i].x - ch.pts[i - 3].x, 0, ch.pts[i].z - ch.pts[i - 3].z});
        Vector3 d1 = Vector3Normalize({ch.pts[i + 3].x - ch.pts[i].x, 0, ch.pts[i + 3].z - ch.pts[i].z});
        bend = d0.x * d1.z - d0.z * d1.x;  // >0: turning toward +side
      }
      const float H = ch.half[i];
      for (float sd : {-1.0f, 1.0f}) {
        const float inside = std::clamp(bend * sd * 12.0f, 0.0f, 1.0f);
        // Cobbles at the water's edge.
        if (u(rng) < (0.35f + 0.5f * inside) * most) {
          Vector3 b = Vector3Add(ch.pts[i], Vector3Scale(sideV, sd * (H * (0.75f + 0.45f * u(rng)))));
          b = Vector3Add(b, Vector3Scale(d, (u(rng) - 0.5f) * 0.8f));
          if (t.roadDistAt(b.x, b.z) >= hw + 1.2f) {
            std::string name = rockOf();
            float want = 0.2f + 0.35f * u(rng);
            float k = want / std::max(partSize(name), 0.1f);
            b.y = lowGround(t, b, 0.45f * want) - (0.3f) * want;
            putRockAsIs(soup, name, place(b, u(rng) * 6.283f, k), b);
          }
        }
        // Stones fallen from the bank, at its foot.
        if (u(rng) < 0.15f * most) {
          Vector3 b = Vector3Add(ch.pts[i], Vector3Scale(sideV, sd * (H + 0.2f + 0.5f * ch.bank[i] * u(rng))));
          if (t.roadDistAt(b.x, b.z) >= hw + 1.2f) {
            std::string name = rockOf();
            float want = 0.35f + 0.5f * u(rng);
            float k = want / std::max(partSize(name), 0.1f);
            b.y = lowGround(t, b, 0.45f * want) - (0.35f) * want;
            putRockAsIs(soup, name, place(b, u(rng) * 6.283f, k), b);
          }
        }
      }
      // Out in the water: small stones under it, now and then a boulder
      // standing up out of it.
      if (u(rng) < 0.45f * most) {
        const bool big = u(rng) < 0.35f;
        Vector3 b = Vector3Add(ch.pts[i], Vector3Scale(sideV, (u(rng) - 0.5f) * 1.3f * H));
        if (t.roadDistAt(b.x, b.z) >= hw + 1.2f) {
          std::string name = rockOf();
          float want = big ? 0.6f + 0.6f * u(rng) : 0.25f + 0.3f * u(rng);
          float k = want / std::max(partSize(name), 0.1f);
          b.y = lowGround(t, b, 0.45f * want) - (big ? 0.25f : 0.35f) * want;
          putRockAsIs(soup, name, place(b, u(rng) * 6.283f, k), b);
        }
      }
    }
  }
  if (gStreams) riffleStones(road, t, jungle, soup, seed);
}

// One section of boardwalk at s, laid as they're built: along the trail's slope, level across it, and just high enough
// that the trail's crown and its stones lie under the boards. (Straight on the trail's line they were half buried.)
// The wheels run on them: their tops go into rideOver, run by run.
void layBoards(TiledSoup& soup, const std::string& name, const Course& c, const Terrain& t, const Road& road, float s, float lap,
               std::vector<Road::Over>& rideOver) {
  constexpr float kHalfLong = 1, kHalfWide = 0.43f, kSlat = 0.02f, kTop = 0.063f;  // (the slats' underside and top, above the section's origin)
  const RoadPoint rp = road.at(s);
  const Vector3 f = Vector3Normalize({rp.forward.x, 0, rp.forward.z}), r{-f.z, 0, f.x};
  float h[5][3];
  for (int i = 0; i < 5; i++)
    for (int j = 0; j < 3; j++) {
      const float a = (float(i) - 2) * 0.5f * kHalfLong, w = (float(j) - 1) * kHalfWide;
      const float x = rp.pos.x + f.x * a + r.x * w, z = rp.pos.z + f.z * a + r.z * w;
      // (The trail as it is drawn, stones and all, or the ground beside it.)
      h[i][j] = std::max(t.surfaceAt(x, z), t.heightAt(x, z) + kTrailFlush + trailRough(c, s + a, &t.form));
    }
  auto top = [&](int i) { return std::max({h[i][0], h[i][1], h[i][2]}); };
  const float slope = (top(4) - top(0)) / (2 * kHalfLong);
  float y = -1e9f;
  for (int i = 0; i < 5; i++) y = std::max(y, top(i) - slope * (float(i) - 2) * 0.5f * kHalfLong);
  y += lap - kSlat;
  const float pitch = std::atan(slope), yaw = alongYaw(f);
  {
    // The riding line over this section, joined to the one before it if they touch.
    constexpr float kStep = 0.1f;
    const float from = s - kHalfLong;
    const bool on = !rideOver.empty() && from - (rideOver.back().from + kStep * float(rideOver.back().y.size() - 1)) < 0.15f;
    if (!on) rideOver.push_back({from - 0.2f, kStep, {0, 0}});
    Road::Over& v = rideOver.back();
    for (int i = int(v.y.size()); v.from + kStep * float(i) <= s + kHalfLong + 0.01f; i++) {
      const float at = v.from + kStep * float(i);
      const RoadPoint q = road.at(at);
      v.y.push_back(std::max(0.0f, y + kTop + slope * (at - s) - q.pos.y - trailRough(c, at, &t.form)));
    }
  }
  // (MatrixRotate about r by +pitch lifts the end ahead.)
  Matrix m = MatrixMultiply(MatrixMultiply(MatrixRotateY(yaw), MatrixRotate(r, pitch)), MatrixTranslate(rp.pos.x, y, rp.pos.z));
  if (!gHouseLayer || !hasPart(name + "_mid")) {
    putModel(soup, name, m, rp.pos);
    return;
  }
  if (gPlaced) (*gPlaced)[name]++;
  noteThing(name, m);
  DetailPiece pc;
  pc.kind = gHouseLayer->kind(name, false, true, 0, kPropNear, kPropLite);
  pc.at = {rp.pos.x, y, rp.pos.z};
  pc.yaw = yaw, pc.tiltAxis = r, pc.tilt = pitch, pc.reach = 1e5f, pc.whole = true;
  gHouseLayer->add(pc);
  soup.farAt(rp.pos).append(partFar(name, false), m, 1, false, 0);
}

// Trail-centre furniture: a trailhead board, waymarkers in the trail's
// grade colour, rocks along the edges, boardwalk over wet ground.
void trailFurniture(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, uint32_t seed,
                    const std::vector<Boards>& planks, std::vector<float>& boards, std::vector<Road::Over>& rideOver) {
  std::mt19937 rng(seed + 313);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  auto put = [&](const std::string& name, Matrix m, Vector3 p) { putModel(soup, name, m, p); };
  auto beside = [&](float s, float side, float off) {
    RoadPoint rp = road.at(s);
    return Vector3Add(rp.pos, Vector3Scale(rp.right, side * off));
  };
  // (In an invented place, where its trails start, not at every junction.)
  if (!c.place || c.plan.start) {
    Vector3 p = beside(12, -1, hw + 3);
    if (t.inside(p.x, p.z, 3)) {
      p.y = t.heightAt(p.x, p.z);
      put("trailhead", place(p, alongYaw(road.at(12).right) + PI), p);
    }
  }
  if (B.cliffs) {
    // A national trail, not a trail centre: no grade posts, but now and
    // then a waymark, a short squared oak post with the acorn plaque on
    // its face and the trail's arrow, set back in the verge.
    const Color oak = mix3(hex(0x8a7356), B.verge, 0.12f), plaque = hex(0x2c3a2e), arrow = hex(0xd9b23a);
    for (float s = 140 + 120 * u(rng); s < c.length - 40; s += 420 + 260 * u(rng)) {
      if (t.form.bridgeAt(s, 6) || obstacleAt(c, s, 15)) continue;
      const Stretch* st = t.form.at(s);
      if (st && st->kind == Setting::Village) continue;
      const RoadPoint rp = road.at(s);
      // On the landward side (the sea side is the drop).
      float at, q;
      t.coast.locate(rp.pos.x, rp.pos.z, &at, &q);
      const Vector3 o = t.coast.out[std::min(size_t(at), t.coast.out.size() - 1)];
      const float side = rp.right.x * o.x + rp.right.z * o.z > 0 ? -1.0f : 1.0f;
      Vector3 foot = beside(s, side, hw + 0.4f);
      if (!t.inside(foot.x, foot.z, 2)) continue;
      foot.y = t.surfaceAt(foot.x, foot.z) - 0.15f;
      // Square to the trail, a touch askew (posts get knocked).
      const float yaw = alongYaw(rp.forward) + 0.15f * (u(rng) - 0.5f);
      const Vector3 f{std::sin(yaw), 0, std::cos(yaw)}, r{f.z, 0, -f.x}, up{0, 1, 0};
      Soup sp;
      auto box = [&](Vector3 cc, Vector3 ax, Vector3 ay, Vector3 az, Color k) {  // centre, half-extent axes
        Vector3 v[8];
        for (int i = 0; i < 8; i++)
          v[i] = Vector3Add(cc, Vector3Add(Vector3Scale(ax, i & 1 ? 1.0f : -1.0f),
                                           Vector3Add(Vector3Scale(ay, i & 2 ? 1.0f : -1.0f), Vector3Scale(az, i & 4 ? 1.0f : -1.0f))));
        const int qd[5][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {1, 5, 7, 3}};
        for (const auto& k4 : qd) sp.quad(v[k4[0]], v[k4[1]], v[k4[2]], v[k4[3]], k);
        sp.quad(v[0], v[2], v[6], v[4], k);
      };
      const float h = 1.0f + 0.15f * u(rng);
      box(Vector3Add(foot, {0, h / 2, 0}), Vector3Scale(f, 0.065f), Vector3Scale(up, h / 2), Vector3Scale(r, 0.065f), oak);
      // Its top bevelled to shed the rain.
      Vector3 tp = Vector3Add(foot, {0, h, 0});
      Vector3 c0 = Vector3Add(tp, Vector3Add(Vector3Scale(f, 0.065f), Vector3Scale(r, 0.065f)));
      Vector3 c1 = Vector3Add(tp, Vector3Add(Vector3Scale(f, -0.065f), Vector3Scale(r, 0.065f)));
      Vector3 c2 = Vector3Add(tp, Vector3Add(Vector3Scale(f, -0.065f), Vector3Scale(r, -0.065f)));
      Vector3 c3 = Vector3Add(tp, Vector3Add(Vector3Scale(f, 0.065f), Vector3Scale(r, -0.065f)));
      Vector3 apex = Vector3Add(tp, {0, 0.05f, 0});
      const Color capk = shade(oak, 1.08f);
      sp.tri(c0, c1, apex, capk), sp.tri(c1, c2, apex, capk), sp.tri(c2, c3, apex, capk), sp.tri(c3, c0, apex, capk);
      // The plaque on each face along the trail (toward the rider coming
      // either way), the arrow under it.
      for (float e : {-1.0f, 1.0f}) {
        Vector3 pc = Vector3Add(Vector3Add(foot, {0, h - 0.15f, 0}), Vector3Scale(f, 0.07f * e));
        box(pc, Vector3Scale(f, 0.008f), Vector3Scale(up, 0.06f), Vector3Scale(r, 0.05f), plaque);
        box(Vector3Add(pc, {0, -0.15f, 0}), Vector3Scale(f, 0.008f), Vector3Scale(up, 0.012f), Vector3Scale(r, 0.05f), arrow);
      }
      putBoth(soup, foot, sp);
    }
  }
  // Waymark posts stand where a rider would wonder which way: as the trail
  // leaves the start, where it meets a village's lane and where it leaves it
  // again, at a river's crossing, going into the sharpest bends; and one
  // now and then on a long stretch with none, to say you're still on it.
  // (Not in Lapland: its winter route has its own blue poles, biomeExtras.)
  if (!B.cliffs && B.id != BiomeId::Winter) {
    struct Post {
      float s, side;
    };
    std::vector<Post> posts;
    auto post = [&](float s, float side, float apart) {
      if (s < 20 || s > c.length - 20 || t.form.bridgeAt(s, 3) || obstacleAt(c, s, 3)) return;
      for (const Post& q : posts)
        if (std::fabs(q.s - s) < apart) return;
      posts.push_back({s, side});
    };
    post(32, 1, 0);
    for (const Stretch& st : t.form.stretches)
      if (st.kind == Setting::Village) {
        float l0, l1;
        villageLane(st, &l0, &l1);
        post(l0 - 6, 1, 20), post(l1 + 6, 1, 20);
      }
    for (const Bridge& b : t.form.bridges) post(b.from - 9, 1, 60);
    // (A bend's post stands on its outside, at the way in, where it's looked for.)
    for (float s = 40; s < c.length - 40; s += 2) {
      const RoadPoint rp = road.at(s + 10);
      if (rp.hairpin > 0.4f && rp.outside != 0 && road.at(s + 8).hairpin <= 0.4f) post(s, float(rp.outside), 90);
    }
    for (float s = 60; s < c.length - 60; s += 20) post(s, 1, 420);
    for (const Post& q : posts) {
      // (Never in a drop, a deck or the like, nor on a berm or a jump's earth: back along the way, then out past it.)
      float at = q.s, out = hw + 0.7f;
      while (obstacleAt(c, at, 2) && at > q.s - 24 && at > 8) at -= 2;
      if (obstacleAt(c, at, 2)) continue;
      Vector3 p = beside(at, q.side, out);
      for (; out < hw + 4 && t.inside(p.x, p.z, 2) && (t.earthAt(p.x, p.z) > 0.02f || (c.surveyed() && gLine.onLane(p.x, p.z, 0.1f))); out += 0.4f) p = beside(at, q.side, out);
      if (!t.inside(p.x, p.z, 2)) continue;
      p.y = std::min(t.heightAt(p.x, p.z), road.at(at).pos.y);
      put("trailpost_" + std::to_string(trailGrade(c, at, 400)), place(p, faceYaw(Vector3Negate(road.at(at).right))), p);
    }
  }
  // Rocks along the trail's edges.
  for (float s = road.first() + 2; s < road.last() - 2 && !B.snowy && !B.dunes; s += 5) {  // (under the snow, none; in the dunes' sand there's no stone)
    if (u(rng) > 0.35f) continue;
    float side = u(rng) < 0.5f ? -1.0f : 1.0f;
    Vector3 p = beside(s, side, 0.55f + 0.9f * u(rng));
    if (!t.inside(p.x, p.z, 2) || t.form.bridgeAt(s, 2)) continue;
    p.y = t.heightAt(p.x, p.z) - 0.05f;
    put(B.rocks.pick(u(rng)), place(p, u(rng) * 6.283f, 0.18f + 0.22f * u(rng)), p);
  }
  for (const Boards& w : planks) {
    const float s = w.s;
    // Three sections (0.86 m wide: plenty for singletrack), newer and older boards in runs of a few.
    const std::string name = "boardwalk_" + std::to_string(int(hash01(int(s / 8), 5, seed + 77) * 3) % 3);
    layBoards(soup, name, c, t, road, s, w.lap, rideOver);
    boards.push_back(s);
    // Sedge and rushes in the wet either side.
    if (w.bog && w.lap == 0)
      for (float side : {-1.0f, 1.0f})
        if (u(rng) < 0.55f) {
          Vector3 q = beside(s + 2 * u(rng), side, 0.95f + 1.8f * u(rng));
          if (!t.inside(q.x, q.z, 2)) continue;
          q.y = t.surfaceAt(q.x, q.z) - 0.04f;
          putModel(soup, "sedge_" + std::to_string(int(2 * u(rng)) % 2), place(q, 6.283f * u(rng), 0.7f + 0.4f * u(rng)), q, 0.9f, true);
        }
  }
  // (Off the boards' ends, back onto the trail.)
  for (Road::Over& v : rideOver) v.y.push_back(0);
}

// One of the trail's earthworks (trail_earth.h) as it is drawn: a patch of
// the land's own look, every vertex the land as it is drawn there and lit
// by the land's normal, raised by the earthwork's height over it. The
// trail's wear runs on over it per pixel exactly as on the ribbon (the
// same offsets, the same places), spreading out up a berm's face and over
// a jump, where riders use the width; its rim is just under the land, so
// where it ends nothing shows.
void putEarth(const Road& road, const Terrain& t, const Biome& B, const EarthWork& w, TiledSoup& soup) {
  const float run = w.berm ? 0.5f : 2.0f;  // metres of land beyond each end
  const float len = w.to - w.from;
  // The rows: a third of a metre apart (a berm's half), closer at a lip.
  std::vector<float> xs;
  {
    const float every = w.berm ? 0.5f : 0.34f;
    const int n = std::max(4, int((len + 2 * run) / every));
    for (int i = 0; i <= n; i++) xs.push_back(-run + (len + 2 * run) * float(i) / float(n));
    if (!w.berm && (w.o.kind == ObstacleKind::Drop || w.o.kind == ObstacleKind::RockSteps)) {
      const auto& l = featureProfile(w.o.kind, w.o.variant);
      for (size_t i = 0; i + 1 < l.size(); i++)
        if (std::fabs(l[i + 1] - l[i]) > 0.1f)
          for (float d : {0.0f, 1.0f}) xs.push_back((float(i) + d) * kFeatureStep);
      std::sort(xs.begin(), xs.end());
      xs.erase(std::unique(xs.begin(), xs.end(), [](float a, float b) { return b - a < 0.05f; }), xs.end());
    }
  }
  const int rows = int(xs.size()) - 1;
  // Across: a berm's bowl, crest and back; a hump denser in the middle.
  std::vector<float> zs;
  if (w.berm) {
    const float back = std::max(w.reachL, w.reachR);
    for (float z : {-kBermIn - 0.5f, -kBermIn, -0.55f, -0.2f, 0.15f, 0.5f, 0.85f, 1.15f, kBermCrest, kBermCrest + 0.3f}) zs.push_back(z);
    for (float f : {0.35f, 0.7f, 1.0f}) zs.push_back(kBermCrest + 0.3f + (back + 0.3f - kBermCrest - 0.3f) * f);
    if (w.side < 0) {
      std::reverse(zs.begin(), zs.end());
      for (float& z : zs) z = -z;
    }
  } else {
    for (float u : {-1.0f, -0.82f, -0.64f, -0.48f, -0.34f, -0.22f, -0.1f, 0.0f, 0.1f, 0.22f, 0.34f, 0.48f, 0.64f, 0.82f, 1.0f}) zs.push_back(u * (w.reachR + 0.25f));
  }
  const int cols = int(zs.size());
  struct V {
    Vector3 p, n;
    float off, lift;      // the wear's offset; how far over the land
    Vector3 fwd, right;   // the trail's frame here
    Color col;
    uint8_t m;
    uint16_t bw;
  };
  std::vector<V> g(size_t(rows + 1) * size_t(cols));
  for (int r = 0; r <= rows; r++) {
    const float x = xs[size_t(r)];
    const RoadPoint rp = road.at(w.from + x);
    // How broadly it's ridden here: 0 at its ends, where the wear is the ribbon's.
    const float mid = smoothstep(0.0f, 2.5f, std::min(x, len - x));
    for (int k = 0; k < cols; k++) {
      const float z = zs[size_t(k)];
      const Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, z));
      const bool rim = k == 0 || k == cols - 1 || r == 0 || r == rows;
      const float h = rim ? 0.0f : TrailEarth::heightOf(w, x, z);
      // (On the land, a little over it where the hump is; under it at the rim
      // and wherever there's nothing of it, so only the hump itself shows.)
      const float over = rim ? -0.05f : -0.05f + 0.085f * smoothstep(0.0f, 0.03f, h);
      V& v = g[size_t(r) * size_t(cols) + size_t(k)];
      v.p = {q.x, t.landAt(q.x, q.z) + over + h, q.z};
      v.lift = over + h, v.fwd = rp.forward, v.right = rp.right;
      float wide = 1;
      if (w.berm) wide = z * float(w.side) > 0 ? 1 - 0.55f * mid * std::min(1.0f, w.height / 0.6f) : 1.0f;
      else if (w.o.kind != ObstacleKind::Rollers) wide = 1 - 0.45f * mid;
      v.off = z * wide;
      const Terrain::LandLook L = t.landLookAt(v.p.x, v.p.z);
      v.n = L.n, v.col = L.col;
      // (The land's own colour and materials all over: any soil share in
      // the materials turned off the land's patches (scanned-ground) inside
      // it, and the heave showed as a greener oval with a crisp edge on the
      // Xbox, 26bb7bd. Its bare earth is the trail's wear running over it.)
      v.m = L.m0 && !isPlantMaterial(L.m0) ? L.m0 : mat(groundMaterial(B.id));
      v.bw = L.m1 && !isPlantMaterial(L.m1) && L.w1 > 0.004f ? uint16_t(L.m1 | (uint16_t(std::lround(L.w1 * 255)) << 8)) : uint16_t(0);
      if (!w.berm && w.o.kind == ObstacleKind::Slab) {
        // Bare bedrock standing out of the ground, the soil lapping its
        // edges. (No worn line across it: tyres leave no rut in rock.)
        const float bare = smoothstep(0.05f, 0.16f, h + 0.05f * noise2(x * 1.7f, z * 1.7f, w.seed));
        const float fine = 0.5f + 0.5f * noise2(x * 0.9f, z * 0.9f + 3.5f, w.seed);
        v.col = mix3(L.col, mix3(B.rockA, B.rockB, fine), bare);
        if (bare > 0.4f) v.m = mat(Material::Rock), v.bw = 0;
        v.off += 6 * bare;
      }
    }
  }
  auto at = [&](int r, int k) -> V& { return g[size_t(std::clamp(r, 0, rows)) * size_t(cols) + size_t(std::clamp(k, 0, cols - 1))]; };
  // The land's own normal there (as it is lit: smooth, not its facets),
  // tilted by the heave's own slope over it.
  std::vector<Vector3> ns(g.size());
  for (int r = 0; r <= rows; r++)
    for (int k = 0; k < cols; k++) {
      const V &v = at(r, k), &r0 = at(r - 1, k), &r1 = at(r + 1, k), &k0 = at(r, k - 1), &k1 = at(r, k + 1);
      const float dl = std::hypot(r1.p.x - r0.p.x, r1.p.z - r0.p.z), dz = std::hypot(k1.p.x - k0.p.x, k1.p.z - k0.p.z);
      const float sl = dl > 1e-4f ? (r1.lift - r0.lift) / dl : 0.0f, sz = dz > 1e-4f ? (k1.lift - k0.lift) / dz : 0.0f;
      const Vector3 tilt = Vector3Add(Vector3Scale(v.fwd, -sl), Vector3Scale(v.right, -sz));
      ns[size_t(r) * size_t(cols) + size_t(k)] = Vector3Normalize(Vector3Add(v.n, Vector3{tilt.x, 0, tilt.z}));
    }
  // Drawn every row near, every other far off.
  auto build = [&](int step) {
    Soup s;
    for (int r = 0; r < rows; r += step)
      for (int k = 0; k + 1 < cols; k++) {
        const int e = std::min(r + step, rows);
        const int cr[4][2] = {{r, k}, {e, k}, {e, k + 1}, {r, k + 1}};
        // (Nothing of it in this quad: the land, or the ribbon, shows there.)
        bool any = false;
        for (const auto& q : cr) any = any || at(q[0], q[1]).lift > -0.045f;
        if (!any) continue;
        static const int kTris[2][3] = {{0, 1, 2}, {0, 2, 3}};
        for (const auto& tri : kTris) {
          const V* v[3];
          Vector3 nn[3];
          for (int i = 0; i < 3; i++) {
            const int* q = cr[tri[i]];
            v[i] = &at(q[0], q[1]), nn[i] = ns[size_t(q[0]) * size_t(cols) + size_t(q[1])];
          }
          const Color k3[3] = {v[0]->col, v[1]->col, v[2]->col};
          const uint8_t m3[3] = {v[0]->m, v[1]->m, v[2]->m};
          s.tri(v[0]->p, v[1]->p, v[2]->p, k3, m3);
          const size_t n = s.pos.size();
          s.uv.resize(n, Vector2{0, 0}), s.nrm.resize(n, Vector3{0, 0, 0}), s.blend.resize(n, 0);
          for (size_t i = 0; i < 3; i++) s.uv[n - 3 + i] = {kTrailU + v[i]->off, 0.0f}, s.nrm[n - 3 + i] = nn[i], s.blend[n - 3 + i] = v[i]->bw;
        }
      }
    return s;
  };
  const Vector3 p = road.at(w.from + len / 2).pos;
  soup.at(p).append(build(1), MatrixIdentity());
  soup.farAt(p).append(build(2), MatrixIdentity());
}

// The easier way round an obstacle (line_choice.h) as it is drawn: a strip
// of the land's own look along it, a finger's height over the ground, the
// trail's wear on it per pixel as on the ribbon but narrower (fewer ride
// it), running into the trail's own at both ends.
struct WayRow {
  Vector3 at, right;
  float aside;  // from the trail's own line, to the right (far off: a big number)
};
void putWay(const Terrain& t, const Biome& B, const std::vector<WayRow>& way, TiledSoup& soup) {
  static constexpr float kZ[] = {-0.75f, -0.5f, -0.32f, -0.18f, -0.06f, 0.06f, 0.18f, 0.32f, 0.5f, 0.75f};
  constexpr int cols = int(std::size(kZ));
  struct V {
    Vector3 p, n;
    float off;
    Color col;
    uint8_t m;
    uint16_t bw;
    bool under;  // over the trail's own line or what's on it: nothing of the way there
  };
  const int rows = int(way.size());
  std::vector<V> g(size_t(rows) * size_t(cols));
  for (int r = 0; r < rows; r++) {
    const WayRow& w = way[size_t(r)];
    for (int k = 0; k < cols; k++) {
      const float z = w.aside + kZ[k];
      const Vector3 q = Vector3Add(w.at, Vector3Scale(w.right, kZ[k]));
      V& v = g[size_t(r) * size_t(cols) + size_t(k)];
      const bool rim = k == 0 || k == cols - 1;
      v.p = {q.x, t.landAt(q.x, q.z) + (rim ? -0.02f : kTrailFlush + 0.012f), q.z};
      // (Whichever line is nearer wears the ground here: no seam where they part.)
      v.off = std::min(1.25f * std::fabs(kZ[k]) + 0.05f, std::fabs(z));
      v.under = t.earthAt(q.x, q.z) > 0.03f;
      const Terrain::LandLook L = t.landLookAt(v.p.x, v.p.z);
      v.n = L.n, v.col = L.col;
      v.m = L.m0 && !isPlantMaterial(L.m0) ? L.m0 : mat(groundMaterial(B.id));
      v.bw = L.m1 && !isPlantMaterial(L.m1) && L.w1 > 0.004f ? uint16_t(L.m1 | (uint16_t(std::lround(L.w1 * 255)) << 8)) : uint16_t(0);
    }
  }
  Soup s;
  for (int r = 0; r + 1 < rows; r++)
    for (int k = 0; k + 1 < cols; k++) {
      const V* q[4] = {&g[size_t(r * cols + k)], &g[size_t((r + 1) * cols + k)], &g[size_t((r + 1) * cols + k + 1)], &g[size_t(r * cols + k + 1)]};
      if (q[0]->under || q[1]->under || q[2]->under || q[3]->under) continue;
      // (Along the middle of the trail its own ribbon shows, bare already.)
      const float mid = std::fabs(way[size_t(r)].aside + (kZ[k] + kZ[k + 1]) / 2), mid1 = std::fabs(way[size_t(r) + 1].aside + (kZ[k] + kZ[k + 1]) / 2);
      if (std::max(mid, mid1) < 0.16f) continue;
      static const int kTris[2][3] = {{0, 1, 2}, {0, 2, 3}};
      for (const auto& tri : kTris) {
        const V* v[3] = {q[tri[0]], q[tri[1]], q[tri[2]]};
        const Color k3[3] = {v[0]->col, v[1]->col, v[2]->col};
        const uint8_t m3[3] = {v[0]->m, v[1]->m, v[2]->m};
        s.tri(v[0]->p, v[1]->p, v[2]->p, k3, m3);
        const size_t n = s.pos.size();
        s.uv.resize(n), s.nrm.resize(n), s.blend.resize(n);
        for (size_t i = 0; i < 3; i++) s.uv[n - 3 + i] = {kTrailU + v[i]->off, 0.0f}, s.nrm[n - 3 + i] = v[i]->n, s.blend[n - 3 + i] = v[i]->bw;
      }
    }
  if (s.pos.empty()) return;
  const Vector3 mid = way[way.size() / 2].at;
  soup.at(mid).append(s, MatrixIdentity());
  soup.farAt(mid).append(s, MatrixIdentity());
}

// Stones laid on the trail by hand (or left by the ice), each exactly
// where it's put, and the line a wheel takes over them.
struct TrailStones {
  const Course& c;
  const Road& road;
  const Terrain& t;
  const Biome& B;
  TiledSoup& soup;
  const Obstacle& o;
  struct Stone {
    const Soup* s;
    Matrix m;
    float x, z, r;
  };
  std::vector<Stone> stones;
  uint32_t seed;
  TrailStones(const Course& c_, const Road& road_, const Terrain& t_, const Biome& B_, TiledSoup& soup_, const Obstacle& o_)
      : c(c_), road(road_), t(t_), B(B_), soup(soup_), o(o_), seed(uint32_t(o_.at * 7.0f) + 6203u) {}

  // The trail's surface at x metres along and z across.
  Vector3 ground(float x, float z) const {
    const RoadPoint rp = road.at(o.at + x);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, z));
    p.y = t.surfaceAt(p.x, p.z);
    return p;
  }
  // A stone `size` metres across with its top `up` over height y there,
  // the rest of it in the ground. i: which (its shape and turn).
  void lay(float x, float z, float size, float y, float up, int i) {
    const std::string name = B.rocks.pick(hash01(i, 5, seed));
    const float sc = size / std::max(partSize(name), 0.01f);
    Vector3 p = ground(x, z);
    float lo = 1e9f;
    for (const Vector3& b : partBase(name)) lo = std::min(lo, b.y);
    if (lo > 1e8f) lo = 0;
    p.y = y + up - (lo + partHeight(name)) * sc;
    const Matrix m = place(p, 6.2831853f * hash01(i, 6, seed), sc);
    // (One that would show its underside is too small to stand so high.)
    if (p.y + lo * sc > t.surfaceAt(p.x, p.z) - 0.02f) return;
    putRockAsIs(soup, name, m, p);
    stones.push_back({&part(name), m, x, z, size * 0.75f});
  }
  // What a wheel does rolling along the trail over all that: the top of the
  // stones (or the riding line's own lift) every 10 cm, then the path of
  // the hub of a 29er wheel over that, since a wheel bridges the gaps
  // between stones and climbs an edge before it gets there.
  Road::Over line() const {
    const float step = 0.1f, R = 0.37f;
    const int n = int(std::lround(o.length / step));
    std::vector<float> top(size_t(n + 1));
    for (int i = 0; i <= n; i++) {
      const float x = float(i) * step;
      const RoadPoint rp = road.at(o.at + x);
      const float lift = obstacleLift(o, x);
      float y = lift;
      for (float z : {-0.025f, 0.025f}) {
        const float px = rp.pos.x + rp.right.x * z, pz = rp.pos.z + rp.right.z * z;
        for (const Stone& st : stones) {
          if (std::fabs(st.x - x) > st.r + 0.3f || std::fabs(st.z) > st.r) continue;
          for (size_t k = 0; k + 2 < st.s->pos.size(); k += 3) {
            const Vector3 a = Vector3Transform(st.s->pos[k], st.m), b = Vector3Transform(st.s->pos[k + 1], st.m), d = Vector3Transform(st.s->pos[k + 2], st.m);
            const float den = (b.z - d.z) * (a.x - d.x) + (d.x - b.x) * (a.z - d.z);
            if (std::fabs(den) < 1e-10f) continue;
            const float u = ((b.z - d.z) * (px - d.x) + (d.x - b.x) * (pz - d.z)) / den, v = ((d.z - a.z) * (px - d.x) + (a.x - d.x) * (pz - d.z)) / den;
            if (u < 0 || v < 0 || u + v > 1) continue;
            y = std::max(y, u * a.y + v * b.y + (1 - u - v) * d.y - rp.pos.y);
          }
        }
      }
      top[size_t(i)] = std::min(y, lift + 0.3f);
    }
    Road::Over out;
    out.from = o.at, out.step = step;
    for (int i = 0; i <= n; i++) {
      float y = 0;
      for (int k = -3; k <= 3; k++) {
        const float d = float(k) * step;
        if (i + k < 0 || i + k > n) continue;
        y = std::max(y, top[size_t(i + k)] + std::sqrt(R * R - d * d) - R);
      }
      // (On the trail at both ends.)
      const float ends = std::min({1.0f, float(i) * step / 0.5f, float(n - i) * step / 0.5f});
      out.y.push_back(y * ends);
    }
    return out;
  }
};

// A rock garden: the trail's earth worn down to the stones in it. Rocks
// from a fist to a yard across, packed so the wheels are never off them for
// long, low where the line runs and prouder at its sides; the biggest
// standing at the edges, where riders and diggers have rolled them.
void putRockGarden(TrailStones& T) {
  const Obstacle& o = T.o;
  int i = 0;
  for (float x = 0.5f; x < o.length - 0.3f; x += 0.46f)
    for (float z = -1.35f; z <= 1.36f; z += 0.45f) {
      i++;
      const float px = x + 0.34f * (hash01(i, 1, T.seed) - 0.5f), pz = z + 0.34f * (hash01(i, 2, T.seed) - 0.5f);
      const float a = std::fabs(pz), ends = std::min({1.0f, x / 2.0f, (o.length - x) / 2.0f});
      // (Fewer out at its edges and its ends: it thins into the ground.)
      if (hash01(i, 3, T.seed) > (a < 0.7f ? 0.8f : a < 1.1f ? 0.55f : 0.35f) * (0.4f + 0.6f * ends)) continue;
      const float r = hash01(i, 4, T.seed);
      const float size = 0.3f + 0.55f * r * r + (a > 0.8f ? 0.25f * r : 0.0f);
      const float up = a < 0.45f ? (0.03f + 0.11f * hash01(i, 7, T.seed)) * (0.5f + 0.5f * ends) : 0.05f + (0.08f + 0.16f * r) * (a > 0.8f ? 1.3f : 0.9f);
      const Vector3 g = T.ground(px, pz);
      T.lay(px, pz, size, g.y, std::min(up, size * 0.42f), i);
    }
}

// The stones that face a step or a drop's lip: big ones side by side, their
// tops level with it and their faces under it, a few more tumbled at its
// ends where the platform's side falls away.
void putStepStones(TrailStones& T) {
  const Obstacle& o = T.o;
  const auto& l = featureProfile(o.kind, o.variant);
  int i = 0;
  for (size_t k = 0; k + 1 < l.size(); k++) {
    const float a = l[k], b = l[k + 1];
    if (std::fabs(a - b) < 0.1f) continue;
    const bool up = b > a;
    const float top = std::max(a, b), foot = std::min(a, b);
    // The face's own middle, and towards the higher side of it.
    const float face = (float(k) + 0.5f) * kFeatureStep, in = up ? 1.0f : -1.0f;
    for (float z = -1.25f; z <= 1.15f;) {
      i++;
      // (Set touching, each lapping the next, no two in line.)
      const float r = hash01(i, 1, T.seed), size = 0.58f + 0.42f * r * r;
      const float zc = z + size * 0.27f, jitter = 0.22f * (hash01(i, 2, T.seed) - 0.5f);
      const RoadPoint rp = T.road.at(o.at + face);
      const float side = std::fabs(zc) > 0.75f ? 0.45f + 0.35f * hash01(i, 4, T.seed) : 1.0f;  // (lower out where the platform falls away)
      const Vector3 g = Vector3Add(rp.pos, Vector3Scale(rp.right, zc));
      const float base = T.t.landAt(g.x, g.z);
      T.lay(face + in * size * 0.24f + jitter, zc, size, base, foot + (top - foot) * side + 0.02f + 0.045f * hash01(i, 3, T.seed), i);
      z += size * 0.54f;
    }
    // Small ones wedged in at the foot of a step, to its sides.
    if (o.kind == ObstacleKind::RockSteps)
      for (int q = 0; q < 6; q++) {
        i++;
        const float x = face - in * (0.18f + 0.25f * hash01(i, 1, T.seed)), z = (q % 2 ? 1.0f : -1.0f) * (0.3f + 1.1f * hash01(i, 2, T.seed));
        T.lay(x, z, 0.2f + 0.2f * hash01(i, 3, T.seed), T.ground(x, z).y, 0.05f, i);
      }
    // At the foot of a drop, a few that have rolled off to the sides.
    if (o.kind == ObstacleKind::Drop)
      for (float side : {-1.0f, 1.0f})
        for (int q = 0; q < 2; q++) {
          i++;
          const float x = face + 0.2f + 0.9f * hash01(i, 1, T.seed), z = side * (1.0f + 0.7f * hash01(i, 2, T.seed));
          T.lay(x, z, 0.28f + 0.25f * hash01(i, 3, T.seed), T.ground(x, z).y, 0.1f, i);
        }
  }
}

// Sawn timber in the weathered-planks photo (the "timber" atlas, material
// M; plain colour without it), for what's built where it stands: the
// trail's ramps and its footbridges.
constexpr float kTimberSpan = 1.6f;          // metres the photo spans
constexpr float kPhotoBoard = 1.0f / 11.0f;  // one board's width in it (11 across it)

// A textured face a b c d with (u, v) in texture units at the corners, its
// normal turned to face `towards`.
void sawnFace(Soup& s, uint8_t M, Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector2 ua, Vector2 ub, Vector2 uc, Vector2 ud, Color k, Vector3 towards) {
  if (!M) {
    s.quad(a, b, c, d, k);
    return;
  }
  Vector3 n = Vector3CrossProduct(Vector3Subtract(c, a), Vector3Subtract(d, b));
  if (Vector3LengthSqr(n) < 1e-12f) return;
  n = Vector3Normalize(n);
  if (Vector3DotProduct(n, towards) < 0) n = Vector3Negate(n);
  const Vector3 ns[3] = {n, n, n};
  const Vector3 p0[3] = {a, b, c}, p1[3] = {a, c, d};
  const Vector2 t0[3] = {ua, ub, uc}, t1[3] = {ua, uc, ud};
  s.tri(p0, ns, t0, k, M);
  s.tri(p1, ns, t1, k, M);
}

// A length of timber between two cross-sections (four corners each, round
// in order: top-left, top-right, bottom-right, bottom-left as seen along
// it), its grain along it: u across a board's face (u0..u1 = one board of
// the photo), v along its length, from v0.
void sawn(Soup& s, uint8_t M, const Vector3 A[4], const Vector3 Bq[4], float u0, float u1, float len, float v0, Color k, bool ends) {
  const float v1 = v0 + len / kTimberSpan;
  const Vector3 mid = Vector3Scale(Vector3Add(Vector3Add(A[0], A[2]), Vector3Add(Bq[0], Bq[2])), 0.25f);
  for (int f = 0; f < 4; f++) {
    const int g = (f + 1) % 4;
    const Vector3 c = Vector3Scale(Vector3Add(Vector3Add(A[f], A[g]), Vector3Add(Bq[f], Bq[g])), 0.25f);
    // (Each long face its own shade: the underside and the side away
    // from the sky a little darker, as weathered boards are.)
    const Color kk = f == 0 ? k : shade(k, f == 2 ? 0.8f : 0.9f);
    sawnFace(s, M, A[f], A[g], Bq[g], Bq[f], {u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}, kk, Vector3Subtract(c, mid));
  }
  if (!ends) return;
  const Vector3 da = Vector3Subtract(A[0], Bq[0]), db = Vector3Subtract(Bq[0], A[0]);
  const float w = (u1 - u0) * 0.3f;  // (end grain: a sliver of the photo, darker)
  sawnFace(s, M, A[0], A[1], A[2], A[3], {u0, v0}, {u0 + w, v0}, {u0 + w, v0 + 0.03f}, {u0, v0 + 0.03f}, shade(k, 0.7f), da);
  sawnFace(s, M, Bq[0], Bq[1], Bq[2], Bq[3], {u0, v1}, {u0 + w, v1}, {u0 + w, v1 + 0.03f}, {u0, v1 + 0.03f}, shade(k, 0.7f), db);
}

// A timber ramp ("ladder") built where it stands, along the trail's own
// curve and lean: slats across two stringers, the stringers on posts down
// into the ground, each face in the weathered-planks photo (the "timber"
// atlas, as the trail's footbridges) with texture coordinates in metres,
// the grain running along each slat, so it reads as old boards, not a
// flat-painted block (the model it replaces, blender/biomes.py
// obst_ladder, was plain bright colour). The deck is the riding line
// itself (the road there carries the ramp's lift: liftRoad), so the bike
// rolls on the boards.
void putRamp(const Course& c, const Road& road, const Terrain& t, const Biome& B, const Obstacle& o, TiledSoup& soup) {
  const int atlas = plantAtlas("timber");
  const uint8_t M = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : 0;
  const uint32_t seed = uint32_t(o.at * 7.0f) + 4301u;
  // Old softwood, greyed and darkened by weather, a touch greener in the
  // wetter biomes (the photo's own mean is near this, so it keeps its
  // look; vertex colour is the tint it's matched to: world_ps
  // plantMaterial).
  const Color wood = mix3(hex(0x5e4f40), hex(0x58553f), B.snowy ? 0.0f : 0.3f);
  // The riding line's height over its own foot x metres in.
  auto deck = [&](float x) { return obstacleLift(o, std::clamp(x, 0.0f, o.length)); };
  // A point x metres in, z across (to the right), y over the trail's
  // surface: the road as it is before the ride's line is lifted
  // (stage.cpp liftRoad, after the scenery), with the trail's own lumps
  // the bike rides over (trailRough), so deck + this is the riding line.
  // (A north shore trail's deck is built level across, whatever the ground
  // under it does; it leans with the trail only where it comes down to it.)
  const bool shore = o.kind == ObstacleKind::NorthShore;
  auto at = [&](float x, float z, float y) {
    const float sx = o.at + x;
    const RoadPoint rp = road.at(sx);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, z));
    const float lean = shore ? 1 - smoothstep(0.1f, 0.4f, deck(x)) : 1.0f;
    p.y += y + (c.bike == Bike::Mtb ? trailRough(c, sx, &t.form) : 0.0f) + t.crossFall(sx) * z * lean;
    return p;
  };
  Soup s;
  auto beam = [&](const Vector3 A[4], const Vector3 Bq[4], float u0, float u1, float len, float v0, Color k, bool ends) {
    sawn(s, M, A, Bq, u0, u1, len, v0, k, ends);
  };
  const float plank = kPhotoBoard;
  // The slats: 21 cm boards with 4 cm gaps, 5 cm thick, each a little
  // longer or shorter, a little off square, its own board of the photo and
  // its own shade, the top face on the riding line.
  // (A north shore trail is narrower: 80 cm or so.)
  const float half = shore ? 0.36f + 0.1f * hash01(1, int(seed), 17u) : kObstacleHalf + 0.12f, th = 0.05f;
  const int n = std::max(2, int(std::floor(o.length / 0.25f)));
  const float pitch = o.length / float(n);
  for (int i = 0; i < n; i++) {
    const float xc = (float(i) + 0.5f) * pitch, w = 0.105f;
    const float r1 = hash01(i, int(seed), 11u), r2 = hash01(i, int(seed), 12u), r3 = hash01(i, int(seed), 13u);
    const float zl = -half - 0.05f * r1, zr = half + 0.05f * r2, skew = (r3 - 0.5f) * 0.03f;
    const float xa = xc - w, xb = xc + w;
    // (Its top follows the riding line under its middle, tilted to its
    // slope, so a slat's leading edge doesn't stand proud.)
    const float yc = deck(xc), slope = (deck(xb) - deck(xa)) / (xb - xa);
    auto top = [&](float x) { return std::max(0.0f, yc + slope * (x - xc)) + 0.015f; };
    const Vector3 A[4] = {at(xa - skew, zl, top(xa)), at(xb - skew, zl, top(xb)), at(xb - skew, zl, top(xb) - th), at(xa - skew, zl, top(xa) - th)};
    const Vector3 Bq[4] = {at(xa + skew, zr, top(xa)), at(xb + skew, zr, top(xb)), at(xb + skew, zr, top(xb) - th), at(xa + skew, zr, top(xa) - th)};
    const int board = int(hash01(i, int(seed), 14u) * 11.0f) % 11;
    const float u0 = (float(board) + 0.06f) * plank, u1 = (float(board) + 0.94f) * plank;
    const Color k = shade(wood, 0.88f + 0.24f * hash01(i, int(seed), 15u));
    beam(A, Bq, u0, u1, zr - zl, hash01(i, int(seed), 16u) * 4.0f, k, true);
  }
  // Two stringers under the slats, along the whole ramp, 0.16 m deep.
  const float sz = half - (shore ? 0.12f : 0.2f), sw = 0.06f, sd = 0.16f;
  const Color dark = shade(wood, 0.82f);
  for (float side : {-1.0f, 1.0f}) {
    const int segs = std::max(2, int(std::ceil(o.length / 0.5f)));
    for (int j = 0; j < segs; j++) {
      const float xa = o.length * float(j) / float(segs), xb = o.length * float(j + 1) / float(segs);
      const float ya = std::max(deck(xa) + 0.015f - th, 0.0f), yb = std::max(deck(xb) + 0.015f - th, 0.0f);
      const float z0 = side * sz - sw, z1 = side * sz + sw;
      const Vector3 A[4] = {at(xa, z0, ya), at(xa, z1, ya), at(xa, z1, ya - sd), at(xa, z0, ya - sd)};
      const Vector3 Bq[4] = {at(xb, z0, yb), at(xb, z1, yb), at(xb, z1, yb - sd), at(xb, z0, yb - sd)};
      const float u = side < 0 ? 2.0f * plank : 7.0f * plank;
      beam(A, Bq, u + 0.05f * plank, u + 0.95f * plank, xb - xa, float(j) * 0.5f / kTimberSpan, dark, j == 0 || j == segs - 1);
    }
  }
  // Posts under the stringers wherever the deck stands clear of the
  // ground, down past the ground's lowest point under them, and a rail
  // across between each pair.
  for (float x = 1.0f; x < o.length - 0.5f; x += shore ? 2.0f : 1.5f) {
    const float y = deck(x) + 0.015f - th - sd;
    if (y < 0.18f) continue;
    for (float side : {-1.0f, 1.0f}) {
      const float z = side * sz, e = 0.055f;
      float low = 1e9f;
      for (float dz : {-e, e})
        for (float dx : {-e, e}) {
          const Vector3 q = at(x + dx, z + dz, 0);
          low = std::min(low, t.heightAt(q.x, q.z) - q.y);
        }
      const float foot = std::min(low, 0.0f) - 0.25f;  // (into the soil)
      const Vector3 A[4] = {at(x - e, z - e, y), at(x + e, z - e, y), at(x + e, z + e, y), at(x - e, z + e, y)};
      // (A north shore's legs splay out to its feet: it's tall and narrow.)
      const float zf = z + (shore ? side * 0.28f * (y - foot) : 0.0f);
      const Vector3 Bq[4] = {at(x - e, zf - e, foot), at(x + e, zf - e, foot), at(x + e, zf + e, foot), at(x - e, zf + e, foot)};
      beam(A, Bq, 4.05f * plank, 4.95f * plank, y - foot, x, dark, false);
    }
    const float ry = std::max(y * 0.45f, 0.08f);
    const Vector3 A[4] = {at(x - 0.04f, -sz, ry + 0.04f), at(x + 0.04f, -sz, ry + 0.04f), at(x + 0.04f, -sz, ry - 0.04f), at(x - 0.04f, -sz, ry - 0.04f)};
    const Vector3 Bq[4] = {at(x - 0.04f, sz, ry + 0.04f), at(x + 0.04f, sz, ry + 0.04f), at(x + 0.04f, sz, ry - 0.04f), at(x - 0.04f, sz, ry - 0.04f)};
    beam(A, Bq, 9.05f * plank, 9.95f * plank, 2 * sz, x * 0.3f, dark, true);
  }
  putBoth(soup, road.at(o.at).pos, s);
}

// Roots across the trail (tools/plants/build_deadwood.py root_web), in patches: x runs down the trail from the
// obstacle's start, their tops at each metre mark where the wheels are lifted to (obstacleLift), and they grow
// from an old stump on the rider's left.
void putRoots(const Road& road, const Terrain& t, const Obstacle& o) {
  const int seed = int(o.at * 7);
  const float half = 0.5f * o.length, stump = kObstacleHalf + 1.4f;  // (STUMP in build_deadwood.py)
  const RoadPoint rp = road.at(o.at + half);
  const Vector3 ahead = Vector3Normalize({rp.forward.x, 0, rp.forward.z}), right = Vector3Normalize({rp.right.x, 0, rp.right.z});
  // The lean of the ground they lie on, over all of it, and its height where the wheels go.
  float along = 0, across = 0, sum = 0, ww = 0, xx = 0, zz = 0;
  for (int i = -4; i <= 4; i++)
    for (int j = -3; j <= 3; j++) {
      const float x = half * 0.22f * float(i), z = 0.5f * float(j);
      const float y = t.surfaceAt(rp.pos.x + ahead.x * x + right.x * z, rp.pos.z + ahead.z * x + right.z * z);
      along += x * y, across += z * y, xx += x * x, zz += z * z;
      if (std::abs(j) <= 1) sum += y, ww += 1;
    }
  const Vector3 n = Vector3Normalize({-(ahead.x * along / xx + right.x * across / zz), 1, -(ahead.z * along / xx + right.z * across / zz)});
  DetailPiece pc;
  pc.yaw = std::atan2(-ahead.z, ahead.x);
  const float len = std::hypot(n.x, n.z);
  if (len > 0.01f) pc.tiltAxis = {n.z / len, 0, -n.x / len}, pc.tilt = std::acos(std::clamp(n.y, -1.0f, 1.0f));
  pc.at = {rp.pos.x, sum / ww + 0.03f, rp.pos.z};  // (the middle of a worn trail is its lowest)
  const Vector3 off = Vector3Subtract(detailPoint(pc, {half, 0, 0}), pc.at);  // (the model's middle, not its start, to the trail's)
  pc.at = Vector3Subtract(pc.at, off);
  pc.kind = gRocks->kind("trailroots_0", false, true, 0, kRockNear * 0.5f, kRockLite * 0.5f);
  pc.tint = 0.95f + 0.1f * hash01(1, seed, 59u), pc.rank = 0, pc.reach = 60;
  gRocks->add(pc);
  if (gPlaced) (*gPlaced)["trailroots_0"]++;
  const Vector3 p = Vector3Add(rp.pos, Vector3Scale(right, -stump));
  putDetail(*gRocks, "oldstump_0", {p.x, t.surfaceAt(p.x, p.z) - 0.08f, p.z}, 6.28f * hash01(1, seed, 60u), 1.6f, 1, 0, 60, false, true);
}

// The trail's obstacles (obstacle.h): each one's model laid along the
// trail, pitched with it; the rollers heaped up out of the trail's own
// dirt; and a warning post a few seconds before each.
void trailObstacles(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, std::vector<Road::Over>& rideOver) {
  for (const EarthWork& w : t.earth().works) {
    const Vector3 a = road.at(w.from).pos, b = road.at(w.to).pos;
    if (t.inside(a.x, a.z, 5) && t.inside(b.x, b.z, 5)) putEarth(road, t, B, w, soup);
  }
  for (const Road::Way& w : road.ways) {
    std::vector<WayRow> way;
    for (size_t k = 0; k < w.off.size(); k++) {
      const RoadPoint rp = road.at(std::min(w.from + float(k) * Road::Way::step, w.to));
      way.push_back({Vector3Add(rp.pos, Vector3Scale(rp.right, w.off[k])), rp.right, w.off[k]});
    }
    putWay(t, B, way, soup);
  }
  // The place's other trails, in pieces a tile takes whole: parting from
  // this one at the junctions, and seen across the valley.
  for (const std::vector<Vector3>& p : road.paths)
    for (size_t from = 0; from + 1 < p.size(); from += 24) {
      std::vector<WayRow> way;
      for (size_t i = from; i <= std::min(from + 24, p.size() - 1); i++) {
        const Vector3 a = p[i > 0 ? i - 1 : 0], b = p[std::min(i + 1, p.size() - 1)];
        const Vector3 along = Vector3Normalize({b.x - a.x, 0, b.z - a.z}), right{-along.z, 0, along.x};
        float aside = 1e6f;
        if (t.roadDistAt(p[i].x, p[i].z) < 6) {
          const RoadPoint rp = road.at(t.roadSAt(p[i].x, p[i].z));
          const Vector3 d = Vector3Subtract(p[i], rp.pos);
          aside = (d.x * right.x + d.z * right.z);
          if (std::fabs(rp.right.x * right.x + rp.right.z * right.z) < 0.5f) aside = 1e6f;  // (crossing it, not beside it)
        }
        way.push_back({p[i], right, aside});
      }
      putWay(t, B, way, soup);
    }
  // An obstacle is wider than the worn line it sits across, but no wider
  // than the gap in the trees (kTrailClear): the models, made 2.2 m wide,
  // are narrowed to fit, and a roller's hump is this far across each way.
  const float hw = kObstacleHalf;
  for (const Obstacle& o : c.obstacles) {
    Vector3 p0 = road.at(o.at).pos, p1 = road.at(o.at + o.length).pos;
    if (!t.inside(p0.x, p0.z, 3) || !t.inside(p1.x, p1.z, 3)) continue;
    if (o.kind == ObstacleKind::NorthShore) {
      putRamp(c, road, t, B, o, soup);
      continue;
    }
    if (o.kind == ObstacleKind::RockGarden || o.kind == ObstacleKind::RockSteps || o.kind == ObstacleKind::Drop) {
      TrailStones stones(c, road, t, B, soup, o);
      if (o.kind == ObstacleKind::RockGarden) putRockGarden(stones);
      else putStepStones(stones);
      rideOver.push_back(stones.line());
      continue;
    }
    // The model's +X down the trail, +Y square to it, +Z to the rider's right.
    Vector3 fwd = Vector3Normalize(Vector3Subtract(p1, p0));
    // Leaning across with the trail where it crosses a hillside (as the
    // trail's own ribbon does: Terrain::crossFall), so neither side floats.
    Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, {0, 1, 0}));
    const float fall = t.crossFall(o.at + 0.5f * o.length);
    right = Vector3Normalize({right.x, fall, right.z});
    right = Vector3Normalize(Vector3Subtract(right, Vector3Scale(fwd, Vector3DotProduct(right, fwd))));
    Vector3 up = Vector3CrossProduct(right, fwd);
    Matrix m = MatrixIdentity();
    m.m0 = fwd.x, m.m1 = fwd.y, m.m2 = fwd.z;
    m.m4 = up.x, m.m5 = up.y, m.m6 = up.z;
    m.m8 = right.x, m.m9 = right.y, m.m10 = right.z;
    m.m12 = p0.x, m.m13 = p0.y + 0.04f, m.m14 = p0.z;  // on the trail's surface
    Matrix narrow = MatrixMultiply(MatrixScale(1, 1, kObstacleHalf / 1.1f), m);
    if (gTrailNew && !B.snowy) {
      // New (trail_wear.h): rollers are the ground itself heaved up, not a
      // pad laid on the trail (Andy, 2026-12-16: bumps as "hints" that
      // deform the terrain): putEarth, above. The other obstacles lie on
      // the trail with no bed of their own: the trail's wear is their earth.
    } else {
      // Rollers: humps of the trail's own soil, heaped up out of the ground: the worn
      // line runs on over the top, loose soil either side, and the flanks
      // spread out wide and low, fading into the land's own colour and
      // material where they meet it, so they read as dug and shaped there.
      // Under a log, rock or roots: a low scuff of the same, widest where
      // riders have spread out round it and narrowing to the worn line at
      // each end, its edge wandering, so it lies in the ground as an
      // uneven oval, never a laid rectangle.
      const bool humps = obstacleIsEarth(o.kind);
      const float x0 = humps ? 0.0f : -1.6f, x1 = humps ? o.length : o.length + 1.6f;
      const Color dirt = trailDirt(B);
      const uint8_t soil = mat(B.snowy ? Material::Snow : Material::Dirt);  // (on snow: humps of packed snow)
      const uint32_t seed = uint32_t(o.at * 7.0f) + 911u;
      Soup s;
      // Along the trail's own curve and lean (not the straight chord the
      // model sits on), so the bed lies on the ribbon all the way.
      auto at = [&](float x, float z, float y) {
        const float sx = o.at + x;
        RoadPoint rp = road.at(sx);
        Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, z));
        p.y += y + 0.04f + t.crossFall(sx) * z;
        return p;
      };
      // How far the scuff spreads at x (0 at its ends, 1 at its widest),
      // and its edge's wander each side.
      auto spread = [&](float x) {
        if (humps) return 1.0f;
        const float u = std::clamp((x - x0) / (x1 - x0), 0.0f, 1.0f);
        return std::pow(std::sin(3.14159f * u), 0.7f);
      };
      auto wander = [&](float x, float side) { return 1.0f + 0.28f * (noise2(x * 0.9f, side * 3.1f, seed) - 0.5f) * 2.0f; };
      // Across: worn line, soil, the flank's shoulder, its foot out on the land.
      const float in = kTrailLine / 2 + 0.03f;
      const float zs[7] = {-(hw + 1.4f), -(hw + 0.35f), -in, 0, in, hw + 0.35f, hw + 1.4f};
      const float lift[7] = {-0.1f, 0.55f, 1, 1, 1, 0.55f, -0.1f};  // of the hump's height there
      const int steps = std::max(2, int((x1 - x0) * 3));
      for (int i = 0; i < steps; i++) {
        float x[2] = {x0 + (x1 - x0) * i / steps, x0 + (x1 - x0) * (i + 1) / steps};
        Vector3 P[2][7];
        Color K[2][7];
        uint8_t M[2][7];
        for (int e = 0; e < 2; e++) {
          const float w = spread(x[e]);
          // Rounded: ease the profile so the humps have no hard crests.
          float h = humps ? obstacleLift(o, x[e]) : 0.035f * w;
          if (humps && (x[e] <= x0 + 0.01f || x[e] >= x1 - 0.01f)) h = -0.03f;
          for (int j = 0; j < 7; j++) {
            float hh = lift[j] < 0 ? lift[j] : h * lift[j];
            const float side = j < 3 ? -1.0f : 1.0f;
            float zz = zs[j];
            if (humps) {
              // The flanks run out further where the hump is higher.
              if (j == 0 || j == 6) zz *= 0.7f + 0.5f * std::max(h, 0.0f) / 0.5f;
            } else if (j != 3) {
              // Narrowing to the worn line at the ends, wider and uneven between.
              const float edge = std::fabs(zs[j]), least = j == 2 || j == 4 ? in : in + 0.1f * (j == 1 || j == 5 ? 1 : 2);
              zz = side * (least + (edge - least) * w * (j == 2 || j == 4 ? 1.0f : wander(x[e], side * float(j))));
            }
            P[e][j] = at(x[e], zz, hh);
            // The flanks' feet in the land, wherever it lies.
            if (j == 0 || j == 6) P[e][j].y = std::min(P[e][j].y, t.heightAt(P[e][j].x, P[e][j].z) - 0.08f);
            uint8_t gm = 0;
            Color g = t.groundAt(P[e][j].x, P[e][j].z, &gm);
            if (!gm || isPlantMaterial(gm)) gm = mat(groundMaterial(B.id));
            float var = 0.95f + 0.08f * hash01(i, j + 7 * e, int(o.at));
            // (Not rollers: the scuff only as bare as the trail itself at its
            // ends, barer where it spreads.)
            const float bare = humps ? 1.0f : w;
            if (j == 0 || j == 6) K[e][j] = g, M[e][j] = gm;
            // (The land's own colour, bared: as the trail itself.)
            else if (j == 1 || j == 5) K[e][j] = shade(mix3(g, dirt, 0.4f * bare), var), M[e][j] = soil;
            else K[e][j] = shade(mix3(g, dirt, 0.3f + 0.05f * bare), var * (j == 3 ? 0.95f : 1.0f)), M[e][j] = soil;
          }
        }
        for (int j = 0; j < 6; j++) {
          Color k0[3] = {K[0][j], K[1][j], K[1][j + 1]}, k1[3] = {K[0][j], K[1][j + 1], K[0][j + 1]};
          uint8_t m0[3] = {M[0][j], M[1][j], M[1][j + 1]}, m1[3] = {M[0][j], M[1][j + 1], M[0][j + 1]};
          // (Wound as the trail's own quads: along, then to the right.)
          s.tri(P[0][j], P[1][j], P[1][j + 1], k0, m0);
          s.tri(P[0][j], P[1][j + 1], P[0][j + 1], k1, m1);
        }
      }
      putBoth(soup, p0, s);
    }
    if (gTrailNew && o.kind == ObstacleKind::Ladder) putRamp(c, road, t, B, o, soup);
    else if (gTrailNew && gDeadwood && gRocks && o.kind == ObstacleKind::Roots && !B.snowy && hasPart("trailroots_0")) putRoots(road, t, o);
    else if (!obstacleIsEarth(o.kind)) {
      std::string name = obstacleModel(o.kind);
      if (o.kind == ObstacleKind::RockRoll && B.id == BiomeId::Canyon) name += "_red";
      Soup& tile = soup.at(p0);
      const size_t from = tile.pos.size();
      putModel(soup, name, narrow, p0);
      // (Its earth, a log pile's bed: the trail's own dirt, in the trail's
      // colour, not a paler patch over it.)
      const Color dirt = trailDirt(B);
      for (size_t i = from; i < tile.mat.size() && i < tile.col.size(); i++)
        if (tile.mat[i] == mat(Material::Dirt)) tile.col[i] = {dirt.r, dirt.g, dirt.b, tile.col[i].a};
    }
    // (No warning post before it: Andy, 2026-12-05. A real trail doesn't
    // sign its logs and rocks; the rider sees them coming.)
  }
}

// Things a trail comes upon that nobody put there for it: it squeezes
// between two boulders, ducks under a tree that has blown over and hung up
// in its neighbour, or fords a brook beside its stepping stones. All to
// look at, none in the wheels' way: the riding line runs through at the
// same height, and between the boulders there's room for the bars.
void naturalOddities(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, Scenery& out) {
  // (Nothing made up on a real place's trail; under the snow, none show.)
  if (c.surveyed() || B.snowy || B.id == BiomeId::Neon) return;
  const uint32_t seed = c.seed * 31u + 9203u;
  const std::vector<Vector4>& trees = out.treeLayer.spots;
  auto beside = [&](float s, float off) {
    const RoadPoint rp = road.at(s);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
    p.y = t.surfaceAt(p.x, p.z);
    return p;
  };
  // Plain trail, `pad` metres each way: none of its own features, bends, banks, bridges or villages.
  auto plain = [&](float s, float pad) {
    if (s - pad < 90 || s + pad > c.length - 80 || obstacleAt(c, s, pad + 6) || t.form.bridgeAt(s, pad + 6)) return false;
    for (const Stretch& st : t.form.stretches)
      if (st.kind == Setting::Village && s > st.from - 40 && s < st.to + 40) return false;
    for (const Road::Way& w : road.ways)
      if (s > w.from - pad && s < w.to + pad) return false;
    for (float x = -pad; x <= pad; x += 1) {
      const Vector3 p = road.at(s + x).pos;
      if (road.at(s + x).hairpin > 0.02f || t.onChannel(p.x, p.z) || t.surfaceAt(p.x, p.z) < t.waterY + 0.6f) return false;
      for (float off : {-1.4f, 1.4f}) {
        const Vector3 q = beside(s + x, off);
        if (t.earthAt(q.x, q.z) > 0.03f) return false;
      }
    }
    return Vector3DotProduct(road.at(s - pad).forward, road.at(s + pad).forward) > 0.94f;
  };
  // (Not onto another part of the trail, where it doubles back.)
  auto alone = [&](const Vector3& p, float s, float r) {
    for (size_t i = 0; i < road.pts.size(); i += 2)
      if (std::fabs(float(i) - road.lead - s) > 20 && std::hypot(road.pts[i].pos.x - p.x, road.pts[i].pos.z - p.z) < r) return false;
    return true;
  };

  // Stepping stones over a ford: flat ones, a stride apart, beside the
  // wheels' line, for whoever walks the trail.
  for (const Terrain::FallPlan& f : t.fallPlans) {
    if (!f.crosses || f.culvert) continue;
    const float side = hash01(int(f.roadS), 1, seed) < 0.5f ? -1.0f : 1.0f;
    int i = 0, laid = 0;
    for (float x = -7; x <= 7; x += 0.62f) {
      i++;
      const float off = side * (0.95f + 0.12f * hash01(i, 2, seed)), s = f.roadS + x + 0.1f * hash01(i, 3, seed);
      const Vector3 p = beside(s, off);
      float level = 0;
      if (!t.onChannel(p.x, p.z) || t.channelAt(p.x, p.z, &level) < 0.6f || p.y > level + 0.03f) continue;  // (only in the water)
      const std::string name = B.rocks.pick(hash01(i, 4, seed));
      const float size = 0.5f + 0.16f * hash01(i, 5, seed), sc = size / std::max(partSize(name), 0.01f);
      // (Its broad top level, a hand's breadth out of the water, its foot in the bed.)
      const float top = std::max(level, p.y) + 0.09f + 0.05f * hash01(i, 6, seed), tall = std::max(top - p.y + 0.12f, 0.22f);
      Matrix m = MatrixMultiply(MatrixScale(sc, tall / std::max(partHeight(name), 0.01f), sc), MatrixRotateY(6.2831853f * hash01(i, 7, seed)));
      m.m12 = p.x, m.m13 = top - tall, m.m14 = p.z;
      putRockAsIs(soup, name, m, p);
      laid++;
    }
    if (laid) out.oddities.push_back({Scenery::Oddity::SteppingStones, f.roadS});
  }

  // (One of each to a stage, two on a long one: each is a surprise.)
  float lastTrunk = -1e9f, lastSqueeze = -1e9f;
  for (float s = 130 + 500 * hash01(1, 8, seed); s < c.length - 100; s += 3) {
    if (s < std::max(lastTrunk, lastSqueeze) + 250) continue;
    const Stretch* st = t.form.at(s);
    const bool woods = st && st->kind == Setting::Woods;

    // A blown-over tree, its root plate up one bank, its top hung in a
    // standing tree across the trail.
    if (s > lastTrunk + 1100 && (woods || B.id == BiomeId::Rainforest) && hasPart("deadlog_1") && plain(s, 5)) {
      const Soup& log = part("deadlog_1");
      const RoadPoint rp = road.at(s);
      bool done = false;
      for (const Vector4& T : trees) {
        const float dx = T.x - rp.pos.x, dz = T.z - rp.pos.z;
        const float across = dx * rp.right.x + dz * rp.right.z, along = dx * rp.forward.x + dz * rp.forward.z;
        if (T.w < 11 || std::fabs(along) > 1.5f || std::fabs(across) < 2.2f || std::fabs(across) > 5.2f) continue;
        const float side = across > 0 ? 1.0f : -1.0f;
        const float dA = 4.6f + 1.2f * hash01(int(s), 9, seed), skew = 2.2f * (hash01(int(s), 10, seed) - 0.5f);
        const Vector3 foot = beside(s + skew, -side * dA);
        // Past the near side of the standing tree's trunk, touching it.
        const float touch = skew > along ? 0.42f : -0.42f;
        const Vector3 by = Vector3Add(Vector3{T.x, 0, T.z}, Vector3Scale(rp.forward, touch));
        Vector3 d{by.x - foot.x, 0, by.z - foot.z};
        const float span = std::hypot(d.x, d.z);
        d = Vector3Scale(d, 1 / span);
        const float sc = 1.45f + 0.15f * hash01(int(s), 11, seed);
        if (7.0f * sc * 0.87f < span + 0.6f || !t.inside(foot.x, foot.z, 4) || !alone(foot, s, 5) || t.onChannel(foot.x, foot.z)) continue;
        // Clear of every other trunk.
        bool room = true;
        for (const Vector4& o : trees) {
          if (&o == &T) continue;
          const float ox = o.x - foot.x, oz = o.z - foot.z, u = std::clamp(ox * d.x + oz * d.z, 0.0f, span + 2), e = std::hypot(ox - u * d.x, oz - u * d.z);
          room = room && e > (u < 1.5f ? 2.1f : 1.0f);
        }
        if (!room) continue;
        // As low as clears a rider's helmet, no steeper than a tree would hang.
        for (float pitch = 0.2f; pitch < 0.6f && !done; pitch += 0.02f) {
          const float cp = std::cos(pitch), sp = std::sin(pitch);
          Matrix m{};
          m.m0 = d.x * cp * sc, m.m1 = sp * sc, m.m2 = d.z * cp * sc;
          m.m4 = -d.x * sp * sc, m.m5 = cp * sc, m.m6 = -d.z * sp * sc;
          m.m8 = -d.z * sc, m.m9 = 0, m.m10 = d.x * sc;
          // (The root plate's foot, a little in the ground, at `foot`.)
          const Vector3 root = Vector3Add(Vector3Scale(Vector3{m.m0, m.m1, m.m2}, -3.5f), Vector3Scale(Vector3{m.m4, m.m5, m.m6}, 0.25f));
          m.m12 = foot.x - root.x, m.m13 = foot.y - root.y, m.m14 = foot.z - root.z, m.m15 = 1;
          float low = 1e9f, high = -1e9f;
          // (Along the trunk's faces, not only its corners: over the width of the bars.)
          for (size_t k = 0; k + 2 < log.pos.size(); k += 3) {
            const Vector3 v[3] = {Vector3Transform(log.pos[k], m), Vector3Transform(log.pos[k + 1], m), Vector3Transform(log.pos[k + 2], m)};
            float z[3], lo = 1e9f, hi = -1e9f;
            for (int j = 0; j < 3; j++) z[j] = (v[j].x - rp.pos.x) * rp.right.x + (v[j].z - rp.pos.z) * rp.right.z;
            for (int j = 0; j < 3; j++) {
              if (std::fabs(z[j]) < 0.6f) lo = std::min(lo, v[j].y), hi = std::max(hi, v[j].y);
              const int n = (j + 1) % 3;
              for (float edge : {-0.6f, 0.6f})
                if ((z[j] - edge) * (z[n] - edge) < 0) {
                  const float y = v[j].y + (v[n].y - v[j].y) * (edge - z[j]) / (z[n] - z[j]);
                  lo = std::min(lo, y), hi = std::max(hi, y);
                }
            }
            low = std::min(low, lo), high = std::max(high, hi);
          }
          const float over = low - rp.pos.y;
          if (over < kDuckClear) continue;
          if (over > kDuckClear + 0.35f || low > 1e8f) break;
          soup.at(rp.pos).append(log, m, 0.95f);
          soup.farAt(rp.pos).append(partFar("deadlog_1", false), m, 0.95f, false, 0);
          if (gPlaced) (*gPlaced)["deadlog_1"]++;
          out.oddities.push_back({Scenery::Oddity::LowTrunk, s, over});
          done = true;
        }
        if (done) break;
      }
      if (done) {
        lastTrunk = s;
        continue;
      }
    }

    // Two boulders, a bar's width and a bit between them, and the rest of
    // the rockfall they came down with. Where the land has rock to give.
    const float rocky = obstacleWeight(c.biome, ObstacleKind::RockGarden) * (st && (st->kind == Setting::Ridge || st->kind == Setting::Balcony || st->kind == Setting::Gorge) ? 2.0f : woods ? 0.7f : 1.0f);
    bool planks = false;  // (none over a boardwalk: that's wet ground)
    for (float b : out.boards) planks = planks || std::fabs(b - s) < 8;
    if (s > lastSqueeze + 1400 && !planks && rocky > 0 && hash01(int(s), 12, seed) < 0.02f * rocky && plain(s, 4)) {
      const RoadPoint rp = road.at(s);
      struct Put {
        std::string name;
        Matrix m;
        Vector3 p;
      };
      std::vector<Put> puts;
      bool ok = true;
      float gap = 0;
      for (int i = 0; i < 2 && ok; i++) {
        const float side = i ? 1.0f : -1.0f;
        // (The tallest shape of a few: shoulder high, not a low hump.)
        std::string name = B.rocks.pick(hash01(int(s) + i, 13, seed));
        for (int k = 1; k < 5; k++) {
          const std::string other = B.rocks.pick(hash01(int(s) + i, 30 + k, seed));
          if (partHeight(other) * partSize(name) > partHeight(name) * partSize(other)) name = other;
        }
        const float size = 3.1f + 1.1f * hash01(int(s) + i, 14, seed), sc = size / std::max(partSize(name), 0.01f);
        const float yaw = 6.2831853f * hash01(int(s) + i, 15, seed), stagger = 0.5f * (hash01(int(s), 16, seed) - 0.5f) * side;
        // Its face to the trail 0.6 m from the line, at any height a rider fills.
        Matrix m = place({0, 0, 0}, yaw, sc);
        float in = 1e9f;
        for (const Vector3& v : part(name).pos) in = std::min(in, side * Vector3DotProduct(Vector3Transform(v, m), rp.right));
        Vector3 p = beside(s + stagger, side * (kSqueezeHalf - in));
        p.y -= 0.22f * partHeight(name) * sc;
        m.m12 = p.x, m.m13 = p.y, m.m14 = p.z;
        ok = t.inside(p.x, p.z, 4) && alone(p, s, size + 1.5f) && std::fabs(beside(s, side * 2).y - rp.pos.y) < 0.8f && !t.onChannel(p.x, p.z);
        for (const Vector4& o : trees) ok = ok && std::hypot(o.x - p.x, o.z - p.z) > size * 0.4f + 0.5f;
        puts.push_back({name, m, p});
        gap += kSqueezeHalf;
      }
      if (ok) {
        // The smaller ones that lie about them, thinning away from the pair.
        for (int k = 0; k < 14; k++) {
          const float side = k % 2 ? 1.0f : -1.0f, u = hash01(int(s) + k, 17, seed), v = hash01(int(s) + k, 18, seed);
          const std::string name = B.rocks.pick(hash01(int(s) + k, 19, seed));
          const float size = 0.3f + 1.1f * hash01(int(s) + k, 20, seed) * (1 - 0.5f * u), sc = size / std::max(partSize(name), 0.01f);
          Vector3 p = beside(s + 11 * (v - 0.5f), side * (1.5f + size * 0.6f + 5.5f * u));
          if (!t.inside(p.x, p.z, 4) || !alone(p, s, 3) || t.onChannel(p.x, p.z)) continue;
          bool room = true;
          for (const Vector4& o : trees) room = room && std::hypot(o.x - p.x, o.z - p.z) > size * 0.5f + 0.35f;
          if (!room) continue;
          p.y -= 0.25f * partHeight(name) * sc;
          puts.push_back({name, place(p, 6.2831853f * hash01(int(s) + k, 21, seed), sc), p});
        }
        for (const Put& q : puts) putRockAsIs(soup, q.name, q.m, q.p);
        out.oddities.push_back({Scenery::Oddity::Squeeze, s, gap});
        lastSqueeze = s;
      }
    }
  }
}

// A bridge over a stream's gully: the deck the road lies on, a parapet
// each side, and arches down to piers standing in the gully, all in stone (a
// trail's is footbridge() below). Built along the road's own curve, so not a
// model: each face carries texture coordinates in metres over a repeating
// photo (the "masonry" atlas, tools/buildings/bridge_textures.py), the
// vertex colour keeping the biome's hue.
void bridgeOver(const Bridge& b, const Road& road, const Terrain& t, const Biome& B, TiledSoup& out) {
  const float hw = road.width / 2;
  const float ow = hw + 0.95f;            // the deck's edge
  const float slab = 0.9f;                 // the deck's thickness at its thinnest
  const float wallH = 0.95f, wallT = 0.4f;
  Color stone = mix3(B.rockA, hex(0xcfc6b4), B.id == BiomeId::Coast ? 0.7f : 0.35f);
  Color dark = shade(stone, 0.72f), cap = shade(stone, 1.12f);
  const int atlas = plantAtlas("masonry");
  const uint8_t M = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : 0;
  const float T = 3.0f;  // metres the photo spans
  // Bays of about 13 m between piers.
  const float len = b.to - b.from;
  const int bays = std::max(1, int(std::lround(len / 13.0f)));
  const float bay = len / float(bays);
  const float rise = std::min(3.2f, bay * 0.3f);  // how far the arch springs below its crown
  auto soffit = [&](float s) {  // the underside's depth below the road
    float f = (s - b.from) / bay;
    f -= std::floor(f);
    return slab + rise * (1 - std::sqrt(std::max(0.0f, 1 - (2 * f - 1) * (2 * f - 1))));
  };
  auto at = [&](float s, float off, float y) {
    RoadPoint rp = road.at(s);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
    p.y += y;
    return p;
  };
  // A textured face, a b c d round it, with (u, v) in metres at each
  // corner; its normal turned to face `towards` (it's drawn both ways).
  auto face = [&](Soup& s, Vector3 a, Vector3 bb, Vector3 c, Vector3 d, Vector2 ua, Vector2 ub, Vector2 uc, Vector2 ud, Color k,
                  Vector3 towards) {
    if (!M) {
      s.quad(a, bb, c, d, k);
      return;
    }
    Vector3 n = Vector3CrossProduct(Vector3Subtract(c, a), Vector3Subtract(d, bb));
    if (Vector3LengthSqr(n) < 1e-12f) return;
    n = Vector3Normalize(n);
    if (Vector3DotProduct(n, towards) < 0) n = Vector3Negate(n);
    const float sc = 1.0f / T;
    const Vector3 ns[3] = {n, n, n};
    const Vector3 p0[3] = {a, bb, c}, p1[3] = {a, c, d};
    const Vector2 t0[3] = {Vector2Scale(ua, sc), Vector2Scale(ub, sc), Vector2Scale(uc, sc)};
    const Vector2 t1[3] = {Vector2Scale(ua, sc), Vector2Scale(uc, sc), Vector2Scale(ud, sc)};
    s.tri(p0, ns, t0, k, M);
    s.tri(p1, ns, t1, k, M);
  };
  const Vector3 up{0, 1, 0}, down{0, -1, 0};
  const float step = 1.625f;
  const int n = std::max(1, int(std::ceil(len / step)));
  for (int i = 0; i < n; i++) {
    float s0 = b.from + len * float(i) / float(n), s1 = b.from + len * float(i + 1) / float(n);
    float l0 = s0 - b.from, l1 = s1 - b.from;  // along the bridge, for the texture
    Vector3 right = road.at(0.5f * (s0 + s1)).right;
    Soup s;
    float u0 = soffit(s0 + 0.01f), u1 = soffit(s1 - 0.01f);
    for (float side : {-1.0f, 1.0f}) {
      Vector3 outward = Vector3Scale(right, side), inward = Vector3Negate(outward);
      float e = side * ow, in = side * (ow - wallT), k = side * hw;
      // The deck beside the road: stone flags.
      face(s, at(s0, k, 0.02f), at(s1, k, 0.02f), at(s1, in, 0.02f), at(s0, in, 0.02f), {l0, k}, {l1, k}, {l1, in}, {l0, in}, stone, up);
      face(s, at(s0, in, 0), at(s1, in, 0), at(s1, in, wallH), at(s0, in, wallH), {l0, 0}, {l1, 0}, {l1, -wallH}, {l0, -wallH}, stone,
           inward);
      face(s, at(s0, in, wallH), at(s1, in, wallH), at(s1, e, wallH), at(s0, e, wallH), {l0, in}, {l1, in}, {l1, e}, {l0, e}, cap, up);
      // The outer side, from the parapet's top down to the arch.
      const float top = wallH;
      face(s, at(s0, e, top), at(s1, e, top), at(s1, e, -u1), at(s0, e, -u0), {l0, -top}, {l1, -top}, {l1, u1}, {l0, u0},
           shade(stone, side > 0 ? 0.95f : 0.88f), outward);
    }
    face(s, at(s0, -ow, -u0), at(s1, -ow, -u1), at(s1, ow, -u1), at(s0, ow, -u0), {l0, -ow}, {l1, -ow}, {l1, ow}, {l0, ow}, dark, down);
    putBoth(out, road.at(s0).pos, s);
  }
  // The parapets' ends.
  for (float e : {b.from, b.to})
    for (float side : {-1.0f, 1.0f}) {
      Soup s;
      Vector3 along = Vector3Scale(road.at(e).forward, e == b.from ? -1.0f : 1.0f);
      float i0 = side * (ow - wallT), i1 = side * ow;
      face(s, at(e, i0, 0), at(e, i1, 0), at(e, i1, wallH), at(e, i0, wallH), {i0, 0}, {i1, 0}, {i1, -wallH}, {i0, -wallH}, cap, along);
      putBoth(out, road.at(e).pos, s);
    }
  // Piers between the bays (the ends rest on the banks).
  for (int k = 1; k < bays; k++) {
    float sp = b.from + bay * float(k), th = 1.1f;
    float top = slab + rise;
    float low = 1e9f;
    for (float o : {-ow, 0.0f, ow})
      for (float ds : {-th, th}) {
        Vector3 p = at(sp + ds, o, 0);
        low = std::min(low, t.heightAt(p.x, p.z) - p.y);
      }
    low -= 0.6f;
    if (low > -top) continue;  // the ground is right under the deck here
    Soup s;
    RoadPoint rp = road.at(sp);
    const float lp = sp - b.from;
    auto pier = [&](float o0, float o1) {
      Color f = shade(stone, 0.8f), g = shade(stone, 0.9f);
      face(s, at(sp - th, o0, -top), at(sp - th, o1, -top), at(sp - th, o1, low), at(sp - th, o0, low), {o0, top}, {o1, top}, {o1, -low},
           {o0, -low}, f, Vector3Negate(rp.forward));
      face(s, at(sp + th, o0, -top), at(sp + th, o1, -top), at(sp + th, o1, low), at(sp + th, o0, low), {o0, top}, {o1, top}, {o1, -low},
           {o0, -low}, f, rp.forward);
      face(s, at(sp - th, o0, -top), at(sp + th, o0, -top), at(sp + th, o0, low), at(sp - th, o0, low), {lp - th, top}, {lp + th, top},
           {lp + th, -low}, {lp - th, -low}, g, Vector3Scale(rp.right, o0 < o1 ? -1.0f : 1.0f));
      face(s, at(sp - th, o1, -top), at(sp + th, o1, -top), at(sp + th, o1, low), at(sp - th, o1, low), {lp - th, top}, {lp + th, top},
           {lp + th, -low}, {lp - th, -low}, g, Vector3Scale(rp.right, o0 < o1 ? 1.0f : -1.0f));
    };
    pier(-ow, ow);
    putBoth(out, road.at(sp).pos, s);
  }
}

// A textured face, a b c d round it, (u, v) in metres at each corner over
// a repeating photo `span` metres across (atlas material M; plain colour
// if there's none), with its normal n.
void metreFace(Soup& sp, uint8_t M, float span, Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector2 ua, Vector2 ub, Vector2 uc, Vector2 ud,
               Vector3 n, Color k) {
  if (!M) {
    sp.quad(a, b, c, d, k);
    return;
  }
  const float sc = 1.0f / span;
  const Vector3 ns[3] = {n, n, n};
  const Vector3 p0[3] = {a, b, c}, p1[3] = {a, c, d};
  const Vector2 t0[3] = {Vector2Scale(ua, sc), Vector2Scale(ub, sc), Vector2Scale(uc, sc)};
  const Vector2 t1[3] = {Vector2Scale(ua, sc), Vector2Scale(uc, sc), Vector2Scale(ud, sc)};
  sp.tri(p0, ns, t0, k, M);
  sp.tri(p1, ns, t1, k, M);
}

// A trail's footbridge over a stream's gully, put together as a real one is
// (Geograph's photos of English bridleway bridges): boards across three
// bearers, a finger's gap between them, each its own; posts bolted to the
// deck's sides, every pair on a longer cross piece whose ends carry a strut
// raked up to each post; three rails on the posts, a flat one along their
// tops; a stone sill at each bank; and, over a deep gully, trestles of two
// splayed legs, crossed with braces. All in the "timber" photo, a board of
// it to each piece. The deck is the riding line.
void footbridge(const Bridge& b, const Road& road, const Terrain& t, const Biome& B, TiledSoup& out) {
  const int atlas = plantAtlas("timber"), stones = plantAtlas("drystone");
  const uint8_t M = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : 0, D = stones >= 0 ? uint8_t(kPlantMaterial + stones) : 0;
  const uint32_t seed = uint32_t(b.at * 5.0f) + 2203u;
  const float len = b.to - b.from;
  // Old softwood: grey, greener where it's wet (as the ramps', a little paler: a bridge dries in the wind).
  const Color wood = mix3(hex(0x84776a), hex(0x757256), B.snowy ? 0.0f : 0.35f), dark = shade(wood, 0.78f);
  const float half = 0.66f, top = 0.02f, th = 0.045f;  // the deck
  const float bearer = 0.24f, under = top - th - bearer;
  const float postAt = half + 0.05f, postTop = 1.08f;
  auto at = [&](float s, float off, float y) {
    const RoadPoint rp = road.at(s);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
    p.y += y;
    return p;
  };
  // One board of the photo for a piece, by its number.
  auto board = [&](int id, uint32_t salt) { return float(int(hash01(id, int(seed), salt) * 11.0f) % 11) * kPhotoBoard; };
  auto put = [&](Soup& s, const Vector3 A[4], const Vector3 Z[4], float len, int id, uint32_t salt, Color k, bool ends) {
    const float u = board(id, salt);
    sawn(s, M, A, Z, u + 0.06f * kPhotoBoard, u + 0.94f * kPhotoBoard, len, hash01(id, int(seed), salt + 1) * 4.0f, shade(k, 0.86f + 0.28f * hash01(id, int(seed), salt + 2)), ends);
  };
  // A piece along the bridge, s0..s1, o0..o1 across it, y0..y1 high.
  auto along = [&](Soup& s, float s0, float s1, float o0, float o1, float y0, float y1, int id, uint32_t salt, Color k, bool ends) {
    const Vector3 A[4] = {at(s0, o0, y1), at(s0, o1, y1), at(s0, o1, y0), at(s0, o0, y0)};
    const Vector3 Z[4] = {at(s1, o0, y1), at(s1, o1, y1), at(s1, o1, y0), at(s1, o0, y0)};
    put(s, A, Z, s1 - s0, id, salt, k, ends);
  };
  // A stick from (o0, y0) to (o1, y1) in the plane across the bridge at s,
  // w wide along it and d deep.
  auto stick = [&](Soup& s, float sp, float o0, float y0, float o1, float y1, float w, float d, int id, uint32_t salt, Color k, bool ends) {
    const float l = std::hypot(o1 - o0, y1 - y0);
    if (l < 1e-3f) return;
    const float no = -(y1 - y0) / l * d / 2, ny = (o1 - o0) / l * d / 2;
    const Vector3 A[4] = {at(sp - w / 2, o0 + no, y0 + ny), at(sp + w / 2, o0 + no, y0 + ny), at(sp + w / 2, o0 - no, y0 - ny), at(sp - w / 2, o0 - no, y0 - ny)};
    const Vector3 Z[4] = {at(sp - w / 2, o1 + no, y1 + ny), at(sp + w / 2, o1 + no, y1 + ny), at(sp + w / 2, o1 - no, y1 - ny), at(sp - w / 2, o1 - no, y1 - ny)};
    put(s, A, Z, l, id, salt, k, ends);
  };
  // The lowest ground under a patch of the bridge, from the road's height there.
  auto ground = [&](float sp, float ds, float o0, float o1) {
    float low = 1e9f;
    for (float o : {o0, (o0 + o1) / 2, o1})
      for (float d : {-ds, ds}) {
        const Vector3 p = at(sp + d, o, 0);
        low = std::min(low, t.heightAt(p.x, p.z) - at(sp, o, 0).y);
      }
    return low;
  };
  // Bay by bay, from post to post: the near one and, for the far tiles, its shape alone.
  const int bays = std::max(2, int(std::lround(len / 1.9f)));
  const float bay = len / float(bays);
  for (int i = 0; i < bays; i++) {
    const float s0 = b.from + bay * float(i), s1 = s0 + bay;
    Soup s, far;
    along(far, s0, s1, -half, half, under, top, i, 1, wood, false);
    const int n = std::max(1, int(std::lround(bay / 0.19f)));
    const float pitch = bay / float(n);
    for (int j = 0; j < n; j++) {
      const int id = i * 64 + j;
      const float r1 = hash01(id, int(seed), 11u), r2 = hash01(id, int(seed), 12u), r3 = hash01(id, int(seed), 13u);
      const float a = s0 + pitch * float(j) + 0.007f, z = a + pitch - 0.014f, skew = (r3 - 0.5f) * 0.008f, y = top - 0.004f * r1;
      const float l = -half - 0.025f * r1, r = half + 0.025f * r2;
      const Vector3 A[4] = {at(a - skew, l, y), at(z - skew, l, y), at(z - skew, l, y - th), at(a - skew, l, y - th)};
      const Vector3 Z[4] = {at(a + skew, r, y), at(z + skew, r, y), at(z + skew, r, y - th), at(a + skew, r, y - th)};
      put(s, A, Z, r - l, id, 14u, wood, true);
    }
    const float e0 = i == 0 ? 0.25f : 0.0f, e1 = i == bays - 1 ? 0.25f : 0.0f;  // (onto the sills)
    for (float o : {-half + 0.1f, 0.0f, half - 0.1f}) along(s, s0 - e0, s1 + e1, o - 0.05f, o + 0.05f, under, top - th - 0.002f, i / 2 * 3 + int(o * 9), 20u, dark, e0 + e1 > 0);
    // The rails, in lengths of two bays, butted at a post.
    for (float side : {-1.0f, 1.0f}) {
      const int id = (i / 2) * 2 + (side > 0);
      const float in = side * (postAt - 0.05f), back = side * (postAt - 0.09f);
      uint32_t salt = 30u;
      for (float y : {0.3f, 0.66f, 0.96f}) {
        along(s, s0, s1, std::min(in, back), std::max(in, back), y - 0.06f, y + 0.06f, id, salt, wood, i == 0 || i == bays - 1);
        along(far, s0, s1, std::min(in, back), std::max(in, back), y - 0.06f, y + 0.06f, id, salt, wood, false);
        salt += 5;
      }
      along(s, s0 - (i == 0 ? 0.08f : 0.0f), s1 + (i == bays - 1 ? 0.08f : 0.0f), side * postAt - 0.075f, side * postAt + 0.075f, postTop, postTop + 0.04f, id, 50u, shade(wood, 1.08f), i == 0 || i == bays - 1);
    }
    putBothLevels(out, road.at((s0 + s1) / 2).pos, s, far);
  }
  for (int i = 0; i <= bays; i++) {
    const float sp = std::clamp(b.from + bay * float(i), b.from + 0.05f, b.to - 0.05f);
    Soup s, far;
    const float out0 = half + 0.62f;  // the cross piece's ends
    stick(s, sp, -out0, under - 0.05f, out0, under - 0.05f, 0.1f, 0.1f, i, 60u, dark, true);
    for (float side : {-1.0f, 1.0f}) {
      const int id = i * 2 + (side > 0);
      stick(s, sp, side * postAt, under - 0.1f, side * postAt, postTop, 0.1f, 0.1f, id, 64u, wood, false);
      stick(far, sp, side * postAt, under - 0.1f, side * postAt, postTop, 0.1f, 0.1f, id, 64u, wood, false);
      stick(s, sp, side * (out0 - 0.06f), under - 0.02f, side * (postAt + 0.07f), 0.78f, 0.075f, 0.075f, id, 68u, shade(wood, 0.92f), true);
    }
    putBothLevels(out, road.at(sp).pos, s, far);
  }
  // The sills: rough stone under each end, down into the bank.
  for (float end : {b.from, b.to}) {
    const float dir = end == b.from ? 1.0f : -1.0f, s0 = end - 0.32f * dir, s1 = end + 0.3f * dir;
    const float low = std::min(ground(end, 0.35f, -half - 0.2f, half + 0.2f), 0.0f) - 0.4f, hi = top - th - 0.03f, o = half + 0.12f;
    Soup s;
    const Color k = mix3(shade(B.rockA, 0.75f), hex(0x625c50), 0.6f);
    auto side = [&](Vector3 p, Vector3 q, float l, Vector3 n) {  // an upright face under the line p..q (at the road's own height)
      const Vector3 r{q.x, q.y + low, q.z}, w{p.x, p.y + low, p.z};
      p.y += hi, q.y += hi;
      metreFace(s, D, 2.0f, p, q, r, w, {0, -hi}, {l, -hi}, {l, -low}, {0, -low}, n, k);
    };
    const RoadPoint rp = road.at(end);
    const Vector3 a = at(s0, -o, 0), bb = at(s0, o, 0), c = at(s1, o, 0), d = at(s1, -o, 0);
    side(a, bb, 2 * o, Vector3Scale(rp.forward, -dir));
    side(d, c, 2 * o, Vector3Scale(rp.forward, dir));
    side(a, d, 0.62f, Vector3Negate(rp.right));
    side(bb, c, 0.62f, rp.right);
    metreFace(s, D, 2.0f, at(s0, -o, hi), at(s0, o, hi), at(s1, o, hi), at(s1, -o, hi), {0, 0}, {2 * o, 0}, {2 * o, 0.62f}, {0, 0.62f}, {0, 1, 0}, shade(k, 1.05f));
    putBoth(out, rp.pos, s);
  }
  // The trestles, every six metres or so (the ends rest on the banks).
  const int spans = std::max(1, int(std::lround(len / 6.0f)));
  for (int k = 1; k < spans; k++) {
    // (Under the nearest posts, so a leg stands below each.)
    const float sp = b.from + bay * std::round(float(k) * float(bays) / float(spans));
    const float cap = under - 0.1f;
    if (ground(sp, 0.15f, -half, half) > cap - 0.1f) continue;  // the ground is right under the deck here
    Soup s, far;
    stick(s, sp, -half - 0.2f, cap - 0.09f, half + 0.2f, cap - 0.09f, 0.18f, 0.18f, k, 80u, dark, true);
    const float legTop = cap - 0.18f;
    float foot[2], splay[2];
    for (int q = 0; q < 2; q++) {
      const float side = q ? 1.0f : -1.0f;
      foot[q] = ground(sp, 0.15f, side * half, side * (half + 0.5f)) - 0.5f;
      splay[q] = side * (half + std::clamp((legTop - foot[q]) * 0.13f, 0.0f, 0.7f));
      if (foot[q] > legTop - 0.05f) continue;
      stick(s, sp, splay[q], foot[q], side * half, legTop, 0.18f, 0.18f, k * 2 + q, 84u, dark, false);
      stick(far, sp, splay[q], foot[q], side * half, legTop, 0.18f, 0.18f, k * 2 + q, 84u, dark, false);
    }
    // Braces from leg to leg, crossed, and a rail under them, where it stands tall enough.
    const float h = legTop - std::max(foot[0], foot[1]) - 0.5f;
    if (h > 1.3f) {
      const float lo = legTop - std::min(h - 0.25f, 2.6f);
      auto legAt = [&](int q, float y) { return Lerp((q ? half : -half), splay[q], (legTop - y) / (legTop - foot[q])); };
      stick(s, sp - 0.115f, legAt(0, lo), lo, legAt(1, legTop - 0.12f), legTop - 0.12f, 0.05f, 0.14f, k, 90u, wood, true);
      stick(s, sp + 0.115f, legAt(1, lo), lo, legAt(0, legTop - 0.12f), legTop - 0.12f, 0.05f, 0.14f, k, 94u, wood, true);
    }
    putBothLevels(out, road.at(sp).pos, s, far);
  }
}

// A garden's boundary from a to b following the ground: a wall of stone
// (or mud brick) h high, or, with fence, a timber post-and-rail fence.
void boundary(TiledSoup& soup, const Terrain& t, Vector3 a, Vector3 b, float h, bool fence, Color k, bool cope) {
  const int atlas = plantAtlas(fence ? "timber" : "masonry");
  const uint8_t M = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : 0;
  Vector3 d{b.x - a.x, 0, b.z - a.z};
  const float len = Vector3Length(d);
  if (len < 0.3f) return;
  d = Vector3Scale(d, 1.0f / len);
  const Vector3 side{-d.z, 0, d.x};
  // A box from p to q (level ends), w wide, from y0 to y1 at each end.
  auto box = [&](Vector3 p, Vector3 q, float w, float p0, float p1, float q0, float q1, float u0, Color c) {
    Soup& sp = soup.at(p);
    Vector3 o = Vector3Scale(side, w / 2);
    auto at = [](Vector3 v, Vector3 off, float y) { return Vector3{v.x + off.x, y, v.z + off.z}; };
    const float l = Vector3Length(Vector3Subtract(Vector3{q.x, 0, q.z}, Vector3{p.x, 0, p.z}));
    for (float e : {-1.0f, 1.0f}) {
      Vector3 oe = Vector3Scale(o, e);
      metreFace(sp, M, 3.0f, at(p, oe, p0), at(q, oe, q0), at(q, oe, q1), at(p, oe, p1), {u0, p1 - p0}, {u0 + l, q1 - q0}, {u0 + l, 0},
                {u0, 0}, Vector3Scale(side, e), c);
    }
    metreFace(sp, M, 3.0f, at(p, Vector3Negate(o), p1), at(q, Vector3Negate(o), q1), at(q, o, q1), at(p, o, p1), {u0, 0}, {u0 + l, 0},
              {u0 + l, w}, {u0, w}, {0, 1, 0}, shade(c, 1.08f));
    for (int e = 0; e < 2; e++) {
      Vector3 v = e ? q : p;
      float y0 = e ? q0 : p0, y1 = e ? q1 : p1;
      Vector3 n = Vector3Scale(d, e ? 1.0f : -1.0f);
      metreFace(sp, M, 3.0f, at(v, Vector3Negate(o), y0), at(v, o, y0), at(v, o, y1), at(v, Vector3Negate(o), y1), {0, y1 - y0}, {w, y1 - y0},
                {w, 0}, {0, 0}, n, shade(c, 0.9f));
    }
  };
  if (fence) {
    const int n = std::max(1, int(std::ceil(len / 2.2f)));
    for (int i = 0; i <= n; i++) {
      Vector3 p = Vector3Add(a, Vector3Scale(d, len * float(i) / float(n)));
      float g = t.surfaceAt(p.x, p.z);
      Vector3 pe = Vector3Add(p, Vector3Scale(d, 0.12f));
      box(p, pe, 0.12f, g - 0.3f, g + h + 0.08f, g - 0.3f, g + h + 0.08f, 0, k);
      if (i == n) break;
      Vector3 q = Vector3Add(a, Vector3Scale(d, len * float(i + 1) / float(n)));
      float gq = t.surfaceAt(q.x, q.z);
      for (float r : {0.45f, 0.9f}) box(p, q, 0.06f, g + h * r - 0.07f, g + h * r + 0.07f, gq + h * r - 0.07f, gq + h * r + 0.07f, 0, shade(k, 0.95f));
    }
    return;
  }
  // Stone: a course at a time along the ground, each piece level-topped
  // on the higher of its two ends (walls step, they don't slope).
  const int n = std::max(1, int(std::ceil(len / 1.6f)));
  for (int i = 0; i < n; i++) {
    Vector3 p = Vector3Add(a, Vector3Scale(d, len * float(i) / float(n)));
    Vector3 q = Vector3Add(a, Vector3Scale(d, len * float(i + 1) / float(n)));
    float gp = t.surfaceAt(p.x, p.z), gq = t.surfaceAt(q.x, q.z);
    float top = std::max(gp, gq) + h;
    box(p, q, cope ? 0.6f : 0.45f, std::min(gp, gq) - 0.3f, top, std::min(gp, gq) - 0.3f, top, len * float(i) / float(n), k);
    // (A field wall's coping: a narrower course of stones set on edge.)
    if (cope) box(p, q, 0.34f, top - 0.02f, top + 0.2f, top - 0.02f, top + 0.2f, len * float(i) / float(n) + 0.7f, shade(k, 0.82f));
  }
}

// A village: houses close along both sides of the street, set back a
// little further here and there, with the odd one behind.
//
// Where a house can stand: level ground under all of it (no more than
// 0.7 m from its lowest corner to its highest, so it neither sinks into a
// slope nor stands on stilts), dry, and in plain sight of the road from
// `from` (no hill between, hiding half of it). The height it stands at, or
// NaN.
float houseSite(const Terrain& t, Vector3 q, Vector3 from, float relief = 0.7f) {
  float lo = 1e9f, hi = -1e9f;
  for (float dx : {-4.5f, 0.0f, 4.5f})
    for (float dz : {-4.0f, 0.0f, 4.0f}) {
      float h = t.heightAt(q.x + dx, q.z + dz);
      lo = std::min(lo, h), hi = std::max(hi, h);
    }
  if (hi - lo > relief || lo < t.waterY + 1 || t.riverLandAt(q.x, q.z) > 0.01f) return NAN;
  for (float f = 0.15f; f < 0.9f; f += 0.15f) {
    float x = from.x + (q.x - from.x) * f, z = from.z + (q.z - from.z) * f;
    float sight = from.y + 1.5f + (lo + 2.0f - from.y - 1.5f) * f;  // eye to the house's middle
    if (t.heightAt(x, z) > sight) return NAN;
  }
  return lo;
}

std::vector<Laavu> laavuSites(const Course& c, const Road& road, const Terrain& t, uint32_t seed) {
  // Every couple of kilometres along the trail (Ylläs's winter routes have
  // lean-tos and wilderness cafés to ride to), on level ground set back a
  // little from it, its open front and fire to the trail; not on a fell's
  // bare top or out on the bog's ice, nor in a village.
  std::vector<Laavu> out;
  std::mt19937 rng(seed + 4417);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  for (float s = 500 + 600 * u(rng); s < c.length - 200; s += 1700 + 1000 * u(rng)) {
    for (int tries = 0; tries < 8; tries++) {
      const float at = s + 120 * (u(rng) - 0.5f) * float(tries > 0), side = u(rng) < 0.5f ? -1.0f : 1.0f;
      if (at < 60 || at > c.length - 60 || t.form.weight(Setting::Village, at) > 0 || t.form.bridgeAt(at, 30)) continue;
      RoadPoint rp = road.at(at);
      Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + 9 + 5 * u(rng))));
      if (!t.inside(q.x, q.z, 10) || t.roadDistAt(q.x, q.z) < hw + 7 || t.gullyAt(q.x, q.z) > 0.02f) continue;
      const float y = houseSite(t, q, rp.pos, 0.55f);
      if (std::isnan(y) || y > t.treeLine - 10 || y < t.waterY + 2) continue;
      Vector3 to = Vector3Subtract(rp.pos, q);
      out.push_back({{q.x, y, q.z}, std::atan2(-to.z, to.x), at, side});
      break;
    }
  }
  return out;
}

// A trail village: the trail joins the village's lane at one end and
// leaves it at the other, and the lane itself goes on past each junction
// to somewhere else (off the map), bending away from the trail, as a real
// road does (Andy, 2026-12-05: "all roads go somewhere"; the track meets
// the road at a junction, not one turning into the other). l0..l1 is the
// lane along the trail; the spurs start there.
constexpr float kLaneHalf = 1.6f, kSpurTurn = 1.0f, kSpurMax = 600;
}  // namespace

void villageLane(const Stretch& st, float* l0, float* l1) { *l0 = st.from + 25, *l1 = st.to - 25; }
std::vector<std::vector<Vector3>> villageSpurs(const Stretch& st, const Road& road, const Terrain& t) {
  float l0, l1;
  villageLane(st, &l0, &l1);
  std::vector<std::vector<Vector3>> out;
  for (int end = 0; end < 2; end++) {
    const float s = end ? l1 : l0, dir = end ? 1.0f : -1.0f;
    const RoadPoint at = road.at(s);
    const Vector3 ahead = Vector3Scale(at.forward, dir);
    // Bend away from where the trail goes next.
    const Vector3 next = road.at(s + dir * 60).pos;
    const float trailSide = (next.x - at.pos.x) * at.right.x + (next.z - at.pos.z) * at.right.z;
    std::vector<Vector3> best;
    // (Each way, turning off harder or easier: the one that gets furthest.)
    for (int go = 0; go < 8; go++) {
      const float side = ((go % 2 == 0) == (trailSide > 0)) ? -1.0f : 1.0f, sharp = go < 2 ? 1.0f : go < 4 ? 1.35f : go < 6 ? 0.7f : 1.7f;
      std::vector<Vector3> line{at.pos};
      Vector3 p = at.pos, h = ahead;
      for (float d = 3; d <= kSpurMax; d += 3) {
        // Round a bend over the first 15 m (a lane bend, so it parts from the trail at once), then on with a gentle wander,
        // steering clear of the trail where it comes back near.
        float turn = d <= 15 ? side * sharp * kSpurTurn * 3 / 15 : 0.02f * (hash01(int(d / 21), int(st.from) + 13 * go, 77) - 0.5f) * 3;
        if (d > 15) {
          auto clearAhead = [&](float a) {
            Vector3 q{p.x + 12 * (h.x * std::cos(a) - h.z * std::sin(a)), 0, p.z + 12 * (h.x * std::sin(a) + h.z * std::cos(a))};
            return t.roadDistAt(q.x, q.z);
          };
          if (clearAhead(0) < 18) turn = clearAhead(0.3f) > clearAhead(-0.3f) ? 0.15f : -0.15f;
        }
        const float c = std::cos(turn), sn = std::sin(turn);
        h = Vector3Normalize({h.x * c - h.z * sn, 0, h.x * sn + h.z * c});
        p = Vector3Add(p, Vector3Scale(h, 3));
        if (!t.inside(p.x, p.z, 2)) {  // off the map: it goes somewhere
          line.push_back(p);
          break;
        }
        if (t.surfaceAt(p.x, p.z) < t.waterY + 0.4f || t.gullyAt(p.x, p.z) > 0.05f) break;
        if (d > 40 && t.roadDistAt(p.x, p.z) < 6) break;  // back across the trail
        line.push_back(p);
      }
      if (line.size() > best.size()) best = line;
      if (!t.inside(best.back().x, best.back().z, 2) || float(best.size()) * 3 >= kSpurMax) break;  // reached the edge, or far out of sight
    }
    out.push_back(best);
  }
  return out;
}

namespace {

void village(const Stretch& st, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, std::mt19937& rng, bool trail) {
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  // On a trail, the village's lane: worn tarmac a car's width through the
  // village, so the houses face a street and not singletrack across a
  // field; past each end it goes on its own way (villageSpurs), and the
  // trail meets it there at a junction marked by a bridleway fingerpost.
  const float laneHalf = kLaneHalf;
  std::vector<Vector3> harbourLane;  // a fishing village's lane down to its harbour
  if (trail) {
    const Color tar = hex(0x5d5a54), edgeSoil = mix3(B.verge, hex(0x6b5a45), 0.5f);
    float l0, l1;
    villageLane(st, &l0, &l1);
    // One strip of tarmac along a list of centre points and sideways vectors.
    auto strip = [&](const std::vector<Vector3>& mid, const std::vector<Vector3>& right, bool follow) {
      for (size_t i = 0; i + 1 < mid.size(); i++) {
        auto at = [&](size_t j, float off, float y) {
          Vector3 v = Vector3Add(mid[j], Vector3Scale(right[j], off));
          v.y = follow ? std::max(mid[j].y + y, t.surfaceAt(v.x, v.z) + y - 0.04f) : t.surfaceAt(v.x, v.z) + y + 0.02f;
          return v;
        };
        float var = 0.94f + 0.12f * hash01(int(i), int(mid[0].x), 5);
        Soup sp;
        const float ha = laneHalf;
        sp.quad(at(i, -ha, 0.05f), at(i + 1, -ha, 0.05f), at(i + 1, ha, 0.05f), at(i, ha, 0.05f), shade(tar, var), mat(Material::Asphalt));
        for (float side : {-1.0f, 1.0f}) {  // crumbling edges into the grass
          Vector3 a0 = at(i, side * ha, 0.05f), b0 = at(i + 1, side * ha, 0.05f), a1 = at(i, side * (ha + 0.45f), 0.02f),
                  b1 = at(i + 1, side * (ha + 0.45f), 0.02f);
          if (side < 0) sp.quad(a1, b1, b0, a0, shade(edgeSoil, var), mat(Material::Dirt));
          else sp.quad(a0, b0, b1, a1, shade(edgeSoil, var), mat(Material::Dirt));
        }
        putBoth(soup, mid[i], sp);
      }
    };
    {  // Through the village, on the trail's own line.
      std::vector<Vector3> mid, right;
      // (Its last point exactly at l1, where the spur takes over.)
      for (float s = l0; s < l1 + 1.49f; s += 1.5f) {
        if (t.form.bridgeAt(s, 6)) {
          strip(mid, right, true), mid.clear(), right.clear();
          continue;
        }
        RoadPoint p = road.at(std::min(s, l1));
        mid.push_back(p.pos), right.push_back(p.right);
      }
      strip(mid, right, true);
    }
    // Where the trail leaves the lane: no apron (a flat slab over the
    // trail's ruts, 2026-12-06); the tarmac's end crumbles instead, in
    // ragged teeth and a few broken pieces, and the trail's own worn
    // surface runs up to it.
    for (int end = 0; end < 2; end++) {
      const float s0 = end ? l1 : l0, dir = end ? 1.0f : -1.0f;
      const RoadPoint e = road.at(s0);
      const Vector3 out = Vector3Scale(e.forward, dir);
      auto on = [&](Vector3 v, float y) {
        v.y = std::max(e.pos.y + y, t.surfaceAt(v.x, v.z) + y - 0.01f);
        return v;
      };
      Soup sp;
      const int seedE = int(st.from) * 2 + end;
      const float step = 0.35f;
      for (float x = -laneHalf; x < laneHalf - 0.01f; x += step) {
        const float x1 = std::min(x + step, laneHalf);
        // Teeth longest in the middle (worn by the trail's traffic), short at the sides.
        const float mid = 1 - std::fabs((x + x1) * 0.5f) / laneHalf;
        const float len = (0.15f + 0.75f * mid) * hash01(int(x * 10 + 50), seedE, 61);
        const Vector3 a0 = Vector3Add(e.pos, Vector3Scale(e.right, x)), b0 = Vector3Add(e.pos, Vector3Scale(e.right, x1));
        const Vector3 a1 = Vector3Add(a0, Vector3Scale(out, len)), b1 = Vector3Add(b0, Vector3Scale(out, len * (0.6f + 0.5f * hash01(int(x * 10), seedE, 67))));
        const float var = 0.9f + 0.15f * hash01(int(x * 10), seedE, 71);
        if (end) sp.quad(on(a0, 0.05f), on(a1, 0.04f), on(b1, 0.04f), on(b0, 0.05f), shade(tar, var), mat(Material::Asphalt));
        else sp.quad(on(b0, 0.05f), on(b1, 0.04f), on(a1, 0.04f), on(a0, 0.05f), shade(tar, var), mat(Material::Asphalt));
      }
      // A few broken-off pieces lying a little way out.
      for (int k = 0; k < 4; k++) {
        const float x = (hash01(k, seedE, 73) - 0.5f) * 1.6f * laneHalf, d = 0.9f + 1.4f * hash01(k, seedE, 79);
        const float r = 0.12f + 0.14f * hash01(k, seedE, 83), yaw = 6.283f * hash01(k, seedE, 89);
        const Vector3 c = Vector3Add(Vector3Add(e.pos, Vector3Scale(e.right, x)), Vector3Scale(out, d));
        Vector3 q[4];
        for (int j = 0; j < 4; j++) {
          const float an = yaw + j * 1.5708f, rr = r * (0.7f + 0.5f * hash01(k * 4 + j, seedE, 97));
          q[j] = on({c.x + std::cos(an) * rr, 0, c.z + std::sin(an) * rr}, 0.035f);
        }
        const Color kc = shade(tar, 0.85f + 0.2f * hash01(k, seedE, 101));
        sp.quad(q[3], q[2], q[1], q[0], kc, mat(Material::Asphalt));  // (both ways up: tiny, and
        sp.quad(q[0], q[1], q[2], q[3], kc, mat(Material::Asphalt));  // its winding needn't be worked out)
      }
      putBoth(soup, e.pos, sp);
    }
    int spurEnd = 0;
    for (const auto& line : villageSpurs(st, road, t)) {
      const float from = spurEnd++ ? l1 : l0;
      if (line.size() < 2) continue;
      std::vector<Vector3> right;
      for (size_t i = 0; i < line.size(); i++) {
        Vector3 a = line[i > 0 ? i - 1 : 0], b = line[std::min(i + 1, line.size() - 1)];
        Vector3 f = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
        right.push_back({-f.z, 0, f.x});
      }
      // (Square to the lane where it takes over from it: square to its own
      // bend, a wedge of the ground showed through the join.)
      const Vector3 square = road.at(from).right;
      right[0] = Vector3Scale(square, Vector3DotProduct(square, right[0]) < 0 ? -1.0f : 1.0f);
      // (And lapped a hand's width over the lane's end: the two lie at
      // slightly different heights, which left a hairline of ground.)
      std::vector<Vector3> lapped = line;
      lapped[0] = Vector3Subtract(lapped[0], Vector3Scale(Vector3Normalize({line[1].x - line[0].x, 0, line[1].z - line[0].z}), 0.2f));
      strip(lapped, right, false);
    }
    // On the coast, a fishing village (Coastline::harbour): the land falls
    // from its street to a cove, and a lane goes down to the harbour, its
    // cottages stepping down beside it on stone plinths, to a slipway on
    // the sand and a granite quay arm curving out round the boats.
    if (t.coast.on && !t.coast.harbour.empty()) {
      const RoadPoint rp = road.at((st.from + st.to) / 2);
      float at, q;
      t.coast.locate(rp.pos.x, rp.pos.z, &at, &q);
      const size_t ai = std::min(size_t(at + 0.5f), t.coast.axis.size() - 1);
      if (t.coast.harbour[ai] > 0.8f) {
        const Vector3 out = t.coast.out[ai], along{-out.z, 0, out.x};
        const Vector3 H = Vector3Add(t.coast.axis[ai], Vector3Scale(out, t.coast.value(t.coast.edge, at) - 3));
        const float side = rp.right.x * out.x + rp.right.z * out.z > 0 ? 1.0f : -1.0f;
        const Vector3 A = Vector3Add(rp.pos, Vector3Scale(rp.right, side * laneHalf * 0.7f));
        // Down the slope on a slant (a dog-leg halves the gradient).
        const float run = Vector3Distance({A.x, 0, A.z}, {H.x, 0, H.z});
        const float leg = (hash01(int(st.from), 3, 61) < 0.5f ? -1.0f : 1.0f) * 0.4f * run;
        const Vector3 C = Vector3Add(Vector3Lerp(A, H, 0.5f), Vector3Scale(along, leg));
        std::vector<Vector3> line, right;
        for (float f = 0; f <= 1.0001f; f += 3 / std::max(run * 1.2f, 3.0f)) {
          const float g = 1 - f;
          Vector3 p{g * g * A.x + 2 * g * f * C.x + f * f * H.x, 0, g * g * A.z + 2 * g * f * C.z + f * f * H.z};
          if (!t.inside(p.x, p.z, 3)) break;
          p.y = t.surfaceAt(p.x, p.z);
          line.push_back(p);
        }
        for (size_t i = 0; i < line.size(); i++) {
          Vector3 a = line[i > 0 ? i - 1 : 0], b = line[std::min(i + 1, line.size() - 1)];
          Vector3 f = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
          right.push_back({-f.z, 0, f.x});
        }
        if (line.size() > 4) {
          strip(line, right, false);
          harbourLane = line;
          const Color stone = mix3(B.rockA, hex(0xa8a296), 0.55f), granite = mix3(B.rockB, hex(0x8f8b84), 0.5f);
          auto slab = [&](Soup& sp, Vector3 a, Vector3 b, float w, float y0a, float y1a, float y0b, float y1b, Color k) {
            const Vector3 d = Vector3Normalize({b.x - a.x, 0, b.z - a.z}), n{-d.z, 0, d.x};
            Vector3 v[8];
            for (int i = 0; i < 8; i++) {
              const Vector3 c = i & 1 ? b : a;
              const float o = i & 2 ? w : -w, y = i & 4 ? (i & 1 ? y1b : y1a) : (i & 1 ? y0b : y0a);
              v[i] = {c.x + n.x * o, y, c.z + n.z * o};
            }
            sp.quad(v[4], v[5], v[7], v[6], k);                     // top
            sp.quad(v[0], v[1], v[5], v[4], shade(k, 0.85f));       // sides
            sp.quad(v[2], v[6], v[7], v[3], shade(k, 0.85f));
            sp.quad(v[0], v[4], v[6], v[2], shade(k, 0.8f));        // ends
            sp.quad(v[1], v[3], v[7], v[5], shade(k, 0.8f));
          };
          // Cottages down the lane, each on a plinth cut into the slope.
          std::vector<Vector3> houses;
          float lenSoFar = 0;
          for (size_t i = 1; i < line.size(); i++) {
            lenSoFar += Vector3Distance(line[i - 1], line[i]);
            if (lenSoFar < 30 || i + 4 > line.size() || (i % 4) != 0) continue;
            for (float sd : {-1.0f, 1.0f}) {
              if (u(rng) < 0.2f) continue;
              Vector3 hq = Vector3Add(line[i], Vector3Scale(right[i], sd * (laneHalf + 6.5f + 1.5f * u(rng))));
              if (!t.inside(hq.x, hq.z, 8) || t.roadDistAt(hq.x, hq.z) < hw + 8 || t.coast.past(hq.x, hq.z) > -6) continue;
              bool room = true;
              for (const Vector3& o : houses) room = room && Vector3Distance(o, hq) > 11.5f;
              for (size_t j = 0; j < line.size() && room; j += 2) room = Vector3Distance({line[j].x, 0, line[j].z}, {hq.x, 0, hq.z}) > laneHalf + 5;
              if (!room) continue;
              const float yaw = faceYaw(Vector3Scale(right[i], -sd)) + (u(rng) - 0.5f) * 0.15f;
              const Vector3 fw{std::sin(yaw), 0, std::cos(yaw)}, rt{fw.z, 0, -fw.x};
              float lo = 1e9f, hi = -1e9f;
              for (float dx : {-4.5f, 4.5f})
                for (float dz : {-4.0f, 4.0f}) {
                  float h = t.surfaceAt(hq.x + rt.x * dx + fw.x * dz, hq.z + rt.z * dx + fw.z * dz);
                  lo = std::min(lo, h), hi = std::max(hi, h);
                }
              if (hi - lo > 4.5f || lo < t.waterY + 1.5f) continue;
              const float y = lo + 0.55f * (hi - lo);
              Soup sp;
              const Vector3 a = Vector3Add(hq, Vector3Scale(rt, -4.6f)), b = Vector3Add(hq, Vector3Scale(rt, 4.6f));
              slab(sp, a, b, 4.1f, lo - 0.4f, y + 0.05f, lo - 0.4f, y + 0.05f, stone);
              putBoth(soup, hq, sp);
              houses.push_back(hq);
              // (On its 9.2 m plinth: the cottage or the two-storey one, not the long ones.)
              std::string hn = u(rng) < 0.65f ? (u(rng) < 0.7f ? "cottage_white" : "cottage_spring") : "croft";
              if (hn != "croft" && hash01(int(hq.x), int(hq.z), 77u) < 0.5f) hn += "_3";
              putModel(soup, hn, place({hq.x, y - 0.15f, hq.z}, yaw), hq, 0.9f + 0.15f * u(rng));
            }
          }
          // The slipway: down the sand from the lane's end into the water.
          {
            Soup sp;
            const Color concrete = mix3(hex(0x9b968c), B.sand, 0.2f);
            Vector3 d = Vector3Normalize({H.x - line[line.size() - 2].x, 0, H.z - line[line.size() - 2].z});
            for (float o = 0; o < 34; o += 2) {
              Vector3 a = Vector3Add(H, Vector3Scale(d, o)), b = Vector3Add(H, Vector3Scale(d, o + 2));
              float ya = t.surfaceAt(a.x, a.z), yb = t.surfaceAt(b.x, b.z);
              if (ya < t.waterY - 1.2f) break;
              slab(sp, a, b, 2.2f, ya - 0.5f, ya + 0.12f, yb - 0.5f, yb + 0.12f, concrete);
            }
            putBoth(soup, H, sp);
          }
          // The quay: a granite arm from the cove's side out round the
          // harbour, its top a few metres over the water, a parapet on the
          // sea side.
          const float armSide = leg > 0 ? -1.0f : 1.0f;
          std::vector<Vector3> arm;
          for (float d = -6; d <= 70; d += 4) {
            const float bend = d > 34 ? (d - 34) * 0.75f : 0;
            arm.push_back(Vector3Add(Vector3Add(H, Vector3Scale(along, armSide * (34 - bend))), Vector3Scale(out, std::min(d, 34 + (d - 34) * 0.35f))));
          }
          {
            Soup sp;
            for (size_t i = 0; i + 1 < arm.size(); i++) {
              const float topA = std::max(t.waterY + 3.4f, t.surfaceAt(arm[i].x, arm[i].z) + 0.4f);
              const float topB = std::max(t.waterY + 3.4f, t.surfaceAt(arm[i + 1].x, arm[i + 1].z) + 0.4f);
              const Color k = shade(granite, 0.95f + 0.1f * hash01(int(i), 7, 5));
              slab(sp, arm[i], arm[i + 1], 2.6f, t.waterY - 6, topA, t.waterY - 6, topB, k);
              // The parapet, on the open sea's side.
              const Vector3 dd = Vector3Normalize({arm[i + 1].x - arm[i].x, 0, arm[i + 1].z - arm[i].z});
              const Vector3 nn = Vector3Scale(Vector3{-dd.z, 0, dd.x}, armSide * 2.2f);
              slab(sp, Vector3Add(arm[i], nn), Vector3Add(arm[i + 1], nn), 0.4f, topA - 0.1f, topA + 1.1f, topB - 0.1f, topB + 1.1f, shade(k, 0.9f));
            }
            putBoth(soup, H, sp);
          }
          // Boats: pulled up on the sand by the slip, and moored in the
          // harbour's lee.
          int up = 0, moored = 0;
          for (int k = 0; k < 400 && (up < 3 || moored < 4); k++) {
            Vector3 p = Vector3Add(Vector3Add(H, Vector3Scale(along, armSide * (4 + 26 * u(rng)))), Vector3Scale(out, 4 + 40 * u(rng)));
            const float h = t.surfaceAt(p.x, p.z);
            bool roomy = true;
            for (const Vector3& o : arm) roomy = roomy && Vector3Distance({o.x, 0, o.z}, {p.x, 0, p.z}) > 6;
            if (!roomy || !t.inside(p.x, p.z, 4)) continue;
            if (h > t.waterY + 0.5f && h < t.waterY + 2.5f && up < 3) {
              // (Bow up the sand, the keel on it: the waterline is the model's floor.)
              p.y = h + 0.42f;
              putModel(soup, "fishingboat_" + std::to_string(up % 2), place(p, faceYaw(Vector3Negate(out)) - PI / 2 + (u(rng) - 0.5f) * 0.6f), p);
              up++;
            } else if (h < t.waterY - 1.5f && moored < 4) {
              p.y = t.waterY;
              putModel(soup, "fishingboat_" + std::to_string((moored + 1) % 2), place(p, faceYaw(along) + (u(rng) - 0.5f) * 0.8f), p);
              moored++;
            }
          }
        }
      }
    }
    // A fingerpost where the trail leaves the lane, on the trail's side of
    // the junction, its arm pointing up the trail: a bridleway's sign.
    for (int end = 0; end < 2; end++) {
      const float s = end ? l1 + 6 : l0 - 6, dir = end ? 1.0f : -1.0f;
      const RoadPoint rp = road.at(s);
      const float side = hash01(int(st.from), end, 91) < 0.5f ? -1.0f : 1.0f;
      Vector3 foot = Vector3Add(rp.pos, Vector3Scale(rp.right, side * 1.6f));
      foot.y = t.surfaceAt(foot.x, foot.z) - 0.1f;
      const Color wood = mix3(hex(0x7a6248), B.verge, 0.15f), arm = hex(0xe8e2d2);
      const Vector3 f = Vector3Scale(rp.forward, dir), r = rp.right;
      Soup sp;
      auto box = [&](Vector3 c, Vector3 ax, Vector3 ay, Vector3 az, Color k) {  // centre, half-extent axes
        Vector3 v[8];
        for (int i = 0; i < 8; i++)
          v[i] = Vector3Add(c, Vector3Add(Vector3Scale(ax, i & 1 ? 1.0f : -1.0f),
                                          Vector3Add(Vector3Scale(ay, i & 2 ? 1.0f : -1.0f), Vector3Scale(az, i & 4 ? 1.0f : -1.0f))));
        const int q[5][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {1, 5, 7, 3}};
        for (const auto& k4 : q) sp.quad(v[k4[0]], v[k4[1]], v[k4[2]], v[k4[3]], k);
        sp.quad(v[0], v[2], v[6], v[4], k);
      };
      const Vector3 up{0, 1, 0};
      box(Vector3Add(foot, {0, 0.75f, 0}), Vector3Scale(f, 0.05f), Vector3Scale(up, 0.85f), Vector3Scale(r, 0.05f), wood);
      // The arm: out over the trail's way, a cream board on it.
      Vector3 c = Vector3Add(Vector3Add(foot, {0, 1.42f, 0}), Vector3Scale(f, 0.32f));
      box(c, Vector3Scale(f, 0.3f), Vector3Scale(up, 0.07f), Vector3Scale(r, 0.025f), wood);
      box(Vector3Add(c, Vector3Scale(f, 0.02f)), Vector3Scale(f, 0.24f), Vector3Scale(up, 0.05f), Vector3Scale(r, 0.03f), arm);
      putBoth(soup, foot, sp);
    }
  }
  // A path from a garden's gate (at g, the house's front fwd) out to the street.
  auto path = [&](Vector3 g, Vector3 fwd, float len) {
    if (len < 0.4f) return;
    const Vector3 side{fwd.z, 0, -fwd.x};
    const Color gravel = mix3(B.verge, hex(0xa89f8e), 0.5f);
    Soup sp;
    const int n = std::max(1, int(std::ceil(len / 1.2f)));
    for (int i = 0; i < n; i++) {
      auto at = [&](float f, float o) {
        Vector3 v = Vector3Add(Vector3Add(g, Vector3Scale(fwd, f)), Vector3Scale(side, o));
        v.y = t.surfaceAt(v.x, v.z) + 0.04f;
        return v;
      };
      float f0 = len * float(i) / float(n), f1 = len * float(i + 1) / float(n);
      sp.quad(at(f0, -0.55f), at(f0, 0.55f), at(f1, 0.55f), at(f1, -0.55f), gravel, mat(Material::Dirt));
    }
    putBoth(soup, g, sp);
  };
  for (float side : {-1.0f, 1.0f})
    for (float s = st.from + 45 + 10 * u(rng); s < st.to - 45; s += 13 + 9 * u(rng)) {
      if (u(rng) < 0.14f) continue;  // a gap: a garden, a lane
      RoadPoint rp = road.at(s);
      if (rp.hairpin > 0.05f || t.form.bridgeAt(s, 12)) continue;
      for (int row = 0; row < 2; row++) {
        if (row == 1 && u(rng) > 0.3f) break;
        float off = hw + 8.5f + 3.5f * u(rng) + 17 * row;
        Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * off));
        if (!t.inside(q.x, q.z, 8) || t.roadDistAt(q.x, q.z) < hw + 7 || t.normalAt(q.x, q.z).y < 0.9f || t.gullyAt(q.x, q.z) > 0.01f) continue;
        bool onHarbourLane = false;
        for (size_t j = 0; j < harbourLane.size(); j += 2)
          onHarbourLane = onHarbourLane || Vector3Distance({harbourLane[j].x, 0, harbourLane[j].z}, {q.x, 0, q.z}) < laneHalf + 6;
        if (onHarbourLane) continue;
        const float y = houseSite(t, q, rp.pos);
        if (std::isnan(y)) continue;
        // (A seaside village's houses are ordinary stone and whitewashed
        // cottages, as in a Cornish or Devon fishing village; beach huts are on
        // the beach: biomeExtras.)
        const float pick = u(rng);
        const std::string name = housePlan(B.id == BiomeId::Coast || B.cliffs ? (pick < 0.4f ? "cottage_white" : pick < 0.6f ? "cottage_spring" : "croft") : B.house.pick(pick), q);
        const float scale = 0.9f + 0.2f * u(rng);
        const float yaw = faceYaw(Vector3Scale(rp.right, -side)) + (u(rng) - 0.5f) * 0.25f;
        putModel(soup, name, place({q.x, y - 0.2f, q.z}, yaw), q, scale);
        // A front garden (the front row's): walled in stone or mud brick,
        // or fenced in timber, from beside the house to the road's verge,
        // with a gap at the front for the gate. Not for a beach hut, an
        // open fale or a jungle longhouse.
        const bool stone = name.rfind("cottage", 0) == 0 || name.rfind("farmhouse", 0) == 0 || name.rfind("croft", 0) == 0 ||
                           name.rfind("chalet", 0) == 0;
        const bool mud = name.rfind("adobe", 0) == 0 || name.rfind("kasbah", 0) == 0;
        const bool fence = name.rfind("cabin", 0) == 0 || name.rfind("villa", 0) == 0 || name.rfind("dunehouse", 0) == 0;  // (a timber fence: an NZ villa's, a Dutch house's)
        if (row == 0 && (stone || mud || fence)) {
          const Vector3 fwd{std::sin(yaw), 0, std::cos(yaw)}, rt{fwd.z, 0, -fwd.x};
          const float street = trail ? laneHalf + 0.9f : hw + 2.4f;  // where the garden stops, from the middle
          const float front = off - street;  // to the verge, along fwd
          auto P = [&](float x, float z) { return Vector3Add(q, Vector3Add(Vector3Scale(rt, x), Vector3Scale(fwd, z))); };
          if (front > 4.8f) {
            const float hx = std::max(5.6f, houseHalfWidth(name) * scale + 1.0f), back = -5.5f, gate = 0.75f;  // (round the house's ends)
            Color k = mud ? mix3(B.rockA, hex(0xd9c2a0), 0.6f) : fence ? hex(0x8a7560) : mix3(B.rockA, hex(0xb8b2a6), 0.5f);
            float h = fence ? 1.0f : mud ? 1.1f : 0.85f;
            // (None across the verge where the road bends towards it.)
            auto run = [&](Vector3 a, Vector3 b) {
              for (float f : {0.0f, 0.5f, 1.0f})
                if (t.roadDistAt(a.x + (b.x - a.x) * f, a.z + (b.z - a.z) * f) < hw + 1.3f) return;
              if (fence || mud || !gWallsOn) return boundary(soup, t, a, b, h, fence, k);
              // A cottage garden's wall: dry stone in rough courses, copes
              // on edge along its top (walls.h), kept up.
              WallLook l;
              l.kind = WallLook::Coursed, l.height = h - 0.15f, l.base = 0.62f, l.top = 0.44f, l.stone = k;
              l.lichenAmt = 0.25f, l.ruin = 0;
              buildWall(soup, t, {a, b}, l, uint32_t(std::fabs(a.x * 13 + a.z * 7)) + 7717u, [](float, float) { return WallCut::None; },
                        [](float, float) { return true; }, nullptr);
            };
            run(P(-hx, front), P(-gate, front));
            run(P(gate, front), P(hx, front));
            run(P(-hx, back), P(-hx, front));
            run(P(hx, back), P(hx, front));
            run(P(-hx, back), P(hx, back));
            // Its path, from the gate out to the street (on a road, to the
            // verge's gravel; on a trail, to the lane).
            path(P(0, front), fwd, street - (trail ? laneHalf : hw + kVerge) + 0.1f);
            path(P(0, 4.0f), fwd, front - 4.0f);  // and up the garden to the door
          }
        }
      }
    }
}
}  // namespace

// A long low model (a row of a crop: +X along it) laid on sloping ground:
// turned along dir and tipped to the land's fall along its length (half
// of it is `half` metres) and across its width, so neither end is left in
// the air or under the ground.
Matrix layAlong(const Terrain& t, Vector3 p, Vector3 dir, float half, float halfWidth) {
  Vector3 side{-dir.z, 0, dir.x};
  auto at = [&](Vector3 d, float k) { return Vector3{p.x + d.x * k, t.heightAt(p.x + d.x * k, p.z + d.z * k), p.z + d.z * k}; };
  Vector3 a = at(dir, half), b = at(dir, -half);
  Vector3 x = Vector3Normalize(Vector3Subtract(a, b));
  Vector3 z = Vector3Normalize(Vector3Subtract(at(side, halfWidth), at(side, -halfWidth)));
  Vector3 y = Vector3Normalize(Vector3CrossProduct(z, x));
  z = Vector3CrossProduct(x, y);
  // Between the ends' height and the middle's, where the land bends.
  float lift = ((a.y + b.y) / 2 - t.heightAt(p.x, p.z)) / 2;
  Matrix m = MatrixIdentity();
  m.m0 = x.x, m.m1 = x.y, m.m2 = x.z;
  m.m4 = y.x, m.m5 = y.y, m.m6 = y.z;
  m.m8 = z.x, m.m9 = z.y, m.m10 = z.z;
  m.m12 = p.x, m.m13 = p.y + lift, m.m14 = p.z;
  return m;
}

// What a deer or a zebra could walk into, as far out from the line as any roams.
void Scenery::noteStanding(const Terrain& t) {
  constexpr float kRoam = 220;
  std::vector<Vector3> walls;
  walls.swap(standing);  // (stoneWalls' own, noted as they were laid)
  auto put = [&](float x, float z, float r) {
    if (t.roadDistAt(x, z) < kRoam) standing.push_back({x, r, z});
  };
  for (const Vector3& w : walls) put(w.x, w.z, -w.y);  // (low: what a deer leaps)
  for (const Vector2& p : treeSpots) put(p.x, p.y, 0.4f);
  for (const Vector4& q : scatter)
    if (q.z > 0.8f) put(q.x, q.y, q.z);
  for (const House& h : houses) put(h.p.x, h.p.z, 9.0f);
  standing.shrink_to_fit();
}

void Scenery::noteGround() {
  groundSoup = TiledSoup{64};
  const TiledSoup& all = soup;
  for (const Soup* s : all.soups()) {
    if (s->uv.size() != s->pos.size() || s->mat.size() != s->pos.size()) continue;
    for (size_t i = 0; i + 2 < s->pos.size(); i += 3) {
      bool land = true;
      for (size_t v = i; v < i + 3; v++) land = land && s->uv[v].x > 1.5f && s->mat[v] >= mat(Material::Rock) && s->mat[v] <= mat(Material::Snow);
      if (!land) continue;
      Soup& to = groundSoup.at(s->pos[i]);
      to.tri(s->pos[i], s->pos[i + 1], s->pos[i + 2], &s->col[i], &s->mat[i]);
      const size_t n = to.pos.size() - 3;
      to.uv.resize(n + 3), to.nrm.resize(n + 3), to.blend.resize(n + 3);
      for (size_t v = 0; v < 3; v++) {
        to.uv[n + v] = s->uv[i + v];
        to.nrm[n + v] = i + v < s->nrm.size() ? s->nrm[i + v] : Vector3{0, 0, 0};
        to.blend[n + v] = i + v < s->blend.size() ? s->blend[i + v] : uint16_t(0);
      }
    }
  }
  groundSoup.shrink();
}

void Scenery::upload() {
  UploadQueue q;
  queueUpload(q);
  q.run(0);
}

void Scenery::queueUpload(UploadQueue& q) {
  soup.queueUpload(tiles, q, false, &farGroups);  // full detail is streamed in round the rider
  groundSoup.queueUpload(groundTiles, q);
  tileAt.clear();
  for (size_t i = 0; i < tiles.size(); i++) tileAt[{tiles[i].kx, tiles[i].kz}].push_back(int(i));
  for (int k = 0; k < 2; k++) part("cloud_" + std::to_string(k)).queueUpload(clouds[k], q);
  grass.queueUpload(q);
  detail.queueUpload(q);
  treeLayer.queueUpload(q);
}

void Scenery::unload() {
  unloadTiles(tiles);
  tileAt.clear();
  unloadGroups(farGroups);
  unloadTiles(groundTiles);
  for (auto& m : clouds) UnloadMesh(m), m = Mesh{};
  grass.unload();
  detail.unload();
  treeLayer.unload();
}

// Tuscany's farms, Val d'Orcia style: a farmhouse alone on a rise back
// from the road, reached by a straight white gravel drive (the trees thread
// lines it with cypresses). On a road the drive runs to the road; on a
// trail, a farm has no business with singletrack, so its drive runs away
// from the trail to the map's edge instead, its own way out. Nothing else
// stands on a drive or in the yard.
std::vector<Scenery::Farm> planFarms(const Course& c, const Road& road, const Terrain& t, uint32_t seed) {
  std::vector<Scenery::Farm> out;
  const std::vector<TownWall> towns = townWalls(c, road, t);
  std::mt19937 rng(seed + 4421);
  std::uniform_real_distribution<float> u(0, 1);
  const float hw = road.width / 2;
  const bool trail = c.bike == Bike::Mtb;
  for (float s = 150 + 250 * u(rng); s < c.length - 150 && out.size() < 4; s += 330 + 400 * u(rng)) {
    const RoadPoint rp = road.at(s);
    if (t.form.at(s) && t.form.at(s)->kind == Setting::Village) continue;
    const float side = u(rng) < 0.5f ? -1.0f : 1.0f;
    // The highest level, dry site of a few back from the road.
    Vector3 best{};
    float bestY = -1e9f;
    for (int k = 0; k < 40; k++) {
      const float off = 80 + 130 * u(rng), along = (u(rng) - 0.5f) * 120;
      Vector3 q = Vector3Add(rp.pos, Vector3Add(Vector3Scale(rp.right, side * off), Vector3Scale(rp.forward, along)));
      if (!t.inside(q.x, q.z, 20) || t.roadDistAt(q.x, q.z) < hw + 60) continue;
      const float y = houseSite(t, q, rp.pos, 1.1f);
      if (std::isnan(y)) continue;
      if (y > t.treeLine || t.gullyAt(q.x, q.z) > 0.01f || townDist(towns, q.x, q.z) < 40) continue;
      bool far = true;  // (not on another farm)
      for (const auto& f : out) far = far && Vector3Distance(f.house, q) > 120;
      if (far && y > bestY) best = {q.x, y, q.z}, bestY = y;
    }
    if (bestY < -1e8f) continue;
    // The way out: towards the road, or (on a trail) straight away from it.
    Vector3 to = Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + 0.5f)));
    Vector3 dir = Vector3Normalize({to.x - best.x, 0, to.z - best.z});
    if (trail) dir = Vector3Scale(dir, -1);
    const float len = trail ? 4000.0f : Vector3Distance({best.x, 0, best.z}, {to.x, 0, to.z});
    const Vector3 rightOf{-dir.z, 0, dir.x};
    const float bend = (u(rng) - 0.5f) * 0.12f * len, start = 9;  // (from the yard's edge)
    Scenery::Farm f{best, faceYaw(dir), {}};
    bool ok = true;
    for (float d = start; d <= len + 0.01f; d += 3) {
      const float k = std::min(d / len, 1.0f);
      Vector3 v = Vector3Add(best, Vector3Add(Vector3Scale(dir, d), Vector3Scale(rightOf, bend * std::sin(3.14159f * k))));
      if (!t.inside(v.x, v.z, 1)) {
        if (!trail || f.drive.size() < 20) ok = false;  // (a trail's farm: its drive runs off the map)
        break;
      }
      // Not through water, and (on a trail) never across the trail.
      if (t.riverLandAt(v.x, v.z) > 0.05f || t.surfaceAt(v.x, v.z) < t.waterY + 0.3f) ok = false;
      if (trail && t.roadDistAt(v.x, v.z) < hw + 8) ok = false;
      if (!trail && d < len - 12 && t.roadDistAt(v.x, v.z) < hw + 4) ok = false;  // (another leg of the road)
      if (townDist(towns, v.x, v.z) < 6) ok = false;  // (nor through a town's wall)
      if (!ok) break;
      f.drive.push_back({v.x, t.surfaceAt(v.x, v.z), v.z});
    }
    if (ok && f.drive.size() >= 8) out.push_back(std::move(f));
  }
  return out;
}

std::atomic<bool> gLineup{false};

// A surveyed place's open heath in October (photos of the ridge above
// Lustleigh Cleave): bracken gone to rust, waist high, in drifts right up
// to the trail in places and lying back from it behind a lawn of bitten
// turf in others; here and there a low spreading oak the wind has kept
// down, a birch, a holly, a clump of gorse, a granite boulder.
void openHeath(const Course& c, const Terrain& t, TiledSoup& soup, Scenery& out, uint32_t seed, float density) {
  const HeightGrid& H = c.place->land->heath;
  auto heathAt = [&](float x, float z) { return H.covers(x + c.placeX, z + c.placeZ) ? H.at(x + c.placeX, z + c.placeZ) : 0.0f; };
  auto on = [&](float x, float z) { return Vector3{x, t.surfaceAt(x, z), z}; };
  // By the trail each plant; further back, where they close up into one
  // rust sheet, bigger and further apart.
  constexpr float kBeside = 26, kBack = 80;
  for (int far = 0; far < 2; far++) {
    const float step = far ? 1.9f : 0.95f;
    for (int ix = int(t.minX / step); ix < int(t.maxX / step); ix++)
      for (int iz = int(t.minZ / step); iz < int(t.maxZ / step); iz++) {
        const uint32_t sd = seed + 921 + uint32_t(far);
        const float x = (float(ix) + hash01(ix, iz, sd)) * step, z = (float(iz) + hash01(ix, iz, sd + 2)) * step;
        if (!t.inside(x, z, 3)) continue;
        const float rd = t.roadDistAt(x, z);
        if (far ? rd < kBeside || rd > kBack : rd > kBeside) continue;
        const float thick = brackenAt(c, x, z), r = hash01(ix, iz, sd + 4);
        // (The lawn along the trail: from a stride to several wide.)
        const float lawn = 0.9f + 3.2f * smoothstep(-0.2f, 0.3f, fbm(x * 0.045f, z * 0.045f, seed + 925, 2));
        if (r > thick * density * smoothstep(lawn * 0.7f, lawn * 1.2f, rd)) continue;
        const float r2 = hash01(ix, iz, sd + 6), edge = smoothstep(0.2f, 0.9f, thick);
        putDetail(out.detail, r2 < 0.6f ? "brackengeo_2" : "brackengeo_3", {x, t.surfaceAt(x, z) - 0.04f, z}, r2 * 60, (r2 < 0.6f ? 0.8f : 1.15f) * (0.65f + 0.4f * edge + 0.3f * r) * (far ? 1.45f : 1.0f),
                  0.86f + 0.26f * hash01(ix, iz, sd + 8), std::fmod(r * 13.7f, 1.0f), far ? 130.0f : 75.0f, true, rd < 9, 0.7f);
      }
  }
  constexpr float kPlot = 13;
  for (int ix = int(t.minX / kPlot); ix < int(t.maxX / kPlot); ix++)
    for (int iz = int(t.minZ / kPlot); iz < int(t.maxZ / kPlot); iz++) {
      const uint32_t sd = seed + 941;
      const float x = (float(ix) + hash01(ix, iz, sd)) * kPlot, z = (float(iz) + hash01(ix, iz, sd + 1)) * kPlot, r = hash01(ix, iz, sd + 2), r2 = hash01(ix, iz, sd + 3);
      if (!t.inside(x, z, 6) || heathAt(x, z) < 0.6f || t.roadDistAt(x, z) < 4.5f || t.roadDistAt(x, z) > 260) continue;
      // (Trees come in loose groups, spreading out from the wood's edge.)
      const float near = smoothstep(0.0f, 0.35f, fbm(x * 0.012f, z * 0.012f, seed + 943, 2)) + 0.8f * woodsAt(c, x, z);
      const Vector3 p = on(x, z);
      const std::string v = std::to_string(int(r2 * 97) % 2);
      if (r < 0.05f + 0.2f * near) putTree(out.treeLayer, soup, "oakau_" + v, {p.x, p.y - 0.1f, p.z}, r2 * 40, 0.32f + 0.2f * r2, 0.92f + 0.14f * r2);
      else if (r < 0.08f + 0.3f * near) putTree(out.treeLayer, soup, "silverbirchau_" + v, {p.x, p.y - 0.1f, p.z}, r2 * 40, 0.35f + 0.25f * r2, 0.95f + 0.1f * r2);
      else if (r > 0.95f) putTree(out.treeLayer, soup, (r2 < 0.5f ? "hollybush_" : "bramble_") + v, {p.x, p.y - 0.05f, p.z}, r2 * 40, 0.8f + 0.4f * r2, 0.9f, kShrubNear, kShrubLite);
      else if (r > 0.87f)
        for (int k = 0; k < 3; k++) {
          const Vector3 q = on(x + 2.2f * (hash01(ix * 3 + k, iz, sd + 5) - 0.5f), z + 2.2f * (hash01(ix * 3 + k, iz, sd + 6) - 0.5f));
          putModel(soup, "gorse_" + v, place({q.x, q.y - 0.1f, q.z}, r2 * 40 + float(k), 0.55f + 0.35f * hash01(k, ix, sd + 7)), q, 0.85f, true);
        }
      else if (r > 0.80f) putModel(soup, "rock_" + std::to_string(int(r2 * 4.99f)), place({p.x, p.y - 0.2f, p.z}, r2 * 40, 0.6f + 0.9f * r2), p, 1, false);
    }
}

// A real place's lines of one kind that come onto the stage's land, in
// pieces of it: points about every 1.3 m.
std::vector<std::vector<Vector3>> mappedLines(const Course& c, const Terrain& t, const char* kind) {
  std::vector<std::vector<Vector3>> out;
  for (const RealPlace::Line& l : c.place->lines) {
    if (l.kind != kind) continue;
    std::vector<Vector3> run;
    auto flush = [&] {
      if (run.size() > 3) out.push_back(run);
      run.clear();
    };
    for (size_t i = 0; i + 1 < l.pts.size(); i++) {
      const Vector2 a = l.pts[i], b = l.pts[i + 1];
      const int n = std::max(1, int(std::lround(std::hypot(b.x - a.x, b.y - a.y) / 1.3f)));
      for (int k = 0; k < n + int(i + 2 == l.pts.size()); k++) {
        const float x = a.x + (b.x - a.x) * float(k) / float(n) - c.placeX, z = a.y + (b.y - a.y) * float(k) / float(n) - c.placeZ;
        if (t.inside(x, z, 4)) run.push_back({x, 0, z});
        else flush();
      }
    }
    flush();
  }
  return out;
}

// A real place's lanes and farm tracks on the stage's land.
struct MappedLane {
  std::vector<Vector3> mid;
  float half = 1.5f;
  bool tarmac = true, stoned = false;
};
std::vector<MappedLane> mappedLanes(const Course& c, const Terrain& t) {
  std::vector<MappedLane> out;
  if (!c.surveyed()) return out;
  for (const RealPlace::Line& l : c.place->lines) {
    if (l.kind != "lane" && l.kind != "track") continue;
    Course one = c;
    auto only = std::make_shared<RealPlace>();
    only->lines = {l};
    one.place = only;
    for (auto& run : mappedLines(one, t, l.kind.c_str()))
      out.push_back({std::move(run), l.half, l.kind == "lane" && l.surface.rfind("asphalt", 0) == 0, l.surface == "compacted" || l.surface == "gravel" || l.surface == "fine_gravel"});
  }
  return out;
}

// Laid on the land: a lane in worn tarmac, a car wide, mud and moss down
// its middle and its edges crumbling into the banks; a farm track as two
// wheel ways of rolled stone with grass between (photos of the track to
// Foxworthy), on an unmade one bare earth. Where the trail runs along one,
// it is laid to the trail's own line.
void layLanes(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup) {
  const Color tar = hex(0x5b5a57), grit = hex(0x8b8374), earth = mix3(hex(0x6b5a45), B.verge, 0.25f), moss = hex(0x5a6436);
  int li = 0;
  const std::vector<MappedLane> lanes = mappedLanes(c, t);
  // (Where the tarmac gives out onto a track or the trail, not where the map only splits one lane in two.)
  auto givesOut = [&](const MappedLane& l, Vector3 e) {
    if (!l.tarmac || t.roadDistAt(e.x, e.z) > 6) return false;
    for (const MappedLane& o : lanes)
      if (&o != &l && o.tarmac)
        for (const Vector3& q : o.mid)
          if (std::hypot(q.x - e.x, q.z - e.z) < 2.0f) return false;
    return true;
  };
  for (const MappedLane& l : lanes) {
    li++;
    const size_t n = l.mid.size();
    const bool out0 = givesOut(l, l.mid.front()), out1 = givesOut(l, l.mid.back());
    std::vector<float> cols;  // offsets of the strip's columns
    if (l.tarmac) cols = {-l.half - 0.4f, -l.half, -0.22f, 0, 0.22f, l.half, l.half + 0.4f};
    else cols = {-1.2f, -1.0f, -0.55f, -0.35f, 0.35f, 0.55f, 1.0f, 1.2f};
    const int m = int(cols.size());
    std::vector<Vector3> p(n * size_t(m));
    std::vector<Color> k(p.size());
    std::vector<uint8_t> mt(p.size());
    std::vector<char> off(n, 0);
    for (size_t i = 0; i < n; i++) {
      const Vector3 a = l.mid[i > 1 ? i - 2 : 0], b = l.mid[std::min(i + 2, n - 1)], at = l.mid[i];
      const Vector3 f = Vector3Normalize({b.x - a.x, 0, b.z - a.z}), right{-f.z, 0, f.x};
      const float s = t.roadSAt(at.x, at.z), near = t.roadDistAt(at.x, at.z) < 8 ? road.distTo(at.x, at.z, s) : 99.0f;
      off[i] = t.onChannel(at.x, at.z) || (near < 4 && t.form.bridgeAt(s, 3));
      for (int q = 0; q < m; q++) {
        const size_t v = i * size_t(m) + size_t(q);
        const float wander = 0.12f * fbm(at.x * 0.3f + float(q) * 5, at.z * 0.3f, uint32_t(li) + 91, 2);
        const float o = cols[size_t(q)] + (q == 0 || q == m - 1 || !l.tarmac ? wander : 0.0f);
        p[v] = {at.x + right.x * o, 0, at.z + right.z * o};
        const bool rim = q == 0 || q == m - 1;
        const float rise = 0.045f + 0.003f * float(li % 5);
        p[v].y = t.surfaceAt(p[v].x, p[v].z) + (rim ? -0.02f : rise);
        // (Over the trail's own ribbon, and only there: a lane that ends
        // across the trail keeps to the land each side of it.)
        if (near < 3 && l.tarmac && !rim) {
          const float vs = t.roadSAt(p[v].x, p[v].z);
          if (road.distTo(p[v].x, p[v].z, vs) < road.width / 2 + 0.35f) p[v].y = std::max(p[v].y, road.at(vs).pos.y + rise + 0.05f);
        }
        const float var = 0.93f + 0.14f * hash01(int(i), q, uint32_t(li) + 17), patch = fbm(p[v].x * 0.35f, p[v].z * 0.35f, 97, 2);
        // (A track that gives out at a gate or a field's edge fades into the grass.)
        const float fade = l.tarmac ? 1.0f : smoothstep(0.0f, 7.0f, float(std::min(i, n - 1 - i)) + (near < 6 ? 8.0f * smoothstep(6.0f, 2.0f, near) : 0.0f));
        if (l.tarmac) {
          k[v] = rim ? shade(earth, var) : q == m / 2 ? mix3(shade(tar, var), mix3(earth, moss, 0.5f), 0.35f + 0.5f * patch) : shade(tar, var);
          mt[v] = mat(rim ? Material::Dirt : Material::Asphalt);
          // (Its broken end: tarmac, then grit, then the ground.)
          const float left = std::min(out0 ? float(i) : 99.0f, out1 ? float(n - 1 - i) : 99.0f) + 1.6f * (hash01(int(i / 2), q, uint32_t(li) + 23) - 0.5f);
          if (left < 3.2f) {
            const Terrain::LandLook L = t.landLookAt(p[v].x, p[v].z);
            const float w = smoothstep(3.2f, 0.6f, left);
            k[v] = mix3(k[v], mix3(grit, L.col, 0.6f * w), w);
            if (w > 0.45f) mt[v] = mat(Material::Dirt);
            if (i == 0 || i == n - 1) p[v].y = std::min(p[v].y, t.surfaceAt(p[v].x, p[v].z) + 0.01f);
          }
        } else {
          const bool edge = q == 0 || q == m - 1 || q == 3 || q == 4;
          const Terrain::LandLook L = t.landLookAt(p[v].x, p[v].z);
          k[v] = mix3(L.col, shade(edge ? mix3(L.col, earth, 0.25f) : l.stoned ? mix3(grit, earth, 0.3f + 0.4f * patch) : earth, var), fade);
          mt[v] = (edge || fade < 0.35f) && L.m0 && !isPlantMaterial(L.m0) ? L.m0 : mat(Material::Dirt);
        }
      }
    }
    for (size_t from = 0; from + 1 < n; from += 24) {
      Soup s;
      for (size_t i = from; i < std::min(from + 24, n - 1); i++) {
        if (off[i] || off[i + 1]) continue;
        for (int q = 0; q + 1 < m; q++) {
          if (!l.tarmac && q == 3) continue;  // (the grass between the wheels)
          const size_t v[4] = {i * size_t(m) + size_t(q), (i + 1) * size_t(m) + size_t(q), (i + 1) * size_t(m) + size_t(q) + 1, i * size_t(m) + size_t(q) + 1};
          for (const auto& tr : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
            const size_t a = v[size_t(tr[0])], b = v[size_t(tr[1])], d = v[size_t(tr[2])];
            const Color k3[3] = {k[a], k[b], k[d]};
            const uint8_t m3[3] = {mt[a], mt[b], mt[d]};
            s.tri(p[a], p[b], p[d], k3, m3);
            s.nrm.resize(s.pos.size());
            for (int e = 1; e <= 3; e++) s.nrm[s.pos.size() - size_t(e)] = t.normalAt(p[a].x, p[a].z);
          }
        }
      }
      if (!s.pos.empty()) putBoth(soup, l.mid[from], s);
    }
  }
}

// A real place's buildings, on their mapped plans: a house of a cottage's
// size as one of the cottages, the farms' long houses and barns made to
// measure (mapped.h). Nothing grows where they stand.
void putBuildings(const Course& c, const Terrain& t, TiledSoup& soup, WallMap* map, std::vector<Vector3>* clearings) {
  int bi = 0;
  for (const RealPlace::Building& b : c.place->buildings) {
    bi++;
    const float x = b.p.x - c.placeX, z = b.p.y - c.placeZ, hx = b.w / 2, hz = b.d / 2;
    if (!t.inside(x, z, hx + 6)) continue;
    const float cs = std::cos(b.yaw), sn = std::sin(b.yaw);
    float lo = 1e9f, hi = -1e9f;
    for (float a = -1; a <= 1; a += 0.5f)
      for (float e = -1; e <= 1; e += 0.5f) {
        const float qx = x + cs * a * hx + sn * e * hz, qz = z - sn * a * hx + cs * e * hz, h = t.surfaceAt(qx, qz);
        lo = std::min(lo, h), hi = std::max(hi, h);
        if (map) map->add({qx, 0, qz}, std::max(hx, hz) * 0.3f);
      }
    if (lo < t.waterY + 0.3f) continue;
    clearings->push_back({x, std::hypot(hx, hz) + 2.5f, z});
    if (hasPart(b.style)) {
      const Vector3 at{x, 0, z};
      const std::string name = housePlan(b.style, at);
      putModel(soup, name, place({x, std::min(lo + 0.65f, 0.5f * (lo + hi)), z}, b.yaw, std::clamp(b.w / (2 * houseHalfWidth(name)), 0.95f, 1.3f)), at);
      continue;
    }
    // (A long range down a slope steps down with it, a bay or two at a
    // time; each is cut into the hill at its back, no more than a step up
    // at its front.)
    const int steps = hi - lo > 1.4f ? std::max(1, int(std::lround(b.w / 9))) : 1;
    for (int k = 0; k < steps; k++) {
      const float along = b.w * ((float(k) + 0.5f) / float(steps) - 0.5f), w = b.w / float(steps), sx = x + cs * along, sz = z - sn * along;
      float l0 = 1e9f, h0 = -1e9f;
      for (float a = -1; a <= 1; a += 0.5f)
        for (float e = -1; e <= 1; e += 1) {
          const float h = t.surfaceAt(sx + cs * a * w / 2 + sn * e * hz, sz - sn * a * w / 2 + cs * e * hz);
          l0 = std::min(l0, h), h0 = std::max(h0, h);
        }
      const float rise = std::min(h0 - l0, 1.2f), base = l0 + 0.5f * (h0 - l0 - rise);
      const MappedPiece p = mappedBuilding(b.style, w, b.d, {sx, base, sz}, b.yaw, rise, uint32_t(bi) * 77 + 5 + uint32_t(k) * 13, int(k == 0) + 2 * int(k + 1 == steps));
      if (gHouses) gHouses->push_back({b.style, {sx, base, sz}, b.yaw});
      soup.at({sx, 0, sz}).append(p.full, MatrixIdentity());
      soup.farAt({sx, 0, sz}).append(p.lite, MatrixIdentity());
    }
  }
}

// Devon's hedge banks, where the map or the lidar has them: an earth bank
// faced with stone, grown over, thorn and holly and hazel along its top,
// here let up into a small tree; a gap where the trail or a lane goes through.
void hedgeBanks(const Course& c, const Road& road, const Terrain& t, TiledSoup& soup, Detail& trees, uint32_t seed, WallMap* map) {
  if (!hasPart("cornish_hedge")) return;
  int li = 0;
  for (const char* kind : {"bank", "hedge"})
    for (const std::vector<Vector3>& line : mappedLines(c, t, kind)) {
      li++;
      for (size_t i = 0; i + 3 < line.size(); i += 3) {
        const Vector3 a = line[i], b = line[i + 3], m = Vector3Lerp(a, b, 0.5f);
        const float len = std::hypot(b.x - a.x, b.z - a.z);
        if (len < 1) continue;
        if (t.roadDistAt(m.x, m.z) < 12 && std::min({road.distTo(a.x, a.z, t.roadSAt(a.x, a.z)), road.distTo(b.x, b.z, t.roadSAt(b.x, b.z)), road.distTo(m.x, m.z, t.roadSAt(m.x, m.z))}) < 2.3f) continue;
        if (gLine.onLane(m.x, m.z, 0.9f) || t.channelAt(m.x, m.z) > 0.1f || t.riverAt(m.x, m.z) > 0.1f || map->on(m.x, m.z, 0.2f)) continue;
        const float ya = t.surfaceAt(a.x, a.z), yb = t.surfaceAt(b.x, b.z), hh = 0.85f + 0.3f * hash01(int(i), li, seed + 71);
        // (Sheared, not tilted, down a slope: its stones stay upright.)
        Matrix lm = place({m.x, 0.5f * (ya + yb) - 0.12f, m.z}, alongYaw({b.x - a.x, 0, b.z - a.z}), 1);
        lm.m1 = (yb - ya) / len;
        soup.at(m).append(part("cornish_hedge"), MatrixMultiply(MatrixScale((len + 0.2f) / 4, hh, 1), lm));
        soup.farAt(m).append(partFar("cornish_hedge"), MatrixMultiply(MatrixScale((len + 0.2f) / 4, hh, 1), lm));
        const float top = 0.5f * (ya + yb) - 0.25f + 1.14f * hh, r = hash01(int(i), li, seed + 72);
        const char* const kTop[] = {"hollybush_", "bramble_", "greywillow_", "bramble_"};
        const std::string shrub = kTop[int(r * 3.99f)] + std::to_string(int(r * 97) % 2);
        if (hasPart(shrub)) {
          DetailPiece pc;
          pc.kind = trees.kind(shrub, true, true, 0, kShrubNear, kShrubLite);
          pc.at = {m.x, top, m.z}, pc.yaw = r * 40, pc.scale = 0.55f + 0.4f * hash01(int(i), li, seed + 73), pc.tint = 0.9f + 0.15f * r, pc.reach = 1e5f, pc.whole = true;
          trees.add(pc);
          soup.farAt(m).append(partFar(shrub, true), place(pc.at, pc.yaw, pc.scale), pc.tint, false, 0);
        }
      }
      for (const Vector3& p : line)
        if (t.roadDistAt(p.x, p.z) > 2.5f) map->add(p, 0.8f);
    }
}

// The dry-stone walls of a stage (walls.h). On the moor, Dartmoor's
// farmland: the intake wall along the hillside and the fields' walls
// below it, granite, lichened, a slumped stretch here and there; the trail
// goes through them at gateways, between granite posts. In the English
// woods, the old walls of fields the trees took back (Lustleigh Cleave's):
// mossy, mostly tumbled, the trail through their gaps.
// A real place's walls are its own: where its map and its lidar have them.
void stoneWalls(const Course& c, const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup, Detail& det, uint32_t seed, WallMap* map,
                std::vector<float>* gates, std::vector<Vector3>* standing) {
  const float hw = road.width / 2;
  const Landform& F = t.form;
  const bool woods = englishWoods(B.id);
  auto allowed = [&](float x, float z) {
    if (!t.inside(x, z, 8)) return false;
    const float y = t.surfaceAt(x, z);
    if (y < t.waterY + 1.0f || t.riverLandAt(x, z) > 0.05f) return false;
    // By the hillside's slope over 20 m, not the ground's under the wall:
    // a wall crosses a gully, down one side and up the other. (By the
    // point's own slope, the worn hillsides' gully sides (erosion.h)
    // broke the intake wall into stubs.)
    const float e = 10;
    const float gx = (t.surfaceAt(x + e, z) - t.surfaceAt(x - e, z)) / (2 * e), gz = (t.surfaceAt(x, z + e) - t.surfaceAt(x, z - e)) / (2 * e);
    return 1 / std::sqrt(1 + gx * gx + gz * gz) > 0.6f;  // (fell walls climb steep sides: up to 53 degrees over 20 m)
  };
  // How far from the trail's line, exactly: roadDistAt is the land grid's
  // guess (5-6 m cells), up to ~2.7 m over near the line, which on a
  // singletrack left walls standing across it beside their gateway.
  auto trailDist = [&](float x, float z) {
    const float rd = t.roadDistAt(x, z);
    if (rd > 40) return rd;
    const float d = road.distTo(x, z, t.roadSAt(x, z));
    // (Where two legs of the road meet the grid's s may be the other leg's.)
    return d > rd + 1.0f ? road.distTo(x, z, 0, float(road.pts.size())) : d;
  };
  auto cut = [&](float x, float z) {
    const float rd = trailDist(x, z);
    if (rd < hw + 1.7f) return WallCut::Gate;
    if (gLine.onLane(x, z, 1.5f)) return WallCut::Gap;
    if (t.riverLandAt(x, z) > 0.02f || t.channelAt(x, z) > 0.15f || t.surfaceAt(x, z) < t.waterY + 0.6f) return WallCut::Gap;
    if (rd < 80) {
      const float s = t.roadSAt(x, z);
      if (F.bridgeAt(s, 12) || F.weight(Setting::Village, s) > 0) return WallCut::Gap;
    }
    return WallCut::None;
  };
  auto detail = [&](float x, float z) { return t.roadDistAt(x, z) < 130; };
  WallLook look;
  look.kind = WallLook::Granite;
  look.stone = mix3(B.rockA, hex(0x8f8a80), 0.5f);
  look.lichen = hex(0xb9bca4);
  std::vector<std::vector<Vector3>> lines;
  if (c.surveyed()) {
    lines = mappedLines(c, t, "wall");
    look.height = 1.25f, look.ruin = 0.22f;
  } else if (woods) {
    lines = woodWalls(t, road, seed + 61, allowed);
    look.height = 1.15f, look.ruin = 0.5f;
    look.mossAmt = 0.75f, look.lichenAmt = 0.2f;
    look.moss = B.id == BiomeId::Spring ? hex(0x5c7a34) : hex(0x5f6e36);
    look.stone = mix3(B.rockA, hex(0x77736b), 0.5f);  // (damp, under the trees)
  } else {
    lines = fieldWalls(t, road, seed + 61, allowed);
    look.height = 1.25f, look.ruin = 0.12f;
  }
  WallStats st;
  // Its gateways: where each line meets the trail (for the tour, and the GPU probe's "gateway@moor").
  for (const auto& l : lines)
    for (size_t q = 0; q + 1 < l.size(); q++) {
      const float len = std::hypot(l[q + 1].x - l[q].x, l[q + 1].z - l[q].z);
      for (float f = 0; f < len; f += 1) {
        const Vector3 p = Vector3Lerp(l[q], l[q + 1], f / len);
        if (cut(p.x, p.z) == WallCut::None) standing->push_back({p.x, 0.9f, p.z});  // (for the herds: noteStanding)
        if (trailDist(p.x, p.z) > hw + 1.5f) continue;
        const float s = t.roadSAt(p.x, p.z);
        if (std::none_of(gates->begin(), gates->end(), [&](float g) { return std::fabs(g - s) < 20; })) gates->push_back(s);
      }
    }
  std::sort(gates->begin(), gates->end());
  if (std::getenv("WALLS_DEBUG")) {
    float best = 1e9f;
    for (const auto& l : lines)
      for (const Vector3& p : l) best = std::min(best, t.roadDistAt(p.x, p.z));
    std::printf("walls: nearest point to the road %.1f m (hw %.2f)\n", double(best), double(hw));
  }
  for (size_t i = 0; i < lines.size(); i++) {
    WallLook l = look;
    l.ruin = std::clamp(look.ruin + 0.25f * (hash01(int(i), 1, seed + 62) - 0.4f), 0.0f, 1.0f);
    l.height *= 0.9f + 0.2f * hash01(int(i), 2, seed + 62);
    bool damp = woods;
    if (c.surveyed()) {
      // (Under the trees mossed over and let go; out on the hill lichened, and most of it standing.)
      float shade = 0;
      for (const Vector3& p : lines[i]) shade += woodsAt(c, p.x, p.z) / float(lines[i].size());
      damp = shade > 0.45f;
      l.mossAmt = damp ? 0.75f : 0.12f, l.lichenAmt = damp ? 0.2f : 0.4f;
      l.moss = hex(0x5f6e36);
      if (damp) l.ruin = std::min(1.0f, l.ruin + 0.15f);
    }
    buildWall(soup, t, lines[i], l, seed * 131 + uint32_t(i) * 7919u, cut, detail, map, &st, &det, damp ? "woods" : "moor");
  }
  if (std::getenv("WALLS_DEBUG")) {
    std::printf("walls: %s %zu lines, %.0f m standing, %ld stones, %zu gateways\n", B.key, lines.size(), double(st.length), st.stones, gates->size());
    if (const char* dir = std::getenv("WALLS_DUMP")) {  // (a map of them: tools/walls_map.py)
      std::string path = std::string(dir) + "/walls-" + B.key + "-" + std::to_string(c.seed) + (c.bike == Bike::Mtb ? "-mtb" : "") + ".txt";
      if (FILE* f = std::fopen(path.c_str(), "w")) {
        std::fprintf(f, "block %g %g %g %g %g\n", double(t.minX), double(t.maxX), double(t.minZ), double(t.maxZ), double(t.waterY));
        for (float z = t.minZ; z <= t.maxZ; z += 8) {
          std::fprintf(f, "h");
          for (float x = t.minX; x <= t.maxX; x += 8) std::fprintf(f, " %.1f", double(t.surfaceAt(x, z)));
          std::fprintf(f, "\n");
        }
        std::fprintf(f, "road");
        for (size_t i = 0; i < road.pts.size(); i += 5) std::fprintf(f, " %.1f %.1f", double(road.pts[i].pos.x), double(road.pts[i].pos.z));
        std::fprintf(f, "\n");
        for (const auto& l : lines) {
          std::fprintf(f, "wall");
          for (const Vector3& p : l) std::fprintf(f, " %.1f %.1f", double(p.x), double(p.z));
          std::fprintf(f, "\n");
        }
        std::fclose(f);
      }
      // And the walls round where one first meets the trail, with the land
      // under them, as a .ply for a look in Blender (tools/walls_map.py).
      Vector3 focus{NAN, 0, NAN};
      for (const auto& l : lines) {
        for (size_t q = 0; q + 1 < l.size() && std::isnan(focus.x); q++)
          for (float f = 0; f < 1; f += 0.1f) {
            Vector3 p = Vector3Lerp(l[q], l[q + 1], f);
            if (t.roadDistAt(p.x, p.z) < hw + 1 && t.roadSAt(p.x, p.z) > 300) {
              focus = p;
              break;
            }
          }
        if (!std::isnan(focus.x)) break;
      }
      if (const char* at = std::getenv("WALLS_AT")) std::sscanf(at, "%f,%f", &focus.x, &focus.z);
      if (!std::isnan(focus.x)) {
        TiledSoup one(64, true);
        Detail stonesNear;
        for (size_t i = 0; i < lines.size(); i++) {
          bool nearIt = false;
          for (const Vector3& p : lines[i]) nearIt = nearIt || std::hypot(p.x - focus.x, p.z - focus.z) < 200;
          if (!nearIt) continue;
          WallLook l = look;
          l.ruin = std::clamp(look.ruin + 0.25f * (hash01(int(i), 1, seed + 62) - 0.4f), 0.0f, 1.0f);
          l.height *= 0.9f + 0.2f * hash01(int(i), 2, seed + 62);
          buildWall(one, t, lines[i], l, seed * 131 + uint32_t(i) * 7919u, cut, detail, nullptr, nullptr, &stonesNear, woods ? "woods" : "moor");
        }
        // Three files: the walls' cores (the photo's coordinates), their
        // stones (rock), and the land.
        struct Ply {
          std::vector<Vector3> p, n;
          std::vector<Vector2> uv;
          std::vector<Color> k;
        } ply[3];
        // (The instanced stones, laid out as the shader lays them.)
        Soup laid;
        for (const DetailPiece& pc : stonesNear.pieces) {
          if (std::hypot(pc.at.x - focus.x, pc.at.z - focus.z) > 60) continue;
          const Soup& m = part(stonesNear.kinds[size_t(pc.kind)].part);
          for (size_t v = 0; v < m.pos.size(); v += 3) {
            Vector3 P3[3], N3[3];
            const Vector2 T3[3] = {{0, 0}, {0, 0}, {0, 0}};
            for (int e = 0; e < 3; e++) {
              P3[e] = detailPoint(pc, m.pos[v + e]);
              N3[e] = Vector3Normalize(Vector3Subtract(detailPoint(pc, Vector3Add(m.pos[v + e], Vector3Scale(m.nrm[v + e], 0.01f / pc.scale))), P3[e]));
            }
            laid.tri(P3, N3, T3, shade(m.col[v], pc.tint), mat(Material::Rock));
            laid.col[laid.col.size() - 2] = shade(m.col[v + 1], pc.tint), laid.col[laid.col.size() - 1] = shade(m.col[v + 2], pc.tint);
          }
        }
        std::vector<const Soup*> all;
        for (const Soup* sp : one.soups()) all.push_back(sp);
        all.push_back(&laid);
        for (const Soup* sp : all)
          for (size_t v = 0; v < sp->pos.size(); v += 3) {
            const Vector3& a = sp->pos[v];
            if (std::hypot(a.x - focus.x, a.z - focus.z) > 60) continue;
            Ply& o = ply[!sp->mat.empty() && sp->mat[v] == mat(Material::Rock) ? 1 : 0];
            for (int e = 0; e < 3; e++) {
              o.p.push_back(sp->pos[v + e]), o.k.push_back(sp->col[v + e]);
              o.n.push_back(sp->nrm.empty() ? Vector3{0, 1, 0} : sp->nrm[v + e]);
              o.uv.push_back(sp->uv.empty() ? Vector2{0, 0} : sp->uv[v + e]);
            }
          }
        const float R = 60, cs = 1;
        for (float z = focus.z - R; z < focus.z + R; z += cs)
          for (float x = focus.x - R; x < focus.x + R; x += cs) {
            Vector3 a{x, t.surfaceAt(x, z), z}, b{x + cs, t.surfaceAt(x + cs, z), z}, c2{x + cs, t.surfaceAt(x + cs, z + cs), z + cs},
                d{x, t.surfaceAt(x, z + cs), z + cs};
            const bool onRoad = t.roadDistAt(x, z) < hw;
            const Color g = onRoad ? hex(0x8a6a4a) : B.grassA;
            for (const Vector3& v : {a, b, c2, a, c2, d})
              ply[2].p.push_back(v), ply[2].k.push_back(g), ply[2].n.push_back(t.normalAt(v.x, v.z)), ply[2].uv.push_back({0, 0});
          }
        const float y0 = t.surfaceAt(focus.x, focus.z);
        const char* part[3] = {"core", "stones", "land"};
        for (int q = 0; q < 3; q++) {
          std::string path = std::string(dir) + "/walls-" + B.key + "-" + std::to_string(c.seed) + (c.bike == Bike::Mtb ? "-mtb-" : "-") + part[q] + ".ply";
          FILE* f = std::fopen(path.c_str(), "w");
          if (!f) continue;
          const Ply& o = ply[q];
          std::fprintf(f, "ply\nformat ascii 1.0\nelement vertex %zu\nproperty float x\nproperty float y\nproperty float z\n"
                          "property float nx\nproperty float ny\nproperty float nz\nproperty float s\nproperty float t\n"
                          "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %zu\nproperty list uchar int vertex_indices\nend_header\n",
                       o.p.size(), o.p.size() / 3);
          // (Blender's z up: x, -z, y; about the focus.)
          for (size_t v = 0; v < o.p.size(); v++)
            std::fprintf(f, "%.3f %.3f %.3f %.3f %.3f %.3f %.4f %.4f %d %d %d\n", double(o.p[v].x - focus.x), double(-(o.p[v].z - focus.z)),
                         double(o.p[v].y - y0), double(o.n[v].x), double(-o.n[v].z), double(o.n[v].y), double(o.uv[v].x), double(-o.uv[v].y),
                         o.k[v].r, o.k[v].g, o.k[v].b);
          for (size_t v = 0; v < o.p.size(); v += 3) std::fprintf(f, "3 %zu %zu %zu\n", v, v + 1, v + 2);
          std::fclose(f);
        }
        const RoadPoint rp = road.at(t.roadSAt(focus.x, focus.z));
        std::printf("walls: focus %.1f,%.1f at s %.0f, trail heading %.2f,%.2f\n", double(focus.x), double(focus.z), double(t.roadSAt(focus.x, focus.z)),
                    double(rp.forward.x), double(rp.forward.z));
      }
    }
  }
  (void)c;
}

// The English woods' floor close to the trail, where the rider sees it from
// a metre or two (build_woodfloor2.py; after project file woodland-floor/
// reference-photos.jpg): fallen leaves leaf by leaf and twigs, lying along
// the slope over the litter drifts; leaves piled against the uphill side of
// the boulders (they slide and blow down and stop there) and moss on their
// shaded side; a cut stump now and then where the way was cleared, an older
// one rotting with bracket fungi further in; in spring, wood sorrel and wood
// anemone where the bluebells and ramsons aren't. Patchy, by noise: a thick
// drift, then bare litter, then a scatter.
void woodsFloorClose(Scenery& out, const Course& c, const Road& road, const Terrain& t, const Landform& F, uint32_t seed, float hw, float thin) {
  (void)road;
  const bool autumn = c.biome == BiomeId::Autumn;
  Detail& d = out.detail;
  auto woodAt = [&](float x, float z) {
    return smoothstep(0.25f, 0.6f, std::max(woodsAt(c, x, z), F.weight(Setting::Woods, t.roadSAt(x, z))));
  };
  auto fit = [&](float x, float z) {
    if (!t.inside(x, z, 3) || t.normalAt(x, z).y < 0.75f || t.gullyAt(x, z) > 0.5f) return false;
    if (t.surfaceAt(x, z) < t.waterY + 0.6f) return false;
    return F.weight(Setting::Village, t.roadSAt(x, z)) <= 0.3f;
  };
  // Leaves, twigs and the spring flowers, on a 1.25 m grid within 18 m of the way.
  for (float z = t.minZ; z < t.maxZ; z += 1.25f)
    for (float x = t.minX; x < t.maxX; x += 1.25f) {
      const int ix = int(std::floor(x * 8)), iz = int(std::floor(z * 8));
      const float px = x + (hash01(ix, iz, seed + 701) - 0.5f) * 1.1f, pz = z + (hash01(ix, iz, seed + 702) - 0.5f) * 1.1f;
      const float rd = t.roadDistAt(px, pz);
      if (rd > hw + 18 || rd < hw + 0.4f || !fit(px, pz)) continue;
      const float wood = woodAt(px, pz);
      if (wood < 0.2f) continue;
      const float r = hash01(ix, iz, seed + 703), k = hash01(ix, iz, seed + 704), rank = hash01(ix, iz, seed + 705);
      const float patch = smoothstep(-0.35f, 0.35f, fbm(px * 0.11f, pz * 0.11f, seed + 706, 2));
      float blue = 0, ram = 0;
      if (!autumn) springFloor(px, pz, c.seed, &blue, &ram);
      const float open = 1 - std::max(blue, ram);
      const Vector3 p{px, t.surfaceAt(px, pz), pz};
      // (Thickest along the way's edges, where the rider looks.)
      const float edge = 1 - smoothstep(hw + 4, hw + 12, rd);
      const float leaves = (autumn ? 0.4f + 0.4f * edge : (0.22f + 0.15f * edge) * open + 0.04f) * (0.25f + 1.1f * patch) * wood * thin;
      const float twigs = (0.07f + 0.05f * edge) * wood * thin;
      const float flowers = autumn ? 0.0f : 0.3f * open * smoothstep(0.45f, 0.8f, patch) * wood * thin;
      if (r < leaves) {
        putDetail(d, "leafgeo_" + std::to_string((autumn ? 0 : 2) + int(k * 97) % 2), p, k * 40, 0.9f + 0.45f * hash01(ix, iz, seed + 707),
                  0.85f + 0.25f * k, rank, 30);
      } else if (r < leaves + twigs && hasPart("twiggeo_0")) {
        putDetail(d, "twiggeo_" + std::to_string(int(k * 97) % 2), p, k * 40, 0.8f + 0.4f * k, 0.88f + 0.2f * k, rank, 25);
      } else if (r < leaves + twigs + flowers && hasPart("sorrelgeo_0")) {
        putDetail(d, std::fmod(fbm(px * 0.05f, pz * 0.05f, seed + 708, 1) + 2, 1.0f) < 0.5f ? "sorrelgeo_0" : "anemonegeo_0",
                  {p.x, p.y - 0.01f, p.z}, k * 40, 0.85f + 0.35f * k, 0.92f + 0.12f * k, rank, 35, true);
      }
    }
  // Stumps: cut where the way was cleared, close by it; an old one rotting further in.
  for (float z = t.minZ; z < t.maxZ; z += 4)
    for (float x = t.minX; x < t.maxX; x += 4) {
      const int ix = int(std::floor(x)), iz = int(std::floor(z));
      const float px = x + (hash01(ix, iz, seed + 711) - 0.5f) * 3.5f, pz = z + (hash01(ix, iz, seed + 712) - 0.5f) * 3.5f;
      const float rd = t.roadDistAt(px, pz);
      if (rd > hw + 35 || rd < hw + 1.2f || !fit(px, pz)) continue;
      const float wood = woodAt(px, pz), r = hash01(ix, iz, seed + 713), k = hash01(ix, iz, seed + 714);
      const bool cut = rd < hw + 10;
      if (r > (cut ? 0.035f : 0.012f) * wood * thin) continue;
      const Vector3 p{px, t.surfaceAt(px, pz) - 0.04f, pz};
      // (As it was scanned, moss, litter and all: the old ones, and some of those by the way.)
      const bool old = gDeadwood && hasPart("oldstump_0") && (!cut || (k > 0.6f && rd > hw + 2.2f));
      const std::string name = old ? "oldstump_0" : cut || !hasPart("stumpgeo_1") ? "stumpgeo_0" : "stumpgeo_1";
      const float sc = (old ? 1.6f : 1.0f) * (0.75f + 0.45f * k);
      const size_t had = d.pieces.size();
      putDetail(d, name, p, k * 40, sc, 0.9f + 0.15f * k, hash01(ix, iz, seed + 715), 60, false, true);
      if (d.pieces.size() > had) noteThing(name, place(p, k * 40, sc));
      // Moss creeping over its foot on one side, and the year's leaves caught against it.
      const float a = k * 6.2831853f;
      if (!old && k < 0.6f && hasPart("mossgeo_0"))
        putDetail(d, "mossgeo_" + std::to_string(int(k * 97) % 2), {px + std::cos(a) * 0.55f, p.y, pz + std::sin(a) * 0.55f}, a, 0.8f + 0.3f * k, 0.95f,
                  hash01(ix, iz, seed + 716), 35);
    }
  // Against the boulders: leaves piled on the uphill side, moss on the
  // shaded (north, -z) side. (The boulders are already placed: rocksToDetail.)
  std::vector<Vector4> rocks;
  for (const DetailPiece& pc : d.pieces) {
    const std::string& name = d.kinds[size_t(pc.kind)].part;
    if (name.rfind("rock_", 0) != 0) continue;
    const float size = partSize(name) * pc.scale;
    if (size < 0.5f || t.roadDistAt(pc.at.x, pc.at.z) > hw + 25) continue;
    rocks.push_back({pc.at.x, pc.at.y, pc.at.z, size});
  }
  for (const Vector4& rk : rocks) {
    const int ix = int(std::floor(rk.x * 3)), iz = int(std::floor(rk.z * 3));
    const float k = hash01(ix, iz, seed + 721);
    if (!fit(rk.x, rk.z) || woodAt(rk.x, rk.z) < 0.2f) continue;
    const Vector3 n = t.normalAt(rk.x, rk.z);
    const float len = std::hypot(n.x, n.z);
    // (n leans downhill: uphill is against it.)
    const float ux = len > 0.03f ? -n.x / len : std::cos(k * 6.2831853f), uz = len > 0.03f ? -n.z / len : std::sin(k * 6.2831853f);
    const float off = 0.45f * rk.w + 0.25f;
    for (int j = 0; j < 1 + int(rk.w > 1.2f); j++) {
      const float side = j ? 0.6f : 0.0f, qx = rk.x + (ux + uz * side) * off, qz = rk.z + (uz - ux * side) * off;
      if (fit(qx, qz))
        putDetail(d, "leafgeo_" + std::to_string((autumn ? 0 : 2) + (j + int(k * 97)) % 2), {qx, t.surfaceAt(qx, qz), qz}, k * 40 + float(j),
                  1.0f + 0.4f * k, 0.8f + 0.2f * k, hash01(ix, iz, seed + 722 + j), 35);
    }
    if (k < 0.55f && hasPart("mossgeo_0")) {
      const float qx = rk.x + 0.15f * (k - 0.3f) * rk.w, qz = rk.z - 0.42f * rk.w - 0.15f;
      if (fit(qx, qz))
        putDetail(d, "mossgeo_" + std::to_string(int(k * 97) % 2), {qx, t.surfaceAt(qx, qz), qz}, k * 40, 0.8f + 0.3f * k, 0.9f, hash01(ix, iz, seed + 725), 35);
    }
  }
}

// The Alpine stage's ground close to the way (build_alpinegeo.py; after
// project file alpine-detail-reference.jpg), each where it grows or falls:
// under the spruces, cones and needles, a dead limb now and then, bilberry
// in the shade; at the forest's edge and up to the tree line, alpenrose and
// dwarf juniper; on the open pasture, mountain avens and moss campion where
// the turf is thin; on rock, houseleeks in the cracks, scree chips below
// the steep faces; and along the way's edges, cobbles kicked aside, grey
// with lichen. Patchy, by noise, as in the woods.
void alpineFloor(Scenery& out, const Course& c, const Terrain& t, const Landform& F, uint32_t seed, float hw, float forestK) {
  Detail& d = out.detail;
  auto forestAt = [&](float x, float z) { return smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, seed + 2, 3)) * forestK; };
  auto fit = [&](float x, float z) {
    if (!t.inside(x, z, 3) || t.gullyAt(x, z) > 0.5f) return false;
    if (t.surfaceAt(x, z) < t.waterY + 0.8f || t.riverAt(x, z) > 0.5f) return false;
    return F.weight(Setting::Village, t.roadSAt(x, z)) <= 0.3f;
  };
  (void)c;
  // Small things on a 1.5 m grid within 22 m of the way; shrubs on a 3 m grid within 40 m.
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.5f, band = pass ? 40.0f : 22.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 731 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 733 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !fit(px, pz)) continue;
        const Vector3 n = t.normalAt(px, pz);
        const float y = t.surfaceAt(px, pz);
        if (y > t.snowLine - 10) continue;
        uint8_t m = 0;
        t.groundAt(px, pz, &m);
        const bool rock = m == mat(Material::Rock) || n.y < 0.72f;
        const float forest = y < t.treeLine ? forestAt(px, pz) : 0.0f;
        const float high = smoothstep(t.treeLine - 120, t.treeLine + 20, y);  // (towards and above the tree line)
        const float r = hash01(ix, iz, seed + 735 + pass), k = hash01(ix, iz, seed + 737 + pass), rank = hash01(ix, iz, seed + 739 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.09f, pz * 0.09f, seed + 741 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 743 + pass), tint = 0.9f + 0.15f * k;
        if (pass == 0) {
          if (rock) {
            // Scree below and on the steep faces; houseleeks in the cracks.
            if (n.y < 0.9f && r < 0.35f * (0.3f + patch))
              putDetail(d, "screegeo_" + std::to_string(int(k * 97) % 2), p, yaw, sc * 1.1f, tint, rank, 35);
            else if (r > 0.82f && n.y > 0.6f)
              putDetail(d, "houseleekgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 25);
            continue;
          }
          if (forest > 0.3f && n.y > 0.75f) {
            // Under the spruces: cones and needles in drifts, bilberry where light comes through.
            if (r < (0.16f + 0.3f * patch) * forest) putDetail(d, "conegeo_" + std::to_string(int(k * 97) % 2), p, yaw, sc, tint, rank, 30);
            else if (r < (0.2f + 0.45f * patch) * forest) putDetail(d, "bilberrygeo_" + std::to_string(int(k * 97) % 2), {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
            continue;
          }
          // The pasture: thin turf over stone shows avens mats and campion cushions, more of them up high.
          const float thinTurf = (0.05f + 0.25f * high) * (0.4f + patch);
          if (r < thinTurf * 0.5f) putDetail(d, "dryasgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
          else if (r < thinTurf) putDetail(d, "campiongeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
          // Stones kicked to the edges of the way, lichened.
          else if (rd < hw + 3.5f && r > 0.9f)
            putDetail(d, "cobblegeo_" + std::to_string(int(k * 97) % 2), {p.x, p.y - 0.05f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 40, false, true);
        } else {
          if (rock || n.y < 0.7f) continue;
          if (forest > 0.4f) {
            // A dead limb, fallen along the slope.
            if (r < 0.05f * forest && n.y > 0.8f) {
              const float down = std::atan2(n.x, n.z);
              putDetail(d, "limbgeo_0", p, down + (k - 0.5f), sc, tint, rank, 45, false, true);
            }
            continue;
          }
          // Alpenrose and juniper: the forest's edge and the slopes up to and past the tree line, in banks.
          const float edge = 0.25f + (forestAt(px, pz) > 0.05f ? 0.6f : 0.0f) + high;
          const float bank = smoothstep(0.0f, 0.4f, fbm(px * 0.05f, pz * 0.05f, seed + 745, 2));
          if (r < 0.4f * edge * bank) {
            const bool rose = std::fmod(k * 7.3f, 1.0f) < 0.6f;
            putDetail(d, rose ? "alpenrosegeo_" + std::to_string(int(k * 97) % 2) : std::string("junipergeo_0"), {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60,
                      true, true);
          }
        }
      }
  }
}

// The moor's ground close to the way (build_moorgeo.py; after project file
// moor-detail-reference.jpg, Dartmoor): heather in the same sweeps as the
// heather cards and the land's heather-dark patches (bell heather on the
// drier, steeper bits of them); between them purple moor grass in tussocks,
// tormentil in the short turf; where water lies (low ground by the lakes,
// the streams' gullies and banks, flat hollows) sphagnum hummocks, cotton
// grass and soft rush; western gorse in banks on the dry slopes; granite
// cobbles kicked to the way's edges.
void moorFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw) {
  Detail& d = out.detail;
  auto fit = [&](float x, float z) {
    if (!t.inside(x, z, 3)) return false;
    if (t.surfaceAt(x, z) < t.waterY + 0.9f || t.riverAt(x, z) > 0.75f) return false;
    return F.weight(Setting::Village, t.roadSAt(x, z)) <= 0.3f;
  };
  auto wetAt = [&](float x, float z, float y, const Vector3& n) {
    const float low = 1 - smoothstep(t.waterY + 0.8f, t.waterY + 3.5f, y);
    const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(x, z)), smoothstep(0.05f, 0.4f, t.riverAt(x, z)));
    // (A flat hollow holds water only in a few places: not every level bit of hillside is a bog.)
    const float hollow = 0.75f * smoothstep(0.985f, 0.998f, n.y) * smoothstep(0.3f, 0.55f, fbm(x * 0.02f, z * 0.02f, seed + 761, 2));
    return std::max({low, stream, hollow});
  };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.5f, band = pass ? 40.0f : 22.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 751 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 753 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !fit(px, pz)) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.7f) continue;
        const float y = t.surfaceAt(px, pz);
        const float wet = wetAt(px, pz, y, n);
        const float hp = fbm(px * 0.03f, pz * 0.03f, seed - 101 + 45, 2);  // (the heather's sweeps: as the cards', buildScenery)
        const float heath = hp > 0.05f ? smoothstep(0.05f, 0.3f, hp) : 0.0f;
        const float r = hash01(ix, iz, seed + 755 + pass), k = hash01(ix, iz, seed + 757 + pass), rank = hash01(ix, iz, seed + 759 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.09f, pz * 0.09f, seed + 763 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 765 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          if (wet > 0.5f) {
            // The bog: sphagnum hummocks, cotton grass, rush along its edge.
            // (Mostly the green-gold carpet; the red hummocks here and there.)
            if (r < 0.3f * wet * (0.4f + patch)) putDetail(d, k < 0.3f ? "sphagnumgeo_0" : "sphagnumgeo_1", p, yaw, sc, tint, rank, 35);
            else if (r < 0.45f * wet * (0.4f + patch)) putDetail(d, "cottongrassgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (r < 0.55f * wet) putDetail(d, "rushgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
            continue;
          }
          if (heath > 0) {
            // Heather, clump against clump; bell heather where the sweep is drier, on a slope.
            if (r < (0.25f + 0.45f * heath) * (0.5f + 0.5f * patch)) {
              const bool bell = n.y < 0.93f && std::fmod(k * 5.7f, 1.0f) < 0.45f;
              putDetail(d, bell ? std::string("bellheathergeo_0") : "heathergeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 40, true);
            }
            continue;
          }
          // The grass: moor grass tussocks (more where it's damp), tormentil in the short turf.
          // (Thickest along the way's edges, where the rider looks; rush where it's merely damp.)
          const float edge = 1 - smoothstep(hw + 3, hw + 10, rd);
          const float tuss = (0.1f + 0.08f * edge + 0.25f * wet) * (0.3f + patch);
          if (r < tuss) putDetail(d, "tussockgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 45, true, true);
          else if (r < tuss + (0.06f + 0.06f * edge) * (1 - patch)) putDetail(d, "tormentilgeo_0", p, yaw, sc, tint, rank, 25);
          else if (wet > 0.25f && r < tuss + 0.12f + 0.2f * wet) putDetail(d, "rushgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
          else if (rd < hw + 3.5f && r > 0.92f && hasPart("cobblegeo_0"))
            putDetail(d, "cobblegeo_" + v, {p.x, p.y - 0.05f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 40, false, true);
        } else {
          // Western gorse in banks on the dry slopes; soft rush clumps in the damp.
          const float bank = smoothstep(0.1f, 0.45f, fbm(px * 0.04f, pz * 0.04f, seed + 767, 2));
          if (wet < 0.3f && r < 0.35f * bank * (1 - 0.6f * heath))
            putDetail(d, "gorsegeo_" + v, {p.x, p.y - 0.04f, p.z}, yaw, 0.9f + 0.5f * hash01(ix, iz, seed + 769), tint, rank, 60, false, true);
          else if (wet > 0.3f && r < 0.3f * wet)
            putDetail(d, "rushgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc * 1.1f, tint, rank, 50, true, true);
        }
      }
  }
}

// Meadow flowers in the turf (build_meadowgeo.py), in drifts by kind, as a
// grazed field or cliff top has them: buttercups and red clover standing
// up out of the long grass (the grass layer, grass.cpp, is knee high: the
// low ones vanish in it, Xbox 68a3ea7), white clover and bird's-foot
// trefoil only where the turf is short (turf: 1 at the way's trodden edge);
// by the sea (seaside), thrift cushions and sea campion. Returns whether it
// put one.
bool meadowFlower(Detail& d, Vector3 p, float x, float z, float r, float k, float rank, float yaw, float sc, float tint, float want, bool seaside,
                  float turf, uint32_t seed) {
  if (r >= want || !hasPart("clovergeo_0")) return false;
  const float which = std::fmod(fbm(x * 0.045f, z * 0.045f, seed + 811, 1) + 2.0f, 1.0f);
  const bool low = std::fmod(k * 3.7f, 1.0f) < turf;
  std::string name;
  if (seaside && which < 0.45f) name = which < 0.28f ? "thriftgeo_" + std::to_string(int(k * 97) % 2) : std::string("seacampiongeo_0");
  else if (low) name = which < 0.7f ? "clovergeo_0" : "trefoilgeo_0";
  else if (which < 0.6f) name = std::fmod(k * 5.3f, 1.0f) < 0.35f ? "clovergeo_1" : "buttercupgeo_" + std::to_string(int(k * 97) % 2);
  else name = "buttercupgeo_" + std::to_string(int(k * 97) % 2);
  const bool tall = name.rfind("buttercup", 0) == 0 || name == "clovergeo_1";
  const bool sea = name.rfind("thrift", 0) == 0 || name == "seacampiongeo_0";
  putDetail(d, name, {p.x, p.y - 0.01f, p.z}, yaw, sc * (tall ? 1.2f : sea ? 1.3f : 1.0f), tint, rank, tall || sea ? 40 : 30, tall);
  return true;
}

// The fjord's ground close to the way (build_fjordgeo.py; after project
// file fjord-detail-reference.jpg, western Norway): up among the pines
// (above 25 m, as the trees, buildScenery) the dry, thin, rocky floor of
// reindeer lichen cushions, crowberry mats and lingonberry; down among the
// birches lady ferns, wood cranesbill and globeflowers in their glades;
// meadowsweet where water runs; on the fjord's shore, just above the water,
// stones hung with bladderwrack; granite cobbles kicked to the way's edges.
void fjordFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw, float forestK) {
  Detail& d = out.detail;
  auto forestAt = [&](float x, float z) { return smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, seed + 2, 3)) * forestK; };
  // (Pass 2: the meadow flowers again, on a finer grid near the way, so a
  // drift is thick with them as a real one is: Xbox 9a0997c, one to 50 m²
  // read as none.)
  for (int pass = 0; pass < 3; pass++) {
    const float step = pass == 2 ? 0.75f : pass ? 3.0f : 1.5f, band = pass == 2 ? 14.0f : pass ? 40.0f : 22.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 771 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 773 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 0.5f || y > t.snowLine - 10 || t.riverAt(px, pz) > 0.75f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.65f) continue;
        uint8_t m = 0;
        t.groundAt(px, pz, &m);
        const bool rock = m == mat(Material::Rock) || n.y < 0.8f;
        const float r = hash01(ix, iz, seed + 775 + pass), k = hash01(ix, iz, seed + 777 + pass), rank = hash01(ix, iz, seed + 779 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.09f, pz * 0.09f, seed + 781 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 783 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        const bool shore = y < t.waterY + 1.6f;
        const bool pines = y > t.waterY + 25;
        const float wood = forestAt(px, pz);
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        if (pass == 2) {
          if (shore || pines || rock || stream > 0.3f) continue;
          const float drift = smoothstep(-0.15f, 0.35f, fbm(px * 0.06f, pz * 0.06f, seed + 809, 2));
          meadowFlower(d, p, px, pz, r, k, rank, yaw, sc, tint, 0.55f * drift * (1 - smoothstep(0.2f, 0.6f, wood)), false, 1 - smoothstep(hw + 1, hw + 3, rd), seed);
          continue;
        }
        if (pass == 0) {
          if (shore) {
            // The fjord's edge: stones with the wrack hung on them, in a band.
            // (On the splash line, not under the water: the fjord here has no tide to leave it bare.)
            if (y > t.waterY + 0.7f && r < 0.35f * (0.3f + patch)) putDetail(d, "wrackgeo_" + v, p, yaw, sc, tint, rank, 45, false, true);
            continue;
          }
          if (stream > 0.3f && !pines) {
            if (r < 0.3f * stream * (0.4f + patch)) putDetail(d, "meadowsweetgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 50, true, true);
            else if (r < 0.45f * stream) putDetail(d, "ladyferngeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
            continue;
          }
          if (pines || rock) {
            // The thin dry floor among the pines and on rock: lichen, crowberry, lingonberry.
            const float dry = (pines ? 0.45f : 0.25f) * (0.4f + patch);
            if (r < dry * 0.4f) putDetail(d, "cladoniageo_" + v, p, yaw, sc, tint, rank, 35);
            else if (r < dry * 0.75f) putDetail(d, "crowberrygeo_" + v, p, yaw, sc, tint, rank, 35);
            else if (r < dry) putDetail(d, "lingonberrygeo_" + v, {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30, true);
            else if (rd < hw + 3.5f && r > 0.92f && hasPart("cobblegeo_0"))
              putDetail(d, "cobblegeo_" + v, {p.x, p.y - 0.05f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 40, false, true);
            continue;
          }
          // Among the birches and in their glades: ferns in the shade, the flowers in the light.
          const float shade = smoothstep(0.2f, 0.6f, wood);
          if (r < 0.14f * shade * (0.4f + patch)) putDetail(d, "ladyferngeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
          // (The flowers in the open meadows too, in drifts, thickest along the way's edges.)
          else if (r < 0.14f * shade * (0.4f + patch) + (0.1f + 0.12f * (1 - smoothstep(hw + 3, hw + 10, rd))) * (1 - shade) * smoothstep(0.25f, 0.7f, patch)) {
            const bool globe = std::fmod(fbm(px * 0.05f, pz * 0.05f, seed + 785, 1) + 2, 1.0f) < 0.35f;
            putDetail(d, globe ? "globeflowergeo_0" : "cranesbillgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
          } else if (meadowFlower(d, p, px, pz, 1 - r, k, rank, yaw, sc, tint,
                                  (0.1f + 0.4f * smoothstep(0.35f, 0.75f, fbm(px * 0.06f, pz * 0.06f, seed + 809, 2))) * (1 - shade), false,
                                  1 - smoothstep(hw + 1, hw + 3, rd), seed)) {
          } else if (r > 0.93f && rd < hw + 3.5f && hasPart("cobblegeo_0"))
            putDetail(d, "cobblegeo_" + v, {p.x, p.y - 0.05f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 40, false, true);
        } else {
          // Bigger ferns at the wood's edge, a few each side.
          if (!shore && !pines && !rock && wood > 0.15f && wood < 0.6f && r < 0.12f) putDetail(d, "ladyferngeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc * 1.15f, tint, rank, 60, true, true);
        }
      }
  }
}

// The British coast's ground close to the way, with the moor's and the
// woods' plants (the same species grow there): on the coast path's cliff
// tops (B.cliffs) heather and bell heather in the heath's sweeps between
// the way and the edge, western gorse in banks; inland of the path and
// along the seaside's lanes and fields, bracken banks on the slopes, moor
// grass tussocks and tormentil at the way's edges; by the sea, just above
// it, stones hung with wrack; cobbles kicked to the edges.
void coastFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw, bool cliffs) {
  Detail& d = out.detail;
  // (Pass 2: the flowers again, finer, near the way: fjordFloor.)
  for (int pass = 0; pass < 3; pass++) {
    const float step = pass == 2 ? 0.75f : pass ? 3.0f : 1.5f, band = pass == 2 ? 14.0f : pass ? 40.0f : 22.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 791 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 793 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 0.5f || t.riverAt(px, pz) > 0.75f || t.gullyAt(px, pz) > 0.5f) continue;
        const float edge = cliffs ? t.coastAt(px, pz) : -1.0f;
        if (edge >= 2) continue;  // (past the cliff's edge: its face)
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.72f) continue;
        const float r = hash01(ix, iz, seed + 795 + pass), k = hash01(ix, iz, seed + 797 + pass), rank = hash01(ix, iz, seed + 799 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.09f, pz * 0.09f, seed + 801 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 803 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        const bool shore = y < t.waterY + 1.6f;
        // (The heath: the cliff top between the way and the edge, in the heather cards' sweeps, buildScenery.)
        const float hp = fbm(px * 0.03f, pz * 0.03f, seed - 101 + 45, 2);
        const float heath = cliffs && edge >= 0 && hp > 0.05f ? smoothstep(0.05f, 0.3f, hp) : 0.0f;
        const float wayEdge = 1 - smoothstep(hw + 3, hw + 10, rd);
        if (pass == 2) {
          if (shore || heath > 0) continue;
          const float drift = smoothstep(-0.15f, 0.35f, fbm(px * 0.06f, pz * 0.06f, seed + 809, 2));
          meadowFlower(d, p, px, pz, r, k, rank, yaw, sc, tint, 0.55f * drift, (cliffs && edge >= 0) || y < t.waterY + 12, 1 - smoothstep(hw + 1, hw + 3, rd), seed);
          continue;
        }
        if (pass == 0) {
          if (shore) {
            if (y > t.waterY + 0.7f && r < 0.3f * (0.3f + patch) && hasPart("wrackgeo_0")) putDetail(d, "wrackgeo_" + v, p, yaw, sc, tint, rank, 45, false, true);
            continue;
          }
          if (heath > 0) {
            if (r < (0.2f + 0.4f * heath) * (0.5f + 0.5f * patch)) {
              const bool bell = std::fmod(k * 5.7f, 1.0f) < (n.y < 0.93f ? 0.5f : 0.25f);
              putDetail(d, bell ? std::string("bellheathergeo_0") : "heathergeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 40, true);
            }
            continue;
          }
          // (The grass along the way's edges: grazed and walked, so sparse away from them.)
          const float tuss = (0.03f + 0.1f * wayEdge) * (0.3f + patch);
          // (Flowers in drifts through the turf; thrift and campion where the sea is near.)
          const float drift = smoothstep(0.35f, 0.75f, fbm(px * 0.06f, pz * 0.06f, seed + 809, 2));
          const bool seaside = (cliffs && edge >= 0) || y < t.waterY + 12;
          if (meadowFlower(d, p, px, pz, 1 - r, k, rank, yaw, sc, tint, (0.12f + 0.45f * drift) * (0.6f + 0.4f * wayEdge), seaside,
                           1 - smoothstep(hw + 1, hw + 3, rd), seed)) continue;
          if (r < tuss) putDetail(d, "tussockgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc * 0.85f, tint, rank, 45, true, true);
          else if (r < tuss + 0.05f * wayEdge * (1 - patch)) putDetail(d, "tormentilgeo_0", p, yaw, sc, tint, rank, 25);
          else if (rd < hw + 3.5f && r > 0.93f && hasPart("cobblegeo_0"))
            putDetail(d, "cobblegeo_" + v, {p.x, p.y - 0.05f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 40, false, true);
        } else {
          if (shore) continue;
          // Gorse in banks, on the heath and the rough ground by the way; bracken on the slopes inland.
          const float bank = smoothstep(0.1f, 0.45f, fbm(px * 0.04f, pz * 0.04f, seed + 805, 2));
          const float slope = smoothstep(0.97f, 0.88f, n.y);
          if (r < 0.3f * bank * (cliffs && edge >= 0 ? 1.0f : 0.5f))
            putDetail(d, "gorsegeo_" + v, {p.x, p.y - 0.04f, p.z}, yaw, 0.9f + 0.5f * hash01(ix, iz, seed + 807), tint, rank, 60, false, true);
          else if (heath == 0 && hasPart("brackengeo_0") && r < 0.3f * bank + 0.35f * slope * (0.3f + patch))
            putDetail(d, "brackengeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
        }
      }
  }
}

// The canyon's ground close to the way (build_canyongeo.py; after project
// file canyon-detail-reference.jpg, Utah): the Colorado Plateau's sandy
// flats between the junipers knit together by dark biological soil crust
// (none where the way's edge is trodden: a footstep kills it), with
// blackbrush, Mormon tea, prickly pear and Indian ricegrass in it, a
// globemallow or paintbrush flowering here and there; in the washes
// ricegrass, globemallow and Mormon tea; on bare slickrock and ledges
// sandstone slabs weathered off in flakes, rubble at their foot, a claret
// cup in a crack; dead juniper limbs lying silver among the living trees.
void canyonFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw, float forestK) {
  Detail& d = out.detail;
  auto forestAt = [&](float x, float z) { return smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, seed + 2, 3)) * forestK; };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.5f, band = pass ? 40.0f : 28.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 831 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 833 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.62f) continue;
        uint8_t m = 0;
        t.groundAt(px, pz, &m);
        const bool rock = m == mat(Material::Rock) || n.y < 0.8f;
        const float gully = t.gullyAt(px, pz);
        const bool wash = gully > 0.08f && gully < 0.7f;
        const float r = hash01(ix, iz, seed + 835 + pass), k = hash01(ix, iz, seed + 837 + pass), rank = hash01(ix, iz, seed + 839 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.09f, pz * 0.09f, seed + 841 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 843 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        const float wayEdge = 1 - smoothstep(hw + 3, hw + 10, rd);
        const float wood = forestAt(px, pz);
        if (pass == 0) {
          if (rock) {
            // Slickrock and ledges: flakes weathered off, rubble, a cactus in a crack.
            if (r < 0.18f * (0.4f + patch)) putDetail(d, "slabgeo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 45, false, true);
            else if (r < 0.18f * (0.4f + patch) + 0.03f) putDetail(d, "claretcupgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, false, true);
            continue;
          }
          if (wash) {
            // The dry wash: grass and flowers where the water sinks in after a storm.
            const float w = 0.6f * (0.4f + patch);
            if (r < w * 0.45f) putDetail(d, "ricegrassgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (r < w * 0.75f) putDetail(d, "globemallowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
            else if (r < w) putDetail(d, "mormonteageo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
            continue;
          }
          // The flats. Crust in its patches, kept back from the trodden edge.
          const float crust = smoothstep(0.0f, 0.4f, fbm(px * 0.05f, pz * 0.05f, seed + 845, 2)) * smoothstep(hw + 1.5f, hw + 5, rd);
          if (r < 0.35f * crust) {
            // (Xbox 9a0997c: still a tar stain on the sand at its albedo; lifted.)
            // (Broken up, as crust is between the plants: a few small
            // pieces to the cell, sand between them. Xbox d42350e: one
            // whole patch read as a mat laid on top.)
            for (int j = 0; j < 3; j++) {
              const float a = hash01(ix, iz, seed + 851 + j) * 6.283f, rr = 0.25f + 0.45f * hash01(ix, iz, seed + 855 + j);
              const float qx = px + std::cos(a) * rr, qz = pz + std::sin(a) * rr;
              putDetail(d, "crustgeo_" + std::to_string((int(k * 97) + j) % 2), {qx, t.surfaceAt(qx, qz), qz}, yaw + j * 2.1f,
                        0.35f + 0.25f * hash01(ix, iz, seed + 859 + j), tint * 1.45f, rank, 25);
            }
            continue;
          }
          // (Xbox d645b17: a third of this read as bare ground.)
          const float plants = (0.5f + 0.25f * wayEdge) * (0.5f + patch);
          const float which = std::fmod(k * 7.3f, 1.0f);
          if (r < 0.35f * crust + plants) {
            if (which < 0.35f) putDetail(d, "ricegrassgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (which < 0.6f) putDetail(d, "pricklypeargeo_" + v, {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, false, true);
            else if (which < 0.78f) putDetail(d, "globemallowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc * 1.25f, tint, rank, 40, true);
            else if (which < 0.88f) putDetail(d, "paintbrushgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc * 1.25f, tint, rank, 40, true);
            else putDetail(d, "claretcupgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, false, true);
          } else if (rd < hw + 3 && r > 0.94f)
            putDetail(d, "slabgeo_1", {p.x, p.y - 0.03f, p.z}, yaw, 0.5f + 0.4f * k, tint, rank, 40, false, true);
        } else {
          // The shrubs, spaced as the dry land spaces them; dead juniper among the trees.
          if (rock) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 847, 2));
          if (wood > 0.15f && r < 0.08f * wood) {
            const float down = std::atan2(n.x, n.z);
            putDetail(d, "snaggeo_0", {p.x, p.y - 0.04f, p.z}, down + (k - 0.5f) * 2, sc, tint, rank, 50, false, true);
          } else if (r < 0.4f * bank)
            putDetail(d, std::fmod(k * 5.3f, 1.0f) < 0.6f ? "blackbrushgeo_0" : "mormonteageo_0", {p.x, p.y - 0.04f, p.z}, yaw, 0.9f + 0.4f * hash01(ix, iz, seed + 849),
                      tint, rank, 60, false, true);
        }
      }
  }
}

// Tuscany's and Provence's ground close to the way (build_medgeo.py; after
// project file med-detail-reference.jpg), each thing where the land's use
// puts it (fieldAt): corn poppies in the wheat's margins and the verges,
// and a few in the wheat itself; chicory and wild fennel on the verges the
// mower misses; ploughed clay in clods on the ploughed fields; asphodel in
// the grazed grass under the olives, with stones cleared to the plot's
// edge. Where nothing is farmed (no field, or too steep to plough) the
// scrub: in Provence the garrigue of rosemary, thyme, kermes oak and grey
// cistus among limestone, more rock the steeper it gets; in Tuscany the
// macchia of Spanish broom, cistus and kermes oak, broom thickest on the
// banks above the road.
void medFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, uint32_t fieldSeed, float hw, bool provence) {
  Detail& d = out.detail;
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.0f, band = pass ? 40.0f : 24.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 861 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 863 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f || t.gullyAt(px, pz) > 0.5f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.65f) continue;
        float edge = 0;
        uint32_t id = 0;
        const int crop = fieldAt(px, pz, fieldSeed, provence, &edge, &id);
        const bool steep = n.y < 0.9f;
        const bool olives = crop < 0 && !steep && oliveGrove(id, fieldSeed);
        const bool scrub = (crop < 0 && !olives) || steep;
        const bool verge = rd < hw + 4;
        const bool margin = crop >= 0 && edge > 0.44f;  // (within 2.4 m of the field's edge)
        const float r = hash01(ix, iz, seed + 865 + pass), k = hash01(ix, iz, seed + 867 + pass), rank = hash01(ix, iz, seed + 869 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.08f, pz * 0.08f, seed + 871 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 873 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          if (scrub) {
            // Low scrub and stone between the shrubs (pass 1).
            const float rock = (provence ? 0.06f : 0.03f) + 0.12f * smoothstep(0.95f, 0.8f, n.y);
            if (r < rock * (0.5f + patch)) {
              const bool big = std::fmod(k * 3.1f, 1.0f) < 0.3f;
              putDetail(d, big ? "limestonegeo_0" : "limestonegeo_1", {p.x, p.y - (big ? 0.12f : 0.02f), p.z}, yaw, 0.7f + 0.6f * k, tint, rank, 45,
                        false, true);
            } else if (r < rock + (provence ? 0.18f : 0.06f) * (0.4f + patch))
              putDetail(d, "thymegeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < rock + (provence ? 0.22f : 0.1f) * (0.4f + patch))
              putDetail(d, "asphodelgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true);
            continue;
          }
          if (verge || margin) {
            // The strip the plough and the mower leave: poppies thick in
            // drifts, chicory and fennel standing up out of it.
            const float drift = smoothstep(-0.1f, 0.35f, fbm(px * 0.05f, pz * 0.05f, seed + 875, 2));
            const float want = (crop == 0 || crop == 5 || crop < 0 ? 0.45f : 0.25f) * drift;
            if (r < want) putDetail(d, "poppygeo_" + v, {p.x, p.y - 0.01f, p.z}, yaw, sc * 1.1f, tint, rank, 45, true);
            else if (verge && r < want + 0.06f) putDetail(d, "chicorygeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 45, true);
            else if (verge && r < want + 0.1f) putDetail(d, "fennelgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 55, true, true);
            else if (r > 0.96f) putDetail(d, "limestonegeo_1", {p.x, p.y - 0.02f, p.z}, yaw, 0.6f + 0.4f * k, tint, rank, 35, false, true);
            continue;
          }
          if (olives) {
            // Grazed grass under the olives: asphodel (the sheep leave it), stones.
            if (r < 0.05f * (0.4f + patch)) putDetail(d, "asphodelgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true);
            else if (r > 0.975f) putDetail(d, "limestonegeo_1", {p.x, p.y - 0.02f, p.z}, yaw, 0.6f + 0.4f * k, tint, rank, 35, false, true);
            continue;
          }
          if (crop == 2) {
            // The plough: clay turned up in clods.
            if (r < 0.3f) putDetail(d, "clodgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, 0.8f + 0.5f * k, tint, rank, 40);
          } else if (crop == 0) {
            // A poppy here and there in the wheat itself.
            if (r < 0.025f * (0.3f + patch)) putDetail(d, "poppygeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc * 1.15f, tint, rank, 45, true);
          } else if (crop == 5 && r < 0.02f)
            putDetail(d, "chicorygeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 45, true);
        } else {
          if (!scrub) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 877, 2));
          if (r >= 0.85f * bank) continue;
          const float w = std::fmod(k * 5.3f, 1.0f);
          std::string name;
          if (provence) name = w < 0.35f ? "rosemarygeo_0" : w < 0.6f ? "kermesgeo_0" : w < 0.85f ? "cistusgeo_0" : "broomgeo_0";
          else name = w < 0.4f ? "broomgeo_0" : w < 0.65f ? "cistusgeo_0" : w < 0.85f ? "kermesgeo_0" : "rosemarygeo_0";
          putDetail(d, name, {p.x, p.y - 0.04f, p.z}, yaw, 0.85f + 0.4f * hash01(ix, iz, seed + 879), tint, rank, 60, name == "broomgeo_0", true);
        }
      }
  }
}

// The Japanese valley's ground close to the way (build_sakurageo.py; after
// project file sakura-detail-reference.jpg), from what stands over it: the
// cherries' fallen petals under the avenues' crowns (from the instanced
// trees themselves, treeLayer), a violet or two in the verge; under the
// sugi and in the wood, the cedar's shed sprays and cones, painted ferns,
// moss on the stones, dwarf bamboo (sasa) where the wood meets the open and
// on its slopes; by running water butterbur and horsetail; on the low flat
// open ground of the valley floor (the fallow paddies' ground) the pink
// milk vetch in drifts, horsetail shoots and violets on the banks of the
// way.
void sakuraFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw, float forestK) {
  Detail& d = out.detail;
  auto forestAt = [&](float x, float z) { return smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, seed + 2, 3)) * forestK; };
  // What stands over each 2 m cell: 1 a cherry's crown, 2 a cedar's.
  std::unordered_map<int64_t, uint8_t> over;
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    const uint8_t what = part.rfind("yoshino_", 0) == 0 || part.rfind("sakura_", 0) == 0 ? 1 : part.rfind("sugi_", 0) == 0 ? 2 : 0;
    if (!what) continue;
    const float rad = (what == 1 ? 6.0f : 4.0f) * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) over[cell(p.at.x + dx, p.at.z + dz)] |= what;
  }
  auto overAt = [&](float x, float z) {
    auto it = over.find(cell(x, z));
    return it == over.end() ? uint8_t(0) : it->second;
  };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.0f, band = pass ? 40.0f : 24.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 881 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 883 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || y > t.snowLine - 20 || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.68f) continue;
        const uint8_t above = overAt(px, pz);
        const float wood = forestAt(px, pz);
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        const bool wet = stream > 0.3f || y < t.waterY + 2.0f;
        const bool shade = (above & 2) || wood > 0.45f;
        const float r = hash01(ix, iz, seed + 885 + pass), k = hash01(ix, iz, seed + 887 + pass), rank = hash01(ix, iz, seed + 889 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.08f, pz * 0.08f, seed + 891 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 893 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        const float wayEdge = 1 - smoothstep(hw + 1, hw + 4, rd);
        if (pass == 0) {
          if (above & 1) {
            // Under the blossom: the fallen petals, thickest under the crown.
            if (r < 0.3f) putDetail(d, "petalgeo_" + v, {p.x, p.y + 0.003f, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.34f) putDetail(d, "violetgeo_0", p, yaw, sc, tint, rank, 25);
            continue;
          }
          if (wet) {
            if (r < 0.22f * (0.4f + patch)) putDetail(d, "fukigeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true, true);
            else if (r < 0.36f * (0.4f + patch)) putDetail(d, "horsetailgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 35, true);
            else if (r > 0.96f) putDetail(d, "mossstonegeo_0", {p.x, p.y - 0.06f, p.z}, yaw, 0.8f + 0.5f * k, tint, rank, 40, false, true);
            continue;
          }
          if (shade) {
            if (r < 0.35f * (0.5f + patch)) putDetail(d, "cedarlittergeo_0", {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.35f * (0.5f + patch) + 0.07f) putDetail(d, "paintedferngeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (r > 0.965f) putDetail(d, "mossstonegeo_0", {p.x, p.y - 0.06f, p.z}, yaw, 0.8f + 0.5f * k, tint, rank, 40, false, true);
            continue;
          }
          // The open valley floor: milk vetch in drifts on the low flats, violets and horsetail on the way's banks.
          const float flats = smoothstep(0.95f, 0.985f, n.y) * (1 - smoothstep(t.waterY + 6, t.waterY + 20, y));
          const float drift = smoothstep(-0.1f, 0.35f, fbm(px * 0.05f, pz * 0.05f, seed + 895, 2));
          if (r < 0.4f * flats * drift) putDetail(d, "gengegeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 35);
          else if (r < 0.4f * flats * drift + 0.08f * wayEdge) putDetail(d, "violetgeo_0", p, yaw, sc, tint, rank, 25);
          else if (r < 0.4f * flats * drift + 0.13f * wayEdge) putDetail(d, "horsetailgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc * 0.8f, tint, rank, 30, true);
          else if (r > 0.985f) putDetail(d, "dayflowergeo_0", p, yaw, sc, tint, rank, 25);
        } else {
          // Dwarf bamboo: the wood's edge and its slopes; butterbur colonies by water.
          if (above & 1) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 897, 2));
          const float edgeWood = smoothstep(0.15f, 0.4f, wood) * (1 - 0.5f * smoothstep(0.7f, 1.0f, wood)) + 0.5f * smoothstep(0.95f, 0.8f, n.y) * wood;
          if (wet && r < 0.3f * bank) putDetail(d, "fukigeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc * 1.15f, tint, rank, 55, true, true);
          else if (r < 0.7f * edgeWood * bank)
            putDetail(d, "sasageo_" + v, {p.x, p.y - 0.03f, p.z}, yaw, 0.9f + 0.4f * hash01(ix, iz, seed + 899), tint, rank, 60, true, true);
        }
      }
  }
}

// The Costa Rican rainforest's floor close to the way (build_rforestgeo.py;
// after project file rainforest-detail-reference.jpg). Under the closed
// canopy about one per cent of the light reaches the ground, so what grows
// there follows the light and the water: the floor itself is fallen leaves,
// thickest at the giants' feet between their buttresses (the instanced
// ceibas and almendros, treeLayer), where an anthurium or a young monstera
// climbing a stump has taken hold; in the deep shade calathea, dieffenbachia
// and spikemoss; along the streams and on wet ground the cyclanthus and
// calathea crowd in, spikemoss on the banks; in the gaps a fallen tree has
// opened, and along the way where the trail lets light in, the pioneers:
// hot lips and Piper. Marasmius on bits of rotting wood in the litter.
void rainforestFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw) {
  Detail& d = out.detail;
  // Within each 2 m cell: 1 a giant's foot (its buttresses' spread and a little more).
  std::unordered_map<int64_t, uint8_t> giant;
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    if (part.rfind("ceiba_", 0) != 0 && part.rfind("almendro_", 0) != 0) continue;
    const float rad = 7.0f * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) giant[cell(p.at.x + dx, p.at.z + dz)] = 1;
  }
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.25f, band = pass ? 40.0f : 26.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 901 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 903 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.6f) continue;
        const bool foot = giant.count(cell(px, pz)) > 0;
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        const bool wet = stream > 0.3f || y < t.waterY + 2.5f;
        // Light: a treefall gap here and there, and the strip the trail opens.
        const float gap = smoothstep(0.35f, 0.6f, fbm(px * 0.02f, pz * 0.02f, seed + 905, 2));
        const float wayEdge = 1 - smoothstep(hw + 1, hw + 5, rd);
        const float light = std::max(gap, 0.6f * wayEdge);
        const float r = hash01(ix, iz, seed + 907 + pass), k = hash01(ix, iz, seed + 909 + pass), rank = hash01(ix, iz, seed + 911 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.07f, pz * 0.07f, seed + 913 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 915 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          // The litter: everywhere but the wettest ground, thickest at a giant's foot.
          const float litter = wet ? 0.12f : foot ? 0.55f : 0.3f * (0.5f + patch) * (1 - 0.5f * light);
          if (r < litter) {
            putDetail(d, "tropleafgeo_" + v, {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            continue;
          }
          const float q = (r - litter) / std::max(0.01f, 1 - litter);  // (what is left of the cell's chance)
          if (foot) {
            if (q < 0.06f) putDetail(d, "anthuriumgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (q < 0.09f) putDetail(d, "monsterageo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 45, true, true);
            else if (q < 0.12f) putDetail(d, "marasmiusgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, 1.0f + 0.3f * k, tint, rank, 20);
            continue;
          }
          if (wet) {
            if (q < 0.18f * (0.4f + patch)) putDetail(d, "selaginellageo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
            else if (q < 0.3f * (0.4f + patch)) putDetail(d, "calatheageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true);
            continue;
          }
          if (light > 0.3f) {
            if (q < 0.06f * light) putDetail(d, "hotlipsgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
            else if (q < 0.1f * light) putDetail(d, "selaginellageo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
            continue;
          }
          // The deep shade: spikemoss, calathea, dieffenbachia, scattered; a fungus on a bit of wood.
          if (q < 0.07f * patch) putDetail(d, "selaginellageo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
          else if (q < 0.07f * patch + 0.025f) putDetail(d, "calatheageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true);
          else if (q < 0.07f * patch + 0.04f) putDetail(d, "dieffengeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 45, true);
          else if (q > 0.99f) putDetail(d, "marasmiusgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, 1.0f + 0.3f * k, tint, rank, 20);
        } else {
          // The bigger plants, in colonies: cyclanthus by the water, the
          // pioneers (Piper, hot lips) in the light, the odd monstera on a
          // stump and dieffenbachia clumps in the shade.
          if (foot) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 917, 2));
          if (wet && r < 0.35f * bank) putDetail(d, "cyclanthusgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
          else if (r < 0.3f * light * bank) putDetail(d, k < 0.55f ? "pipergeo_0" : "hotlipsgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
          else if (r < 0.3f * light * bank + 0.05f * bank * (1 - light)) putDetail(d, k < 0.5f ? "dieffengeo_0" : "monsterageo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 55, true, true);
        }
      }
  }
}

namespace {
// Crash barriers round the outside of a road's hairpins: panels end to end along the bend's own outer edge, each
// tipped to the road's slope, the ends of a run turned down into the ground. (Weathering steel on timber posts in
// Utah, galvanised steel everywhere else: tools/buildings/build_roadside.py.)
constexpr float kPanel = 4.0f;  // from one panel's splice to the next, metres
void crashBarriers(const Road& road, const Terrain& t, const Biome& B, TiledSoup& soup) {
  const std::string panel = B.id == BiomeId::Canyon && hasPart("barrier_1") ? "barrier_1" : "barrier", end = panel + "_end";
  const float off = road.width / 2 + 0.7f;
  auto lay = [&](const std::string& name, Vector3 at, Vector3 dir) {
    dir = Vector3Normalize(dir);
    const Vector3 side = Vector3Normalize({-dir.z, 0, dir.x}), up = Vector3CrossProduct(side, dir);
    Matrix m = MatrixIdentity();
    m.m0 = dir.x, m.m1 = dir.y, m.m2 = dir.z, m.m4 = up.x, m.m5 = up.y, m.m6 = up.z, m.m8 = side.x, m.m9 = side.y, m.m10 = side.z;
    m.m12 = at.x, m.m13 = at.y, m.m14 = at.z;
    putModel(soup, name, m, at);
  };
  for (size_t i = 0; i < road.pts.size();) {
    // A run: the points of one bend and the few before and after it, their outer edge.
    const float outside = float(road.pts[i].outside);
    std::vector<Vector3> edge;
    for (; i < road.pts.size() && road.pts[i].hairpin >= 0.3f && outside != 0 && float(road.pts[i].outside) == outside; i++) {
      Vector3 p = Vector3Add(road.pts[i].pos, Vector3Scale(road.pts[i].right, outside * off));
      if (!t.inside(p.x, p.z, 6)) break;
      p.y -= 0.05f;
      edge.push_back(p);
    }
    if (edge.size() < 2) {
      i++;
      continue;
    }
    // Its corners, a panel apart as the crow flies.
    std::vector<Vector3> corner{edge[0]};
    for (const Vector3& p : edge) {
      const float d = Vector3Distance(corner.back(), p);
      if (d >= kPanel) corner.push_back(Vector3Add(corner.back(), Vector3Scale(Vector3Subtract(p, corner.back()), kPanel / d)));
    }
    if (corner.size() < 3) continue;
    for (size_t k = 0; k + 1 < corner.size(); k++)
      lay(panel, Vector3Lerp(corner[k], corner[k + 1], 0.5f), Vector3Subtract(corner[k + 1], corner[k]));
    if (!hasPart(end)) continue;
    const size_t n = corner.size();
    lay(end, corner[n - 1], Vector3Subtract(corner[n - 1], corner[n - 2]));
    lay(end, corner[0], Vector3Subtract(corner[0], corner[1]));
  }
}
}  // namespace

namespace {
// The towns' walls (townWalls): panel after panel, each leant to the ground's fall along it (its uprights upright),
// a tower at every corner and here and there between.
void layTownWalls(const std::vector<TownWall>& towns, TiledSoup& soup) {
  if (!hasPart("town_wall_0")) return;
  for (const TownWall& w : towns)
    for (int k = 0; k < 2; k++) {
      const std::vector<Vector3>& l = w.line[k];
      // The model's outer face is its +Z, on the right of its +X: the right side runs forward, the left back.
      auto panel = [&](Vector3 a, Vector3 b, size_t i) {
        if (k == 0) std::swap(a, b);
        const Vector3 d = Vector3Subtract(b, a), at = Vector3Lerp(a, b, 0.5f);
        const float len = std::hypot(d.x, d.z);
        if (len < 0.5f) return;
        Matrix m = MatrixIdentity();
        m.m0 = d.x / kTownPanel, m.m1 = d.y / kTownPanel, m.m2 = d.z / kTownPanel;
        m.m8 = -d.z / len, m.m10 = d.x / len;
        m.m12 = at.x, m.m13 = at.y, m.m14 = at.z;
        putModel(soup, i * 7 % 5 < 3 ? "town_wall_0" : "town_wall_1", m, at);
      };
      for (size_t i = 0; i + 1 < l.size(); i++) panel(l[i], l[i + 1], i);
      for (size_t i : w.towers[k]) {
        if (i == 0 || i + 1 >= l.size()) continue;
        const Vector3 a = Vector3Normalize({l[i].x - l[i - 1].x, 0, l[i].z - l[i - 1].z}), b = Vector3Normalize({l[i + 1].x - l[i].x, 0, l[i + 1].z - l[i].z});
        // (Square to the wall's outside there: a corner's looks out along one of its two walls' ways.)
        const bool corner = Vector3DotProduct(a, b) < 0.6f;
        const Vector3 f = corner ? a : Vector3Normalize(Vector3Add(a, b)), out = corner ? f : Vector3Scale({-f.z, 0, f.x}, k ? 1.0f : -1.0f);
        putModel(soup, "town_tower", place(l[i], faceYaw(out)), l[i]);
      }
    }
}
}  // namespace

// The Kenyan bushed grassland's ground close to the way (build_savannageo.py;
// after project file savanna-detail-reference.jpg). The red oat grass stands
// knee high, so what grows low grows where the grass doesn't: under the
// umbrella thorns' crowns (the instanced tortilis, treeLayer), where the
// ground is bare and shaded and littered with their leaflets, pods and
// thorns, and sansevieria and aloe colonies and the gloriosa scrambling up
// what is left of a bush; on the trampled ground at the way's edge, where
// the game walk the trail too, dung, tribulus mats, woolly aerva and the
// Sodom apple that comes up where the grass is grazed down; by water and
// under the fever trees commelina and the fireball lily; out in the grass,
// what stands up through it: indigofera, barleria, an aloe on the stony
// rises.
void savannaFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw) {
  Detail& d = out.detail;
  // What stands over each 2 m cell: 1 an umbrella thorn's crown, 2 a fever tree's.
  std::unordered_map<int64_t, uint8_t> over;
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    const uint8_t what = part.rfind("tortilis_", 0) == 0 ? 1 : part.rfind("yfever_", 0) == 0 ? 2 : 0;
    if (!what) continue;
    const float rad = (what == 1 ? 6.5f : 4.5f) * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) over[cell(p.at.x + dx, p.at.z + dz)] |= what;
  }
  auto overAt = [&](float x, float z) {
    auto it = over.find(cell(x, z));
    return it == over.end() ? uint8_t(0) : it->second;
  };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.25f, band = pass ? 40.0f : 26.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 921 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 923 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.7f) continue;
        const uint8_t above = overAt(px, pz);
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        const bool wet = stream > 0.3f || y < t.waterY + 3.0f || (above & 2);
        const float wayEdge = 1 - smoothstep(hw + 1, hw + 6, rd);
        // Where the herds graze the grass down (and leave their dung).
        const float grazed = smoothstep(0.1f, 0.45f, fbm(px * 0.015f, pz * 0.015f, seed + 925, 2));
        const float stony = smoothstep(0.96f, 0.88f, n.y);
        const float r = hash01(ix, iz, seed + 927 + pass), k = hash01(ix, iz, seed + 929 + pass), rank = hash01(ix, iz, seed + 931 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.07f, pz * 0.07f, seed + 933 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 935 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          if (above & 1) {
            // Under the thorn: its litter on the bare shaded ground, a few plants that want the shade.
            if (r < 0.4f) putDetail(d, "thornlittergeo_" + v, {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.43f) putDetail(d, "commelinageo_0", p, yaw, sc, tint, rank, 25);
            else if (r < 0.45f) putDetail(d, "dunggeo_" + v, {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);  // (they rest in the shade)
            continue;
          }
          if (wet) {
            if (r < 0.2f * (0.4f + patch)) putDetail(d, "commelinageo_0", p, yaw, sc, tint, rank, 25);
            else if (r < 0.2f * (0.4f + patch) + 0.03f) putDetail(d, "scadoxusgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
            continue;
          }
          if (wayEdge > 0.05f) {
            // The trampled edge of the way (the game use it as much as the riders).
            const float w = wayEdge * (0.5f + 0.5f * grazed);
            if (r < 0.18f * w) putDetail(d, "tribulusgeo_0", {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.23f * w) putDetail(d, "dunggeo_" + v, {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.32f * w) putDetail(d, "aervageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
            continue;
          }
          // Out in the grass: what stands up through it.
          if (r < 0.07f * (0.4f + patch)) putDetail(d, "indigoferageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc * 1.1f, tint, rank, 35, true);
          else if (r < 0.07f * (0.4f + patch) + 0.04f) putDetail(d, "barleriageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc * 1.1f, tint, rank, 35, true);
          else if (r < 0.07f * (0.4f + patch) + 0.04f + 0.02f * grazed) putDetail(d, "dunggeo_" + v, {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
          else if (r > 0.995f) putDetail(d, "scadoxusgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
        } else {
          // The bigger plants, in colonies: sansevieria and aloe under and
          // round the thorns and on the stony rises, gloriosa in a thorn's
          // shelter, the Sodom apple where the grass is grazed down.
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 937, 2));
          if (above & 1) {
            if (r < 0.25f * bank) putDetail(d, "sansevieriageo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 55, true, true);
            else if (r < 0.25f * bank + 0.08f) putDetail(d, "aloegeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
            else if (r < 0.25f * bank + 0.12f) putDetail(d, "gloriosageo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 50, true, true);
            continue;
          }
          if (wet) continue;
          if (r < 0.12f * stony * bank) putDetail(d, "aloegeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
          else if (r < 0.12f * stony * bank + 0.2f * grazed * bank) putDetail(d, "sodomgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
          else if (r < 0.12f * stony * bank + 0.2f * grazed * bank + 0.04f * bank) putDetail(d, "aloegeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
        }
      }
  }
}

// Lapland's ground in deep winter close to the way (build_wintergeo.py; after
// project file winter-detail-reference.jpg). Everything is under half a metre
// of snow, so what shows is what stands out of it or has fallen on it since:
// under the spruces (the instanced snowspruce, treeLayer) their shed twig
// tips, needles, cones and horsehair lichen on the snow, a stump under its
// snow cap; out on the open bog the dead sedge tops on their hummocks, dwarf
// birch and Labrador tea twigs and the reindeer's feeding craters dug down to
// the lichen, their tracks between; willow along the streams; on the fells'
// shoulders, wind-scoured, juniper mats and boulders under snow pillows. The
// snow is blown from one quarter, so whatever the wind has shaped faces one
// way (kLee).
void winterFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, float hw) {
  Detail& d = out.detail;
  constexpr float kLee = 0.8f;  // (radians: the wind-shaped models all turned alike, a little scatter)
  std::unordered_map<int64_t, uint8_t> over;  // 1 a spruce's crown, 2 a pine's
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    const uint8_t what = part.rfind("snowspruce_", 0) == 0 ? 1 : part.rfind("snowscots_", 0) == 0 ? 2 : 0;
    if (!what) continue;
    const float rad = (what == 1 ? 2.5f : 3.0f) * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) over[cell(p.at.x + dx, p.at.z + dz)] |= what;
  }
  auto overAt = [&](float x, float z) {
    auto it = over.find(cell(x, z));
    return it == over.end() ? uint8_t(0) : it->second;
  };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.4f, band = pass ? 45.0f : 26.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 941 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 943 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.6f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.7f) continue;
        const uint8_t above = overAt(px, pz);
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        const float bog = smoothstep(0.97f, 0.99f, n.y) * smoothstep(t.waterY + 10, t.waterY + 3, y);
        const float line = t.treeLine + 30 * fbm(px * 0.01f, pz * 0.01f, seed + 64, 2);
        const float fell = smoothstep(line - 80, line - 30, y);
        const float r = hash01(ix, iz, seed + 945 + pass), k = hash01(ix, iz, seed + 947 + pass), rank = hash01(ix, iz, seed + 949 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.07f, pz * 0.07f, seed + 951 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, lee = kLee + (k - 0.5f) * 0.5f, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 953 + pass), tint = 0.92f + 0.12f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          if (above) {
            // Under a spruce (or a pine): what it has shed on the snow.
            if (r < (above & 1 ? 0.45f : 0.25f)) putDetail(d, "sprucesnowgeo_" + v, {p.x, p.y + 0.003f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            else if (r < (above & 1 ? 0.47f : 0.27f)) putDetail(d, "snowstumpgeo_0", {p.x, p.y - 0.04f, p.z}, lee, sc, tint, rank, 50, false, true);
            continue;
          }
          if (bog > 0.4f) {
            // The open bog: sedge on its hummocks, dwarf birch and Labrador tea, the reindeer's craters and tracks.
            const float b = bog * (0.5f + 0.5f * patch);
            if (r < 0.16f * b) putDetail(d, "sedgesnowgeo_0", {p.x, p.y - 0.02f, p.z}, lee, sc, tint, rank, 40);
            else if (r < 0.24f * b) putDetail(d, "birchsnowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (r < 0.29f * b) putDetail(d, "ledumsnowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.31f * b) putDetail(d, "feedcratergeo_0", {p.x, p.y + 0.1f, p.z}, yaw, sc, tint, rank, 40);  // (on its berm: the pit's floor at the snow's surface)
            else if (r < 0.33f * b) putDetail(d, "hooftrackgeo_0", {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
            continue;
          }
          if (stream > 0.3f) {
            if (r < 0.1f * (0.4f + patch)) putDetail(d, "birchsnowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            continue;
          }
          if (fell > 0.3f) {
            // The wind-scoured shoulders of the fells: juniper mats, crowberry and lichen dug out by the reindeer, stones.
            if (r < 0.06f * fell * (0.4f + patch)) putDetail(d, "junipersnowgeo_0", {p.x, p.y - 0.03f, p.z}, lee, sc, tint, rank, 45);
            else if (r < 0.08f * fell) putDetail(d, "feedcratergeo_0", {p.x, p.y + 0.1f, p.z}, yaw, sc, tint, rank, 40);
            else if (r < 0.1f * fell) putDetail(d, "hooftrackgeo_0", {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
            continue;
          }
          // The forest's open snow between the trees: dwarf birch and Labrador tea, a stump, the odd track.
          if (r < 0.05f * (0.3f + patch)) putDetail(d, "birchsnowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
          else if (r < 0.05f * (0.3f + patch) + 0.03f) putDetail(d, "ledumsnowgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
          else if (r < 0.05f * (0.3f + patch) + 0.04f) putDetail(d, "hooftrackgeo_0", {p.x, p.y + 0.002f, p.z}, yaw, sc, tint, rank, 30);
          else if (r > 0.993f) putDetail(d, "snowstumpgeo_0", {p.x, p.y - 0.04f, p.z}, lee, sc, tint, rank, 50, false, true);
        } else {
          // The bigger things: willow thickets along the streams and the bog's
          // edge, boulders under their pillows on the fells and in the forest.
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 955, 2));
          if (above) continue;
          const float edge = std::max(stream, bog * (1 - bog) * 4);
          if (r < 0.35f * edge * bank) putDetail(d, "willowsnowgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 60, true, true);
          else if (r < 0.35f * edge * bank + (0.05f + 0.08f * fell) * bank)
            putDetail(d, "snowstonegeo_" + v, {p.x, p.y - 0.05f, p.z}, lee, 0.8f + 0.5f * k, tint, rank, 60, false, true);
        }
      }
  }
}

// Rotorua's ground close to the way (build_rotoruageo.py; after project file
// volcano-detail-reference.jpg). Under the redwood groves (the instanced
// sequoias, treeLayer) their soft rust litter of shed sprays, cones and
// bark, kidney fern and umbrella moss on the mounds, the odd fern; under
// the radiata, a mat of long needles and big cones; in the native bush down
// the gullies and by the water, hen-and-chickens and prickly shield ferns,
// kidney fern, umbrella moss; on the steaming ground (rotoruaGeo) bare
// silica sinter, stained yellow and ochre, sulphur vents and pools, and at
// its warm margins the nodding clubmoss and sun orchids; pumice where the
// ground is bare.
void rotoruaFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, uint32_t courseSeed, float hw) {
  Detail& d = out.detail;
  std::unordered_map<int64_t, uint8_t> over;  // 1 a redwood's crown, 2 a radiata's
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    const uint8_t what = part.rfind("sequoia_", 0) == 0 ? 1 : part.rfind("radiata_", 0) == 0 ? 2 : 0;
    if (!what) continue;
    const float rad = (what == 1 ? 6.0f : 4.5f) * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) over[cell(p.at.x + dx, p.at.z + dz)] |= what;
  }
  auto overAt = [&](float x, float z) {
    auto it = over.find(cell(x, z));
    return it == over.end() ? uint8_t(0) : it->second;
  };
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.25f, band = pass ? 40.0f : 26.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 961 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 963 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.65f) continue;
        const uint8_t above = overAt(px, pz);
        const float geo = rotoruaGeo(px, pz, courseSeed);
        const float stream = std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
        const bool bush = stream > 0.2f || y < t.waterY + 6 || n.y < 0.85f;
        const float r = hash01(ix, iz, seed + 965 + pass), k = hash01(ix, iz, seed + 967 + pass), rank = hash01(ix, iz, seed + 969 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.07f, pz * 0.07f, seed + 971 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 973 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        const float wayEdge = 1 - smoothstep(hw + 1, hw + 5, rd);
        if (pass == 0) {
          if (geo > 0.15f) {
            // The steaming ground itself: sinter, stained; vents; stones.
            if (r < 0.35f * smoothstep(0.15f, 0.4f, geo)) putDetail(d, "sintergeo_" + std::string(k < 0.75f ? "0" : "1"), {p.x, p.y + 0.003f + 0.004f * k, p.z}, yaw, sc, tint, rank, 40);
            else if (r < 0.35f * smoothstep(0.15f, 0.4f, geo) + 0.03f) putDetail(d, "sulphurgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.35f * smoothstep(0.15f, 0.4f, geo) + 0.06f) putDetail(d, "pumicegeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, false, true);
            continue;
          }
          if (geo > 0.03f) {
            // Its warm margins: the nodding clubmoss, sun orchids, a stone or two.
            if (r < 0.14f * (0.4f + patch)) putDetail(d, "lycopodiellageo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
            else if (r < 0.14f * (0.4f + patch) + 0.04f) putDetail(d, "orchidgeo_0", p, yaw, sc * 1.1f, tint, rank, 30, true);
            else if (r < 0.14f * (0.4f + patch) + 0.06f) putDetail(d, "pumicegeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, false, true);
            continue;
          }
          if (above & 1) {
            // Under the redwoods: their litter, deep and soft; a mossy mound now and then.
            if (r < 0.5f) putDetail(d, "redwoodlittergeo_" + v, {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.53f) putDetail(d, "umbrellamossgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.55f) putDetail(d, "kidneyferngeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
            continue;
          }
          if (above & 2) {
            if (r < 0.4f) putDetail(d, "radiatalittergeo_0", {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            continue;
          }
          if (bush) {
            // Native bush: the damp floor's mosses and small ferns.
            if (r < 0.1f * (0.4f + patch)) putDetail(d, "kidneyferngeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.18f * (0.4f + patch)) putDetail(d, "umbrellamossgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 30);
            continue;
          }
          // The open track edge: a sun orchid or two.
          if (r < 0.03f * wayEdge) putDetail(d, "orchidgeo_0", p, yaw, sc * 1.1f, tint, rank, 30, true);
        } else {
          // Ferns in colonies: hen-and-chickens and prickly shield in the bush and under the redwoods.
          if (geo > 0.03f) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 975, 2));
          const float want = bush ? 0.45f : (above & 1) ? 0.18f : 0.0f;
          if (r < want * bank) putDetail(d, k < 0.55f ? "henchickensgeo_0" : "pricklyshieldgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 55, true, true);
        }
      }
  }
}

// The Schoorl dunes' ground close to the way (build_dunesgeo.py; after
// project file dunes-detail-reference.jpg; with the moor's heather and
// crowberry and the fjord's Cladonia). In the pine plantations
// (schoorlWoods, and under the instanced pines' crowns, treeLayer) a floor
// of long needles and cones, polypody on the shaded north sides; out on
// the grey dune, the old fixed sand: a crust of grey dune moss and lichen,
// crowberry and heather mats, grey hair-grass tussocks on the bare sand,
// burnet rose and creeping willow thickets in the hollows, viper's
// bugloss, hawkweed and dune pansies where the sand is open; in the
// blowouts (schoorlBlowout), bare rippled sand, sand sedge running in
// lines into it from the edge, and the rabbits' scrapes and burrows in its
// banks.
void dunesFloor(Scenery& out, const Terrain& t, const Landform& F, uint32_t seed, uint32_t courseSeed, float hw) {
  Detail& d = out.detail;
  std::unordered_map<int64_t, uint8_t> over;  // 1 a pine's crown
  auto cell = [](float x, float z) { return (int64_t(std::floor(x / 2)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 2)))); };
  for (const DetailPiece& p : out.treeLayer.pieces) {
    const std::string& part = out.treeLayer.kinds[size_t(p.kind)].part;
    if (part.rfind("corsican_", 0) != 0 && part.rfind("dunescots_", 0) != 0) continue;
    const float rad = 4.0f * p.scale;
    for (float dz = -rad; dz <= rad; dz += 2)
      for (float dx = -rad; dx <= rad; dx += 2)
        if (dx * dx + dz * dz <= rad * rad) over[cell(p.at.x + dx, p.at.z + dz)] = 1;
  }
  const bool moorKinds = hasPart("heathergeo_0") && hasPart("crowberrygeo_0"), lichen = hasPart("cladoniageo_0");
  for (int pass = 0; pass < 2; pass++) {
    const float step = pass ? 3.0f : 1.25f, band = pass ? 40.0f : 26.0f;
    for (float z = t.minZ; z < t.maxZ; z += step)
      for (float x = t.minX; x < t.maxX; x += step) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 981 + pass) - 0.5f) * step * 0.9f, pz = z + (hash01(ix, iz, seed + 983 + pass) - 0.5f) * step * 0.9f;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + band || rd < hw + 0.4f || !t.inside(px, pz, 3) || F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float y = t.surfaceAt(px, pz);
        if (y < t.waterY + 1.0f || t.riverAt(px, pz) > 0.6f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.65f) continue;
        const float wood = std::max(smoothstep(0.35f, 0.75f, schoorlWoods(px, pz, courseSeed)), over.count(cell(px, pz)) ? 1.0f : 0.0f);
        const float blow = schoorlBlowout(px, pz, courseSeed) * (1 - 0.75f * wood);
        const float north = smoothstep(0.1f, 0.4f, -n.z) * smoothstep(0.97f, 0.85f, n.y);  // (a slope facing north: shade)
        const float r = hash01(ix, iz, seed + 985 + pass), k = hash01(ix, iz, seed + 987 + pass), rank = hash01(ix, iz, seed + 989 + pass);
        const float patch = smoothstep(-0.3f, 0.35f, fbm(px * 0.07f, pz * 0.07f, seed + 991 + pass, 2));
        const Vector3 p{px, y, pz};
        const float yaw = k * 40, sc = 0.85f + 0.35f * hash01(ix, iz, seed + 993 + pass), tint = 0.9f + 0.15f * k;
        const std::string v = std::to_string(int(k * 97) % 2);
        if (pass == 0) {
          if (wood > 0.5f) {
            // The plantation's floor: needles and cones; polypody in the shade of a north slope.
            if (r < 0.5f) putDetail(d, "pinelittergeo_" + v, {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.5f + 0.12f * north + 0.02f) putDetail(d, "polypodygeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 35, true);
            continue;
          }
          if (blow > 0.45f) {
            // The blowout: bare sand, rippled, scraped by the rabbits; sedge running in at its edge.
            const float edge = 1 - smoothstep(0.45f, 0.7f, blow);
            if (r < 0.12f) putDetail(d, "blowoutgeo_0", {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.12f + 0.25f * edge) putDetail(d, "sandsedgegeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 35);
            else if (r < 0.12f + 0.25f * edge + 0.03f) putDetail(d, "greyhairgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
            else if (r < 0.12f + 0.25f * edge + 0.04f) putDetail(d, "pansygeo_0", p, yaw, sc, tint, rank, 25);
            continue;
          }
          // The grey dune: moss and lichen crust, crowberry and heather, grey hair-grass, flowers in the open sand.
          const float open = 1 - patch;
          if (r < 0.3f * patch) putDetail(d, "dunemossgeo_" + v, {p.x, p.y + 0.002f + 0.004f * k, p.z}, yaw, sc, tint, rank, 35);
          else if (moorKinds && r < 0.3f * patch + 0.12f) putDetail(d, k < 0.5f ? "crowberrygeo_" + v : "heathergeo_" + v, {p.x, p.y - 0.02f, p.z}, yaw, sc * 0.9f, tint, rank, 40, true);
          else if (lichen && r < 0.3f * patch + 0.16f) putDetail(d, "cladoniageo_0", p, yaw, sc, tint, rank, 30);
          else if (r < 0.3f * patch + 0.16f + 0.08f * open) putDetail(d, "greyhairgeo_0", {p.x, p.y - 0.01f, p.z}, yaw, sc, tint, rank, 30);
          else if (r < 0.3f * patch + 0.16f + 0.11f * open) putDetail(d, "pansygeo_0", p, yaw, sc, tint, rank, 25);
          else if (r < 0.3f * patch + 0.16f + 0.14f * open) putDetail(d, "hawkweedgeo_0", p, yaw, sc, tint, rank, 30, true);
          else if (r < 0.3f * patch + 0.16f + 0.16f * open) putDetail(d, "buglossgeo_0", {p.x, p.y - 0.02f, p.z}, yaw, sc, tint, rank, 40, true);
        } else {
          // Thickets in the hollows and the rabbits' burrows in the banks.
          if (wood > 0.5f) continue;
          const float bank = smoothstep(-0.2f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 995, 2));
          const float hollow = smoothstep(0.985f, 0.95f, n.y) < 0.5f ? 1.0f : 0.4f;
          const float slope = smoothstep(0.97f, 0.85f, n.y);
          if (blow > 0.3f && blow < 0.6f && r < 0.08f + 0.15f * slope) putDetail(d, "burrowgeo_0", {p.x, p.y - 0.02f, p.z}, std::atan2(n.x, n.z), sc, tint, rank, 45, false, true);  // (facing down the bank)
          else if (blow > 0.45f) continue;
          else if (r < 0.25f * bank * hollow) putDetail(d, "burnetrosegeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 55, true, true);
          else if (r < 0.45f * bank * hollow) putDetail(d, "creepingwillowgeo_0", {p.x, p.y - 0.03f, p.z}, yaw, sc, tint, rank, 55, true, true);
        }
      }
  }
}

Scenery buildScenery(const Course& c, const Road& road, const Terrain& t, bool trim, float treeDensity) {
  Scenery out;
  TiledSoup& soup = out.soup;
  if (trim) soup.trimAhead(kNearBudget, kNearReachMin, kNearReach, [&t](float x, float z) { return t.roadDistAt(x, z); });
  const uint32_t seed = c.seed + 101;
  const float hw = road.width / 2;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0, 1);

  const Biome& B = biome(c.biome);
  const Landform& F = t.form;
  const bool trail = c.bike == Bike::Mtb;
  gPlaced = &out.placed;
  gWading = &out.wading;
  gHouses = &out.houses;
  gThings = &out.things;
  std::vector<LyingThing> lying;
  gLying = &lying;
  // A real trail winds back on itself, as a made-up one doesn't: through a
  // wood, half as much trail again within streaming reach of the rider,
  // and so half as many trees again on the GPU. Its trees thin to keep the
  // stage inside the budget a generated one keeps (about 1 km of trail in
  // reach at most).
  float treeFold = 1;
  if (c.real()) {
    float most = 0;
    for (size_t i = 0; i < road.pts.size(); i += 40) {
      float within = 0;
      for (size_t j = 0; j < road.pts.size(); j += 5)
        if (std::hypot(road.pts[j].pos.x - road.pts[i].pos.x, road.pts[j].pos.z - road.pts[i].pos.z) < kStreamIn) within += 5;
      most = std::max(most, within);
    }
    treeFold = std::clamp(980 / std::max(1.0f, most), 0.6f, 1.0f);
  }
  // (A road's asphalt; a trail's worn line and a little either side.)
  gLine = {&t, &road, trail ? kTrailLine / 2 + 0.35f : hw - 0.05f, &out.scatter};
  // (Not a stone circle's, an arch's or a ruined castle's: the turf runs on between their stones.)
  for (const Landmark& lm : c.plan.landmarks) {
    if (lm.over || !hasPart(lm.model) || scatter(lm.model, false) || lm.model == "stone_circle" || lm.model == "natural_arch" || lm.model == "castle_ruin") continue;
    const LandmarkSpot at = landmarkSpot(road, hw, lm);
    RidingLine::Stand st{at.p.x, at.p.z, std::sin(at.yaw), std::cos(at.yaw), 0, 0, 0, 0};
    for (const Vector3& v : part(lm.model).pos) {
      st.x0 = std::min(st.x0, v.x * lm.scale), st.x1 = std::max(st.x1, v.x * lm.scale);
      st.z0 = std::min(st.z0, v.z * lm.scale), st.z1 = std::max(st.z1, v.z * lm.scale);
    }
    gLine.stands.push_back(st);
  }
  const std::vector<TownWall> towns = townWalls(c, road, t);
  for (const TownWall& w : towns)
    for (const auto& l : w.line) {
      out.townWall.insert(out.townWall.end(), l.begin(), l.end());
      for (size_t i = 0; i + 1 < l.size(); i++) {
        const Vector3 at = Vector3Lerp(l[i], l[i + 1], 0.5f), d = Vector3Subtract(l[i + 1], l[i]);
        const float half = std::hypot(d.x, d.z) / 2, yaw = std::atan2(-d.z, d.x);
        gLine.stands.push_back({at.x, at.z, std::sin(yaw), std::cos(yaw), -half, half, -0.9f, 0.9f});
      }
    }
  gRocks = &out.detail;
  gHouseLayer = &out.treeLayer;
  out.treeLayer.standing = true;
  out.lineClear = gLine.clear;
  if (trail)
    for (const Stretch& st : F.stretches)
      if (st.kind == Setting::Village)
      {
        auto add = [&](Vector3 q) {
          if (gLine.lane.empty()) gLine.laneX0 = gLine.laneX1 = q.x, gLine.laneZ0 = gLine.laneZ1 = q.z;
          gLine.laneX0 = std::min(gLine.laneX0, q.x - 2.3f), gLine.laneX1 = std::max(gLine.laneX1, q.x + 2.3f);
          gLine.laneZ0 = std::min(gLine.laneZ0, q.z - 2.3f), gLine.laneZ1 = std::max(gLine.laneZ1, q.z + 2.3f);
          gLine.lane.push_back(q);
        };
        float l0, l1;
        villageLane(st, &l0, &l1);
        for (float s = l0; s <= l1; s += 1.5f) add(road.at(s).pos);
        for (const auto& line : villageSpurs(st, road, t))
          for (size_t i = 0; i < line.size(); i++) {
            add(line[i]);
            if (i + 1 < line.size()) add(Vector3Lerp(line[i], line[i + 1], 0.5f));  // (points 1.5 m apart, as along the lane)
          }
      }
  // (And a real place's own lanes and tracks.)
  for (const MappedLane& l : mappedLanes(c, t))
    for (const Vector3& q : l.mid) {
      if (gLine.lane.empty()) gLine.laneX0 = gLine.laneX1 = q.x, gLine.laneZ0 = gLine.laneZ1 = q.z;
      gLine.laneX0 = std::min(gLine.laneX0, q.x - 2.3f), gLine.laneX1 = std::max(gLine.laneX1, q.x + 2.3f);
      gLine.laneZ0 = std::min(gLine.laneZ0, q.z - 2.3f), gLine.laneZ1 = std::max(gLine.laneZ1, q.z + 2.3f);
      gLine.lane.push_back(q);
    }
  if (B.id == BiomeId::Tuscany) {
    out.farms = planFarms(c, road, t, seed);
    for (const auto& f : out.farms) {
      auto add = [&](Vector3 q) {
        if (gLine.lane.empty()) gLine.laneX0 = gLine.laneX1 = q.x, gLine.laneZ0 = gLine.laneZ1 = q.z;
        gLine.laneX0 = std::min(gLine.laneX0, q.x - 2.3f), gLine.laneX1 = std::max(gLine.laneX1, q.x + 2.3f);
        gLine.laneZ0 = std::min(gLine.laneZ0, q.z - 2.3f), gLine.laneZ1 = std::max(gLine.laneZ1, q.z + 2.3f);
        gLine.lane.push_back(q);
      };
      for (size_t i = 0; i < f.drive.size(); i++) {
        add(f.drive[i]);
        if (i + 1 < f.drive.size()) add(Vector3Lerp(f.drive[i], f.drive[i + 1], 0.5f));
      }
      for (float x = -9; x <= 9; x += 3)  // the yard
        for (float z = -9; z <= 9; z += 3) add({f.house.x + x, f.house.y, f.house.z + z});
    }
  }
  const std::vector<Boards> planks = trail ? planBoards(c, road, t, B) : std::vector<Boards>();
  if (trail) trailSurface(c, road, t, B, planks, soup, out.puddles);
  else roadSurface(road, t, B.verge, B.usRoad, soup);

  auto ground = [&](float x, float z) { return Vector3{x, t.surfaceAt(x, z), z}; };
  auto clear = [&](float x, float z, float m) { return t.roadDistAt(x, z) > hw + m; };
  auto dry = [&](Vector3 p) { return p.y > t.waterY + 0.6f; };
  auto put = [&](const std::string& name, Matrix m, Vector3 p, float tint = 1, bool sway = false) {
    putModel(soup, name, m, p, tint, sway);
  };

  // Plants and rocks near the road, where the camera rides, are the full
  // models; further off, the same shapes in a few triangles each.
  // A model without a "_far" twin is the same everywhere.
  auto lod = [&](const std::string& name, float x, float z) {
    return t.roadDistAt(x, z) < hw + kFullDetail || !hasPart(name + "_far") ? name : name + "_far";
  };

  // The tree line-up (--lineup on, temporary): every tree model there is
  // (the trees and tree ferns the stages plant), side by side along the
  // right of the road from 40 m, each at the scale the stages use (an
  // English wood's drawn up 1.9 x 1.85 tall), and nothing else.
  if (gLineup) {
    static const char* kinds[] = {"acacia",   "autumn",    "baobab",    "birch",  "cedar",   "cypress",  "datepalm", "fellbirch",
                                  "fevertree", "hawthorn", "jungle",    "juniper", "kanuka",  "kapok",    "kelo",
                                  "lappine",  "lapspruce", "mamaku",    "mayblossom", "olive", "palm",     "pine",     "pinyon",
                                  "ponga",    "radpine",   "redwood",   "rfgiant", "rfpalm",  "sakura",   "snowpine", "spring",
                                  "sequoia",  "radiata",   "kunzea",   "spruce",  "larch",   "arolla",   "downybirch", "nordpine", "rowan",
                                  "stonepine", "tree",     "treefern",  "tykky",  "wheki",   "whistling",
                                  "gavilan",  "virola",    "ceiba",     "almendro", "snowspruce", "snowscots", "mtnbirch", "corsican", "dunescots", "yoshino", "sugi", "olivetree", "ccypress", "umbrella", "tortilis", "yfever", "osteo", "edulis", "thorn"};
    std::vector<std::string> names;
    for (const std::string& n : partNames()) {
      size_t e = n.size();
      if (e > 2 && n[e - 2] == '_' && std::isdigit((unsigned char)n[e - 1])) e -= 2;
      for (const char* k : kinds)
        if (n.compare(0, e, k) == 0 && std::strlen(k) == e) names.push_back(n);
    }
    std::sort(names.begin(), names.end());
    // In a row on the right of the trail, each clear of the crown before
    // (the left kept clear, for the camera: --look tree:N).
    float s = 30, last[2] = {30, 30}, lastCrown[2] = {0, 0};
    for (size_t i = 0; i < names.size(); i++) {
      const std::string& n = names[i];
      const bool woods = n.rfind("autumn_", 0) == 0 || n.rfind("spring_", 0) == 0;
      // (The Rainforest draws its canopy trees up 2x (kapok 1.8x), Lapland its pines down to about half.)
      const bool kapok = n.rfind("kapok_", 0) == 0, jungle = n.rfind("jungle_", 0) == 0, lappine = n.rfind("lappine_", 0) == 0;
      const float sc = woods ? 1.9f : jungle ? 2.0f : kapok ? 1.8f : lappine ? 0.55f : 1, stretch = woods ? 1.85f : 1;
      float crown = 0;
      for (const Vector3& v : part(n).pos) crown = std::max(crown, std::hypot(v.x, v.z) * sc);
      const int k = 0;
      s = std::max(s + 6, last[k] + lastCrown[k] + crown + 1);
      if (s > c.length - 10) {
        std::printf("lineup: no room for %s and after (the stage is %.0f m)\n", n.c_str(), c.length);
        break;
      }
      last[k] = s, lastCrown[k] = crown;
      const float side = 1.0f, g = girth(n, sc, stretch);
      RoadPoint rp = road.at(s);
      Vector3 p = ground(rp.pos.x + rp.right.x * side * (hw + 3 + g), rp.pos.z + rp.right.z * side * (hw + 3 + g));
      put(n, MatrixMultiply(MatrixScale(1, stretch, 1), place({p.x, p.y - 0.15f, p.z}, 0, sc)), p, 1, true);
      const float h = topOf(n) * sc * stretch;
      out.lineup.push_back({n, p, s, side, h, g});
      std::printf("lineup: %2zu %4.0f m %s %s (%.1f m tall)\n", i, s, side > 0 ? "right" : "left ", n.c_str(), h);
    }
    out.detail.finish();
    if (trim) out.nearReach = soup.trimNear(kNearBudget, kNearReachMin, kNearReach, [&](float x, float z) { return t.roadDistAt(x, z); });
    soup.shrink();
    gPlaced = nullptr;
    gWading = nullptr;
    gHouses = nullptr;
    gThings = nullptr;
    gLying = nullptr;
    gHouseLayer = nullptr;
    gLine = {};
    return out;
  }
  // Dry-stone walls (walls.h), before anything grows, so nothing grows in
  // them: on the moor its farmland's walls, in the English woods the old
  // walls the trees took back.
  WallMap wallMap;
  if ((B.id == BiomeId::Moor || englishWoods(B.id)) && gWallsOn) {
    stoneWalls(c, road, t, B, soup, out.detail, seed, &wallMap, &out.wallGates, &out.standing);
    gLine.walls = &wallMap;
  }

  // A named route's landmarks keep the trees off their ground.
  std::vector<Vector3> clearings;  // x, z and (in y) the radius
  if (c.surveyed()) {
    layLanes(c, road, t, B, soup);
    putBuildings(c, t, soup, &wallMap, &clearings);
    hedgeBanks(c, road, t, soup, out.treeLayer, seed, &wallMap);
    gLine.walls = &wallMap;
  }
  for (const Landmark& lm : c.plan.landmarks) {
    if (lm.over) continue;
    const Vector3 p = landmarkSpot(road, hw, lm).p;
    clearings.push_back({p.x, lm.pad + 3, p.z});
  }
  // (Nor do they grow against a town's wall: it was kept clear.)
  for (const TownWall& w : towns)
    for (const auto& l : w.line)
      for (const Vector3& p : l) clearings.push_back({p.x, 5.5f, p.z});
  // (Lapland's lean-tos stand in a little clearing of their own.)
  if (B.id == BiomeId::Winter && hasPart("laavu_0"))
    for (const Laavu& l : laavuSites(c, road, t, seed)) clearings.push_back({l.p.x, 8.5f, l.p.z});
  // Pastures: open grass back from the road where a herd grazes, cleared
  // of trees as real grazing is. Cattle on level meadow, sheep on the
  // rougher hillsides too (and, on a moor, all over the open hill). A
  // named route's row of cows or sheep is a run of pastures along it.
  // Deer keep to the woods: a few in a glade at a wood's edge, ready to
  // slip back into the trees.
  auto isStock = [](const std::string& m) { return m == "cow" || m == "sheep"; };
  const bool deerHere = B.animal.name == "deer" || B.animal.name == "sika" || B.animal.name == "reindeer";
  enum Grazer { Cattle, Sheep, Deer };
  struct Pasture {
    Vector3 at;
    float radius;
    Grazer kind;
  };
  std::vector<Pasture> pastures;
  {
    std::mt19937 prng(seed + 733);
    // Look for open ground near s, on this side, and fence it off from the trees.
    auto pasture = [&](float s, float side, float off, Grazer kind, float spread) {
      // (The levellest of a dozen spots: hill sheep make do with a steep side.)
      const bool cattle = kind == Cattle, deer = kind == Deer;
      const float minNy = cattle ? 0.93f : deer ? 0.86f : B.heath ? 0.8f : 0.84f, radius = cattle ? 16.0f : deer ? 9.0f : 24.0f;
      float best = minNy;
      Vector3 pick{};
      for (int tries = 0; tries < 12; tries++) {
        float at = s + spread * (tries ? u(prng) - 0.5f : 0.0f);
        if (at < road.first() + 20 || at > road.last() - 20) continue;
        RoadPoint rp = road.at(at);
        Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + off + radius * 0.6f + 45 * u(prng))));
        float ny = t.normalAt(q.x, q.z).y;
        if (ny < best || !t.inside(q.x, q.z, radius) || !clear(q.x, q.z, off + 4)) continue;
        if (t.gullyAt(q.x, q.z) > 0.05f || t.riverAt(q.x, q.z) > 0.2f || F.bridgeAt(at, 30)) continue;
        // (Out past a village's houses and gardens, not among them.)
        if (F.weight(Setting::Village, at) + F.weight(Setting::Village, at - 50) + F.weight(Setting::Village, at + 50) > 0) continue;
        Vector3 g = ground(q.x, q.z);
        if (!dry(g) || g.y < t.waterY + 2 || (g.y > t.treeLine - 20 && !B.heath)) continue;
        if (deer) {  // (where the woods' own noise has a wood's edge: trees on one side, open on the other)
          float f = smoothstep(-0.15f, 0.2f, fbm(q.x * 0.008f, q.z * 0.008f, seed + 2, 3));
          if (woodsMapped(c)) f = woodsAt(c, q.x, q.z);
          if (f < 0.3f || f > 0.8f) continue;
        }
        best = ny, pick = g;
      }
      if (best <= minNy) return;
      pastures.push_back({pick, radius, kind});
      clearings.push_back({pick.x, radius + (deer ? 2.0f : 5.0f), pick.z});
    };
    if (isStock(B.animal.name) || deerHere) {
      const Grazer kind = deerHere ? Deer : B.animal.name == "cow" ? Cattle : Sheep;
      const float gap = deerHere ? 700.0f : B.heath ? 420.0f : kind == Cattle ? 650.0f : 800.0f;
      for (float s = 150 + 300 * u(prng); s < c.length - 80; s += gap + gap * u(prng))
        pasture(s, u(prng) < 0.5f ? -1.0f : 1.0f, deerHere ? 14.0f : 8.0f, kind, 120);
    }
    for (const PropRow& row : c.plan.rows)
      if (!row.over && row.models.size() == 1 && isStock(row.models[0]))
        for (float s = row.from + 60; s <= std::max(row.to - 60, row.from + 60); s += 200)
          pasture(s, row.side ? float(row.side) : (u(prng) < 0.5f ? -1.0f : 1.0f), row.off, row.models[0] == "cow" ? Cattle : Sheep, 100);
  }
  // A tree of the biome's kind for this height, unless (on a trail) its
  // trunk or low boughs would be in the rider's way.
  auto plant = [&](Vector3 p, float r, float sc, const std::function<std::string(const std::string&, float, float)>& pick) {
    // (The city stands by the road: its trees are in the parks, the Woods stretches, and beyond.)
    if (B.city && t.roadDistAt(p.x, p.z) < 140 && F.weight(Setting::Woods, t.roadSAt(p.x, p.z)) <= 0) return;
    for (const Scenery::Shrine& sh : out.shrines)  // (not through a temple's roof)
      if (std::hypot(p.x - sh.pos.x, p.z - sh.pos.z) < (sh.pagoda ? 9.0f : 15.0f)) return;
    for (const Vector3& cl : clearings)  // (nor a route's landmark: y is the clearing's radius)
      if (std::hypot(p.x - cl.x, p.z - cl.z) < cl.y) return;
    bool lowland = p.y < t.treeLine - 140 || p.y < t.waterY + 40;
    std::string kind;
    if (B.id == BiomeId::Alpine)
      kind = lowland && r < 0.35f ? "tree_" + std::to_string(int(r * 10) % 3) : "pine_" + std::to_string(int(r * 97) % 3);
    else if (B.id == BiomeId::Rainforest) {  // a giant here and there, standing through the canopy
      kind = r < 0.09f ? B.highTrees.pick(std::fmod(r * 13, 1.0f)) : B.trees.pick(std::fmod(r * 7, 1.0f));
      // (Half the emergents a buttressed giant, moss and bromeliads up its trunk.)
      if (r < 0.045f && hasPart("rfgiant_0")) kind = "rfgiant_0";
      // The canopy is 25-40 m up (Britannica, "tropical rainforest"), the
      // emergents above it: tall straight trunks with the crowns overhead,
      // not park trees with their leaves at head height. (The giant is
      // modelled at its full 30 m.)
      sc *= kind == "rfgiant_0" ? 1.0f : kind.rfind("kapok_", 0) == 0 ? 1.8f : 2.0f;
    }
    else if (B.fjord && p.y < t.waterY + 25)  // the fjord's sides: birch woods in summer leaf (birch_2/3), a rowan or other broadleaf among them
      kind = std::fmod(r * 5, 1.0f) < 0.7f ? "birch_" + std::to_string(2 + int(r * 97) % 2) : B.trees.pick(std::fmod(r * 7, 1.0f));
    else if (B.id == BiomeId::Spring)  // (a silver birch in its first leaf here and there among the oaks and beeches)
      kind = std::fmod(r * 5, 1.0f) < 0.04f ? "birch_" + std::to_string(2 + int(r * 97) % 2) : B.trees.pick(std::fmod(r * 7, 1.0f));
    else if (B.id == BiomeId::Sakura) {
      // Cherries are planted, as in photos of the Japanese countryside in
      // spring: in lines along the road and the rivers, by the villages
      // low in the valley; the hills above are dark plantations of cedar,
      // the odd wild cherry pale among them.
      float rd = t.roadDistAt(p.x, p.z);
      bool planted = rd < hw + 30 || t.riverAt(p.x, p.z) > 0.05f || (lowland && rd < hw + 70);
      kind = (planted ? r < 0.8f : r < 0.12f) ? B.trees.pick(std::fmod(r * 7, 1.0f)) : B.highTrees.pick(std::fmod(r * 13, 1.0f));
    } else if (B.id == BiomeId::Savanna && hasPart("whistling_0")) {
      // Kenya's bushed grassland (reference photos: the Mara, Laikipia,
      // Tarangire): umbrella thorns, but as many whistling thorns and
      // grey-green thorn bushes between them; yellow-barked fever trees
      // where there is water; a candelabra euphorbia on the stony rises.
      const float k = std::fmod(r * 7.31f, 1.0f);
      const bool wet = t.riverAt(p.x, p.z) > 0.08f || (!B.sea && p.y < t.waterY + 4);
      if (wet && k < 0.7f) kind = "fevertree_0", sc *= 0.8f + 0.3f * r;
      else if (t.normalAt(p.x, p.z).y < 0.9f && k < 0.3f) kind = "euphorbia_0", sc *= 0.85f + 0.3f * r;
      else if (k < 0.42f) kind = B.trees.pick(std::fmod(r * 7, 1.0f)), sc *= 1.05f + 0.25f * r;
      else if (k < 0.72f) kind = "whistling_" + std::to_string(int(r * 97) % 2), sc = 0.8f + 0.45f * std::fmod(r * 13, 1.0f);
      else kind = "thornbush_" + std::to_string(int(r * 97) % 2), sc = 0.75f + 0.5f * std::fmod(r * 13, 1.0f);
    } else if (B.id == BiomeId::Winter && hasPart("lapspruce_0")) {
      // Lapland (photos of Ylläs, Pallas, Riisitunturi): narrow spruces,
      // Scots pines among them (more on the dry rises), a leafless birch
      // here and there, the odd silver dead pine (kelo). Up the fells'
      // shoulders the spruces stand in crown snow-load, "tykky", hunched
      // white shapes, with crooked mountain birches; out on the open bog
      // only stunted pines.
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f);
      const float line = t.treeLine + 30 * fbm(p.x * 0.01f, p.z * 0.01f, seed + 64, 2);
      const float ny = t.normalAt(p.x, p.z).y;
      const bool bog = ny > 0.985f && p.y < t.waterY + 6;
      const int v2 = int(r * 97) % 2;
      if (p.y > line - 60) {
        // (The hooked one is a curiosity: one in a dozen.)
        // Built up clump by clump (tools/plants/build_tykky.py): the old tykky_ were lathe-turned, and read as snowmen.
        if (k < 0.5f)
          kind = k2 < 0.08f ? "tykkygeo_1" : k2 < 0.38f ? "tykkygeo_0" : k2 < 0.72f ? "tykkygeo_2" : "tykkygeo_3", sc = 0.75f + 0.45f * std::fmod(r * 17, 1.0f);
        else if (k < 0.78f) kind = "fellbirch_" + std::to_string(v2), sc = 0.7f + 0.5f * k2;
        else kind = B.trees.pick(k2), sc *= 0.7f;
      } else if (bog) {
        kind = k < 0.12f ? "kelo_0" : "lappine_" + std::to_string(v2), sc *= k < 0.12f ? 0.8f : 0.4f + 0.3f * k2;
      } else {
        const float dryRise = smoothstep(0.97f, 0.88f, ny);  // (pines take the dry slopes and knolls)
        if (k < 0.62f - 0.25f * dryRise) kind = B.trees.pick(k2);
        else if (k < 0.9f) kind = "lappine_" + std::to_string(v2);
        else if (k < 0.975f) kind = "fellbirch_" + std::to_string(v2), sc *= 0.9f;
        else kind = "kelo_0";
      }
    } else if (B.id == BiomeId::Volcano && hasPart("redwood_0")) {
      // Rotorua's Whakarewarewa Forest (reference photos): groves of coast
      // redwood planted in 1901, now 50-60 m, trunk by trunk; between them
      // radiata pine plantation; and native bush down the gullies, along
      // the streams and lakes and on the steep sides: kanuka, ponga, wheki
      // and the big black mamaku tree fern.
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f), k3 = std::fmod(r * 17.3f, 1.0f);
      const float grove = rotoruaGroves(p.x, p.z, c.seed);
      const bool wet = t.gullyAt(p.x, p.z) > 0.05f || t.riverAt(p.x, p.z) > 0.05f || p.y < t.waterY + 6;
      const float bush = std::max(wet ? 1.0f : 0.0f, std::max(smoothstep(0.85f, 0.7f, t.normalAt(p.x, p.z).y),
                                                              smoothstep(0.1f, 0.35f, fbm(p.x * 0.006f, p.z * 0.006f, c.seed + 181, 2))));
      if (k < grove * (1 - 0.6f * bush)) {
        kind = "redwood_" + std::to_string(int(k2 * 2.99f)), sc = 0.8f + 0.25f * k3;
      } else if (k2 < bush * 0.85f) {
        if (k3 < 0.42f) kind = "kanuka_" + std::to_string(int(r * 97) % 2), sc = 0.75f + 0.45f * k;
        else if (k3 < 0.62f) kind = "mamaku_0", sc = 0.7f + 0.45f * k;
        else if (k3 < 0.85f) kind = "ponga_" + std::to_string(int(r * 97) % 2), sc = 0.8f + 0.4f * k;
        else kind = "wheki_0", sc = 0.8f + 0.4f * k;
      } else {
        kind = "radpine_" + std::to_string(int(r * 97) % 2), sc = 0.82f + 0.25f * k3;
        if (k3 < 0.08f) kind = "kanuka_" + std::to_string(int(r * 97) % 2), sc = 0.8f + 0.4f * k;
      }
    } else if (B.dunes && hasPart("blackpine_0")) {
      // The Schoorl dunes (reference photos): the plantations black
      // (Corsican) pine, trunk by trunk; Scots pine among them and along
      // their ragged edges, more out on the open dune; a birch here and
      // there down in the damp slacks; and now and then one dead and
      // standing, bleached grey.
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f), k3 = std::fmod(r * 17.3f, 1.0f);
      const float wood = schoorlWoods(p.x, p.z, c.seed);
      const int v2 = int(r * 97) % 2;
      if (k < 0.05f) kind = "deadpine_" + std::to_string(v2), sc *= 0.85f + 0.3f * k2;
      else if (p.y < t.waterY + 5 && k < 0.35f) kind = "birch_" + std::to_string(2 + v2), sc *= 0.9f;
      else if (k < 0.15f + 0.65f * wood) kind = "blackpine_" + std::to_string(int(k2 * 2.99f)), sc = (0.85f + 0.25f * k3) * (0.7f + 0.3f * wood);
      else kind = "scotspine_" + std::to_string(v2), sc = (0.75f + 0.35f * k3) * (0.75f + 0.25f * wood);
    } else if (B.id == BiomeId::Coast || B.fjord)  // (the fjord's: pines above the birches)
      kind = p.y < t.waterY + 25 ? B.trees.pick(std::fmod(r * 7, 1.0f)) : B.highTrees.pick(std::fmod(r * 13, 1.0f));
    else
      kind = (lowland ? r < 0.7f : r < 0.3f) ? B.trees.pick(std::fmod(r * 7, 1.0f)) : B.highTrees.pick(std::fmod(r * 13, 1.0f));
    if (p.y > t.treeLine - 30 && !B.fells) sc *= 0.75f;  // stunted high up
    // An English oak or beech wood's trees are 15-25 m tall (English oak
    // grows to 20-40 m: Woodland Trust), drawn up tall and straight by
    // their neighbours, their crowns meeting overhead: not the 4-6 m
    // models as made. Taller still than wider: a wood's trees grow up, not
    // out, and slimmer crowns overlap less (alpha-tested leaves: every layer
    // costs; 2.3x wide crowns cost 5 ms in the woods on the Xbox).
    float stretch = 1;
    // The new trees (tools/plants/build_oak.py and build_woodtrees.py,
    // --trees new): made at their real height (maple 11 m to beech 27 m), so
    // neither stretched nor scaled up; drawn instanced near the road
    // (putTree). Both English woods' oak, beech, field maple, hornbeam and
    // silver birch (spring_/autumn_0..3 and the birches).
    // The Autumn woods': the same trees in October colour (the "au" sets:
    // build_oak.py / build_woodtrees.py autumn).
    const char* species = nullptr;
    if (gTreesNew && (B.id == BiomeId::Spring || B.id == BiomeId::Autumn)) {
      static const std::pair<const char*, const char*> kSpring[] = {
          {"spring_0", "oak_"}, {"spring_1", "beech_"}, {"spring_2", "maple_"}, {"spring_3", "hornbeam_"}, {"birch_", "silverbirch_"}};
      static const std::pair<const char*, const char*> kAutumn[] = {
          {"autumn_0", "oakau_"}, {"autumn_1", "beechau_"}, {"autumn_2", "mapleau_"}, {"autumn_3", "hornbeamau_"}, {"birch_", "silverbirchau_"}};
      for (auto& [from, to] : B.id == BiomeId::Spring ? kSpring : kAutumn)
        if (kind.rfind(from, 0) == 0 && hasPart(std::string(to) + "0")) species = to;
    }
    // Rotorua's (tools/plants/build_rotorua_trees.py): coast redwood 50-66 m, radiata pine 30-38 m, kanuka 7-13 m,
    // in place of the old redwood_, radpine_ and kanuka_ (a pole with boughs on: spruce-like cones far off).
    if (gTreesNew && B.id == BiomeId::Volcano) {
      static const std::pair<const char*, const char*> kRotorua[] = {{"redwood_", "sequoia_"}, {"radpine_", "radiata_"}, {"kanuka_", "kunzea_"}};
      for (auto& [from, to] : kRotorua)
        if (kind.rfind(from, 0) == 0 && hasPart(std::string(to) + "0")) species = to;
    }
    // The Alps' (tools/plants/build_alpine_trees.py, after Swiss and Austrian photos): Norway spruce, the forest's
    // tree, 30-40 m; European larch, light and open, on the sunny slopes and standing alone in the pastures (the
    // larch meadows); and over the last 100 m or so below the tree line, larch and Swiss stone pine (arolla, Zirbe)
    // take over, shorter and wind-shaped, in place of the old 6-8 m pine_ cones.
    float alpineSc = 0;
    int alpineVariant = -1;
    if (gTreesNew && B.id == BiomeId::Alpine && kind.rfind("pine_", 0) == 0 && hasPart("spruce_0") && hasPart("larch_0") && hasPart("arolla_0")) {
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f);
      const float high = smoothstep(t.treeLine - 110, t.treeLine - 15, p.y);
      const float open = 1 - smoothstep(0.15f, 0.55f, smoothstep(-0.15f, 0.2f, fbm(p.x * 0.008f, p.z * 0.008f, seed + 2, 3)));
      const float larch = 0.1f + 0.25f * open + 0.2f * high, arolla = 0.45f * high;
      species = k < arolla ? "arolla_" : k < arolla + larch ? "larch_" : "spruce_";
      // (Shorter towards the tree line: at 2000 m and more a spruce or larch is 15-25 m, not 35.)
      // (The forest's spruce, its lower trunk bare and stubbed, only deep in a wood and back from the way: out in the
      // open and along a wood's edge or a trail, a spruce keeps its live boughs down to the ground.)
      if (species[0] == 's') alpineVariant = open > 0.25f || t.roadDistAt(p.x, p.z) < hw + 14 ? 1 + int(k2 * 1.99f) : int(k2 * 2.99f);
      alpineSc = (0.78f + 0.3f * k2) * (1 - 0.4f * high) * (p.y > t.treeLine - 30 ? 0.8f : 1.0f);
    }
    // The fjords' (tools/plants/build_fjord_trees.py, after Norwegian photos): downy birch, the commonest tree on
    // the fjord sides, 8-16 m, single, in clumps and wind-bent; Scots pine above them, 14-24 m; rowan among the
    // birches. In place of the old birch_ (silver birch, which weeps), tree_ (a generic broadleaf) and pine_ cones.
    float fjordSc = 0;
    if (gTreesNew && B.fjord && hasPart("downybirch_0") && hasPart("nordpine_0") && hasPart("rowan_0")) {
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f);
      if (kind.rfind("birch_", 0) == 0) species = "downybirch_";
      else if (kind.rfind("tree_", 0) == 0) species = k < 0.4f ? "rowan_" : "downybirch_";
      else if (kind.rfind("pine_", 0) == 0) species = "nordpine_";
      // (An invented place's map says which woods are birch and which spruce.)
      if (c.place && c.place->invented && species && hasPart("spruce_0")) {
        const float spruce = c.place->land->spruce.at(p.x + c.placeX, p.z + c.placeZ);
        species = k2 < spruce ? "spruce_" : k < 0.12f ? "rowan_" : k < 0.2f ? "nordpine_" : "downybirch_";
        if (species[0] == 's') alpineVariant = t.roadDistAt(p.x, p.z) < hw + 14 ? 1 + int(k * 1.99f) : int(k * 2.99f), alpineSc = 0.6f + 0.25f * k;
      }
      if (species && alpineSc == 0) {
        const std::string sp = species;
        fjordSc = sp == "nordpine_" ? 0.8f + 0.3f * k2 : sp == "rowan_" ? 0.7f + 0.35f * k2 : 0.75f + 0.35f * k2;
        if (p.y > t.treeLine - 30) fjordSc *= 0.8f;  // (stunted up by the tree line)
      }
    }
    // Lapland's (tools/plants/build_lapland_trees.py, after photos of Pallas, Ylläs and Riisitunturi): the narrow
    // northern spruces and Scots pines under their caps of snow, and the leafless, frosted mountain birches, at much
    // the old models' heights, so at the sizes the Winter block above chose (the bog's stunted pines too).
    float laplandSc = 0;
    if (gTreesNew && B.id == BiomeId::Winter && hasPart("snowspruce_0") && hasPart("snowscots_0") && hasPart("mtnbirch_0")) {
      static const std::pair<const char*, const char*> kLapland[] = {{"lapspruce_", "snowspruce_"}, {"lappine_", "snowscots_"}, {"fellbirch_", "mtnbirch_"}};
      for (auto& [from, to] : kLapland)
        if (kind.rfind(from, 0) == 0) species = to, laplandSc = sc;
    }
    // The Schoorl dunes' (tools/plants/build_dunes_trees.py, after Dutch photos): the plantations' Corsican black
    // pines, 17-23 m, tall dark trunks under high crowns, and out on the open dune the wind-shaped Scots pines,
    // 9-13 m, broad and leaning; a silver birch in the damp slacks. At the sizes the Dunes block above chose.
    float dunesSc = 0;
    if (gTreesNew && B.dunes && hasPart("corsican_0") && hasPart("dunescots_0")) {
      if (kind.rfind("blackpine_", 0) == 0) species = "corsican_", dunesSc = sc;
      else if (kind.rfind("scotspine_", 0) == 0) species = "dunescots_", dunesSc = sc;
      else if (kind.rfind("birch_", 0) == 0 && hasPart("silverbirch_0")) species = "silverbirch_", dunesSc = 0.6f + 0.25f * std::fmod(r * 13.7f, 1.0f);
    }
    // The cherry valley's (tools/plants/build_sakura_trees.py, after Japanese photos): Somei-yoshino cherries in
    // bloom, 9-11 m and wider than tall, and the hills' sugi (Japanese cedar) plantations, 26-30 m, with now and
    // then an old giant of 35 m (sugi_2), in place of the old 6-8 m cherries and 11-14 m cones.
    float sakuraSc = 0;
    int sakuraVariant = -1;
    if (gTreesNew && B.id == BiomeId::Sakura && hasPart("yoshino_0") && hasPart("sugi_0")) {
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f);
      if (kind.rfind("sakura_", 0) == 0) {
        const float rd = t.roadDistAt(p.x, p.z);
        if (rd < hw + 5 || (c.bike == Bike::Mtb && rd < hw + 9.5f && underGates(t, out.shrines, t.roadSAt(p.x, p.z), kGateCrown))) return;  // (a cherry's low, wide crown would fill the way: as the avenues', stood back)
        species = "yoshino_", sakuraSc = 0.7f + 0.25f * k2;
      }
      else if (kind.rfind("cedar_", 0) == 0) {
        // (Nor a cedar's trunk between the gates' pillars, or through the stones under them.)
        if (c.bike == Bike::Mtb && t.roadDistAt(p.x, p.z) < kGateTrunk && underGates(t, out.shrines, t.roadSAt(p.x, p.z), 3)) return;
        species = "sugi_", sakuraSc = 0.85f + 0.2f * k2;
        sakuraVariant = k < 0.05f ? 2 : int(k2 * 1.99f);
        if (sakuraVariant == 2) sakuraSc = 0.9f + 0.12f * k2;
      }
    }
    // Tuscany's and Provence's scattered trees (tools/plants/build_med_trees.py): olive, Italian cypress and stone
    // pine at their real size, in place of the old 3 m olives, 8-9 m cypresses and 8-10 m stone pines.
    float medSc = 0;
    if (gTreesNew && (B.id == BiomeId::Tuscany || B.id == BiomeId::Provence) && hasPart("olivetree_0") && hasPart("ccypress_0") && hasPart("umbrella_0")) {
      const float k2 = std::fmod(r * 13.7f, 1.0f);
      if (kind.rfind("olive_", 0) == 0) species = "olivetree_", medSc = 0.8f + 0.25f * k2;
      else if (kind.rfind("cypress_", 0) == 0) species = "ccypress_", medSc = 0.8f + 0.2f * k2;
      else if (kind.rfind("stonepine_", 0) == 0) species = "umbrella_", medSc = 0.8f + 0.25f * k2;
    }
    // The Savanna's (tools/plants/build_savanna_trees.py, after Kenyan photos): the umbrella thorn, 7-11.5 m under a
    // flat parasol wider than it is tall, and by water the fever tree, 14-22 m, its limbs sulphur yellow, in place
    // of the old 5-6.6 m acacias and the 14 m fevertree_0.
    float savSc = 0;
    if (gTreesNew && B.id == BiomeId::Savanna && hasPart("tortilis_0") && hasPart("yfever_0")) {
      const float k2 = std::fmod(r * 13.7f, 1.0f);
      if (kind.rfind("acacia_", 0) == 0) {
        if (t.roadDistAt(p.x, p.z) < hw + 3) return;  // (a thorn's parasol hangs low: stood back from the way)
        species = "tortilis_", savSc = 0.8f + 0.25f * k2;
      } else if (kind.rfind("fevertree_", 0) == 0) species = "yfever_", savSc = 0.78f + 0.22f * k2;
    }
    // The Red rock canyon's (tools/plants/build_canyon_trees.py, after Utah photos): Utah juniper, 4-6 m, twisted,
    // shreddy and half dead on the rims, and two-needle pinyon, 4.5-8.5 m, in place of build_utah.py's leafy
    // juniper_ and pinyon_. At the sizes the stage chose.
    float canyonSc = 0;
    if (gTreesNew && B.id == BiomeId::Canyon && hasPart("osteo_0") && hasPart("edulis_0")) {
      if (kind.rfind("juniper_", 0) == 0) species = "osteo_", canyonSc = sc;
      else if (kind.rfind("pinyon_", 0) == 0) species = "edulis_", canyonSc = sc;
    }
    // The Cornish coast's, the cliff-top path's and the moor's hawthorns (tools/plants/build_hawthorn_trees.py, after
    // British photos): out in the open and on the cliffs, small and wind-sculpted, all swept the same way (to the
    // north-east, away from the prevailing south-westerlies), the odd gnarled veteran; in a gully or by a river,
    // sheltered, an upright small tree. The coast's sheltered combes: beech and (for sycamore) maple, half grown.
    float thornSc = 0;
    int thornVariant = -1;
    float yaw = r * 6.283f;
    const bool british = B.id == BiomeId::Coast || B.id == BiomeId::CoastPath || B.id == BiomeId::Moor;
    if (gTreesNew && british && kind.rfind("hawthorn_", 0) == 0 && hasPart("thorn_0")) {
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f);
      if (B.sea && p.y < t.waterY + 3) return;  // (no hawthorn out on a beach's sand: they stop at the back of the shore)
      const bool sheltered = t.gullyAt(p.x, p.z) > 0.1f || t.riverAt(p.x, p.z) > 0.1f;
      thornVariant = sheltered ? (k < 0.7f ? 2 : k < 0.85f ? 3 : 1) : (k < 0.45f ? 0 : k < 0.85f ? 1 : 3);
      species = "thorn_", thornSc = 0.8f + 0.3f * k2;
      if (thornVariant != 2) yaw = 0.79f + 0.5f * (k2 - 0.5f);  // (+x of the model, its lee, to the north-east)
    } else if (gTreesNew && B.id == BiomeId::Coast && kind.rfind("tree_", 0) == 0 && hasPart("beech_0") && hasPart("maple_0")) {
      const float k2 = std::fmod(r * 13.7f, 1.0f);
      species = std::fmod(r * 7.31f, 1.0f) < 0.55f ? "beech_" : "maple_", thornSc = 0.55f + 0.2f * k2;
    }
    // The Alps' valley broadleaves, along the wood's lower edges and alone in the pastures: sycamore (the maple of
    // the high farms), beech, and rowan higher up.
    if (gTreesNew && B.id == BiomeId::Alpine && kind.rfind("tree_", 0) == 0 && hasPart("beech_0") && hasPart("maple_0") && hasPart("rowan_0")) {
      const float k = std::fmod(r * 7.31f, 1.0f), k2 = std::fmod(r * 13.7f, 1.0f), up = smoothstep(t.treeLine - 160, t.treeLine - 60, p.y);
      species = k < 0.2f + 0.6f * up ? "rowan_" : k < 0.65f + 0.3f * up ? "maple_" : "beech_";
      thornSc = 0.75f + 0.25f * k2;
    }
    bool oak = species != nullptr;
    if (oak) {
      const float k = std::fmod(r * 31.3f, 1.0f);
      kind = species + std::to_string(int(std::fmod(r * 977, 1.0f) * 2.99f));
      // (A grove's redwoods all much of an age, the 1901 planting: 0.88-1.04 of the models' 50-66 m. Kanuka from
      // young to old, 0.7-1.1 of its 7-13 m.)
      const std::string sp = species;
      sc = sp == "sequoia_" ? 0.88f + 0.16f * k : sp == "kunzea_" ? 0.7f + 0.4f * k : 0.82f + 0.23f * k;
      if (alpineSc > 0) sc = alpineSc;
      if (fjordSc > 0) sc = fjordSc;
      if (dunesSc > 0) sc = dunesSc;
      if (sakuraSc > 0) sc = sakuraSc;
      if (medSc > 0) sc = medSc;
      if (savSc > 0) sc = savSc;
      if (canyonSc > 0) sc = canyonSc;
      if (thornSc > 0) sc = thornSc;
      if (thornVariant >= 0) kind = species + std::to_string(thornVariant);
      if (sakuraVariant >= 0) kind = species + std::to_string(sakuraVariant);
      if (laplandSc > 0) {
        sc = laplandSc;
        if (std::string(species) == "mtnbirch_") kind = species + std::to_string(int(std::fmod(r * 977, 1.0f) * 1.99f));  // (two habits)
      }
      if (alpineVariant >= 0) kind = species + std::to_string(alpineVariant);
    }
    else if (englishWoods(B.id)) sc *= 1.9f, stretch = 1.85f;
    // The Rainforest's new trees (tools/plants/build_rftrees.py, --trees
    // new): gavilán and Virola in the canopy (25-41 m), kapok and almendro
    // standing out of it (41-47 m), at their real height, their buttresses
    // grown out of the bole; instanced near the road as the woods' trees.
    if (gTreesNew && B.id == BiomeId::Rainforest) {
      static const std::pair<const char*, const char*> kRain[] = {{"jungle_0", "gavilan_0"}, {"jungle_1", "gavilan_1"}, {"jungle_2", "virola_0"},
                                                                  {"kapok_0", "ceiba_0"},    {"kapok_1", "ceiba_1"},    {"rfgiant_0", "almendro_0"}};
      for (auto& [from, to] : kRain)
        if (kind == from && hasPart(to)) {
          kind = to, sc = 0.84f + 0.2f * std::fmod(r * 31.3f, 1.0f), oak = true;
          break;
        }
    }
    if (trail && t.roadDistAt(p.x, p.z) < 9) {
      float d = trailDist(road, t, p.x, p.z), g = girth(kind, sc, stretch);
      if (d < kTrailClear + g || t.earthAt(p.x, p.z) > 0.2f) return;  // (nor out of a berm)
      if (d < 12) out.trees.push_back({p, g});
    }
    // (The Rainforest's canopy is a dark, shaded green, its trunks greyed
    // with moss and lichen, not pale: the old trees' atlases were pale, the
    // new ones are painted dark.)
    float tint = B.id == BiomeId::Rainforest ? (oak ? 0.86f + 0.14f * r : 0.72f + 0.16f * r) : 0.92f + 0.16f * r;
    // (The dunes' Scots pines on the Fjords' atlas, painted for a Norwegian summer's softer light: in the dunes' sun
    // they read bright and leafy, where the photos' are a dark blue-green.)
    if (dunesSc > 0 && kind.rfind("dunescots_", 0) == 0) tint *= 0.74f;
    if (sakuraSc > 0 && kind.rfind("yoshino_", 0) == 0) tint *= 0.82f;
    // (The Coast's combe beeches and maples are the Spring woods' models, in May's fresh lime green: a coast in summer
    // has them a deeper green, and the pale clump read as lollipops on the skyline.)
    if (thornSc > 0 && B.id == BiomeId::Coast && (kind.rfind("beech_", 0) == 0 || kind.rfind("maple_", 0) == 0)) tint *= 0.78f;  // (the avenues' cherries likewise: blossom read overexposed white)
    out.treeSpots.push_back({p.x, p.z});
    // (The Alps', the fjords', the dunes' and Lapland's trees instanced out to 100 m from the way, not 35: past that a tree in the soup is only its far
    // twin, a few flat cards, and from a viewpoint over a lake or a meadow those stood out close by as cut-outs.
    // Instanced, each is drawn by its distance from the camera instead: the full model, then its _mid, then _far.)
    // (Lapland's forest and the cherry valley's sugi are thick to the trail: 60 m holds their count near the Spring woods'.)
    const float instanced = laplandSc > 0 || sakuraSc > 0 ? 60.0f : alpineSc > 0 || fjordSc > 0 || dunesSc > 0 || medSc > 0 || savSc > 0 || canyonSc > 0 || thornSc > 0 ? 100.0f : kFullDetail;
    if (kind.rfind("tykkygeo_", 0) == 0 && t.roadDistAt(p.x, p.z) < hw + 80)
      putTree(out.treeLayer, soup, kind, {p.x, p.y - 0.12f, p.z}, yaw, sc, tint, kSnowTreeNear, kSnowTreeLite);
    else if (oak && t.roadDistAt(p.x, p.z) < hw + instanced)
      putTree(out.treeLayer, soup, kind, {p.x, p.y - 0.15f, p.z}, yaw, sc, tint);
    else
      put(pick(kind, p.x, p.z), MatrixMultiply(MatrixScale(1, stretch, 1), place({p.x, p.y - 0.15f, p.z}, yaw, sc)), p, tint, true);
    // Lianas: rooted at a canopy tree's foot and climbing into its crown,
    // their loops and aerial roots hanging beside the trunk. (Near the road
    // only, where they can be seen; scaled to reach into this tree's crown.)
    const bool canopyTree = kind.rfind("jungle_", 0) == 0 || kind.rfind("gavilan_", 0) == 0 || kind.rfind("virola_", 0) == 0;
    if (B.id == BiomeId::Rainforest && canopyTree && t.roadDistAt(p.x, p.z) < hw + kFullDetail + 15 &&
        std::fmod(r * 31.7f, 1.0f) < 0.3f && hasPart("liana_0")) {
      const std::string ln = "liana_" + std::to_string(int(r * 977) % 2);
      float a = r * 53.0f, h = topOf(kind) * sc, lsc = std::clamp(0.62f * h / 21.0f, 0.4f, 1.1f);
      const float off = oak ? 0.95f : 0.7f;  // (clear of the new trees' stouter boles)
      Vector3 q = ground(p.x + off * std::cos(a), p.z + off * std::sin(a));
      bool ok = true;
      if (trail && t.roadDistAt(q.x, q.z) < 9) ok = trailDist(road, t, q.x, q.z) > kTrailClear + 2.2f * lsc + 0.5f;
      if (ok) put(ln, place({q.x, q.y - 0.05f, q.z}, a + 1.2f, lsc), q, 0.85f + 0.15f * r, true);
    }
  };

  // The Rainforest's understorey: under the canopy, in its shade, tree
  // ferns, young palms and saplings of the canopy's own trees, three to six
  // metres high. (On a trail, kept off the line like the trees.)
  auto understorey = [&](Vector3 p, float r, float r2) {
    std::string kind;
    float sc;
    if (r < 0.55f) kind = "treefern_" + std::to_string(int(r2 * 97) % 2), sc = 0.6f + 0.6f * r2;
    else if (hasPart("rfpalm_0")) kind = "rfpalm_" + std::to_string(int(r2 * 97) % 2), sc = 0.6f + 0.5f * r2;
    else kind = "palm_" + std::to_string(int(r2 * 97) % 2), sc = 0.4f + 0.35f * r2;
    if (!hasPart(kind)) return;
    if (trail && t.roadDistAt(p.x, p.z) < 9) {
      float d = trailDist(road, t, p.x, p.z), g = girth(kind, sc);
      if (d < kTrailClear + g || t.earthAt(p.x, p.z) > 0.2f) return;  // (nor out of a berm)
      if (d < 12) out.trees.push_back({p, g});
    }
    put(lod(kind, p.x, p.z), place({p.x, p.y - 0.1f, p.z}, r2 * 6.283f, sc), p, 0.9f + 0.2f * r, true);
  };

  if (B.id == BiomeId::Sakura) out.shrines = shrineSites(c, road, t, seed);

  // (Green woods, where a bush at a wood's edge belongs.)
  const bool lushWoods = !B.snowy && !B.terraces && !B.dunes && !B.city && B.oasis <= 0 && B.grassA.g > B.grassA.r &&
                         B.id != BiomeId::Rainforest && B.id != BiomeId::Volcano;
  // Trees: forests in patches, thinning out to nothing at the tree line.
  for (float z = t.minZ; z < t.maxZ; z += 5.5f, soup.dropShut())
    for (float x = t.minX; x < t.maxX; x += 5.5f) {
      int ix = int(std::lround(x)), iz = int(std::lround(z));
      float px = x + (hash01(ix, iz, seed) - 0.5f) * 5, pz = z + (hash01(ix, iz, seed + 1) - 0.5f) * 5;
      if (!t.inside(px, pz, 2.5f) || (!trail && !clear(px, pz, 3.5f))) continue;
      Vector3 p = ground(px, pz);
      if (!dry(p) || t.normalAt(px, pz).y < 0.6f || t.gullyAt(px, pz) > 0.6f) continue;  // (not in a stream)
      if (B.fields && t.normalAt(px, pz).y > 0.9f) {
        // Not out in the fields (the land's colour has them where it's
        // level enough: see colourOf in terrain.cpp), only along their
        // edges; nor among a Tuscan grove's own planted rows of olives.
        float edge;
        uint32_t id;
        int crop = fieldAt(px, pz, c.seed, B.lavender, &edge, &id);
        if (crop >= 0 && edge < 0.45f) continue;
        if (B.id == BiomeId::Tuscany && crop < 0 && oliveGrove(id, c.seed)) continue;
      }
      float forest = smoothstep(-0.15f, 0.2f, fbm(px * 0.008f, pz * 0.008f, seed + 2, 3));
      if (woodsMapped(c)) forest = woodsAt(c, px, pz);
      // The Rainforest is forest from end to end, not woods in a meadow:
      // gaps only where one has fallen, and the patches here just thin it.
      if (B.id == BiomeId::Rainforest) forest = 0.88f + 0.12f * forest;
      // Rotorua's forest is forest end to end (planted and native), open
      // only by the lakes (the land's colour reads the same noise) and where
      // the ground steams.
      if (B.id == BiomeId::Volcano) {
        const float open = smoothstep(0.2f, 0.5f, fbm(px * 0.009f, pz * 0.009f, c.seed + 165, 2)) * smoothstep(t.waterY + 14, t.waterY + 2, p.y);
        forest = (0.86f + 0.14f * forest) * (1 - open) * (1 - smoothstep(0.02f, 0.15f, rotoruaGeo(px, pz, c.seed)));
      }
      // The Schoorl dunes: pine plantations with open dune between, and no
      // trees in a blowout (the wind took the sand from under them).
      float blowHere = 0;
      if (B.dunes) {
        forest = schoorlWoods(px, pz, c.seed);
        blowHere = schoorlBlowout(px, pz, c.seed) * (1 - 0.75f * smoothstep(0.35f, 0.75f, forest));
      }
      // The tree line isn't a contour: it reaches up the ribs and sheltered
      // hollows and stops short on the open faces, the trees thinning and
      // shrinking over the last 50 m or so.
      const float line = t.treeLine + 30 * fbm(px * 0.01f, pz * 0.01f, seed + 64, 2);
      float alt = 1.0f - smoothstep(line - 45, line + 5, p.y);
      // (Lapland's fells: the crown-snow-loaded spruces and birches go on
      // up past the forest's edge, thinning out over the shoulder; the
      // tops are bare.)
      if (B.fells) alt = 1.0f - smoothstep(line + 10, line + 55, p.y);
      float density = B.forest * (trail ? 1.25f : 1.0f);
      // Out in the open, not one lone tree every so often evenly spread,
      // but a few together here and there, as they seed and shelter each other.
      float clump = smoothstep(0.2f, 0.55f, fbm(px * 0.045f, pz * 0.045f, seed + 61, 2));
      float want = std::min(1.0f, (forest * 0.85f + 0.06f * clump) * density);
      // In the desert, trees only where their roots reach water: thick round an oasis, none on the sand.
      const bool oasis = B.oasis > 0;
      if (oasis) want = 0.5f * smoothstep(t.waterY + B.oasis, t.waterY + B.oasis * 0.5f, p.y);
      // The road's setting here: woods close in on it whatever the
      // patches say; a ridge, a village street and the drop below a
      // balcony road are kept open for the view.
      float rd = t.roadDistAt(px, pz);
      if (rd < 170 && !oasis) {
        const Stretch* st = nullptr;
        float rs = t.roadSAt(px, pz), near = 1 - smoothstep(100, 170, rd);
        if (float w = F.weight(Setting::Woods, rs)) want = std::max(want, 0.78f * w * near);
        else if (float w2 = F.weight(Setting::Ridge, rs) + F.weight(Setting::Village, rs)) want *= 1 - 0.8f * w2 * near;
        else if (float w3 = F.weight(Setting::Balcony, rs, &st)) {
          RoadPoint rp = road.at(rs);
          float lat = (px - rp.pos.x) * rp.right.x + (pz - rp.pos.z) * rp.right.z;
          if (lat * float(st->side) < 0) want *= 1 - 0.7f * w3 * near;
        }
      }
      // A moor is all but treeless, grazed and burnt: a few hawthorns and
      // rowans down the burns' gullies and along the rivers, where the
      // sheep and the wind can't reach, and the odd one alone.
      if (B.heath && !(B.cliffs && rd < 170 && F.weight(Setting::Woods, t.roadSAt(px, pz)) > 0)) want *= 0.08f + 0.92f * std::max(smoothstep(0.03f, 0.25f, t.gullyAt(px, pz)), smoothstep(0.05f, 0.4f, t.riverAt(px, pz)));
      // A fjord's sides: birch and pine woods on the steep lower slopes,
      // none on the bare granite slabs (the same patches as terrain.cpp's,
      // whose seed is 101 back from ours).
      if (B.fjord) {
        float ny = t.normalAt(px, pz).y;
        want *= 0.6f + 0.8f * smoothstep(0.95f, 0.75f, ny);
        if (ny < 0.95f && ny > 0.5f && fbm(px * 0.045f, pz * 0.045f, seed - 101 + 71, 2) > 0.2f - 0.35f * (0.95f - ny)) want = 0;
      }
      // Alpine valleys: the steep sides wooded, the gentler ground grazed
      // open as pasture, with a spruce or two standing alone.
      if (B.id == BiomeId::Alpine) {
        want *= 0.5f + 0.8f * smoothstep(0.95f, 0.8f, t.normalAt(px, pz).y);
        // In the heart of a spruce wood the canopy closes: trunk by trunk.
        want = std::max(want, 0.95f * smoothstep(0.55f, 0.85f, forest));
      }
      // The Savanna: here and there a stand of whistling thorn and thorn
      // bush (on the black-cotton soils of Laikipia whole plains of it),
      // between them open grass with the odd tree.
      if (B.id == BiomeId::Savanna) want = std::max(want, 0.2f * smoothstep(0.3f, 0.55f, fbm(px * 0.012f, pz * 0.012f, seed + 136, 2)));
      // Lapland's open bogs (aapa mires), level and low: a few stunted pines, no forest.
      if (B.id == BiomeId::Winter && t.normalAt(px, pz).y > 0.985f && p.y < t.waterY + 6) want *= 0.12f;
      // (and up on a fell's shoulder they stand apart, in ones and twos)
      if (B.fells && p.y > line - 60) want = std::min(want, 0.22f) * (0.5f + clump);
      if (t.volcano.in(px, pz) > 0.34f) want = 0;  // bare lava up the cone
      if (B.dunes) want *= 1 - smoothstep(0.2f, 0.5f, blowHere);
      if (hash01(ix, iz, seed + 3) > want * alt * treeDensity * treeFold) continue;
      // (Autumn's trees are several times the size: fewer trunks close the canopy, inside the budget.)
      if (englishWoods(B.id) && hash01(ix, iz, seed + 44) > 0.68f) continue;
      float r = hash01(ix, iz, seed + 4), sc = (0.75f + 0.6f * hash01(ix, iz, seed + 5)) * (0.6f + 0.4f * alt);
      // A wood's edge: younger, smaller trees and scrub where it spreads
      // into the open, the old big ones inside it.
      float edge = std::clamp(1 - std::fabs(forest - 0.3f) / 0.28f, 0.0f, 1.0f), inner = smoothstep(0.6f, 1.0f, forest);
      sc *= (1 - 0.3f * edge) * (1 + 0.15f * inner);
      // In May a wood's edge is white with hawthorn blossom ("May"): the
      // scrub where the wood spreads into a glade or a field.
      if (B.id == BiomeId::Spring && edge > 0.3f && hash01(ix, iz, seed + 64) < 0.3f * edge && dry(p) && clear(px, pz, 3) &&
          hasPart("mayblossom_0") && (!trail || t.roadDistAt(px, pz) > 9 || trailDist(road, t, px, pz) > kTrailClear + 2.5f)) {
        put(lod("mayblossom_" + std::to_string(int(hash01(ix, iz, seed + 65) * 977) % 2), px, pz), place(p, r * 40, 0.85f + 0.4f * r), p, 0.94f + 0.12f * r, true);
        continue;
      }
      if (lushWoods && edge > 0.3f && hash01(ix, iz, seed + 62) < 0.35f * edge && dry(p) && clear(px, pz, 2)) {
        putShrub(out.treeLayer, soup, t, B, p, forest, ShrubSpot::Edge, hash01(ix, iz, seed + 63), 1);
        continue;
      }
      if (B.id == BiomeId::Volcano && hasPart("ponga_0")) {
        // Far off, the tall columns of the groves and the pines read the same
        // with fewer of them; near the trail, under them, the understorey of
        // tree ferns (ponga, wheki) and crown fern that the photos show.
        // (Trees two to three times the height of a wood's: far fewer
        // trunks make the forest, inside the vertex budget.)
        if (rd >= hw + kFullDetail) {
          if (hash01(ix, iz, seed + 41) > 0.1f) continue;
          sc *= 1.08f;
        } else if (hash01(ix, iz, seed + 43) > 0.54f) {
          continue;
        } else if (hash01(ix, iz, seed + 41) > 0.52f) {
          const float r2 = hash01(ix, iz, seed + 42);
          std::string kind = r2 < 0.5f ? "ponga_" + std::to_string(int(r2 * 97) % 2) : r2 < 0.7f ? "wheki_0" : "crownfern_" + std::to_string(int(r2 * 97) % 2);
          float usc = r2 < 0.7f ? 0.6f + 0.5f * r : 0.8f + 0.5f * r;
          if (trail && t.roadDistAt(p.x, p.z) < 9) {
            float d = trailDist(road, t, p.x, p.z), g = girth(kind, usc);
            if (d < kTrailClear + g || t.earthAt(p.x, p.z) > 0.2f) continue;
            if (d < 12) out.trees.push_back({p, g});
          }
          put(lod(kind, p.x, p.z), place({p.x, p.y - 0.1f, p.z}, r2 * 6.283f, usc), p, 0.92f + 0.16f * r, true);
          continue;
        }
      }
      if (B.dunes && hasPart("blackpine_0")) {
        // Pines with broad high crowns: far off, fewer and a little bigger
        // read the same (inside the vertex budget); near the trail, the
        // trunks a few metres apart as a plantation's are.
        if (rd >= hw + kFullDetail) {
          if (hash01(ix, iz, seed + 41) > 0.22f) continue;
          sc *= 1.08f;
        } else if (hash01(ix, iz, seed + 43) > 0.62f) {
          continue;
        }
      }
      if (B.id == BiomeId::Rainforest) {
        // A closed canopy looks the same from far off with fewer, wider crowns: it keeps the jungle inside the budget.
        if (rd >= hw + kFullDetail) {
          if (hash01(ix, iz, seed + 41) > 0.26f) continue;
          sc *= 1.15f;
        } else if (hash01(ix, iz, seed + 43) > 0.72f) {
          continue;  // (crowns four times the area: fewer of everything still closes the canopy)
        } else if (hash01(ix, iz, seed + 41) > 0.5f) {
          // Near the road, the tall crowns (twice the size they were) need
          // only half the trunks; under them, the understorey: tree ferns,
          // young palms and saplings waiting for a gap, a few metres high.
          understorey(p, r, hash01(ix, iz, seed + 42));
          continue;
        }
      }
      plant(p, r, sc, lod);
    }

  // Singletrack runs through the trees, not past them: more of them right
  // beside it wherever there's forest, and in the woods a wall of trunks
  // a couple of metres either side, with ferns, grass, stumps and stones
  // crowding the worn line.
  if (trail) {
    std::mt19937 trng(seed + 555);
    auto woodsStretch = [&](float s) { return F.weight(Setting::Woods, s); };
    auto openAt = [&](float s) { return F.weight(Setting::Ridge, s) + F.weight(Setting::Village, s); };
    auto forestAt = [&](float x, float z) {
      float f = smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, seed + 2, 3));
      if (woodsMapped(c)) f = woodsAt(c, x, z);
      if (B.id == BiomeId::Rainforest) f = 0.88f + 0.12f * f;
      if (B.id == BiomeId::Volcano) f = (0.86f + 0.14f * f) * (1 - smoothstep(0.02f, 0.15f, rotoruaGeo(x, z, c.seed)));
      if (B.dunes) f = schoorlWoods(x, z, c.seed) * (1 - smoothstep(0.2f, 0.5f, schoorlBlowout(x, z, c.seed)));
      return f * std::min(1.0f, B.forest);
    };
    auto full = [](const std::string& name, float, float) { return name; };
    for (float s = road.first() + 3; s < road.last() - 3; s += 1.25f)
      for (float side : {-1.0f, 1.0f}) {
        float r0 = u(trng), r1 = u(trng), r2 = u(trng), r3 = u(trng);
        if (F.bridgeAt(s, 3)) continue;
        RoadPoint rp = road.at(s);
        float off = kTrailClear + 0.3f + 6.5f * r1 * r1;
        float px = rp.pos.x + rp.right.x * side * off, pz = rp.pos.z + rp.right.z * side * off;
        if (!t.inside(px, pz, 2.5f)) continue;
        Vector3 p = ground(px, pz);
        if (!dry(p) || t.normalAt(px, pz).y < 0.6f || t.gullyAt(px, pz) > 0.6f) continue;
        float alt = 1.0f - smoothstep(t.treeLine - 25, t.treeLine, p.y);
        float want = std::max(0.16f * forestAt(px, pz), 0.5f * woodsStretch(s)) * (1 - 0.8f * openAt(s));
        if (englishWoods(B.id) || B.id == BiomeId::Volcano || B.dunes) want *= 0.4f;  // (big trees: fewer of them make the wall)
        if (r0 > want * alt * treeDensity * treeFold) continue;
        plant(p, r2, 0.75f + 0.6f * r3, full);
      }

    // Green things where the grass is green; dry grass on sand, snow and rock.
    const bool lush = !B.snowy && !B.terraces && B.grassA.g > B.grassA.r;
    // (The Savanna's: tussocks of red oat grass, knee to thigh high, up to the worn line.)
    const std::string fern = B.id == BiomeId::Autumn ? "bracken_" : "fern_",
                      tuft = lush ? "tuft_" : B.id == BiomeId::Savanna && hasPart("redoat_0") ? "redoat_" : "drygrass_";
    const float thin = std::min(1.0f, treeDensity);
    for (float s = road.first() + 2; s < road.last() - 2; s += 0.8f)
      for (float side : {-1.0f, 1.0f}) {
        float r0 = u(trng), r1 = u(trng), r2 = u(trng), r3 = u(trng);
        if (F.bridgeAt(s, 1.5f)) continue;
        RoadPoint rp = road.at(s);
        float off = 0.5f + 2.6f * r1 * r1;
        float px = rp.pos.x + rp.right.x * side * off, pz = rp.pos.z + rp.right.z * side * off;
        if (!t.inside(px, pz, 2.5f)) continue;
        float woody = std::max(woodsStretch(s), forestAt(px, pz));
        // Not an even fringe (2026-12-17 review: ferns stood along the trail
        // in rows): the edge grows thick in stretches and thin in others,
        // and ferns come in patches (clump), as they spread from their
        // roots, with plain ground between.
        const float stretch = smoothstep(-0.3f, 0.3f, fbm(px * 0.05f, pz * 0.05f, seed + 301, 2));
        const float clump = smoothstep(-0.1f, 0.35f, fbm(px * 0.16f, pz * 0.16f, seed + 303, 2));
        if (r0 > (B.id == BiomeId::Rainforest ? 0.85f : 0.34f + 0.36f * woody) * thin * 1.0f) continue;
        Vector3 p = ground(px, pz);
        if (!dry(p) || t.gullyAt(px, pz) > 0.6f) continue;
        if (trailDist(road, t, px, pz) < 0.45f) continue;  // (another leg of the trail)
        if (gLine.onLane(px, pz, 0.3f)) continue;  // (a village's tarmac lane: nothing grows on it)
        bool onObstacle = false;
        for (const Obstacle& o : c.obstacles) onObstacle |= s > o.at - 1 && s < o.at + o.length + 1 && off < kObstacleHalf + 0.5f;
        if (onObstacle) continue;
        // A berm's face is bare, and so is a jump's.
        if (rp.hairpin > 0.1f && side * float(rp.outside) > 0 && off < 2.2f) continue;
        if (off < kBermCrest + 0.2f && t.earthAt(px, pz) > 0.06f) continue;
        std::string name;
        float sc = 0.9f + 0.7f * r3;
        int v = int(r3 * 977) % 2;
        int fernMates = 0;
        if (lush && r2 < 0.62f * woody) {
          // (Out of their patches, or right on the trodden edge, grass
          // instead; in a patch two or three together, so there are as many
          // as before, gathered.)
          if (gNaturalPlace && (std::fmod(r0 * 3.71f, 1.0f) > 1.6f * clump || off < 1.4f)) name = tuft + std::to_string(v);
          else {
            name = fern + std::to_string(v);
            if (gNaturalPlace && clump > 0.5f) fernMates = 1 + int(std::fmod(r3 * 7.7f, 1.0f) * 1.99f);
          }
        }
        else if (r2 < 0.86f) name = tuft + std::to_string(v), sc *= 0.8f + 0.5f * (1 - woody);
        else if (r2 < 0.93f) {
          // A stone: the few-triangle one does, at this size.
          name = B.rocks.pick(r3), sc = 0.12f + 0.2f * r3, p.y -= 0.04f;
          if (hasPart(name + "_far")) name += "_far";
        }
        else if (off < 1.4f) continue;
        else if (r2 < 0.965f && lush) {
          // A shrub at the trail's side, cut back by those who keep it: smaller than out in the land, its
          // outermost shoots just short of the line.
          const std::string shrub = shrubAt(t, B, p, woody, ShrubSpot::Edge, r3);
          if (shrub.empty() || !hasPart(shrub)) continue;
          const float size = 0.6f + 0.25f * r1, back = std::max(off, 0.7f + partReach(shrub) * size);
          const Vector3 q = ground(rp.pos.x + rp.right.x * side * back, rp.pos.z + rp.right.z * side * back);
          if (t.inside(q.x, q.z, 2.5f) && dry(q)) putShrub(out.treeLayer, soup, t, B, q, woody, ShrubSpot::Edge, r3, size);
          continue;
        }
        else if (r2 < 0.985f && woody > 0.4f && !B.terraces && B.id != BiomeId::Volcano) name = "stump", sc = 0.7f + 0.5f * r3;  // (Not in Rotorua. The old flat-shaded stump read as a lime-green lump there; stump.glb is now textured, PR 194.)
        else continue;
        // (The grass and ferns thick in stretches and thin in others, so the
        // fringe isn't an even line; stones and stumps as they were.)
        if (gNaturalPlace && (name.rfind(tuft, 0) == 0 || name.rfind(fern, 0) == 0) && std::fmod(r0 * 5.13f, 1.0f) > 0.55f + 0.65f * stretch) continue;
        // The English woods' trail edges in real geometry (build_woodfloor2.py):
        // bracken, frond by frond (green in spring, rust in autumn), and the
        // stumps of what was cut back to clear the way, sulphur tuft at the foot.
        if (englishWoods(B.id) && hasPart("brackengeo_0")) {
          const float rank = std::fmod(r1 * 13.7f, 1.0f);
          if (name.rfind(fern, 0) == 0 && off > 1.2f) {
            putDetail(out.detail, "brackengeo_" + std::to_string((B.id == BiomeId::Autumn ? 2 : 0) + v), {p.x, p.y - 0.03f, p.z}, r3 * 40,
                      0.55f + 0.3f * r3, 0.9f + 0.15f * r2, rank, 60, true, true);
            continue;
          }
          if (name == "stump") {
            putDetail(out.detail, "stumpgeo_0", {p.x, p.y - 0.04f, p.z}, r3 * 40, 0.75f + 0.4f * r3, 0.92f + 0.12f * r2, rank, 60, false, true);
            continue;
          }
        }
        // Grass grows in low, spreading clumps, not as single upright
        // spikes (which line a trail like a row of stakes): two or three
        // squat tufts together, wider than they are tall, each leaning a
        // little its own way. (A third fewer clumps, so about the same count.)
        // Under the Rainforest's canopy no grass grows: the trail's edges are
        // the forest's own ferns and seedlings, crowding in where the gap the
        // trail makes lets the light down.
        // A Lapland winter trail's edges: snow, deep and soft, with willow
        // and dwarf birch twigs standing out of it, now and then a young
        // spruce all but buried. (No grass, stones or stumps: they're under it.)
        if (B.id == BiomeId::Winter && hasPart("twigs_0")) {
          if (name.rfind(tuft, 0) == 0) {
            if (std::fmod(r0 * 7.31f, 1.0f) < 0.3f || off < 0.9f) continue;
            name = "twigs_" + std::to_string(v), sc = 0.55f + 0.6f * r3;
          } else if (off > 1.6f && std::fmod(r3 * 5.3f, 1.0f) < 0.5f && hasPart("buried_0")) {
            name = "buried_" + std::to_string(v), sc = 0.55f + 0.5f * r3;
          } else {
            continue;
          }
        }
        // Rotorua's trail edges (photos of the Redwoods' trails): crown fern,
        // ferns and tangle fern crowding the pumice in the bush and the
        // pines; in a redwood grove little but needles; on steaming ground
        // nothing.
        if (B.id == BiomeId::Volcano && hasPart("crownfern_0")) {
          if (rotoruaGeo(px, pz, c.seed) > 0.1f) continue;
          const float grove = rotoruaGroves(px, pz, c.seed);
          if (grove > 0.5f && std::fmod(r0 * 5.3f, 1.0f) < 0.55f) continue;
          if (name.rfind(tuft, 0) == 0) {
            const float k = std::fmod(r3 * 7.13f, 1.0f);
            if (k < 0.45f) name = "crownfern_" + std::to_string(v), sc = 0.7f + 0.5f * r3;
            else if (k < 0.72f) name = "fern_" + std::to_string(v), sc = 0.8f + 0.5f * r3;
            else if (k < 0.86f) name = "tanglefern_0", sc = 0.6f + 0.5f * r3;
          }
        }
        // The Schoorl dunes' trail edges (reference photos): out on the open
        // dune, crowberry and heather mats, grey dune grass, creeping willow,
        // marram where the sand is bare, a young pine seeding in; under the
        // pines mostly needles, the odd young pine. No stones (there are
        // none in the sand) and no old mossy stumps.
        if (B.dunes && hasPart("crowberry_0")) {
          const float wood = smoothstep(0.35f, 0.75f, schoorlWoods(px, pz, c.seed));
          const float blow = schoorlBlowout(px, pz, c.seed) * (1 - 0.75f * wood);
          const float k = std::fmod(r3 * 7.13f, 1.0f);
          if (name.rfind(tuft, 0) == 0) {
            if (wood > 0.5f && std::fmod(r0 * 5.3f, 1.0f) < 0.6f) continue;
            if (blow > 0.45f) {
              if (k < 0.55f) name = "marram", sc = 0.7f + 0.5f * r3;
            } else if (k < 0.3f * (1 - wood) && off > 0.7f) {
              name = "crowberry_" + std::to_string(v), sc = 0.35f + 0.25f * r3;
            } else if (k < 0.45f * (1 - wood) && off > 0.7f) {
              name = "heather_" + std::to_string(v), sc = 0.6f + 0.4f * r3;
            } else if (k < 0.5f && off > 1.2f && hasPart("creepwillow_0")) {
              name = "creepwillow_0", sc = 0.4f + 0.3f * r3;
            }
          } else if (name.rfind("drygrass_", 0) != 0) {
            if (off < 1.6f || std::fmod(r3 * 5.3f, 1.0f) < 0.6f) continue;
            name = "youngpine_" + std::to_string(v), sc = 0.5f + 0.5f * r3;
          }
        }
        if (B.id == BiomeId::Rainforest && name.rfind(tuft, 0) == 0) {
          name = "junglefern_" + std::to_string(v), sc = 0.4f + 0.45f * r3;
          // The gap's own wall: heliconias, elephant ears and calatheas
          // between the ferns, seedlings in the litter at its foot.
          const float k = std::fmod(r3 * 7.13f, 1.0f);
          if (hasPart("bigleaf_0")) {
            if (k < 0.22f) name = "heliconia_" + std::to_string(v), sc = 0.7f + 0.5f * r3;
            else if (k < 0.55f) name = "bigleaf_" + std::to_string(v), sc = 0.8f + 0.6f * r3;
            else if (k < 0.7f) name = "seedlings_0", sc = 0.8f + 0.4f * r3;
          }
          if (off < 0.3f + 0.8f * sc) continue;  // (arching over the edge, not across the line)
          // (The tall ones, heliconias and elephant ears, a step or two back: right by the trail they filled the view.)
          if (gNaturalPlace && (name.rfind("heliconia_", 0) == 0 || name.rfind("bigleaf_", 0) == 0) && off < 1.6f) continue;
        }
        // The Spring woods' trail: under the trees bluebells and wild
        // garlic come right up to the worn line (the floor's own drifts),
        // on the open edges cow parsley stands over the grass.
        if (B.id == BiomeId::Spring && hasPart("bluebell_0") && name.rfind(tuft, 0) == 0) {
          float blue = 0, ram = 0;
          springFloor(px, pz, c.seed, &blue, &ram);
          ram = std::max(ram, smoothstep(0.02f, 0.2f, t.gullyAt(px, pz)));
          const float k = std::fmod(r3 * 7.13f, 1.0f);
          if (woody > 0.45f && k < 0.25f + 0.7f * std::max(blue, ram)) {
            name = (ram > blue ? "ramsons_" : "bluebell_") + std::to_string(v), sc = 0.7f + 0.45f * r3;
            if (off < 0.35f + 0.5f * sc) continue;  // (a drift's edge, not across the line)
          } else if (woody < 0.6f && k > 0.8f && off > 1.0f) {
            name = "cowparsley_" + std::to_string(v), sc = 0.8f + 0.35f * r3;
          }
          // Beside the trail, where the rider looks: the plants in real
          // geometry, bells and petals modelled (detail.h), not cards.
          if (hasPart("bluebellgeo_0") && name.rfind(tuft, 0) != 0) {
            if (name.rfind("cowparsley_", 0) == 0) putGeoClump(out.detail, t, "cowparsleygeo_", p, 2, 0.35f, 1.15f + 0.3f * r3, 1, 70, true);
            else putGeoClump(out.detail, t, ram > blue ? "ramsonsgeo_" : "bluebellgeo_", p, 4 + int(r2 * 3), 0.45f + 0.2f * sc, 1.0f, 1, kDriftReach, false);
            out.undergrowth++;
            continue;
          }
        }
        if (name.rfind(tuft, 0) == 0) {
          if (std::fmod(r0 * 7.31f, 1.0f) < 0.35f) continue;
          const int n = 2 + int(std::fmod(r3 * 13.7f, 1.0f) * 2);
          for (int k = 0; k < n; k++) {
            float a = r1 * 40 + k * 2.4f, d = k == 0 ? 0.0f : 0.18f + 0.14f * std::fmod(r2 * (17 + k * 5), 1.0f);
            Vector3 q = ground(p.x + d * std::cos(a), p.z + d * std::sin(a));
            float h = std::fmod(r3 * (29 + k * 11), 1.0f), wide = 0.8f + 0.5f * h, tall = 0.45f + 0.45f * (1 - h);
            Matrix pm = MatrixMultiply(MatrixMultiply(MatrixScale(wide, tall, wide), MatrixRotateZ(0.25f * (h - 0.5f))),
                                       MatrixMultiply(MatrixRotateY(a * 1.7f), MatrixTranslate(q.x, q.y, q.z)));
            if (!settle(t, name, pm)) continue;
            soup.at(q).append(part(name), pm, 0.88f + 0.2f * std::fmod(r0 * (3 + k), 1.0f), false);
            out.undergrowth++;
          }
          continue;
        }
        if (putBigLeaf(out.treeLayer, soup, t, name, p, r1 * 40, sc, 0.92f + 0.16f * r0, r3)) {
          out.undergrowth++;
          continue;
        }
        // (Too small to need a far stand-in.)
        Matrix pm = place(p, r1 * 40, sc);
        if (!settle(t, name, pm)) continue;
        // (A stone under the rock photo: in its plain colours a mossy one was a lime lump by the trail.)
        if (rocksToDetail(soup, name, place(p, r1 * 40, sc), p, 0.92f + 0.16f * r0)) {
          out.undergrowth++;
          continue;
        }
        soup.at(p).append(part(name), pm, 0.92f + 0.16f * r0, false, isRockPart(name.c_str()) ? mat(Material::Rock) : 0);
        out.undergrowth++;
        // A fern's patch-mates: a metre or so off, away from the trail.
        for (int k = 0; k < fernMates; k++) {
          const float a = r1 * 40 + k * 2.4f, d = 0.7f + 0.6f * std::fmod(r2 * (13 + k * 7), 1.0f);
          const float qx = p.x + d * std::cos(a), qz = p.z + d * std::sin(a);
          if (trailDist(road, t, qx, qz) < 1.4f || !t.inside(qx, qz, 2.5f)) continue;  // (clear of a second line, too)
          const Vector3 q = ground(qx, qz);
          if (!dry(q)) continue;
          Matrix qm = place(q, a * 1.7f, sc * (0.7f + 0.4f * std::fmod(r3 * (5 + k), 1.0f)));
          if (!settle(t, name, qm)) continue;
          soup.at(q).append(part(name), qm, 0.92f + 0.16f * std::fmod(r0 * (3 + k), 1.0f), false, 0);
          out.undergrowth++;
        }
      }
  }

  // The water's edge: reed beds and bulrushes standing in the shallows,
  // sedge and rush tussocks on the wet bank above them, and where the
  // current has sorted it, a strip of shingle. Along every river and
  // round the lakes, wherever the land is green and the water isn't ice.
  if (!B.snowy && !t.frozen && !B.city && B.oasis <= 0 && hasPart("reeds_0")) {
    const bool desert = B.terraces;  // (a canyon's river: sedge and the odd reed, no beds)
    for (float z = t.minZ; z < t.maxZ; z += 1.4f)
      for (float x = t.minX; x < t.maxX; x += 1.4f) {
        int ix = int(std::lround(x * 3)), iz = int(std::lround(z * 3));
        float px = x + (hash01(ix, iz, seed + 70) - 0.5f) * 1.3f, pz = z + (hash01(ix, iz, seed + 71) - 0.5f) * 1.3f;
        if (!t.inside(px, pz, 2) || !clear(px, pz, 1.5f) || t.roadDistAt(px, pz) > 180) continue;
        float wet = t.riverAt(px, pz);
        Vector3 p = ground(px, pz);
        // Round a lake: the land just above its level (not the sea's shore).
        float lake = B.sea ? 0.0f : 1 - smoothstep(0.25f, 0.8f, p.y - t.waterY);
        if (p.y < t.waterY + 0.05f) lake = 0;
        float edge = std::max(lake, smoothstep(0.5f, 0.78f, wet) * (1 - smoothstep(0.83f, 0.86f, wet)));
        float bank = smoothstep(0.35f, 0.55f, wet) * (1 - smoothstep(0.7f, 0.8f, wet));
        if (!B.sea) bank = std::max(bank, smoothstep(0.4f, 0.9f, p.y - t.waterY) * (1 - smoothstep(1.6f, 2.4f, p.y - t.waterY)));
        if (edge <= 0.02f && bank <= 0.02f) continue;
        if (t.normalAt(px, pz).y < 0.75f) continue;  // (not down a cut bank)
        float r = hash01(ix, iz, seed + 72), k = hash01(ix, iz, seed + 73);
        // Beds come and go along the shore, as they do.
        float beds = smoothstep(-0.1f, 0.25f, fbm(px * 0.05f, pz * 0.05f, seed + 74, 2));
        float gravel = smoothstep(0.1f, 0.4f, fbm(px * 0.04f, pz * 0.04f, seed + 75, 2));
        float thin = std::min(1.0f, treeDensity);
        std::string name;
        float sc = 0.8f + 0.45f * k;
        if (edge > bank && r < edge * (desert ? 0.12f : 0.25f + 0.5f * beds) * thin)
          name = gravel > 0.6f && k < 0.4f ? "cattail_0" : "reeds_" + std::to_string(int(k * 97) % 2);
        else if (r < bank * 0.35f * thin)
          name = "sedge_" + std::to_string(int(k * 97) % 2), sc = 0.8f + 0.5f * k;
        else if (wet > 0.65f && r > 1 - 0.3f * gravel * thin && !B.dunes) {
          // A pebble on the shingle (the few-triangle stone does, this small).
          name = B.rocks.pick(k), sc = 0.06f + 0.12f * k;
          if (hasPart(name + "_far")) name += "_far";
          put(name, place({p.x, p.y - 0.02f, p.z}, r * 40, sc), p, 0.85f + 0.2f * k);
          continue;
        } else continue;
        put(lod(name, px, pz), place(p, r * 40, sc), p, 0.9f + 0.2f * k, true);
      }
  }

  // Stream banks: a brook's edge is not lawn cut with a knife. Rush and
  // sedge tussocks stand at the water's edge; ferns crowd the bank and
  // lean out over the water; grass on the bank's lip hangs over it; a mossy
  // stone sits here and there half in the water. (After reference photos
  // of woodland brooks and cloughs: Padley Gorge, Staly Brook, Poynton
  // Brook.) Full plants near the road, thinning to nothing well off it.
  if (!B.snowy && !t.frozen && !B.city && hasPart("sedge_0")) {
    const bool jungle = B.id == BiomeId::Rainforest;
    const bool green = !B.terraces && B.grassA.g > B.grassA.r;
    const std::string fernName = jungle && hasPart("junglefern_0") ? "junglefern_" : (B.id == BiomeId::Autumn || B.heath) && hasPart("bracken_0") ? "bracken_" : "fern_";
    const bool ferns = green && hasPart(fernName + "0");
    const std::string tuftName = green ? "tuft_" : "drygrass_";
    const float thin = std::min(1.0f, treeDensity);
    std::mt19937 brng(seed + 81);
    for (const Terrain::Channel& ch : t.channels())
      for (size_t i = 1; i + 1 < ch.pts.size(); i++) {
        const Vector3 a = ch.pts[i - 1], b = ch.pts[i + 1];
        const Vector3 fwd = Vector3Normalize({b.x - a.x, 0, b.z - a.z}), across = {-fwd.z, 0, fwd.x};
        for (float side : {-1.0f, 1.0f})
          for (int k = 0; k < 3; k++) {
            const float r0 = u(brng), r1 = u(brng), r2 = u(brng), r3 = u(brng);
            const float bk = std::max(1.0f, ch.bank[i]);
            const float off = ch.half[i] - 0.3f + (bk + 1.6f) * r1;
            const float along = (r3 - 0.5f) * 1.0f;
            const float px = ch.pts[i].x + across.x * side * off + fwd.x * along, pz = ch.pts[i].z + across.z * side * off + fwd.z * along;
            if (!t.inside(px, pz, 2) || !clear(px, pz, 1.5f)) continue;
            const float rd = t.roadDistAt(px, pz);
            const float near = 1 - smoothstep(35.0f, 100.0f, rd);
            // Lush stretches and barer ones along the stream, not an even fringe.
            const float lush = 0.55f + 0.6f * smoothstep(-0.3f, 0.3f, fbm(px * 0.06f, pz * 0.06f, seed + 82, 2));
            if (near <= 0 || r0 > near * thin * std::min(1.0f, lush)) continue;
            float e = 0, bw = 0, wy = 0;
            if (!t.waterEdge(px, pz, &e, &bw, &wy) || e < -0.35f) continue;
            if (trail && trailDist(road, t, px, pz) < 0.6f) continue;  // (a ford: the riding line stays clear)
            const Vector3 p = ground(px, pz);
            if (p.y < wy - 0.1f) continue;
            // Towards the water, flat on the ground.
            const Vector3 toWater = Vector3Scale(across, -side);
            const float lip = std::max(0.6f, bw);
            std::string name;
            float sc = 0.8f + 0.5f * r3, lean = 0;
            if (e < 0.5f) {
              // The water's edge: tussocks, and now and then a stone in it.
              // (No stones here: mossrock_ close up reads as a green faceted lump, and the
              // water thread's channelStones already line the bed.)
              if (r2 < 0.6f) name = "sedge_" + std::to_string(int(r3 * 97) % 2), lean = 0.15f;
              else continue;
            } else if (e < lip + 1.2f) {
              // The bank and its lip: ferns leaning out, grass hanging over.
              const float top = smoothstep(0.4f * lip, lip, e);
              // (No ferns up by the tree line and above: sedge and grass there.)
              if (ferns && r2 < 0.5f && p.y < t.treeLine - 40) name = fernName + std::to_string(int(r3 * 97) % 2), lean = 0.35f + 0.2f * top, sc = 0.8f + 0.6f * r3;
              else if (r2 < 0.8f) name = tuftName + std::to_string(int(r3 * 97) % 2), lean = 0.25f + 0.45f * top, sc = 0.9f + 0.5f * r3;
              else if (r2 < 0.9f) name = "sedge_" + std::to_string(int(r3 * 97) % 2), lean = 0.1f;
              else continue;
            } else continue;
            if (!hasPart(name)) continue;
            // In clumps, as they grow: sedge and grass two or three together,
            // a fern now and then with a smaller one beside it.
            const Vector3 axis = Vector3CrossProduct({0, 1, 0}, toWater);
            const bool fern = name.rfind(fernName, 0) == 0;
            const int n = fern ? 1 + int(r2 * 7.3f) % 2 : 2 + int(r0 * 13.7f) % 2;
            for (int j = 0; j < n; j++) {
              const float a = r1 * 40 + j * 2.4f, d = j == 0 ? 0.0f : (fern ? 0.45f : 0.25f) + 0.2f * std::fmod(r3 * (17 + j * 5), 1.0f);
              const Vector3 q = j == 0 ? p : ground(p.x + d * std::cos(a), p.z + d * std::sin(a));
              const float s2 = sc * (j == 0 ? 1.0f : 0.65f + 0.3f * std::fmod(r2 * (29 + j * 11), 1.0f));
              Matrix pm = MatrixMultiply(MatrixMultiply(MatrixScale(s2, s2, s2), MatrixRotateY(a * 1.7f)),
                                         MatrixMultiply(MatrixRotate(axis, lean), MatrixTranslate(q.x, q.y - 0.03f, q.z)));
              if (!settle(t, name, pm)) continue;
              soup.at(q).append(part(name), pm, 0.9f + 0.18f * std::fmod(r0 * (3 + j), 1.0f), false);
            }
          }
      }
  }

  // Rocks on steep ground and above the trees. (Not in the dunes: sand all the way down.)
  for (float z = t.minZ; z < t.maxZ && !B.dunes; z += 8, soup.dropShut())
    for (float x = t.minX; x < t.maxX; x += 8) {
      int ix = int(x), iz = int(z);
      float px = x + (hash01(ix, iz, seed + 6) - 0.5f) * 7, pz = z + (hash01(ix, iz, seed + 7) - 0.5f) * 7;
      if (!t.inside(px, pz, 3) || !clear(px, pz, 2.5f)) continue;
      Vector3 n = t.normalAt(px, pz), p = ground(px, pz);
      float chance = 0.04f + (1 - n.y) * 1.2f + smoothstep(t.treeLine - 20, t.treeLine + 30, p.y) * 0.3f;
      // Granite country (Dartmoor's woods and moors, the fjord): "clitter",
      // boulders strewn down a hillside in fields where the tors above have
      // broken up, with open ground between (the photos of Lustleigh Cleave).
      const bool granite = B.id == BiomeId::Autumn || B.id == BiomeId::Spring || B.id == BiomeId::Moor || B.id == BiomeId::Fjord;
      const float clitter = granite ? smoothstep(0.12f, 0.4f, fbm(px * 0.012f, pz * 0.012f, seed + 911, 2)) : 0.0f;
      chance += clitter * (0.18f + (1 - n.y) * 1.5f);
      if (B.snowy) chance = (1 - n.y) * 1.2f - 0.15f;  // (deep snow buries all but the boulders on steep ground)
      if (hash01(ix, iz, seed + 8) > chance) continue;
      // (Not in a village's gardens: a boulder by a cottage's door, or a wall's
      // length off it, says nobody ever cleared the plot.)
      if (t.roadDistAt(px, pz) < road.width / 2 + 40 && F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.05f) continue;
      float r = hash01(ix, iz, seed + 9);
      const float sc = 0.5f + 1.8f * r * r;
      put(lod(B.rocks.pick(std::fmod(r * 31, 1.0f)), px, pz), place({p.x, p.y - 0.2f, p.z}, r * 6.283f, sc), p);
      // In a field of them, smaller ones lie about the big one, broken from
      // it or rolled against it, sunk deeper.
      if (clitter > 0.2f) {
        const int many = 1 + int(hash01(ix, iz, seed + 912) * 3.5f * clitter);
        for (int j = 0; j < many; j++) {
          const float a = hash01(ix + j, iz, seed + 913) * 6.2831853f, d = (1.1f + 1.6f * hash01(ix, iz + j, seed + 914)) * std::max(sc, 0.7f);
          const float qx = px + std::cos(a) * d, qz = pz + std::sin(a) * d;
          if (!t.inside(qx, qz, 3) || !clear(qx, qz, 2.0f)) continue;
          const Vector3 q = ground(qx, qz);
          const float k = hash01(ix - j, iz + 3 * j, seed + 915), s2 = sc * (0.22f + 0.35f * k);
          put(lod(B.rocks.pick(std::fmod(k * 17, 1.0f)), qx, qz), place({q.x, q.y - 0.12f - 0.1f * s2, q.z}, k * 6.283f, s2), q);
        }
      }
    }

  // Rockfall: blocks that have come off a cliff lie in a talus apron at
  // its foot, big ones furthest out, small ones thick near the face.
  if (B.terraces) {
    for (float z = t.minZ; z < t.maxZ; z += 3.5f)
      for (float x = t.minX; x < t.maxX; x += 3.5f) {
        int ix = int(x * 4), iz = int(z * 4);
        float px = x + (hash01(ix, iz, seed + 40) - 0.5f) * 3.2f, pz = z + (hash01(ix, iz, seed + 41) - 0.5f) * 3.2f;
        if (!t.inside(px, pz, 3) || t.roadDistAt(px, pz) > 400 || !clear(px, pz, 1.5f)) continue;
        float ny = t.normalAt(px, pz).y;
        if (ny < 0.55f) continue;
        float h = t.heightAt(px, pz), apron = 0;
        for (int a = 0; a < 6; a++) {
          float dx = std::cos(a * 1.047f), dz = std::sin(a * 1.047f);
          for (float d : {6.0f, 14.0f, 24.0f})
            if (t.heightAt(px + dx * d, pz + dz * d) > h + d * 0.9f) apron = std::max(apron, 1 - d / 30);
        }
        if (apron <= 0) continue;
        float r = hash01(ix, iz, seed + 42);
        if (r > apron * 0.55f) continue;
        Vector3 p = ground(px, pz);
        if (!dry(p)) continue;
        float k = hash01(ix, iz, seed + 43), sc = 0.25f + (1.4f - apron) * 1.3f * k * k;
        put(lod(B.rocks.pick(std::fmod(k * 31, 1.0f)), px, pz), place({p.x, p.y - 0.15f * sc, p.z}, k * 6.283f, sc), p);
      }
  }

  // The English woods' floor (after photos of oak and beech woods in
  // autumn and spring, project file woodland-floor/reference-photos.jpg):
  // not bare ground but leaves lying in drifts, fallen branches, now and
  // then a whole trunk gone over (lying across the slope, as they roll),
  // mushrooms on the rotting wood, male ferns in the shade. In autumn the
  // year's leaves, fresh and bright; in spring last year's, dark and
  // half rotted, between the bluebells. Near the road only: further off the
  // land's own colour is the floor.
  if (englishWoods(B.id) && hasPart("litter_0")) {
    const bool autumnFloor = B.id == BiomeId::Autumn;
    const float thin = std::min(1.0f, treeDensity);
    for (float z = t.minZ; z < t.maxZ; z += 2.5f)
      for (float x = t.minX; x < t.maxX; x += 2.5f) {
        const int ix = int(std::floor(x * 4)), iz = int(std::floor(z * 4));
        const float px = x + (hash01(ix, iz, seed + 181) - 0.5f) * 2.2f, pz = z + (hash01(ix, iz, seed + 182) - 0.5f) * 2.2f;
        if (!t.inside(px, pz, 3)) continue;
        const float rd = t.roadDistAt(px, pz);
        if (rd > hw + 48 || !clear(px, pz, 0.6f)) continue;
        const float near = 1 - smoothstep(hw + 14, hw + 46, rd);
        const float wood = smoothstep(0.25f, 0.6f, std::max(woodsAt(c, px, pz), F.weight(Setting::Woods, t.roadSAt(px, pz))));
        if (wood < 0.2f) continue;
        const Vector3 n = t.normalAt(px, pz);
        if (n.y < 0.75f || t.gullyAt(px, pz) > 0.5f) continue;
        Vector3 p = ground(px, pz);
        if (!dry(p)) continue;
        if (F.weight(Setting::Village, t.roadSAt(px, pz)) > 0.3f) continue;
        const float r = hash01(ix, iz, seed + 183), k = hash01(ix, iz, seed + 184);
        const float rank = hash01(ix, iz, seed + 186);  // (the order they thin out in, far off: detail.h)
        float blue = 0, ram = 0;
        if (!autumnFloor) springFloor(px, pz, c.seed, &blue, &ram);
        const float open = 1 - std::max(blue, ram);  // (spring: where the flowers aren't)
        // A trunk across the slope, its fungi at the broken end.
        if (r < 0.009f * wood * thin && n.y > 0.85f && rd > hw + 5 && hasPart("deadlog_0")) {
          const float yaw = std::atan2(-n.x, -n.z);  // (+X along the contour)
          const std::string log = gDeadwood ? fallenTrunk(k) : "deadlog_" + std::to_string(int(k * 97) % 2);
          const float sc = gDeadwood ? fallenScale(log, 7.2f + 2.4f * k) : 0.8f + 0.35f * k;
          put(lod(log, px, pz), place(p, yaw, sc), p, 0.9f + 0.15f * k);
          if (k < 0.6f && hasPart("fungi_0")) {
            Vector3 q = ground(px + std::sin(yaw) * 0.55f, pz + std::cos(yaw) * 0.55f);  // (beside it)
            putDetail(out.detail, "fungi_0", q, k * 40, 0.9f + 0.5f * k, 1, rank, 35, false, true);
          }
          // Leaves piled against its uphill side (they slide down and stop
          // there), a moss cushion on the rotting wood's foot.
          if (hasPart("leafgeo_0") && rd < hw + 30) {
            const float len = std::max(0.05f, std::hypot(n.x, n.z)), ux = -n.x / len, uz = -n.z / len;
            for (int j = -1; j <= 1; j++) {
              const float qx = px + ux * 0.55f + std::cos(yaw) * 0.9f * float(j), qz = pz + uz * 0.55f - std::sin(yaw) * 0.9f * float(j);
              putDetail(out.detail, "leafgeo_" + std::to_string((autumnFloor ? 0 : 2) + (j + 1 + int(k * 97)) % 2), ground(qx, qz), k * 40 + float(j),
                        1.0f + 0.3f * k, 0.8f + 0.2f * k, hash01(ix + j, iz, seed + 187), 35);
            }
            if (k > 0.5f && hasPart("mossgeo_0")) {
              const float qx = px - ux * 0.5f, qz = pz - uz * 0.5f;
              putDetail(out.detail, "mossgeo_" + std::to_string(int(k * 31) % 2), ground(qx, qz), yaw, 0.9f + 0.3f * k, 0.9f, rank, 35);
            }
          }
          continue;
        }
        // A fallen branch.
        if (rd < hw + 30 && r < 0.015f + 0.025f * wood * thin) {
          putDetail(out.detail, "branch_" + std::to_string(int(k * 977) % 3), p, k * 40, 0.75f + 0.5f * r * 10, 0.9f + 0.15f * k, rank, 50, false, true);
          continue;
        }
        // Male fern in the shade, more of it in spring (the bracken is autumn's).
        if (rd < hw + 20 && r < 0.04f + (autumnFloor ? 0.01f : 0.025f * open) * wood * thin && hasPart("malefern_0")) {
          // (In real geometry, pinna by pinna, where the models are; a few
          // together, as male fern comes up in the shade.)
          if (hasPart("maleferngeo_0")) putGeoClump(out.detail, t, "maleferngeo_", {p.x, p.y - 0.03f, p.z}, 1 + int(k * 2.99f), 1.0f, 0.75f + 0.4f * k, 0.9f + 0.15f * k, 60, true);
          else putDetail(out.detail, "malefern_" + std::to_string(int(k * 977) % 2), {p.x, p.y - 0.03f, p.z}, k * 40, 0.75f + 0.4f * k, 0.9f + 0.15f * k, rank, 60, true, true);
          continue;
        }
        // Leaves in drifts, overlapping into a carpet near the road. (Each a
        // millimetre or two above the last, so overlapping drifts don't fight.)
        const float drift = autumnFloor ? 0.42f : 0.18f * (0.3f + 0.7f * open);  // (fewer, bigger drifts: each is 22 triangles)
        // (Not with the woodland floor (lighting.h gForestFloor, world_ps):
        // its litter covers the ground under the trees, and these drifts,
        // flat cards, read as cut-outs lying on it. Andy 2026-12-18: "this
        // patch of leaves looks really flat".)
        if (!gForestFloor && r < 0.045f + (0.05f + 0.95f * near) * drift * wood * thin) {
          const std::string leaves = autumnFloor ? "litter_" + std::to_string(int(k * 977) % 3) : "litter_" + std::to_string(3 + int(k * 977) % 2);
          putDetail(out.detail, leaves, {p.x, p.y + 0.002f + 0.006f * k, p.z}, k * 40, 1.1f + 0.6f * hash01(ix, iz, seed + 185), 0.88f + 0.2f * k, rank, 60);
        }
      }
    if (hasPart("leafgeo_0")) woodsFloorClose(out, c, road, t, F, seed, hw, thin);
  }
  if ((B.id == BiomeId::Coast || B.id == BiomeId::CoastPath) && hasPart("gorsegeo_0")) coastFloor(out, t, F, seed, hw, B.cliffs);
  if (B.dunes && hasPart("pinelittergeo_0")) dunesFloor(out, t, F, seed, c.seed, hw);
  if (B.id == BiomeId::Volcano && hasPart("redwoodlittergeo_0")) rotoruaFloor(out, t, F, seed, c.seed, hw);
  if (B.id == BiomeId::Winter && hasPart("sprucesnowgeo_0")) winterFloor(out, t, F, seed, hw);
  if (B.id == BiomeId::Savanna && hasPart("thornlittergeo_0")) savannaFloor(out, t, F, seed, hw);
  if (B.id == BiomeId::Rainforest && hasPart("tropleafgeo_0")) rainforestFloor(out, t, F, seed, hw);
  if (B.id == BiomeId::Sakura && hasPart("petalgeo_0")) sakuraFloor(out, t, F, seed, hw, std::min(1.0f, B.forest) * std::min(1.0f, treeDensity));
  if ((B.id == BiomeId::Tuscany || B.id == BiomeId::Provence) && hasPart("poppygeo_0")) medFloor(out, t, F, seed, c.seed, hw, B.id == BiomeId::Provence);
  if (B.id == BiomeId::Canyon && hasPart("slabgeo_0")) canyonFloor(out, t, F, seed, hw, std::min(1.0f, B.forest) * std::min(1.0f, treeDensity));
  if (B.fjord && hasPart("wrackgeo_0")) fjordFloor(out, t, F, seed, hw, std::min(1.0f, B.forest) * std::min(1.0f, treeDensity));
  if (B.id == BiomeId::Moor && hasPart("heathergeo_0")) moorFloor(out, t, F, seed, hw);
  if (B.id == BiomeId::Alpine && hasPart("conegeo_0")) alpineFloor(out, c, t, F, seed, hw, std::min(1.0f, B.forest) * std::min(1.0f, treeDensity));

  // Flowers on the verges, a bush now and then.
  for (float z = t.minZ; z < t.maxZ; z += 4, soup.dropShut())
    for (float x = t.minX; x < t.maxX; x += 4) {
      int ix = int(x), iz = int(z);
      float px = x + (hash01(ix, iz, seed + 10) - 0.5f) * 3.5f, pz = z + (hash01(ix, iz, seed + 11) - 0.5f) * 3.5f;
      if (!t.inside(px, pz, 2) || !clear(px, pz, 1.8f)) continue;
      if (treeDensity < 1 && hash01(ix, iz, seed + 13) > treeDensity) continue;  // Low: thinner
      Vector3 p = ground(px, pz);
      if (!dry(p) || t.normalAt(px, pz).y < (B.id == BiomeId::Rainforest ? 0.65f : 0.8f) || (p.y > t.treeLine + 15 && !B.heath && !B.snowy)) continue;
      if (t.gullyAt(px, pz) > 0.6f) continue;
      float verge = 1 - smoothstep(hw + 2, hw + 25, t.roadDistAt(px, pz));
      float r = hash01(ix, iz, seed + 12);
      if (B.id == BiomeId::Alpine) {
        if (r < 0.006f + 0.13f * verge)
          put(lod("flowers_" + std::to_string(int(r * 1000) % 2), px, pz), place(p, r * 40, 1.2f), p);
        else if (r > 0.965f)
          putShrub(out.treeLayer, soup, t, B, p, smoothstep(-0.15f, 0.2f, fbm(px * 0.008f, pz * 0.008f, seed + 2, 3)), ShrubSpot::Open, std::fmod(r * 1000, 1.0f), 1);
        continue;
      }
      // Other biomes: their own ground cover, thicker for heather and scrub,
      // sparse for the odd things (toadstools, sledges, hay bales).
      const bool ferns = B.cover.name == "junglefern";
      bool carpet = B.heath || B.cover.name == "scrub" || B.cover.name == "sage" || B.cover.name == "marram" || ferns || B.cover.name == "savgrass" ||
                    B.cover.name == "lupin" || B.cover.name == "poppy" || B.cover.name == "azalea";
      float want = carpet ? 0.015f + 0.08f * verge + (B.heath || ferns ? 0.08f : 0.03f) : 0.002f + 0.012f * verge;
      // The Rainforest's floor near the road: ferns and seedlings thick in
      // patches (where a gap lets light down), thinner between, and a wall
      // of them along the road's own gap.
      if (ferns) {
        float lit = smoothstep(-0.2f, 0.3f, fbm(px * 0.04f, pz * 0.04f, seed + 47, 2));
        float near = 1 - smoothstep(25, 55, t.roadDistAt(px, pz));
        want = 0.04f + near * (0.15f + 0.35f * lit + 0.25f * verge);
      }
      if (B.cover.name == "haybale") {  // on the fields cut for hay and straw, not the verge
        float edge;
        int crop = B.fields ? fieldAt(px, pz, c.seed, B.lavender, &edge) : -1;
        want = crop == 5 && edge < 0.4f && t.normalAt(px, pz).y > 0.9f ? 0.025f : 0.0f;
      }
      if (B.cover.empty()) want = 0;
      // Lapland: willow and dwarf birch twigs out of the snow, thick on the
      // open bog and along its edges, a few in the forest.
      if (B.id == BiomeId::Winter) {
        const float bog = smoothstep(0.97f, 0.99f, t.normalAt(px, pz).y) * smoothstep(t.waterY + 10, t.waterY + 3, p.y);
        want = 0.004f + 0.02f * verge + 0.07f * bog;
      }
      // Desert shrubs grow in patches, thick where the soil holds water
      // (along the washes) and thin on the bare benches between.
      if (B.terraces) {
        float patch = smoothstep(-0.25f, 0.35f, fbm(px * 0.015f, pz * 0.015f, seed + 31, 3));
        float wash = smoothstep(0.02f, 0.2f, t.gullyAt(px, pz));
        want = (0.04f + 0.1f * verge) * (0.15f + 1.6f * patch) + 0.12f * wash;
      }
      // Heather grows in sweeps, a low carpet clump against clump, where the
      // ground is heather-dark (the same patches as the land's colour, see
      // colourOf in terrain.cpp), with grass and peat between: not a lawn
      // dotted with even pink domes.
      float hp = 0;
      if (B.heath) {
        hp = fbm(px * 0.03f, pz * 0.03f, seed - 101 + 45, 2);
        want = (0.08f + 0.5f * smoothstep(0.05f, 0.3f, hp)) * (hp > 0.05f ? 1.0f : 0.0f);
        // (On the coast the heath is the cliff tops' and the trail's: inland, fields.)
        if (B.cliffs && t.coastAt(px, pz) < 0) want *= 1 - smoothstep(25, 60, t.roadDistAt(px, pz));
      }
      // Azaleas likewise: banks of them, bush against bush (as they are
      // planted along a road or a temple's wall, or grow at a wood's
      // edge), and none between, not one pink dome every so often.
      const bool azalea = B.cover.name == "azalea";
      if (azalea) {
        float g = fbm(px * 0.035f, pz * 0.035f, seed + 77, 2);
        want = g > 0.18f ? (0.1f + 0.45f * smoothstep(0.18f, 0.4f, g)) * (0.6f + 0.4f * verge) : 0.0f;
      }
      // The Savanna's grass: red oat grass in tussocks, crowding together
      // close by the road and the trail (where it is seen as grass, not as
      // the land's colour), thinning out away from it; Sansevieria in
      // clumps now and then, and grey thorn bushes dotted through it.
      if (B.id == BiomeId::Savanna && hasPart("redoat_0")) {
        float rd = t.roadDistAt(px, pz), near = 1 - smoothstep(hw + 12, hw + 45, rd);
        float tall = smoothstep(-0.3f, 0.2f, fbm(px * 0.02f, pz * 0.02f, seed + 134, 2));  // (grazed short in places)
        if (r < (0.03f + 0.85f * near) * (0.4f + 0.6f * tall)) {
          const int n = near > 0.3f ? 5 + int(std::fmod(r * 91.3f, 1.0f) * 3) : 1;
          for (int j = 0; j < n; j++) {
            float a = r * 70 + 2.4f * float(j), off = j ? 0.55f + 0.3f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if ((j && !clear(qx, qz, 1.2f)) || gLine.onLane(qx, qz, 0.5f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float k = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            put(lod("redoat_" + std::to_string(int(k * 97) % 2), qx, qz), place({q.x, q.y - 0.03f, q.z}, r * 40 + float(j), (0.8f + 0.45f * k) * (0.7f + 0.3f * tall)), q, 0.9f + 0.18f * k, true);
          }
        } else if (r > 0.993f && hasPart("sansevieria_0")) {
          put(lod("sansevieria_0", px, pz), place(p, r * 40, 0.8f + 20 * (r - 0.993f)), p, 0.95f, true);
        } else if (r > 0.975f && r < 0.986f) {
          put(lod("thornbush_" + std::to_string(int(r * 1000) % 2), px, pz), place({p.x, p.y - 0.08f, p.z}, r * 40, 0.6f + 0.6f * std::fmod(r * 97, 1.0f)), p, 0.9f + 0.2f * std::fmod(r * 31, 1.0f), true);
        }
        continue;
      }
      // The Schoorl dunes' open ground (reference photos, and the Natura
      // 2000 habitats: crowberry heath, heather, sea-buckthorn and
      // creeping-willow scrub): crowberry and heather in sweeps, mat against
      // mat, where the land is dark with them (terrain.cpp's same noise);
      // thickets of sea buckthorn in patches; creeping willow down in the
      // damp slacks; young pines seeding into the open; marram on the bare
      // sand's edges. Under the pines, needles, and little but the odd
      // young pine. Thick near the trail, thinning away from it.
      if (B.dunes && hasPart("crowberry_0")) {
        const float rd = t.roadDistAt(px, pz), near = 1 - smoothstep(hw + 10, hw + 60, rd);
        const float wood = smoothstep(0.35f, 0.75f, schoorlWoods(px, pz, c.seed));
        const float blow = schoorlBlowout(px, pz, c.seed) * (1 - 0.75f * wood);
        const float hp = fbm(px * 0.025f, pz * 0.025f, seed - 101 + 195, 2);
        const float thicket = smoothstep(0.25f, 0.45f, fbm(px * 0.02f, pz * 0.02f, seed + 197, 2));
        const float slack = smoothstep(t.waterY + 5, t.waterY + 1.5f, p.y);
        const float k = std::fmod(r * 53.7f, 1.0f), k2 = std::fmod(r * 91.3f, 1.0f);
        const int v = int(r * 977) % 2;
        if (blow > 0.5f) {
          if (blow < 0.8f && r < 0.08f + 0.2f * near) put(lod("marram", px, pz), place({p.x, p.y - 0.03f, p.z}, r * 40, 0.7f + 0.5f * k), p, 0.9f + 0.15f * k2, true);
          continue;
        }
        if (wood > 0.6f) {
          if (r < 0.006f + 0.01f * near) put(lod("youngpine_" + std::to_string(v), px, pz), place(p, r * 40, 0.5f + 0.5f * k), p, 0.9f + 0.15f * k2, true);
          continue;
        }
        const float open = 1 - wood;
        if (thicket > 0 && r < (0.05f + 0.25f * near) * thicket * open) {
          // Sea buckthorn, bush against bush.
          for (int j = 0; j < 3; j++) {
            float a = r * 70 + 2.1f * float(j), off = j ? 1.4f + 0.4f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if ((j && !clear(qx, qz, 1.8f)) || gLine.onLane(qx, qz, 0.8f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float kk = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            put(lod("seabuckthorn_" + std::to_string(int(kk * 97) % 2), qx, qz), place({q.x, q.y - 0.08f, q.z}, r * 40 + float(j), 0.8f + 0.45f * kk), q, 0.9f + 0.15f * kk, true);
          }
        } else if (slack > 0 && r < 0.2f * slack * open) {
          put(lod("creepwillow_0", px, pz), place({p.x, p.y - 0.03f, p.z}, r * 40, 0.8f + 0.5f * k), p, 0.9f + 0.15f * k2, true);
        } else if (std::fabs(hp) > 0.08f && r < (0.06f + 0.5f * near) * smoothstep(0.08f, 0.3f, std::fabs(hp)) * open) {
          // A sweep of heath: two or three mats running into each other.
          for (int j = 0; j < 3; j++) {
            float a = r * 70 + 2.1f * float(j), off = j ? 1.1f + 0.3f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if ((j && !clear(qx, qz, 1.5f)) || gLine.onLane(qx, qz, 0.6f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float kk = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            const std::string nm = (hp > 0 ? "crowberry_" : "heather_") + std::to_string(int(kk * 97) % 2);
            // (Heather mostly out of flower, dark: in full pink the mats read as
            // candyfloss. Crowberry humped up, smaller and brighter, mat
            // against mat: as one flat 2 m disc each it read as a dark
            // decal pasted on the grass on the Xbox, a24096c.)
            if (hp > 0) {
              const float w = 0.45f + 0.3f * kk;
              Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(w, w * (1.8f + 0.8f * kk), w), MatrixRotateY(r * 40 + float(j))), MatrixTranslate(q.x, q.y - 0.04f, q.z));
              put(lod(nm, qx, qz), m, q, 1.05f + 0.2f * kk, true);
            } else {
              put(lod(nm, qx, qz), place({q.x, q.y - 0.03f, q.z}, r * 40 + float(j), 0.6f + 0.45f * kk), q, 0.62f + 0.14f * kk, true);
            }
          }
        } else if (r > 0.993f - 0.006f * near) {
          put(lod("youngpine_" + std::to_string(v), px, pz), place(p, r * 40, 0.5f + 0.6f * k), p, 0.9f + 0.15f * k2, true);
        }
        continue;
      }
      // The Spring woods' floor near the road (after photos of English
      // bluebell woods in May): carpeted under the trees, drift against
      // drift, bluebells or (in the damp) wild garlic, on the land's own
      // violet and green (terrain.cpp, the same springFloor) so that where
      // the plants thin out away from the road the carpet carries on; cow
      // parsley along the woods' edges and the glades' verges.
      if (B.id == BiomeId::Spring && hasPart("bluebell_0")) {
        const float rd = t.roadDistAt(px, pz), near = 1 - smoothstep(hw + 14, hw + 42, rd);
        const float wood = smoothstep(0.25f, 0.6f, std::max(woodsAt(c, px, pz), F.weight(Setting::Woods, t.roadSAt(px, pz)) * near));
        float blue = 0, ram = 0;
        springFloor(px, pz, c.seed, &blue, &ram);
        const float damp = std::max(smoothstep(0.02f, 0.2f, t.gullyAt(px, pz)), smoothstep(0.02f, 0.3f, t.riverAt(px, pz)));
        ram = std::max(ram, damp * 0.85f), blue *= 1 - damp;
        const float flowers = std::max(blue, ram);
        if (wood > 0.3f && flowers > 0.15f && rd < hw + 70 && r < (0.02f + 0.85f * near) * wood * std::min(1.0f, 1.3f * flowers)) {
          // A drift near the road is patch against patch; further out the odd one.
          const bool garlic = ram > blue;
          const int n = near > 0.5f ? 2 + int(std::fmod(r * 91.3f, 1.0f) * 2) : 1;
          for (int j = 0; j < n; j++) {
            float a = r * 70 + 2.4f * float(j), off = j ? 1.1f + 0.4f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if ((j && !clear(qx, qz, 1.2f)) || gLine.onLane(qx, qz, 0.5f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float k = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            // (Knee-high and below: past 18 m the few-triangle twin reads the same.)
            // Near the trail: real plants, drift-thick (a card drift is 1.5 m
            // across, a clump 0.45 m), each clump its own bells and leaves.
            if (rd < hw + 20 && hasPart("bluebellgeo_0")) {
              putGeoClump(out.detail, t, garlic ? "ramsonsgeo_" : "bluebellgeo_", q, 6 + int(k * 3), 0.75f * (0.8f + 0.4f * k), 1.0f, 0.9f + 0.16f * k, kDriftReach,
                          false);
              continue;
            }
            std::string nm = (garlic ? "ramsons_" : "bluebell_") + std::to_string(int(k * 97) % 2);
            if (rd > hw + 15 && hasPart(nm + "_far")) nm += "_far";
            put(nm,
                place({q.x, q.y - 0.03f, q.z}, r * 40 + float(j), 0.8f + 0.4f * k), q, 0.9f + 0.16f * k, true);
          }
        } else if (wood < 0.5f && rd < hw + 30 && r > 1 - 0.12f * (1 - wood) * (0.4f + 0.6f * verge)) {
          // Cow parsley in twos and threes.
          for (int j = 0; j < 3; j++) {
            float a = r * 70 + 2.1f * float(j), off = j ? 0.6f + 0.3f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if ((j && !clear(qx, qz, 1.0f)) || gLine.onLane(qx, qz, 0.6f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float k = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            if (hasPart("cowparsleygeo_0")) {
              putGeoClump(out.detail, t, "cowparsleygeo_", q, 1, 0, 1.1f + 0.35f * k, 0.92f + 0.12f * k, 70, true);
              continue;
            }
            put(lod("cowparsley_" + std::to_string(int(k * 97) % 2), qx, qz), place({q.x, q.y - 0.03f, q.z}, r * 40 + float(j), 0.8f + 0.35f * k), q, 0.92f + 0.12f * k, true);
          }
        }
        continue;
      }
      if (r < want) {
        float sc = B.cover.name == "haybale" ? 1.0f : 0.8f + 0.6f * std::fmod(r * 97, 1.0f);
        if (azalea) {
          for (int j = 0; j < 4; j++) {
            float a = r * 70 + 1.6f * float(j), off = j ? 1.1f + 0.25f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if (j && !clear(qx, qz, 1.8f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float k = std::fmod(r * 53 + 0.37f * float(j), 1.0f);
            // (A bank is mostly one colour, as they seed, with some in leaf among them.)
            const float bank = fbm(px * 0.02f, pz * 0.02f, seed + 78, 2);
            const std::string name = "azalea_" + std::to_string(std::fmod(k * 7.7f, 1.0f) < 0.3f ? 2 : bank > 0 ? 0 : 1);
            const float size = 0.7f + 0.35f * k, tint = 0.9f + 0.15f * k;
            if (hasPart(name + "_mid") && t.roadDistAt(qx, qz) < hw + 40)
              putTree(out.treeLayer, soup, name, {q.x, q.y - 0.05f, q.z}, r * 40 + float(j), size, tint, kShrubNear * 0.7f, kShrubLite * 0.7f);
            else put(lod(name, qx, qz), place({q.x, q.y - 0.05f, q.z}, r * 40 + float(j), size), q, tint, carpet);
          }
        } else if (B.heath) {
          // Clumps of ling knee high and a metre or so across, two or three
          // together, so they run into one another.
          for (int j = 0; j < 3; j++) {
            float a = r * 70 + 2.1f * float(j), off = j ? 0.9f + 0.3f * float(j) : 0.0f;
            float qx = px + std::cos(a) * off, qz = pz + std::sin(a) * off;
            if (j && !clear(qx, qz, 1.8f)) continue;
            Vector3 q = j ? ground(qx, qz) : p;
            float k = std::fmod(r * 53 + 0.37f * float(j), 1.0f), w = 0.45f + 0.3f * k;
            // (Stood up by a quarter: the model is 0.7 m to its tallest tuft, so
            // a clump comes 0.35 to 0.65 m high, its tops above the lower grass;
            // at 0.2 to 0.45 m the moor's knee-high grass swallowed it, 3a6c408.)
            Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(w, w * (1.15f + 0.1f * k), w), MatrixRotateY(r * 40 + float(j))), MatrixTranslate(q.x, q.y - 0.04f, q.z));
            put(lod(B.cover.pick(std::fmod(r * 1000 + 0.5f * float(j), 1.0f)), qx, qz), m, q, 0.85f + 0.2f * k, carpet);
          }
        } else if (ferns && hasPart("bigleaf_0")) {
          // The Rainforest's floor: seedlings in the litter, ferns, and the
          // big-leaved herbs (elephant ears, calatheas; heliconias where a
          // gap lets the light in) that make a trail's edge a green wall.
          const float k = std::fmod(r * 131.7f, 1.0f), lit = smoothstep(-0.2f, 0.3f, fbm(px * 0.04f, pz * 0.04f, seed + 47, 2));
          const int v = int(r * 977) % 2;
          std::string name = B.cover.pick(std::fmod(r * 1000, 1.0f));
          if (k < 0.3f) name = "seedlings_0";
          else if (k < 0.52f) name = "bigleaf_" + std::to_string(v);
          else if (k < 0.52f + 0.18f * lit) name = "heliconia_" + std::to_string(v);
          const float tint = 0.9f + 0.15f * std::fmod(r * 17, 1.0f);
          if (!putBigLeaf(out.treeLayer, soup, t, name, p, r * 40, sc, tint, r)) put(lod(name, px, pz), place(p, r * 40, sc), p, tint, carpet);
        } else
        put(lod(B.cover.pick(std::fmod(r * 1000, 1.0f)), px, pz), place(p, r * 40, sc), p, 1, carpet);
      } else if (r > 0.985f && !B.snowy && !B.terraces && !B.dunes && !B.city) {
        const float forest = englishWoods(B.id) ? woodsAt(c, px, pz) : smoothstep(-0.15f, 0.2f, fbm(px * 0.008f, pz * 0.008f, seed + 2, 3));
        putShrub(out.treeLayer, soup, t, B, p, forest, ShrubSpot::Open, std::fmod(r * 1000, 1.0f), 1);
      }
    }

  if (c.surveyed() && c.biome == BiomeId::Autumn && hasPart("brackengeo_2")) openHeath(c, t, soup, out, seed, treeDensity);

  // Hamlets by the road: a chalet or three on level ground, cows nearby.
  // (Not on a real place's stage: its houses are where the map has them.)
  // (Nor in the Schoorl dunes: a nature reserve, the village is outside it.)
  for (float s = 250 + 400 * u(rng); s < c.length - 100 && !c.real() && !B.dunes; s += 900 + 900 * u(rng)) {
    RoadPoint rp = road.at(s);
    float side = u(rng) < 0.5f ? -1.0f : 1.0f;
    if (t.coast.on) {
      // On the landward side: nobody builds on the cliff top's slope.
      Vector3 a = Vector3Add(rp.pos, Vector3Scale(rp.right, 15)), b = Vector3Add(rp.pos, Vector3Scale(rp.right, -15));
      side = t.coast.past(a.x, a.z) > t.coast.past(b.x, b.z) ? -1.0f : 1.0f;
    }
    int houses = 1 + int(u(rng) * 3);
    for (int k = 0; k < houses; k++) {
      Vector3 q = Vector3Add(rp.pos, Vector3Add(Vector3Scale(rp.right, side * (hw + 12 + 8 * u(rng))),
                                                Vector3Scale(rp.forward, (k - houses / 2.0f) * 14)));
      if (!t.inside(q.x, q.z, 8) || !clear(q.x, q.z, 8) || t.normalAt(q.x, q.z).y < 0.82f || t.gullyAt(q.x, q.z) > 0.01f || std::fabs(townDist(towns, q.x, q.z)) < 14) continue;
      bool grazed = false;  // (and not built on a herd's pasture)
      for (const Pasture& pa : pastures) grazed |= std::hypot(q.x - pa.at.x, q.z - pa.at.z) < pa.radius + 10;
      if (grazed) continue;
      const float y = houseSite(t, q, rp.pos);
      if (std::isnan(y) || (y > t.treeLine && !B.heath)) continue;
      put(housePlan(B.house.pick(u(rng)), q), place({q.x, y - 0.2f, q.z}, faceYaw(Vector3Scale(rp.right, -side)) + (u(rng) - 0.5f) * 0.3f), q);
      // (A Lapland cabin's winter firewood, stacked by its gable end.)
      if (B.id == BiomeId::Winter && hasPart("woodpile_0")) {
        Vector3 w = Vector3Add(q, Vector3Add(Vector3Scale(rp.forward, 6.5f), Vector3Scale(rp.right, side * 1.5f)));
        if (clear(w.x, w.z, 4)) put("woodpile_0", place({w.x, t.surfaceAt(w.x, w.z) - 0.1f, w.z}, faceYaw(rp.forward)), w);
      }
    }
    if (B.animal.empty() || isStock(B.animal.name) || deerHere) continue;
    for (int k = 0; k < 5; k++) {
      Vector3 q = Vector3Add(rp.pos, Vector3Add(Vector3Scale(rp.right, -side * (hw + 12 + 30 * u(rng))),
                                                Vector3Scale(rp.forward, (u(rng) - 0.5f) * 60)));
      if (!t.inside(q.x, q.z, 3) || !clear(q.x, q.z, 4) || t.normalAt(q.x, q.z).y < 0.85f || t.gullyAt(q.x, q.z) > 0.3f) continue;
      Vector3 p = ground(q.x, q.z);
      // (Camels by a kasbah are resting: standing unloaded, or couched.)
      std::string name = B.animal.name == "camel" ? (u(rng) < 0.5f ? "camel_2" : "camel_3") : B.animal.pick(u(rng));
      if (dry(p) && (p.y < t.treeLine - 20 || B.heath)) put(name, place(p, u(rng) * 6.283f, B.animalScale), p);
    }
  }

  // The herds: together, a few metres apart, mostly heads down and
  // drifting the same way as they graze, some standing chewing the cud,
  // some lying down. On a slope they stand along it, as cattle and sheep
  // do (it's how their paths ring a hillside), never down it.
  for (const Pasture& pa : pastures) {
    std::mt19937 hrng(seed + 811 + uint32_t(pa.at.x * 7.0f) + uint32_t(pa.at.z * 13.0f));
    const bool cattle = pa.kind == Cattle, deer = pa.kind == Deer, sika = deer && B.animal.name == "sika";
    const bool reindeer = deer && B.animal.name == "reindeer";  // (Lapland's: herded, free-ranging, in bigger groups)
    const int n = cattle ? 4 + int(u(hrng) * 7) : reindeer ? 4 + int(u(hrng) * 6) : deer ? 2 + int(u(hrng) * 4) : 8 + int(u(hrng) * 12);
    const float spacing = cattle ? 3.2f : deer ? 2.2f : 1.8f, minNy = cattle ? 0.88f : deer ? 0.8f : 0.76f;
    const std::string kind = cattle ? "cow" : deer ? B.animal.name : B.id == BiomeId::Moor ? "blackface" : "sheep";
    const bool stag = deer && !reindeer && u(hrng) < 0.35f;  // (now and then a stag with his hinds)
    const float heading = u(hrng) * 6.283f;
    std::vector<Vector3> herd;
    for (int k = 0, tries = 0; k < n && tries < n * 12; tries++) {
      // Bunched towards the middle: sqrt spreads them evenly, the square keeps them close.
      float a = u(hrng) * 6.283f, r = pa.radius * (0.25f + 0.75f * u(hrng)) * u(hrng);
      float x = pa.at.x + r * std::cos(a), z = pa.at.z + r * std::sin(a);
      if (!t.inside(x, z, 3) || !clear(x, z, 6) || t.riverAt(x, z) > 0.3f || t.gullyAt(x, z) > 0.3f) continue;
      Vector3 nrm = t.normalAt(x, z);
      if (nrm.y < minNy) continue;
      bool crowded = false;
      for (const Vector3& o : herd) crowded |= std::hypot(o.x - x, o.z - z) < spacing;
      if (crowded) continue;
      Vector3 g = ground(x, z);
      if (!dry(g)) continue;
      float pose = u(hrng);
      int v = cattle ? (pose < 0.5f ? 0 : pose < 0.65f ? 1 : pose < 0.85f ? 2 : 3) : (pose < 0.6f ? 0 : pose < 0.8f ? 1 : 2);
      // Deer: hinds grazing, or heads up and ears turned to whatever's coming; red deer lie up too.
      if (deer) v = stag && k == 0 ? 2 : pose < 0.5f ? 0 : (pose < 0.85f || sika) ? 1 : 3;
      // Reindeer: mostly digging for lichen under the snow, some looking up, one or two on the move or lying.
      if (reindeer) v = pose < 0.45f ? 0 : pose < 0.7f ? 1 : pose < 0.85f ? 2 : 3;
      float yaw = heading + (u(hrng) - 0.5f) * 1.4f + (u(hrng) < 0.15f ? 3.14159f : 0.0f);
      if (deer && v != 0) {  // (watching the road)
        RoadPoint rq = road.at(t.roadSAt(x, z));
        yaw = std::atan2(-(rq.pos.z - z), rq.pos.x - x) + (u(hrng) - 0.5f) * 0.8f;
      }
      float side = std::hypot(nrm.x, nrm.z);
      if (side > 0.12f) {
        // Across the fall line: head one way or the other along the contour.
        float along = std::atan2(nrm.x, nrm.z);  // (yaw turns +X to (cos, -sin): this is (nz, -nx))
        along += std::cos(along - yaw) < 0 ? 3.14159f : 0.0f;
        float k2 = smoothstep(0.12f, 0.3f, side);
        yaw = yaw + k2 * std::remainder(along - yaw, 6.283f) + (u(hrng) - 0.5f) * 0.4f;
      }
      float sc = cattle ? 0.94f + 0.12f * u(hrng) : deer ? 0.94f + 0.12f * u(hrng) : 0.88f + 0.2f * u(hrng);
      std::string name = kind + "_" + std::to_string(v);
      const float off = t.roadDistAt(x, z);
      // (Not near either end: there the stage before or after is in view,
      // and these come to life only with their own stage.)
      const float alongS = t.roadSAt(x, z), courseLen = float(road.pts.size()) - road.lead - road.tail;
      if (!deer && off < hw + 70 && alongS > 150 && alongS < courseLen - 100 && hasPart(name)) {
        out.grazers.push_back({kind, v, g, yaw, sc});  // (live: fauna.h)
        if (gPlaced) (*gPlaced)[name]++;
      } else if (deer) {
        // (Live as well, wherever they are: none lying down, as they'd have to get up.)
        out.beasts.push_back({reindeer ? "reindeer" : sika ? "sika" : stag && k == 0 ? "redstag" : "reddeer", v != 0, g, yaw, sc, int(out.herds.size())});
        if (gPlaced) (*gPlaced)[name]++;
      } else {
        if (off > hw + 90 && hasPart(name + "_far")) name += "_far";
        put(name, place(g, yaw, sc), g);
      }
      herd.push_back(g);
      if (!deer) out.stock.push_back(g);
      k++;
    }
    if (!herd.empty()) out.herds.push_back(pa.at);
  }

  // Villages along their streets, and a bridge over every stream.
  for (const Stretch& st : F.stretches)
    if (st.kind == Setting::Village) village(st, road, t, B, soup, rng, trail);
  for (const Bridge& b : F.bridges) {
    if (!c.surveyed() || !trail) {
      if (trail) footbridge(b, road, t, B, soup);
      else bridgeOver(b, road, t, B, soup);
      continue;
    }
    // (A real place's, of which there is one so far: Clam Bridge, and the
    // clam it stands in for beside it, where the map has a way of wood.)
    auto lay = [&](const MappedPiece& p) {
      if (p.full.pos.empty()) return;
      soup.at(b.centre).append(p.full, MatrixIdentity());
      soup.farAt(b.centre).append(p.lite, MatrixIdentity());
    };
    lay(timberFootbridge(b, road, t));
    for (const RealPlace::Line& l : c.place->lines) {
      if (l.kind != "path" || l.surface != "wood" || l.pts.size() < 2) continue;
      const Vector3 p{l.pts.front().x - c.placeX, 0, l.pts.front().y - c.placeZ}, q{l.pts.back().x - c.placeX, 0, l.pts.back().y - c.placeZ};
      if (std::hypot((p.x + q.x) / 2 - b.centre.x, (p.z + q.z) / 2 - b.centre.z) > 40) continue;
      // (Its handrail is on the downstream side: away from the bridge.)
      const Vector3 along = Vector3Normalize(Vector3Subtract(q, p)), right{-along.z, 0, along.x};
      const float away = (p.x - b.centre.x) * right.x + (p.z - b.centre.z) * right.z;
      lay(logClam(p, q, away > 0 ? 1.0f : -1.0f, t));
    }
  }

  // A named route's stage: its landmarks, its runs of things along the
  // road.
  if (c.place)
    for (const RealPlace::Thing& th : c.place->things) {
      const float x = th.p.x - c.placeX, z = th.p.y - c.placeZ;
      if (!t.inside(x, z, 10) || !hasPart(th.model)) continue;
      // (Down to the lowest ground under it, so that no corner is in the air.)
      const float r = std::min(4.5f, partReach(th.model) * th.scale);
      float lo = t.heightAt(x, z);
      for (float a = 0; a < 6.2f; a += 0.785f) lo = std::min(lo, t.heightAt(x + r * std::cos(a), z + r * std::sin(a)));
      put(th.model, place({x, lo - 0.05f, z}, th.yaw, th.scale), {x, lo, z});
    }
  if (c.surveyed() && hasPart("rock_0")) {
    // A real place's tors and named rocks (the map's): a tor's stacks of
    // slabs (mapped.h) with the blocks fallen from it, a lone named rock a
    // few boulders. Sunk well in: the hill is weathered away from
    // round them, they don't sit on it.
    const char* const kRocks[] = {"rock_0", "rock_1", "rock_2"};
    int ti = 0;
    for (const RealPlace::Spot& sp : c.place->tors) {
      ti++;
      const float x0 = sp.p.x - c.placeX, z0 = sp.p.y - c.placeZ;
      if (!t.inside(x0, z0, 12)) continue;
      const bool tor = sp.kind == "peak" || sp.kind == "tor" || (sp.name.size() > 3 && sp.name.compare(sp.name.size() - 3, 3, "tor") == 0);
      if (tor) {
        const MappedPiece p = granitePile({x0, 0, z0}, 8.5f, 9, seed + 811 + uint32_t(ti), [&](float x, float z) { return t.surfaceAt(x, z); }, &road);
        const Vector3 at = ground(x0, z0);
        soup.at(at).append(p.full, MatrixIdentity());
        soup.farAt(at).append(p.lite, MatrixIdentity());
      }
      const int n = tor ? 9 : 4;  // (round a tor's foot, what has fallen from it)
      const float spread = tor ? 15.0f : 3.0f;
      for (int k = 0; k < n; k++) {
        const float a = hash01(ti, k, seed + 801) * 6.2832f, r = spread * std::sqrt(hash01(ti, k, seed + 802));
        const float x = x0 + r * std::cos(a), z = z0 + r * std::sin(a);
        if (!t.inside(x, z, 4) || t.roadDistAt(x, z) < hw + 4 || t.channelAt(x, z) > 0) continue;
        const float sc = (tor ? 1.1f : 1.4f) * (0.6f + 0.8f * hash01(ti, k, seed + 803)) * (1 - 0.4f * r / std::max(1.0f, spread));
        Vector3 p = ground(x, z);
        p.y -= 0.3f * sc;
        put(kRocks[k % 3], place(p, hash01(ti, k, seed + 804) * 6.2832f, sc), p);
      }
    }
  }
  if (c.plan.on) {
    const Curation& plan = c.plan;
    for (const Landmark& lm : plan.landmarks) {
      if (!hasPart(lm.model)) continue;
      RoadPoint rp = road.at(lm.at);
      if (lm.over) {
        put(lm.model, place(rp.pos, faceYaw(rp.right) + lm.turn * DEG2RAD, lm.scale), rp.pos);
        continue;
      }
      const LandmarkSpot at = landmarkSpot(road, hw, lm);
      const Vector3 q = at.p;
      if (!t.inside(q.x, q.z, 4)) continue;
      // On the lowest of the ground under it, so no corner hangs in the air.
      float y = t.heightAt(q.x, q.z);
      for (int j = 0; j < 6; j++) y = std::min(y, t.heightAt(q.x + 0.5f * lm.pad * std::cos(j * 1.047f), q.z + 0.5f * lm.pad * std::sin(j * 1.047f)));
      put(lm.model, place({q.x, y - 0.15f, q.z}, at.yaw, lm.scale), q);
    }
    for (const PropRow& row : plan.rows) {
      if (row.models.empty() || row.every <= 0) continue;
      if (!row.over && row.models.size() == 1 && isStock(row.models[0])) continue;  // (grazing in pastures: see above)
      if (row.models.size() == 1 && row.models[0] == "wall") {  // a dry-stone wall (walls.h) all along it, not pieces of one
        out.placed["wall"]++;
        for (float side : {-1.0f, 1.0f}) {
          if (row.side != 0 && side != float(row.side)) continue;
          std::vector<Vector3> line;
          for (float s = row.from; s <= row.to; s += 4) {
            RoadPoint rp = road.at(s);
            line.push_back(Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + row.off))));
          }
          WallLook l;
          l.kind = WallLook::Coursed, l.height = 1.15f, l.base = 0.7f, l.top = 0.42f, l.stone = mix3(B.rockA, hex(0xa8a498), 0.5f);
          l.lichenAmt = 0.4f, l.ruin = 0.1f;
          buildWall(soup, t, line, l, seed + 9311u, [&](float x, float z) {
            return !t.inside(x, z, 2) || t.heightAt(x, z) < t.waterY + 0.3f || t.roadDistAt(x, z) < hw + 1.2f || t.channelAt(x, z) > 0.2f ? WallCut::Gap : WallCut::None;
          }, [](float, float) { return true; }, nullptr);
        }
        continue;
      }
      int k = 0;
      for (float s = row.from; s <= row.to; s += row.every)
        for (int side : {-1, 1}) {
          if ((row.side != 0 && side != row.side) || (row.over && side > 0)) continue;
          const std::string& name = row.models[size_t(k++) % row.models.size()];
          float at = s + (u(rng) - 0.5f) * 2 * row.jitter;
          RoadPoint rp = road.at(at);
          float size = row.scale * (1 + (u(rng) - 0.5f) * 2 * row.vary);
          if (row.over) {
            if (hasPart(name) && !F.bridgeAt(at, 3) && rp.hairpin < 0.05f) put(name, place(rp.pos, faceYaw(rp.right) + row.turn * DEG2RAD, size), rp.pos);
            continue;
          }
          Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, float(side) * (hw + row.off + u(rng) * row.jitter)));
          if (!hasPart(name) || !t.inside(q.x, q.z, 3) || F.bridgeAt(at, 3) || !clear(q.x, q.z, std::min(row.off, 0.3f))) continue;
          Vector3 p = ground(q.x, q.z);
          if (!dry(p)) continue;
          // A solid thing (a cairn, a sign) stands on level enough ground,
          // down on the lowest of it, so no side of it hangs off a slope.
          if (!row.plant) {
            const float r = std::clamp(0.4f * partSize(name) * size, 0.3f, 3.0f);
            float lo = p.y, hi = p.y;
            for (int j = 0; j < 8; j++) {
              float h = t.heightAt(q.x + r * std::cos(j * 0.785f), q.z + r * std::sin(j * 0.785f));
              lo = std::min(lo, h), hi = std::max(hi, h);
            }
            if (hi - lo > 0.9f * r) continue;  // steeper than about 40 degrees: a cliff, not a place to build
            p.y = lo;
          }
          Vector3 in = Vector3Scale(rp.right, -float(side));
          float yaw = row.face == PropRow::Road ? faceYaw(in) : row.face == PropRow::Away ? faceYaw(Vector3Negate(in))
                    : row.face == PropRow::Along ? alongYaw(rp.forward) : u(rng) * 6.283f;
          if (row.plant && hasPart(name + "_mid")) {  // (a row of trees with levels of their own: instanced)
            putTree(out.treeLayer, soup, name, {p.x, p.y - 0.05f, p.z}, yaw + row.turn * DEG2RAD, size, 1, kRoadsideNear, kRoadsideLite);
            continue;
          }
          put(row.plant ? lod(name, q.x, q.z) : name, place({p.x, p.y - (row.plant ? 0.15f : 0.05f), p.z}, yaw + row.turn * DEG2RAD, size), p, 1, row.plant);
          // A route's fumaroles steam like the island's own (biomeExtras).
          if (name == "vent") out.steam.push_back({{p.x, p.y + 0.6f * size, p.z}, 0.3f * size, 5.5f * size, {1.2f * size, 0, 0.9f * size}});
        }
    }
  }

  // (No inflatable arches: not at a route's start or finish, nor where an
  // effort starts or ends. They broke the spell of a real road; the HUD
  // says all they did.)

  // Along each river: trees by the water and bushes thick on its banks.
  for (size_t ri = 0; ri < t.form.rivers.size(); ri++) {
    const River& rv = t.form.rivers[ri];
    const bool jungle = B.id == BiomeId::Rainforest;
    for (size_t i = 0; i + 1 < rv.path.size(); i += 2) {
      const Vector3 a = rv.path[i], b = rv.path[i + 1];
      Vector3 dir = Vector3Normalize({b.x - a.x, 0, b.z - a.z}), across{-dir.z, 0, dir.x};
      for (int side : {-1, 1}) {
        const float r = hash01(int(i), side + 2, int(ri) * 7 + 5), r2 = hash01(int(i), side + 5, int(ri) * 7 + 6);
        if (r2 < 0.25f) continue;  // gaps: a beach, a fisherman's path
        // (Where the bank lies open to the trail, only a few on that side.)
        const bool trails = float(side) * rv.trailSide > 0;
        if (trails && !rv.open.empty() && hash01(int(i), side + 8, int(ri) * 7 + 7) < 0.85f * rv.open[i]) continue;
        const bool tree = r < 0.3f;
        float off = rv.half + (tree ? 1.5f + 2.5f * r2 : 0.6f + rv.bank * 0.45f * r2);
        Vector3 q = Vector3Add(a, Vector3Scale(across, float(side) * off));
        q = Vector3Add(q, Vector3Scale(dir, 4 * (r - 0.5f)));
        if (!t.inside(q.x, q.z, 3)) continue;
        Vector3 p = ground(q.x, q.z);
        if (p.y < a.y + 0.25f || p.y > a.y + 6) continue;  // in the water, or up the bank's cliff
        // Trees of the biome's own kinds (plant: kept out of the rider's
        // way); bushes thick between them.
        if (tree) {
          plant(p, r2, 0.8f + 0.4f * r2, lod);
          continue;
        }
        if (!jungle) {
          putShrub(out.treeLayer, soup, t, B, p, 0, ShrubSpot::Bank, r, 0.75f + 0.35f * r2);
          continue;
        }
        std::string name = "junglefern_" + std::to_string(int(r * 20) % 2);
        if (!hasPart(name)) continue;
        put(lod(name, q.x, q.z), place({p.x, p.y - 0.15f, p.z}, r * 40, 0.7f + 0.8f * r2), p, 1, true);
      }
    }
  }

  // Armco round the outside of every hairpin on a road. (Not on a trail:
  // a berm is shaped earth and holds itself up; boards along it would be
  // there for nothing.)
  if (!trail) crashBarriers(road, t, B, soup);
  layTownWalls(towns, soup);

  // A climb gets its kilometre stones, camper vans, marmots and the col's sign.
  if (c.isClimb() && !c.surveyed()) {  // (a real one has what its map shows)
    const float top = c.summitAt();
    // (The stones are a French road's; nobody parks a camper on a trail.)
    const bool french = !trail && (B.id == BiomeId::Alpine || B.id == BiomeId::Provence);
    for (int k = 1; french && k <= 9; k++) {
      float s = top - 1000.0f * k;
      if (s < 5) break;
      RoadPoint rp = road.at(s);
      // (On a bridge, the stone stands on the deck's edge.)
      Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, hw + (F.bridgeAt(s, 2) ? 0.3f : 0.9f)));
      p.y = F.bridgeAt(s, 2) ? rp.pos.y : std::min(t.heightAt(p.x, p.z), rp.pos.y);
      put("marker_" + std::to_string(k), place(p, faceYaw(Vector3Negate(rp.right)) + 0.5f, 1.3f), p);
    }
    for (float s : {top - 900, top - 620, top - 300}) {
      if (s < 20 || trail) continue;
      RoadPoint rp = road.at(s);
      float side = u(rng) < 0.5f ? -1.0f : 1.0f;
      Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, side * (hw + 6.5f)));
      if (!clear(p.x, p.z, 4) || t.normalAt(p.x, p.z).y < 0.8f) continue;
      p.y = std::min(t.heightAt(p.x - 2, p.z), t.heightAt(p.x + 2, p.z)) - 0.1f;
      put("camper", place(p, alongYaw(rp.forward) + (side > 0 ? PI : 0)), p);
    }
    for (int g = 0; g < (B.id == BiomeId::Alpine ? 3 : 0); g++) {
      RoadPoint rp = road.at(top * (0.55f + 0.4f * u(rng)));
      float side = u(rng) < 0.5f ? -1.0f : 1.0f;
      for (int k = 0; k < 4; k++) {
        Vector3 q = Vector3Add(rp.pos, Vector3Add(Vector3Scale(rp.right, side * (hw + 2.5f + 6 * u(rng))),
                                                  Vector3Scale(rp.forward, (u(rng) - 0.5f) * 20)));
        if (!clear(q.x, q.z, 1.5f)) continue;
        Vector3 p = ground(q.x, q.z);
        put("rock_" + std::to_string(k % 3), place({p.x, p.y - 0.25f, p.z}, u(rng) * 6, 0.55f), p);
        // A marmot by its boulder, at its burrow's mouth: sat up on watch, or grazing.
        float a = u(rng) * 6.283f;
        Vector3 m = ground(p.x + 0.75f * std::cos(a), p.z + 0.75f * std::sin(a));
        if (!clear(m.x, m.z, 1.0f)) continue;
        put(u(rng) < 0.6f ? "marmot_0" : "marmot_1", place(m, faceYaw(Vector3Scale(rp.right, -side)) + (u(rng) - 0.5f), 0.9f + 0.2f * u(rng)), m);
      }
    }
    // The col's own sign, on the verge at the top, facing the riders coming up.
    if (c.plan.on && c.name == "Col des Marmottes") {
      RoadPoint rp = road.at(top - 3);
      Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, hw + 1.9f));
      p.y = t.surfaceAt(p.x, p.z);
      put("colsign", place(p, faceYaw(Vector3Negate(rp.forward)) - 0.25f), p);
    }
  }

  biomeExtras(c, road, t, B, soup, seed, out.herds, out.shrines, out.steam, out.treeLayer, out.mills, out.beasts);
  // The farms: the house in its yard, and the white gravel drive.
  for (const auto& f : out.farms) {
    putModel(soup, "farmhouse", place({f.house.x, f.house.y - 0.2f, f.house.z}, f.yaw), f.house);
    const Color white = mix3(hex(0xd8d0bc), B.verge, 0.25f), worn = mix3(white, hex(0x8f8570), 0.35f);
    const std::vector<Vector3>& d = f.drive;
    for (size_t i = 0; i + 1 < d.size(); i++) {
      const Vector3 fw = Vector3Normalize({d[i + 1].x - d[i].x, 0, d[i + 1].z - d[i].z}), r{-fw.z, 0, fw.x};
      auto at = [&](size_t j, float off, float y) {
        Vector3 v = Vector3Add(d[j], Vector3Scale(r, off));
        v.y = t.surfaceAt(v.x, v.z) + y;
        return v;
      };
      const float var = 0.95f + 0.1f * hash01(int(i), int(d[0].x), 23);
      Soup sp;
      // Two pale wheel tracks, a thin green-grey crown between, ragged edges.
      const float e0 = 1.55f + 0.2f * hash01(int(i), 1, 29), e1 = 1.55f + 0.2f * hash01(int(i + 1), 1, 29);
      sp.quad(at(i, -1.3f, 0.04f), at(i + 1, -1.3f, 0.04f), at(i + 1, -0.25f, 0.04f), at(i, -0.25f, 0.04f), shade(white, var), mat(Material::Dirt));
      sp.quad(at(i, 0.25f, 0.04f), at(i + 1, 0.25f, 0.04f), at(i + 1, 1.3f, 0.04f), at(i, 1.3f, 0.04f), shade(white, var), mat(Material::Dirt));
      sp.quad(at(i, -0.25f, 0.035f), at(i + 1, -0.25f, 0.035f), at(i + 1, 0.25f, 0.035f), at(i, 0.25f, 0.035f), shade(worn, var), mat(Material::Dirt));
      sp.quad(at(i, -e0, 0.02f), at(i + 1, -e1, 0.02f), at(i + 1, -1.3f, 0.04f), at(i, -1.3f, 0.04f), shade(worn, var), mat(Material::Dirt));
      sp.quad(at(i, 1.3f, 0.04f), at(i + 1, 1.3f, 0.04f), at(i + 1, e1, 0.02f), at(i, e0, 0.02f), shade(worn, var), mat(Material::Dirt));
      putBoth(soup, d[i], sp);
    }
    // Cypresses lining the drive, as in photos of the Val d'Orcia's farms:
    // both sides every 9 m or so (most farms), or only the last stretch up
    // to the house; 3.4 m out from the middle, clear of the 3 m drive.
    const uint32_t fh = uint32_t(f.house.x * 13 + f.house.z * 7);
    const float upTo = hash01(int(fh), 3, seed + 81) < 0.7f ? 1e9f : 70 + 50 * hash01(int(fh), 4, seed + 81);
    float run = 0, next = 6;
    for (size_t i = 0; i + 1 < d.size() && run < upTo; i++) {
      const Vector3 fw = Vector3Normalize({d[i + 1].x - d[i].x, 0, d[i + 1].z - d[i].z}), r{-fw.z, 0, fw.x};
      const float len = std::hypot(d[i + 1].x - d[i].x, d[i + 1].z - d[i].z);
      for (; next < run + len; next += 8.5f + 1.5f * hash01(int(next), int(fh), seed + 82)) {
        Vector3 m = Vector3Lerp(d[i], d[i + 1], (next - run) / std::max(len, 0.01f));
        for (float side : {-1.0f, 1.0f}) {
          Vector3 q = Vector3Add(m, Vector3Scale(r, side * 3.4f));
          if (!t.inside(q.x, q.z, 2) || t.roadDistAt(q.x, q.z) < hw + 4) continue;
          q.y = t.surfaceAt(q.x, q.z);
          if (q.y < t.waterY + 0.5f) continue;
          float k = hash01(int(next * 3), int(side), seed + 83);
          std::string m2 = "cypress_" + std::to_string(int(k * 2));
          bool farOff = t.roadDistAt(q.x, q.z) > hw + kFullDetail && hasPart(m2 + "_far");
          if (!medTree(out.treeLayer, soup, m2, {q.x, q.y - 0.1f, q.z}, k * 6.283f, t.roadDistAt(q.x, q.z), hw, uint32_t(k * 999983)))
            putModel(soup, farOff ? m2 + "_far" : m2, place({q.x, q.y - 0.1f, q.z}, k * 6.283f, 0.9f + 0.2f * k), q, 1, true);
        }
      }
      run += len;
    }
  }
  if (B.falls) out.falls = waterfalls(c, road, t, B, soup, seed);
  channelStones(road, t, B, soup, seed);
  if (trail) trailFurniture(c, road, t, B, soup, seed, planks, out.boards, out.rideOver);
  if (trail) trailObstacles(c, road, t, B, soup, out.rideOver);
  if (trail) naturalOddities(c, road, t, B, soup, out);

  // Clouds drifting across the block.
  for (int k = 0; k < B.clouds; k++) {
    Scenery::Cloud cl;
    cl.kind = k % 2;
    float lo = t.waterY + 60, hi = std::max(t.peakY + 30, lo + 80);
    cl.pos = {t.minX + (t.maxX - t.minX) * u(rng), lo + (hi - lo) * u(rng), t.minZ + (t.maxZ - t.minZ) * u(rng)};
    cl.scale = 1.6f + 2.2f * u(rng);
    cl.yaw = u(rng) * 6.283f;
    cl.speed = 0.6f + 0.8f * u(rng);
    out.cloudList.push_back(cl);
  }
  // Grass: real blades on the grassy ground near the road (grass.h). Not
  // on the worn line (measured exactly), a village's lanes, or a trail's
  // obstacles (their ramps and boards).
  // (gLine is this thread's: the grass is built on several, so they read it through a reference.)
  const RidingLine& line = gLine;
  out.grass = buildGrass(c, road, t, out.scatter, [&](float x, float z) {
    if (line.onLane(x, z, 0.3f)) return true;
    if (line.walls && line.walls->on(x, z)) return true;
    if (!trail) return false;
    const float rd = t.roadDistAt(x, z);
    if ((rd <= 4 ? !road.ways.empty() || !road.paths.empty() : !road.paths.empty()) && road.wayDist(x, z) < 0.16f + 0.2f * hash01(int(x * 9), int(z * 9), 6197u)) return true;
    // (Where the wheels run; past that it's bare or not as trail_wear.h draws it.)
    if (rd < t.cell() + 2.5f && trailDist(road, t, x, z) < kTrailLine / 2 + (gTrailNew && !B.snowy ? 0.1f : 0.3f)) return true;
    if (rd > 4) return false;
    // (Off the obstacle itself and a stride either side of it, not the
    // whole 8 m across: that left a bare apron round every one.)
    if (rd > 1.8f) return false;
    const float s = t.roadSAt(x, z);
    for (const Obstacle& o : c.obstacles)
      if (s > o.at - 1.5f && s < o.at + o.length + 1.5f) {
        // (Up the sides of one that's earth, thinning where it's ridden.)
        const float bare = o.kind == ObstacleKind::Rollers || o.kind == ObstacleKind::Whoops ? 0.45f : 0.95f;
        return !gTrailNew || !obstacleIsEarth(o.kind) || rd < bare + 0.35f * hash01(int(x * 9), int(z * 9), 6151u);
      }
    // (A berm's face is ridden bare to near its crest.)
    if (rd < kBermCrest - 0.1f && t.earthAt(x, z) > 0.07f + 0.3f * hash01(int(x * 9), int(z * 9), 6173u)) return true;
    return false;
  }, [&](float x, float z) { return trailDist(road, t, x, z); });
  if (trail) {
    const auto from = std::chrono::steady_clock::now();
    out.perches = findPerches(c, road, t, out.detail, lying, out.treeSpots);
    std::printf("perches for the trail cat: %d, found in %.0f ms\n", int(out.perches.size()),
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - from).count());
  }
  out.detail.finish();
  out.treeLayer.finish();
  // The budget: full detail out from the road as far as it fits.
  if (trim) out.nearReach = soup.trimNear(kNearBudget, kNearReachMin, kNearReach, [&](float x, float z) { return t.roadDistAt(x, z); });
  soup.shrink();
  (void)hex;
  gPlaced = nullptr;
  gWading = nullptr;
  gHouses = nullptr;
  gLying = nullptr;
  gThings = nullptr;
  gHouseLayer = nullptr;
  gLine = {};
  gRocks = nullptr;
  return out;
}

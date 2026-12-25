// The named routes in courses/ (route.h), without a window: every file
// loads and makes sense; each stage builds with what the route says is
// there (its villages have houses, its streams have bridges, its
// landmarks stand on dry level ground clear of the road); the finish
// line is where the game looks for it; and the stages stay inside the
// GPU budget the generated ones keep (lod_test).
//
// ROUTE_PROBE=<id> (or "all") prints each stage's road, for laying a route
// out: where the hairpins are, how steep and how straight each 100 m is.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "biome.h"
#include "obstacle.h"
#include "place.h"
#include "route.h"
#include "stage.h"

static int failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    if (!(cond)) {                                       \
      failures++;                                        \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace {

void probe(const Route& r, int index, const Stage& st) {
  const Course& c = st.course;
  std::printf("== %s stage %d \"%s\": %.0f m, %+.0f m, climb %s (summit %.0f)\n", r.id.c_str(), index + 1, c.name.c_str(), c.length,
              c.heightAt(c.length), c.isClimb() ? "yes" : "no", c.summitAt());
  for (float s = 0; s < c.length; s += 100) {
    float pin = 0, turn = 0;
    for (float a = s; a < s + 100 && a < c.length; a += 2) pin = std::max(pin, st.road.at(a).hairpin);
    turn = std::acos(std::clamp(Vector3DotProduct(st.road.at(s).forward, st.road.at(std::min(s + 100, c.length)).forward), -1.0f, 1.0f)) * RAD2DEG;
    const Stretch* str = st.terrain->form.at(s + 50);
    std::printf("  %4.0f  %+5.1f%%  y %+6.1f  turn %3.0f  %s %s%s\n", s, c.gradeAt(s + 50), c.heightAt(s) , turn, pin > 0.3f ? "HAIRPIN" : "       ",
                str ? settingName(str->kind) : "", st.terrain->form.bridgeAt(s + 50, 50) ? " bridge" : "");
  }
  for (auto& b : st.terrain->form.bridges) std::printf("  bridge at %.0f (%.0f-%.0f) depth %.1f\n", b.at, b.from, b.to, b.depth);
  for (auto& o : c.obstacles) std::printf("  obstacle %s at %.0f\n", obstacleName(o.kind), o.at);
  // ROUTE_MAP=<folder>: the road's line, for drawing a map of the stage.
  if (const char* dir = std::getenv("ROUTE_MAP")) {
    std::ofstream out(std::string(dir) + "/" + r.id + "_" + std::to_string(index + 1) + ".csv");
    for (float s = -100; s <= c.length + 100; s += 10) {
      RoadPoint rp = st.road.at(s);
      out << s << "," << rp.pos.x << "," << rp.pos.z << "," << rp.pos.y << "," << rp.right.x << "," << rp.right.z << "," << rp.hairpin << "\n";
    }
    out << "block," << st.terrain->minX << "," << st.terrain->minZ << "," << st.terrain->maxX << "," << st.terrain->maxZ << ",0,0\n";
  }
  std::printf("  water line %.1f m below the start; block %.0f x %.0f m\n", -st.terrain->waterY, st.terrain->maxX - st.terrain->minX,
              st.terrain->maxZ - st.terrain->minZ);
}

// What the scenery of a stage holds on the GPU at once, at worst (as lod_test counts it).
long resident(const Stage& st) {
  std::vector<Tile> props = st.scenery.soup.layout();
  long worst = 0;
  for (float s = 0; s <= st.course.length; s += 100) {
    Vector3 f = st.road.at(s).pos;
    long n = 0;
    for (auto& t : props) {
      float dx = std::max({t.box.min.x - f.x, 0.0f, f.x - t.box.max.x}), dz = std::max({t.box.min.z - f.z, 0.0f, f.z - t.box.max.z});
      if (std::sqrt(dx * dx + dz * dz) < kStreamIn) n += t.mesh.vertexCount;
    }
    worst = std::max(worst, n);
  }
  if (std::getenv("ROUTE_PARTS")) {
    std::printf("  resident: props %.2fM, land %.2fM, far %.2fM\n", worst / 1e6, st.terrain->vertexCount() / 1e6, st.scenery.soup.farVertexCount() / 1e6);
    std::vector<std::pair<long, std::string>> top;
    for (auto& [name, n] : st.scenery.placed) top.push_back({hasPart(name) ? long(n) * long(part(name).pos.size()) : 0L, name});
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < std::min<size_t>(12, top.size()); i++) std::printf("    %6ld %s\n", top[i].first, top[i].second.c_str());
  }
  return worst + long(st.terrain->vertexCount() + st.scenery.soup.farVertexCount());
}

void checkStage(const Route& r, int index, const char* probeId) {
  Course c = r.stages[size_t(index)];
  c.obstacleLevel = r.bike == Bike::Mtb ? 2 : 0;
  const Curation plan = c.plan;
  const std::string where = r.id + " stage " + std::to_string(index + 1);
  const char* w = where.c_str();
  const bool invented = c.real() && !c.surveyed();  // (its stages run from one junction to the next)
  CHECK(c.length >= (invented ? 600 : 1500) && c.length <= 5200, "%s is %.0f m long", w, c.length);
  // (A real place's trail is as steep as the land: Dartmoor's tracks go
  // over 20% in places. The difficulty setting is what eases it.)
  const float steepest = c.real() ? 40.0f : 15.0f;
  for (auto& seg : c.segments) CHECK(seg.grade >= -steepest + 2 && seg.grade <= steepest, "%s: a %.1f%% segment", w, seg.grade);
  CHECK(plan.on, "%s is hand-laid", w);
  CHECK(plan.start == (index == 0), "%s: the start banner is on the first stage only", w);
  CHECK((plan.finish >= 0) == (index == r.way().back()), "%s: the finish is on the last stage only", w);
  for (size_t i = 0; i < plan.places.size(); i++) {
    CHECK(!plan.places[i].name.empty() && plan.places[i].name.size() <= 40, "%s: place %zu has a short name", w, i);
    CHECK(i == 0 || plan.places[i].at >= plan.places[i - 1].at + 100, "%s: \"%s\" comes too soon after \"%s\" to read both", w,
          plan.places[i].name.c_str(), i ? plan.places[i - 1].name.c_str() : "");
    for (unsigned char ch : plan.places[i].name + plan.places[i].note) CHECK(ch < 128, "%s: \"%s\" has a letter the HUD font can't draw", w, plan.places[i].name.c_str());
  }
  CHECK(!plan.places.empty(), "%s names somewhere", w);
  for (size_t i = 0; i < plan.sections.size(); i++) {
    const TimedSection& q = plan.sections[i];
    CHECK(q.to - q.from >= 300 && q.to - q.from <= 1000, "%s: \"%s\" is %.0f m long", w, q.name.c_str(), q.to - q.from);
    CHECK(q.from >= 60 && q.to <= (plan.finish >= 0 ? plan.finish : c.length) - 10, "%s: \"%s\" runs off the stage", w, q.name.c_str());
    for (unsigned char ch : q.name) CHECK(ch < 128, "%s: \"%s\" has a letter the HUD font can't draw", w, q.name.c_str());
    for (const Place& pl : plan.places) CHECK(std::fabs(pl.at - q.from) > 40 && std::fabs(pl.at - q.to) > 40, "%s: \"%s\" and \"%s\" are said at once", w, pl.name.c_str(), q.name.c_str());
  }

  std::unique_ptr<Stage> st = buildStage(c, index);
  if (probeId && (r.id == probeId || std::string(probeId) == "all")) probe(r, index, *st);
  const Terrain& t = *st->terrain;
  const Road& road = st->road;
  const float hw = road.width / 2;

  // A river's waterfall falls in front of the rock it falls down: from
  // the water, looking out level the way the river runs, no land as it is
  // drawn stands before it. (Its height over the ground isn't enough: the
  // face overhangs.)
  if (invented)
    for (const Scenery::Fall& f : st->scenery.falls) {
      std::vector<Vector3> near;
      for (const Soup* s : t.blockSoup().soups())
        for (size_t i = 0; i + 2 < s->pos.size(); i += 3)
          if (Vector3Distance(s->pos[i], f.foot) < 45) near.insert(near.end(), {s->pos[i], s->pos[i + 1], s->pos[i + 2]});
      int hidden = 0, all = 0;
      for (const auto& strand : f.strands)
        for (size_t k = 0; k + 7 < strand.size(); k += 4) {
          const Vector3 m = Vector3Lerp(strand[k + 1], strand[k + 6], 0.5f);
          if (m.y < f.foot.y + 2) continue;  // (the pool's far bank may stand before its foot)
          all++;
          for (size_t i = 0; i < near.size(); i += 3) {
            const Vector3 e1 = Vector3Subtract(near[i + 1], near[i]), e2 = Vector3Subtract(near[i + 2], near[i]), h = Vector3CrossProduct(f.dir, e2);
            const float det = Vector3DotProduct(e1, h);
            if (std::fabs(det) < 1e-7f) continue;
            const Vector3 o = Vector3Subtract(m, near[i]), q = Vector3CrossProduct(o, e1);
            const float u = Vector3DotProduct(o, h) / det, v = Vector3DotProduct(f.dir, q) / det, x = Vector3DotProduct(e2, q) / det;
            if (u < 0 || v < 0 || u + v > 1 || x < 0 || x > 15) continue;
            hidden++;
            break;
          }
        }
      CHECK(all > 40 && hidden == 0, "%s: %d of %d pieces of its waterfall are behind the rock", w, hidden, all);
    }

  // An invented place's lake has water in it: a sheet at its level, its bed
  // under it.
  if (invented && c.place->lakeY > -1e8f) {
    const float y = c.place->lakeY - c.place->trailHeight(c.placeFrom);
    int sheet = 0, dry = 0;
    for (const Vector3& p : t.waterSoup().pos) sheet += std::fabs(p.y - y) < 0.01f;
    const HeightGrid& g = c.place->land->lake;
    for (size_t i = 0; i < g.h.size(); i++) dry += g.h[i] > 0.5f && c.place->land->nearLand.h[i] > c.place->lakeY;
    CHECK(sheet > 100 && dry == 0, "%s: its lake has %d corners of water and %d dry samples in it", w, sheet, dry);
  }

  // The land has what was asked for.
  CHECK(t.form.stretches.size() == plan.stretches.size(), "%s: %zu of %zu stretches laid", w, t.form.stretches.size(), plan.stretches.size());
  size_t spans = 0;  // (a real place's bridges, on the stages that reach them)
  if (c.place)
    for (const RealPlace::Span& sp : c.place->spans) spans += !c.surveyed() || (sp.from > c.placeFrom && sp.to < c.placeFrom + c.length);
  CHECK(t.form.bridges.size() == plan.bridges.size() + spans, "%s: %zu of %zu bridges found a place", w, t.form.bridges.size(), plan.bridges.size() + spans);
  if (c.surveyed()) {
    // A real place's bridge: level, clear of the river's water, which runs under it, and ridden before the finish.
    for (const Bridge& b : t.form.bridges) {
      float wet = 0, water = -1e9f;
      for (float s = b.from; s <= b.to; s += 0.5f) {
        const Vector3 p = road.at(s).pos;
        float wy = 0;
        if (t.channelAt(p.x, p.z, &wy) >= 1) wet += 0.5f, water = std::max(water, wy);
        CHECK(std::fabs(p.y - road.at(b.at).pos.y) < 0.05f, "%s: the bridge's deck isn't level at %.0f m", w, s);
      }
      CHECK(wet > 4, "%s: %.1f m of water under the bridge", w, wet);
      CHECK(road.at(b.at).pos.y > water + 1, "%s: the bridge's deck is %.2f m over the water", w, road.at(b.at).pos.y - water);
      CHECK(plan.finish < 0 || plan.finish > b.to + 5, "%s: the finish comes before the bridge", w);
    }
    // Its buildings stand clear of the line, and nothing of a stage race stands on it.
    for (const RealPlace::Building& b : c.place->buildings) {
      const float x = b.p.x - c.placeX, z = b.p.y - c.placeZ;
      if (!t.inside(x, z, b.w / 2 + 6)) continue;
      for (float a = -0.5f; a <= 0.5f; a += 0.1f)
        for (float e : {-0.5f, 0.0f, 0.5f}) {
          const float qx = x + std::cos(b.yaw) * a * b.w + std::sin(b.yaw) * e * b.d, qz = z - std::sin(b.yaw) * a * b.w + std::cos(b.yaw) * e * b.d;
          const float d = road.distTo(qx, qz, 0, float(road.pts.size()));
          CHECK(d > 1.0f, "%s: a %s stands %.1f m from the line", w, b.style.c_str(), d);
        }
    }
    CHECK(!st->scenery.placed.count("summit_arch") && !st->scenery.placed.count("camper"), "%s: an arch or a camper van on it", w);
  }
  int villages = 0;
  for (const Stretch& s : plan.stretches) {
    float pin = 0;
    for (float a = s.from; a <= s.to; a += 2) pin = std::max(pin, road.at(a).hairpin);
    if (s.kind == Setting::Village) {
      villages++;
      float grade = (c.heightAt(s.to) - c.heightAt(s.from)) / (s.to - s.from) * 100;
      CHECK(std::fabs(grade) <= 6, "%s: the village at %.0f m is on a %.1f%% street", w, s.from, grade);
      CHECK(pin < 0.05f, "%s: the village at %.0f m is on a hairpin", w, s.from);
    } else if (s.kind != Setting::Woods) {
      CHECK(pin < 0.05f || r.bike == Bike::Mtb, "%s: the %s at %.0f m runs through a hairpin", w, settingName(s.kind), s.from);
    }
  }
  int houses = 0;
  const Biome& B = biome(c.biome);
  for (auto& [name, n] : st->scenery.placed)
    if (!B.house.empty() && name.rfind(B.house.name, 0) == 0) houses += n;
  CHECK(houses >= 9 * villages, "%s: %d houses for %d villages", w, houses, villages);

  // A town gate has its town: a wall round the houses from gate to gate, on the ground, no house or road through it.
  int gates = 0;
  for (const Landmark& lm : plan.landmarks) gates += lm.model == "town_gate";
  CHECK(gates == 0 || (gates % 2 == 0 && !st->scenery.townWall.empty()), "%s: %d town gates and no wall to stand in", w, gates);
  for (const Vector3& p : st->scenery.townWall) {
    const float g = t.heightAt(p.x, p.z);
    CHECK(t.inside(p.x, p.z, 4), "%s: the town's wall is off the block", w);
    CHECK(g - p.y < 1.2f && g - p.y > -1.6f, "%s: the ground is %.1f m from the foot of the town's wall", w, g - p.y);
    CHECK(t.roadDistAt(p.x, p.z) > hw + 4, "%s: the town's wall is %.1f m from the road's middle", w, t.roadDistAt(p.x, p.z));
    CHECK(t.channelAt(p.x, p.z) < 0.2f && t.riverAt(p.x, p.z) < 0.05f && g > t.waterY + 0.5f, "%s: the town's wall stands in water", w);
    for (const auto& h : st->scenery.houses)
      CHECK(std::hypot(h.p.x - p.x, h.p.z - p.z) > 6, "%s: a %s stands %.1f m from the town's wall", w, h.name.c_str(), std::hypot(h.p.x - p.x, h.p.z - p.z));
  }

  // Every landmark is a model there is, stands inside the block on dry,
  // fairly level ground, and no bit of road runs through it.
  std::set<std::string> wanted;
  for (const Landmark& lm : plan.landmarks) {
    CHECK(hasPart(lm.model), "%s: no model \"%s\"", w, lm.model.c_str());
    wanted.insert(lm.model);
    if (lm.over) {
      CHECK(road.at(lm.at).hairpin < 0.05f && !t.form.bridgeAt(lm.at, 6), "%s: %s stands astride a hairpin or a bridge", w, lm.model.c_str());
      continue;
    }
    RoadPoint rp = road.at(lm.at);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, float(lm.side) * (hw + lm.off)));
    CHECK(t.inside(p.x, p.z, 6), "%s: %s at %.0f m is off the block", w, lm.model.c_str(), lm.at);
    if (!t.inside(p.x, p.z, 6)) continue;
    CHECK(t.roadDistAt(p.x, p.z) > hw + std::min(lm.off, 0.6f * lm.pad) - 1.5f, "%s: the road passes %.1f m from the middle of %s at %.0f m", w,
          t.roadDistAt(p.x, p.z), lm.model.c_str(), lm.at);
    CHECK(t.heightAt(p.x, p.z) > t.waterY + 0.6f, "%s: %s at %.0f m is in the water", w, lm.model.c_str(), lm.at);
    float lo = 1e9f, hi = -1e9f;
    for (int j = 0; j < 8; j++) {
      float h = t.heightAt(p.x + 0.5f * lm.pad * std::cos(j * 0.785f), p.z + 0.5f * lm.pad * std::sin(j * 0.785f));
      lo = std::min(lo, h), hi = std::max(hi, h);
    }
    CHECK(hi - lo < 2.2f, "%s: the ground under %s at %.0f m falls %.1f m across it", w, lm.model.c_str(), lm.at, hi - lo);
    CHECK(t.gullyAt(p.x, p.z) < 0.05f, "%s: %s at %.0f m is in a stream's gully", w, lm.model.c_str(), lm.at);
  }
  for (const std::string& m : wanted) {
    int asked = 0;
    for (const Landmark& lm : plan.landmarks) asked += lm.model == m;
    auto it = st->scenery.placed.find(m);
    CHECK(it != st->scenery.placed.end() && it->second >= asked, "%s: %d of %d %s placed", w, it == st->scenery.placed.end() ? 0 : it->second,
          asked, m.c_str());
  }
  for (const PropRow& row : plan.rows) {
    CHECK(row.to > row.from, "%s: a row from %.0f to %.0f", w, row.from, row.to);
    int there = 0;
    for (const std::string& m : row.models) {
      // (Cows and sheep graze in herds, in their poses: cow_0, cow_2_far...; a moor's sheep are Blackfaces.)
      CHECK(hasPart(m) || hasPart(m + "_0"), "%s: no model \"%s\"", w, m.c_str());
      for (auto& [name, k] : st->scenery.placed)
        if (name == m || name == m + "_far" || (!hasPart(m) && name.rfind(m + "_", 0) == 0) || (m == "sheep" && name.rfind("blackface_", 0) == 0)) there += k;
    }
    CHECK(there > 0, "%s: nothing of the row of %s from %.0f m was placed", w, row.models.empty() ? "?" : row.models[0].c_str(), row.from);
  }
  // No inflatable arches (they broke the spell): no banner at the start or the finish.
  CHECK(!st->scenery.placed.count("route_start") && !st->scenery.placed.count("route_finish"), "%s: an arch", w);
  if (plan.finish >= 0) {
    CHECK(road.at(plan.finish).hairpin < 0.05f && !t.form.bridgeAt(plan.finish, 6), "%s: the finish is on a hairpin or a bridge", w);
    CHECK(std::fabs(c.gradeAt(plan.finish)) < 9, "%s: the finish is on a %.1f%% slope", w, c.gradeAt(plan.finish));
  }
  // A trail has things to ride over; a route that lists its own gets them.
  if (r.bike == Bike::Mtb) {
    CHECK(c.length < 2000 || st->course.obstacles.size() >= 3, "%s: %zu obstacles", w, st->course.obstacles.size());
    if (!plan.obstacles.empty()) CHECK(st->course.obstacles.size() == plan.obstacles.size(), "%s: %zu of %zu obstacles found a place", w, st->course.obstacles.size(), plan.obstacles.size());
  }
  // A real place's stage: the trail where the map has it, on the land the
  // survey says is there (in the stage's frame: the trail's start at 0, 0).
  if (c.real()) {
    const RealPlace& pl = *c.place;
    const float y0 = pl.trailHeight(c.placeFrom);
    for (float s = 0; s <= c.length; s += 50) {
      Vector2 q = pl.trailAt(c.placeFrom + s);
      Vector3 p = road.at(s).pos;
      CHECK(std::hypot(p.x - (q.x - c.placeX), p.z - (q.y - c.placeZ)) < (t.form.bridgeAt(s, 40) ? 4.0f : 0.5f), "%s: the trail is off the map's line at %.0f m", w, s);  // (laid straight over a bridge)
      CHECK(std::fabs(t.heightAt(p.x, p.z) - (pl.height(q.x, q.y) - y0)) < 2.5f, "%s: the land under the trail at %.0f m is %.1f m off the survey", w,
            s, t.heightAt(p.x, p.z) - (pl.height(q.x, q.y) - y0));
      // (and away from it, the land is the survey's)
      Vector3 off = Vector3Add(p, Vector3Scale(road.at(s).right, 60));
      if (t.inside(off.x, off.z, 10))
        CHECK(std::fabs(t.heightAt(off.x, off.z) - (pl.height(off.x + c.placeX, off.z + c.placeZ) - y0)) < (invented ? 3.5f : 2.5f),
              "%s: the land 60 m off the trail at %.0f m is %.1f m off the survey", w, s,
              t.heightAt(off.x, off.z) - (pl.height(off.x + c.placeX, off.z + c.placeZ) - y0));
    }
  }
  // The road stays out of the water, and the stage inside the GPU budget.
  for (float s = 0; s <= c.length; s += 10) CHECK(road.at(s).pos.y > t.waterY + 1, "%s: the road is in the water at %.0f m", w, s);
  long gpu = resident(*st);
  // (7.8M vertices is 280 MB; raised from 6.5M to 7.5M for the textured
  // Alpine pines, about 3x the old ones, in the densest forest stage, and
  // to 7.8M for the Rainforest trees' solid buttresses: Jaguar Falls'
  // first stage went from 7.37M to 7.69M.)
  CHECK(gpu < 7800000, "%s holds %ld vertices on the GPU", w, gpu);
  std::printf("%-30s %4.1f km  %zu stretches, %zu bridges, %zu landmarks, %zu rows, %d houses, %.2fM vertices on the GPU\n", w, c.length / 1000,
              t.form.stretches.size(), t.form.bridges.size(), plan.landmarks.size(), plan.rows.size(), houses, gpu / 1e6);
}

void testLoading() {
  // A file that doesn't make sense says which file and what.
  std::string dir = std::string(TEST_TMP) + "/route_test_files";
  std::filesystem::create_directories(dir);
  auto write = [&](const char* name, const char* text) {
    std::ofstream(dir + "/" + name) << text;
    return dir + "/" + name;
  };
  auto fails = [&](const std::string& path, const char* expect) {
    try {
      loadRoute(path);
    } catch (const std::exception& e) {
      return std::string(e.what()).find(expect) != std::string::npos;
    }
    return false;
  };
  CHECK(fails(dir + "/nothing.json", "cannot open"), "a missing file");
  CHECK(fails(write("bad.json", "{ not json"), "bad.json"), "a damaged file names itself");
  CHECK(fails(write("biome.json", R"({"stages":[{"biome":"atlantis","segments":[{"length":2000,"grade":1}]}]})"), "atlantis"), "an unknown biome");
  CHECK(fails(write("off.json", R"({"stages":[{"segments":[{"length":2000,"grade":1}],"landmarks":[{"model":"chapel","at":2500}]}]})"), "off the stage"),
        "a landmark past the end");
  CHECK(fails(write("overlap.json", R"({"stages":[{"segments":[{"length":2000,"grade":1}],"stretches":[{"kind":"woods","from":100,"to":500},{"kind":"village","from":400,"to":700}]}]})"),
              "overlap"), "stretches that overlap");
  // The oldest kind of file, its segments at the top, is one stage.
  Route one = loadRoute(write("old.json", R"({"name":"Old","start_elevation":900,"segments":[{"length":1500,"grade":2},{"length":500,"grade":-1}]})"));
  CHECK(one.id == "old" && one.name == "Old" && one.stages.size() == 1 && one.bike == Bike::Road, "an old file is one road stage");
  CHECK(std::fabs(one.length() - 1960) < 1 && one.stages[0].plan.finish == 1960 && one.stages[0].plan.start, "which starts and finishes: %.0f", one.length());
  CHECK(one.gain() > 25 && one.gain() < 31, "and climbs %.1f m", one.gain());
  // Two stages: the second starts where the first ended; a trail is broken into pitches but climbs the same.
  Route two = loadRoute(write("two.json", R"({"name":"Two","bike":"mtb","order":3,"gentle":true,"start_elevation":100,"stages":[
      {"biome":"moor","seed":5,"segments":[{"length":2000,"grade":3}],"stretches":[{"kind":"woods","from":200,"to":600,"side":"left","name":"Dark Wood"}],
       "obstacles":[{"kind":"rock","at":900}]},
      {"biome":"coast","seed":6,"segments":[{"length":1800,"grade":-1}],"finish_at":1500}]})"));
  CHECK(two.bike == Bike::Mtb && two.gentle && two.order == 3 && two.stages.size() == 2, "the route's own settings");
  CHECK(two.stages[0].biome == BiomeId::Moor && two.stages[1].biome == BiomeId::Coast, "each stage's biome");
  CHECK(std::fabs(two.stages[1].startElevation - 160) < 1.5f, "the second stage starts at %.1f m", two.stages[1].startElevation);
  CHECK(two.stages[0].segments.size() > 4, "a trail's segment is broken into pitches");
  CHECK(two.stages[0].plan.stretches.size() == 1 && two.stages[0].plan.stretches[0].side == -1, "the stretch, on the left");
  CHECK(two.stages[0].plan.places.size() == 1 && two.stages[0].plan.places[0].name == "Dark Wood", "a named stretch is a place");
  CHECK(two.stages[0].plan.obstacles.size() == 1 && two.stages[0].plan.obstacles[0].kind == ObstacleKind::RockRoll, "its obstacle");
  CHECK(two.stages[0].plan.finish < 0 && two.stages[1].plan.finish == 1500 && std::fabs(two.length() - 3500) < 1, "the finish: %.0f m", two.length());
  std::vector<float> sk = two.sketch(12);
  CHECK(sk.size() == 12 && sk[0] < 0.05f && *std::max_element(sk.begin(), sk.end()) > 0.9f, "a sketch of its profile");
  // A folder: in order, the bad ones left out.
  std::vector<Route> all = loadRoutes(dir);
  CHECK(all.size() == 2 && all[0].id == "two" && all[1].id == "old", "a folder's routes, in order (%zu)", all.size());
  // The journey: the route's stages in turn, then the free road on from
  // the last one's height in the same country.
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.route = kFirstRoute;
  Journey j(spec, true);
  CHECK(j.route && j.route->id == kFirstRoute, "the journey finds its route");
  if (j.route) {
    float finish = 0, elevation = j.route->stages[0].startElevation;
    for (size_t i = 0; i < j.route->stages.size(); i++) {
      Course c = j.nextCourse();
      CHECK(c.plan.on && c.name == j.route->stages[i].name, "stage %zu is the route's", i + 1);
      CHECK(std::fabs(c.startElevation - elevation) < 0.5f, "stage %zu starts where the last ended", i + 1);
      elevation = c.startElevation + c.heightAt(c.length);
      finish += c.plan.finish >= 0 ? c.plan.finish : c.length;
    }
    CHECK(std::fabs(j.finishAt() - finish) < 0.5f && std::fabs(j.route->length() - finish) < 0.5f, "the finish line is %.0f m in", j.finishAt());
    Course after = j.nextCourse();
    CHECK(!after.plan.on && std::fabs(after.startElevation - elevation) < 0.5f, "then the free road, from the same height");
  }
  Journey none(defaultSpec(Mode::Rolling), false);
  CHECK(!none.route && none.finishAt() == 0, "a generated ride has no finish line");
}

}  // namespace

// An invented place's trails divide (Curation::forks): every way through it
// joins up and comes home, and the ways go off to the sides they say.
void testForks() {
  const Route* r = findRoute("skimdalen");
  CHECK(r != nullptr, "Skimdalen is there");
  if (!r) return;
  auto at = [](const Course& c, float s) { return c.place->trailAt(c.placeFrom + s); };
  std::set<int> seen;
  std::set<std::vector<int>> ways;
  std::vector<std::vector<int>> open{{0}};
  while (!open.empty()) {
    std::vector<int> way = open.back();
    open.pop_back();
    CHECK(way.size() < 9, "a way that never comes home");
    if (way.size() >= 9) return;
    const Course& c = r->stages[size_t(way.back())];
    seen.insert(way.back());
    if (c.plan.finish >= 0) {
      ways.insert(way);
      const Vector2 a = at(r->stages[0], 0), b = at(c, c.length);
      CHECK(std::hypot(a.x - b.x, a.y - b.y) < 30, "a way ends %.0f m from where it started", std::hypot(a.x - b.x, a.y - b.y));
      continue;
    }
    CHECK(!c.plan.forks.empty(), "%s goes nowhere", c.name.c_str());
    const Vector2 end = at(c, c.length);
    for (const Curation::Fork& f : c.plan.forks) {
      const Course& n = r->stages[size_t(f.stage)];
      const Vector2 from = at(n, 0), on = at(n, 45);
      CHECK(std::hypot(from.x - end.x, from.y - end.y) < 2.5f, "%s starts %.1f m from the end of %s", n.name.c_str(), std::hypot(from.x - end.x, from.y - end.y), c.name.c_str());
      CHECK(std::fabs(n.startElevation - (c.startElevation + c.heightAt(c.length))) < 1.0f, "%s starts %.1f m above the end of %s", n.name.c_str(),
            n.startElevation - c.startElevation - c.heightAt(c.length), c.name.c_str());
      way.push_back(f.stage), open.push_back(way), way.pop_back();
    }
    if (c.plan.forks.size() == 2) {
      // Which goes off to the right (x east, z south), seen from where they
      // part: that can be round a bend both of them take.
      const auto& f = c.plan.forks;
      const Course &p = r->stages[size_t(f[0].stage)], &q = r->stages[size_t(f[1].stage)];
      float part = 0;
      while (part < 120 && std::hypot(at(p, part).x - at(q, part).x, at(p, part).y - at(q, part).y) < 4) part += 1;
      const Vector2 here = part > 10 ? at(p, part) : end, back = part > 10 ? at(p, part - 10) : at(c, c.length - 10);
      const Vector2 a = at(p, part + 20), b = at(q, part + 20);
      const float right = (here.x - back.x) * (a.y - b.y) - (here.y - back.y) * (a.x - b.x);
      CHECK(part < 120 && f[0].side == -f[1].side && f[0].side != 0 && right * float(f[0].side) > 0, "at %s, %s goes off to the wrong side of %s (they part %.0f m on)",
            c.plan.junction.c_str(), f[0].name.c_str(), f[1].name.c_str(), part);
      CHECK(!f[0].name.empty() && !f[1].name.empty() && !c.plan.junction.empty(), "a choice with no name");
    }
  }
  CHECK(ways.size() == 4, "%zu ways round", ways.size());
  CHECK(seen.size() == r->stages.size(), "%zu of %zu trails are on a way round", seen.size(), r->stages.size());
  // The ride hands them out as they're picked, the first of them if nothing is.
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.route = "skimdalen", spec.bike = 1;
  Journey low(spec, true), high(spec, true);
  while (low.leg < int(r->stages.size())) low.nextCourse();
  CHECK(low.legs == r->way(), "with nothing picked the ride is the route's own way");
  while (high.leg < int(r->stages.size())) {
    const Course c = high.nextCourse();
    if (c.plan.forks.size() > 1) high.leg = c.plan.forks[1].stage;
  }
  CHECK(high.legs.size() > 3 && high.legs != low.legs, "picking the other way each time goes another way");
}

int main() {
  testLoading();
  preloadParts();
  const char* probeId = std::getenv("ROUTE_PROBE");
  const std::vector<Route>& all = routes();
  CHECK(all.size() >= 8, "%zu routes", all.size());
  CHECK(findRoute(kFirstRoute) != nullptr, "the first course is there");
  std::set<std::string> names;
  int road = 0, trail = 0, gentle = 0;
  for (const Route& r : all) {
    CHECK(names.insert(r.name).second, "two routes called %s", r.name.c_str());
    for (unsigned char ch : r.name + r.blurb) CHECK(ch < 128, "%s: a letter the menu font can't draw", r.id.c_str());
    CHECK(!r.blurb.empty() && r.blurb.size() <= 110, "%s: a blurb that fits the screen (%zu letters)", r.id.c_str(), r.blurb.size());
    CHECK(r.way().size() >= 2 && r.way().size() <= 4, "%s has %zu stages", r.id.c_str(), r.way().size());
    CHECK(r.length() >= 3000 && r.length() <= 14000, "%s is %.1f km", r.id.c_str(), r.length() / 1000);
    (r.bike == Bike::Mtb ? trail : road)++;
    if (r.gentle) {
      gentle++;
      // (A trail's climbing counts every little pitch up, so it reads higher than a road's.)
      CHECK(r.length() <= 5500 && r.gain() <= 110, "%s is gentle: %.1f km, %.0f m of climbing", r.id.c_str(), r.length() / 1000, r.gain());
      for (auto& c : r.stages)
        for (float g : c.grade) CHECK(g <= 7.5f, "%s is gentle, but has a %.1f%% pitch", r.id.c_str(), g);
    }
    std::printf("%s: %s, %.1f km, +%.0f m, %zu stages\n", r.name.c_str(), r.bike == Bike::Mtb ? "mtb" : "road", r.length() / 1000, r.gain(), r.stages.size());
    for (size_t i = 0; i < r.stages.size(); i++) checkStage(r, int(i), probeId);
  }
  testForks();
  CHECK(road >= 3 && trail >= 3, "%d road routes and %d trails", road, trail);
  CHECK(gentle >= 1, "a gentle route for a young rider");
  std::printf(failures ? "%d FAILED\n" : "route tests passed\n", failures);
  return failures ? 1 : 0;
}

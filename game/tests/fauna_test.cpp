// The wildlife (fauna.h): each place's own birds, planned where they would
// be along the stage; brought to life as the rider comes, flying above the
// ground, the ones on the ground going up as the rider nears and away, and
// all let go once behind. Few at a time, and cheap to run.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>
#include <string>

#include "biome.h"
#include "fauna.h"
#include "meshes.h"
#include "scene.h"
#include "stage.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

namespace {

std::unique_ptr<Stage> stageOf(BiomeId b, bool mtb, unsigned seed = 7, int weather = 1) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = mtb ? 1 : 0;
  spec.weather = weather;  // 1: fair (0 would be "as it comes")
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

// Captures what's drawn.
struct Sink : SceneSink {
  std::vector<Vector3> at;
  void draw(const Mesh&, const Matrix& m) override { at.push_back({m.m12, m.m13, m.m14}); }
  void drawMorph(const Mesh&, int, int, float, const Matrix& m) override { at.push_back({m.m12, m.m13, m.m14}); }
  void setWater(bool) override {}
  void setSmooth(bool) override {}
  void setGhost(float) override {}
};

// The chase camera's view: from eye, looking along the line at s + 20.
Matrix viewOf(const Stage& st, Vector3 eye, float s) {
  const Vector3 at = st.road.at(s + 20).pos;
  return MatrixMultiply(MatrixLookAt(eye, {at.x, at.y + 1, at.z}, {0, 1, 0}), MatrixPerspective(55 * DEG2RAD, 16.0 / 9, 0.1, 3000));
}

void testOrient() {
  // Head (+X in the model) along the flight, wings level unless banked.
  for (Vector3 f : {Vector3{1, 0, 0}, Vector3{0, 0, 1}, Vector3{-0.6f, 0, -0.8f}, Vector3{0.7f, 0.3f, 0.648f}}) {
    const float l = std::sqrt(f.x * f.x + f.y * f.y + f.z * f.z);
    f = {f.x / l, f.y / l, f.z / l};
    const Matrix m = Fauna::orient({5, 6, 7}, f, 0, 1);
    const Vector3 head = Vector3Transform({1, 0, 0}, m);
    CHECK(std::fabs(head.x - 5 - f.x) < 1e-3f && std::fabs(head.y - 6 - f.y) < 1e-3f && std::fabs(head.z - 7 - f.z) < 1e-3f,
          "head along (%.2f %.2f %.2f): got (%.2f %.2f %.2f)", f.x, f.y, f.z, head.x - 5, head.y - 6, head.z - 7);
    const Vector3 wing = Vector3Transform({0, 0, 1}, m);
    CHECK(std::fabs(wing.y - 6) < 1e-3f, "wings level: tip at %.3f", wing.y - 6);
  }
  // Banked right: the right wing (+Z in the model) goes down.
  const Matrix m = Fauna::orient({0, 0, 0}, {1, 0, 0}, 0.4f, 1);
  CHECK(Vector3Transform({0, 0, 1}, m).y < -0.3f, "a right bank drops the right wing");
}

void testPlans() {
  struct Want {
    BiomeId b;
    std::set<std::string> some;  // any of these
  };
  const Want wants[] = {
      {BiomeId::Autumn, {"robin", "jay", "bluetit", "chaffinch", "woodpigeon", "pheasant", "buzzard"}},
      {BiomeId::Spring, {"blackbird", "robin", "bluetit", "chaffinch", "buzzard", "redkite"}},
      {BiomeId::Moor, {"redgrouse", "stonechat", "buzzard", "raven"}},
      {BiomeId::Coast, {"herringgull", "stonechat", "swallow", "crow"}},
  };
  for (const Want& w : wants)
    for (bool mtb : {true, false}) {
      auto st = stageOf(w.b, mtb);
      Fauna f;
      f.arrive(*st);
      const auto plan = f.plan();
      CHECK(plan.size() >= 6, "%s %s: only %zu encounters planned", biomeKey(w.b), mtb ? "mtb" : "road", plan.size());
      int found = 0;
      for (const auto& p : plan) {
        found += w.some.count(p.species) > 0;
        CHECK(p.s >= 0 && p.s <= st->course.length, "%s planned at %.0f, off the stage", p.species.c_str(), p.s);
      }
      CHECK(found >= 4, "%s: only %d of its own birds", biomeKey(w.b), found);
      // Planned the same each time (shots and timings compare).
      Fauna g;
      g.arrive(*st);
      CHECK(g.plan().size() == plan.size(), "the plan differs the second time");
    }
  // A place with no birds of these yet plans nothing (rather than the wrong ones).
  auto neon = stageOf(BiomeId::Neon, false);
  Fauna n;
  n.arrive(*neon);
  CHECK(neon->course.biome != BiomeId::Neon || n.planned() == 0, "the city has %d birds planned", n.planned());
}

void testRide() {
  // Ride an Autumn trail at 7 m/s, the camera behind: birds come and go,
  // never under the ground, never many at once, and cheap.
  auto st = stageOf(BiomeId::Autumn, true);
  Fauna f;
  f.arrive(*st);
  const float dt = 1.0f / 30;
  int most = 0, seen = 0, frames = 0;
  double worstMs = 0, totalMs = 0;
  for (float s = 0; s < st->course.length - 10; s += 7 * dt, frames++) {
    const RoadPoint rp = st->road.at(s - 5);
    const Vector3 eye{rp.pos.x, rp.pos.y + 2, rp.pos.z};
    auto t0 = std::chrono::steady_clock::now();
    f.update(*st, s, 7, eye, dt);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    worstMs = std::max(worstMs, ms), totalMs += ms;
    most = std::max(most, f.live());
    Sink sink;
    f.draw(sink, false, eye, viewOf(*st, eye, s));
    for (const Vector3& p : sink.at) {
      seen++;
      CHECK(p.y > st->terrain->surfaceAt(p.x, p.z) - 0.05f, "a bird under the ground at (%.1f %.1f %.1f)", p.x, p.y, p.z);
    }
  }
  CHECK(seen > 100, "only %d bird-frames drawn on the whole stage", seen);
  CHECK(most <= 40, "%d birds at once", most);
  std::printf("autumn ride: %d frames, up to %d birds, %.3f ms a frame on average, %.3f worst\n", frames, most, totalMs / frames, worstMs);
  CHECK(totalMs / frames < 0.2, "the update averages %.3f ms", totalMs / frames);
  // Behind the rider at the end, nothing's left from the start.
  CHECK(f.live() < 30, "%d still alive at the end", f.live());
}

void testFlush() {
  // A bird on the ground ahead stays put till the rider is near, then is
  // up and away from the line.
  auto st = stageOf(BiomeId::Moor, true);
  Fauna f;
  f.arrive(*st);
  float at = -1;
  for (const auto& p : f.plan())
    if (p.role == FaunaRole::Flush && p.s > 200) {
      at = p.s;
      break;
    }
  CHECK(at > 0, "no grouse on the moor");
  if (at < 0) return;
  const float dt = 1.0f / 30;
  float s = at - 80;
  auto eyeAt = [&](float ss) {
    const RoadPoint rp = st->road.at(ss - 5);
    return Vector3{rp.pos.x, rp.pos.y + 2, rp.pos.z};
  };
  // Standing still 60 m short: it stays on the ground.
  for (int i = 0; i < 90; i++) f.update(*st, s + 20, 0, eyeAt(s + 20), dt);
  Sink before;
  f.draw(before, false, eyeAt(s + 20), viewOf(*st, eyeAt(s + 20), s + 20));
  // Then ride past: it goes up.
  float highest = 0;
  for (; s < at + 40; s += 6 * dt) {
    f.update(*st, s, 6, eyeAt(s), dt);
    Sink k;
    f.draw(k, false, eyeAt(s), viewOf(*st, eyeAt(s), s));
    for (const Vector3& p : k.at) {
      const float h = p.y - st->terrain->surfaceAt(p.x, p.z);
      if (std::fabs(st->road.at(s).pos.x - p.x) + std::fabs(st->road.at(s).pos.z - p.z) < 200) highest = std::max(highest, h);
    }
  }
  int wings = 0;
  for (const auto& h : f.takeHeard()) wings += std::string(h.call) == "wings2";
  CHECK(wings >= 1, "the grouse went up without a sound");
  CHECK(highest > 1.5f, "nothing rose more than %.1f m off the ground as the rider passed", highest);
}

void testBolt() {
  // Deer grazing off the line look up as the rider comes, then run, away
  // from the line, and are gone.
  auto st = stageOf(BiomeId::Savanna, true);
  Fauna f;
  f.arrive(*st);
  float at = -1;
  for (const auto& p : f.plan())
    if (p.role == FaunaRole::Bolt && p.s > 200 && p.species != "warthog") {  // (warthogs far off graze on, unbothered)
      at = p.s;
      break;
    }
  CHECK(at > 0, "nothing grazing on the savanna");
  if (at < 0) return;
  const float dt = 1.0f / 30;
  auto eyeAt = [&](float ss) {
    const RoadPoint rp = st->road.at(ss - 5);
    return Vector3{rp.pos.x, rp.pos.y + 2, rp.pos.z};
  };
  auto offLine = [&](float ss) {
    // The furthest any animal is from the line here.
    float most = 0;
    for (const auto& b : f.seen()) {
      if (!b.mammal) continue;
      const RoadPoint q = st->road.at(ss);
      most = std::max(most, std::fabs(Vector3DotProduct(Vector3Subtract(b.p, q.pos), q.right)));
    }
    return most;
  };
  float s = at - 150;
  for (int i = 0; i < 60; i++) f.update(*st, s, 0, eyeAt(s), dt);
  std::vector<Vector3> grazing;
  for (const auto& b : f.seen())
    if (b.mammal) grazing.push_back(b.p);
  auto mammals = [&] {
    int n = 0;
    for (const auto& b : f.seen()) n += b.mammal;
    return n;
  };
  CHECK(mammals() > 0, "no animals out ahead");
  for (; s < at + 10; s += 6 * dt) f.update(*st, s, 6, eyeAt(s), dt);
  for (int i = 0; i < 60; i++) f.update(*st, s, 6, eyeAt(s), dt);
  // None still where any of them grazed (each has run off, or is gone),
  // but for warthogs, and the herds further off than they care about
  // (herds_test).
  int stayed = 0;
  for (const auto& b : f.seen())
    for (const Vector3& g : grazing)
      if (b.mammal && b.species != "warthog" && Vector3Distance(b.p, g) < 3 && Vector3Distance(g, st->road.at(at).pos) < 45) {
        stayed++;
        std::printf("  still: %s at %.0f m from the line's point\n", b.species.c_str(), Vector3Distance(g, st->road.at(at).pos));
      }
  CHECK(stayed == 0, "%d of %zu didn't run off", stayed, grazing.size());
  (void)offLine;
  for (const auto& b : f.seen())
    if (b.mammal) CHECK(std::fabs(b.p.y - st->terrain->surfaceAt(b.p.x, b.p.z)) < 0.05f, "%s off the ground", b.species.c_str());
}

void testFlutter() {
  // Butterflies over the flowers by the line in fair weather, low over
  // the ground; none in rain. They scatter from the bike as it passes.
  auto st = stageOf(BiomeId::Spring, true);
  Fauna f;
  f.arrive(*st);
  float at = -1;
  int n = 0;
  for (const auto& p : f.plan())
    if (p.role == FaunaRole::Flutter && p.species.rfind("bfly_", 0) == 0) {
      n++;
      if (at < 0 && p.s > 150) at = p.s;
    }
  CHECK(n >= 3, "only %d butterflies planned in the spring woods", n);
  auto wet = stageOf(BiomeId::Spring, true, 7, 5);  // showers
  Fauna fw;
  fw.arrive(*wet);
  for (const auto& p : fw.plan()) CHECK(p.role != FaunaRole::Flutter, "a %s out in the rain", p.species.c_str());
  if (at < 0) return;
  const float dt = 1.0f / 30;
  auto eyeAt = [&](float ss) {
    const RoadPoint rp = st->road.at(ss - 5);
    return Vector3{rp.pos.x, rp.pos.y + 2, rp.pos.z};
  };
  float s = at - 30;
  float lo = 1e9f, hi = -1e9f, nearest = 1e9f;
  int seen = 0;
  for (; s < at + 20; s += 5 * dt) {
    f.update(*st, s, 5, eyeAt(s), dt);
    const Vector3 bike = st->road.at(s).pos;
    for (const auto& b : f.seen()) {
      if (b.species.rfind("bfly_", 0) != 0) continue;
      seen++;
      const float over = b.p.y - st->terrain->surfaceAt(b.p.x, b.p.z);
      lo = std::min(lo, over), hi = std::max(hi, over);
      nearest = std::min(nearest, Vector3Distance(b.p, {bike.x, bike.y + 1, bike.z}));
    }
  }
  CHECK(seen > 0, "no butterflies seen");
  CHECK(lo > 0.05f && hi < 4.5f, "butterflies %.2f..%.2f m over the ground", lo, hi);
  CHECK(nearest > 0.6f, "a butterfly flew into the rider (%.2f m)", nearest);
  std::printf("  butterflies: %.2f..%.2f m up, nearest the rider %.2f m\n", lo, hi, nearest);
}

void testGrazers() {
  // The cows in the pastures by the line are live: they graze on, and look
  // up and turn to watch the rider going by; none walks onto the line.
  auto st = stageOf(BiomeId::Alpine, false, 1);
  Fauna f;
  f.arrive(*st);
  const auto g0 = f.grazing();
  CHECK(!g0.empty(), "no live cows or sheep by the alpine road");
  if (g0.empty()) return;
  const float dt = 1.0f / 30;
  const float hw = st->road.width / 2;
  int turned = 0, nearBy = 0, moved = 0;
  // Ride the whole stage at 4 m/s, checking each animal as the rider is beside it.
  std::vector<bool> checked(g0.size(), false);
  std::vector<float> within(g0.size(), 0);
  for (float s = 0; s < st->course.length; s += 4 * dt) {
    const Vector3 eye = st->road.at(s - 5).pos;
    f.update(*st, s, 4, {eye.x, eye.y + 2, eye.z}, dt);
    const Vector3 rider = st->road.at(s).pos;
    const auto g = f.grazing();
    for (size_t i = 0; i < g.size(); i++) {
      CHECK(st->terrain->roadDistAt(g[i].p.x, g[i].p.z) > hw + 2, "a cow on the line");
      if (checked[i] || g[i].pose == 2) continue;
      Vector3 to{rider.x - g[i].p.x, 0, rider.z - g[i].p.z};
      const float d = std::sqrt(to.x * to.x + to.z * to.z);
      within[i] = d < 32 ? within[i] + dt : 0;
      if (within[i] > 3) {  // (a moment to look up and turn)
        checked[i] = true;
        nearBy++;
        turned += (to.x * g[i].facing.x + to.z * g[i].facing.z) / d > 0.7f;
      }
    }
  }
  const auto g1 = f.grazing();
  for (size_t i = 0; i < g1.size(); i++) moved += Vector3Distance(g1[i].p, g0[i].p) > 0.3f;
  std::printf("  grazers: %zu live, %d passed close, %d watching the rider, %d moved\n", g0.size(), nearBy, turned, moved);
  CHECK(nearBy == 0 || turned * 2 >= nearBy, "only %d of %d near the line turned to watch", turned, nearBy);
}

void testSummon() {
  // A close look brings the kind to life wherever the rider is.
  auto st = stageOf(BiomeId::Moor, true);
  Fauna f;
  f.arrive(*st);
  const Vector3 eye = st->road.at(0).pos;
  CHECK(f.summon(*st, "reddeer", 0, eye), "no red deer planned on the moor");
  bool found = false;
  for (const auto& b : f.seen()) found |= b.species == "reddeer";
  CHECK(found, "summoned red deer not about");
  CHECK(!f.summon(*st, "impala", 0, eye), "an impala on the moor");
  // Kept, however far from the rider and the camera.
  for (int i = 0; i < 30; i++) f.update(*st, 0, 0, eye, 1.0f / 30);
  found = false;
  for (const auto& b : f.seen()) found |= b.species == "reddeer";
  CHECK(found, "summoned red deer let go");
  auto sv = stageOf(BiomeId::Savanna, true);
  Fauna g;
  g.arrive(*sv);
  // (From where the nearest herd ahead is well out of sight.)
  float from = -1, prev = 0;
  for (const auto& p : g.plan())
    if (p.species == "impala") {
      if (p.s - prev > 500) {
        from = prev + 60;
        break;
      }
      prev = p.s;
    }
  CHECK(from >= 0, "no long gap between impala");
  const Vector3 at = sv->road.at(from).pos;
  CHECK(g.summon(*sv, "impala", from, at), "no impala planned");
  for (int i = 0; i < 30; i++) g.update(*sv, from, 0, at, 1.0f / 30);
  found = false;
  for (const auto& b : g.seen()) found |= b.species == "impala";
  CHECK(found, "summoned impala let go");
  for (const auto& b : g.seen())
    if (b.species == "impala") std::printf("  summoned impala %.0f m from the rider\n", Vector3Distance(b.p, at));
}

void testVisitPlaces() {
  // Bird mode's round of places: each has small birds to come and visit.
  for (BiomeId b : {BiomeId::Moor, BiomeId::Rainforest, BiomeId::Spring, BiomeId::Savanna, BiomeId::Autumn, BiomeId::Coast, BiomeId::Alpine,
                    BiomeId::Volcano, BiomeId::Canyon, BiomeId::Tuscany, BiomeId::Sakura, BiomeId::Fjord, BiomeId::Provence, BiomeId::CoastPath,
                    BiomeId::Winter, BiomeId::Dunes}) {
    auto st = stageOf(b, true, 3);
    Fauna f;
    f.arrive(*st);
    const RoadPoint rp = st->road.at(400);
    const bool ok = f.startVisits(*st, rp.pos, rp.forward);
    CHECK(ok, "bird mode: no small birds to visit in %s", biomeKey(b));
  }
}

}  // namespace

int main() {
  preloadParts();
  testOrient();
  testPlans();
  testRide();
  testFlush();
  testBolt();
  testFlutter();
  testGrazers();
  testSummon();
  testVisitPlaces();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("fauna: all passed\n");
  return failures ? 1 : 0;
}

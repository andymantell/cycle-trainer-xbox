// The live herds (herds.h): deer, reindeer and the savanna's animals graze,
// look up as the rider comes, move off together away from a line that
// passes near them, and graze on where they stop: on the ground, out of the
// water, clear of the trunks and the line, never gone from view, and their
// feet keeping pace with the ground.
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>

#include "biome.h"
#include "fauna.h"
#include "herds.h"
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

std::unique_ptr<Stage> stageOf(BiomeId b, unsigned seed = 7) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = 1;
  spec.weather = 1;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

struct Sink : SceneSink {
  int plain = 0, morphs = 0;
  float worst = 0;
  void draw(const Mesh&, const Matrix&) override { plain++; }
  void drawMorph(const Mesh& set, const PoseMix& m, const Matrix&) override {
    morphs++;
    const int a = m.pose[0], b = m.pose[1];
    const float t = m.w[1];
    CHECK(set.vertexCount > 0 && a >= 0 && b >= 0 && t >= 0 && t <= 1, "drawn between %d and %d at %.2f", a, b, t);
  }
  void setWater(bool) override {}
  void setSmooth(bool) override {}
  void setGhost(float) override {}
};

const char* kKinds[] = {"reddeer", "redstag", "sika", "roedeer", "muledeer", "reindeer", "chamois", "impala", "gazelle", "zebra", "giraffe", "elephant"};

void testSets() {
  for (const char* k : kKinds) {
    const PoseSet& s = poseSet(k);
    CHECK(s.ok(), "%s: its poses aren't one set", k);
    CHECK(s.grazes == 3 && s.ups == 3 && s.walks == 8 && (s.runs == 8 || std::string(k) == "elephant"), "%s: %d %d %d %d poses", k, s.grazes, s.ups, s.walks, s.runs);
    CHECK(s.tall > 0.5f && s.tall < 7, "%s: %.1f m tall", k, s.tall);
  }
  CHECK(!Herds::knows("crow"), "a crow isn't a herd's");
}

// From grazing to looking to walking to running and back, a small step at a
// time: every change is to the next pose along, never a jump, and a stride
// covers the ground it should.
void testPoses() {
  std::mt19937 rng(3);
  for (const char* k : {"zebra", "elephant", "gazelle"}) {
    const PoseSet& s = poseSet(k);
    Posed p;
    p.start(s, false);
    const Gait seq[] = {Gait::Graze, Gait::Look, Gait::Walk, Gait::Graze, Gait::Run, Gait::Look, Gait::Run, Gait::Walk, Gait::Look, Gait::Graze};
    for (Gait g : seq) {
      int was = p.b;
      float t = p.t;
      for (int i = 0; i < 240; i++) {
        p.step(s, g, 1.0f / 60, g == Gait::Run ? 0.1f : g == Gait::Walk ? 0.02f : 0, 1.5f, 4.0f, false, rng);
        CHECK(p.b == was || p.a == was, "%s: jumped to %d-%d from %d at %.2f", k, p.a, p.b, was, t);
        CHECK(p.t >= 0 && p.t < 1, "%s: %.2f between poses", k, p.t);
        was = p.b, t = p.t;
      }
      const bool there = g == Gait::Graze ? p.b < s.graze + s.grazes : g == Gait::Look ? p.b == s.alert : g == Gait::Walk || !s.runs ? p.b >= s.walk && p.b < s.walk + s.walks : p.b >= s.run;
      CHECK(there, "%s: after 4 s still at pose %d", k, p.b);
    }
    // Twenty strides' worth of ground is twenty times round.
    int turns = 0, last = -1;
    p.start(s, true);
    for (int i = 0; i < 1500; i++) {
      p.step(s, Gait::Walk, 1.0f / 60, 0.02f, 1.5f, 4.0f, false, rng);
      if (p.a == s.walkIn && last != p.a) turns++;
      last = p.a;
    }
    CHECK(turns >= 19 && turns <= 20, "%s: 30 m in %d strides of 1.5 m", k, turns);
  }
}

void testRide(BiomeId b, std::set<std::string> want, unsigned seed) {
  auto st = stageOf(b, seed);
  Fauna f;
  f.arrive(*st);
  const Terrain& t = *st->terrain;
  auto first = f.herds().seen();
  std::map<int, std::string> kinds;
  for (const auto& h : first)
    if (kinds.count(h.herd) == 0) kinds[h.herd] = h.kind;
  bool found = false;
  for (const auto& kv : kinds) found |= want.count(kv.second) > 0;
  CHECK(found, "%s: no live herd (%zu animals)", biome(b).key, first.size());
  const size_t n0 = first.size();
  const float dt = 1.0f / 20, v = 6;
  struct Track {
    float least = 1e9f, start = 0, end = 0;
    Vector3 from{};
    bool watched = false, went = false, calm = false, back = false;
    Vector3 last{};
  };
  std::vector<Track> tr(n0);
  for (size_t i = 0; i < n0; i++) tr[i].from = tr[i].last = first[i].p, tr[i].start = t.roadDistAt(first[i].p.x, first[i].p.z);
  std::map<std::string, int> wet, through;
  int ups = 0, looks = 0, steps = 0;
  Sink sink;
  for (float s = 0; s < st->course.length; s += v * dt) {
    const Vector3 rider = st->road.at(s).pos;
    const Vector3 eye = Vector3Add(st->road.at(s - 5).pos, {0, 2, 0});
    f.update(*st, s, v, eye, dt);
    const auto h = f.herds().seen();
    if (std::getenv("HERD_TRACE"))  // (every animal, every quarter second: to draw where they went)
      if (static int n = 0; n++ % 5 == 0)
        for (size_t i = 0; i < n0; i++) std::printf("T %.1f %.1f %.1f %zu %d %.2f %.2f %.2f %.1f\n", s, rider.x, rider.z, i, int(h[i].mood), h[i].p.x, h[i].p.z, Vector3Length(h[i].v), h[i].p.y);
    // (The stage's own herds come first and stay: encounters' come and go after them.)
    CHECK(h.size() >= n0, "%s: %zu of %zu animals left", biome(b).key, h.size(), n0);
    if (h.size() < n0) return;
    for (size_t i = 0; i < n0; i++) {
      Track& q = tr[i];
      const float d = Vector3Distance(h[i].p, rider);
      q.least = std::min(q.least, d);
      q.watched |= h[i].mood == Herds::Mood::Watch, q.went |= h[i].mood == Herds::Mood::Go;
      q.back |= q.went && h[i].mood == Herds::Mood::Back;
      const float moved = std::hypot(h[i].p.x - q.last.x, h[i].p.z - q.last.z);
      CHECK(moved < 9.5f * dt, "%s: a %s jumped %.1f m", biome(b).key, h[i].kind.c_str(), moved);
      if (moved > 1e-4f) {
        steps++;
        if (t.surfaceAt(h[i].p.x, h[i].p.z) < t.waterY || t.channelAt(h[i].p.x, h[i].p.z) > 0.6f) wet[h[i].kind]++;
        CHECK(t.roadDistAt(h[i].p.x, h[i].p.z) > st->road.width / 2 + 2, "%s: a %s on the line", biome(b).key, h[i].kind.c_str());
        CHECK(std::fabs(h[i].p.y - t.surfaceAt(h[i].p.x, h[i].p.z)) < 0.12f * h[i].span + 0.12f, "%s: a %s %.2f m off the ground", biome(b).key, h[i].kind.c_str(),
              h[i].p.y - t.surfaceAt(h[i].p.x, h[i].p.z));
        for (const Vector3& o : st->scenery.standing)
          if (std::fabs(o.x - h[i].p.x) < 1 && std::hypot(o.x - h[i].p.x, o.z - h[i].p.z) < 0.3f && o.y < 1) {
            through[h[i].kind]++;
            break;
          }
      }
      if (h[i].mood == Herds::Mood::Calm && d < 300) looks++, ups += !h[i].grazing;
      q.last = h[i].p, q.end = t.roadDistAt(h[i].p.x, h[i].p.z);
    }
  }
  std::map<std::string, std::array<int, 4>> sum;
  std::map<std::string, float> gone;
  int herdsPassed = 0, herdsWent = 0;
  std::set<int> split;
  std::map<int, int> went;
  for (size_t i = 0; i < n0; i++) {
    auto& a = sum[first[i].kind];
    a[0]++, a[1] += tr[i].watched, a[2] += tr[i].went, a[3] += tr[i].back;
    if (tr[i].went) gone[first[i].kind] += std::hypot(tr[i].last.x - tr[i].from.x, tr[i].last.z - tr[i].from.z);
    went[first[i].herd] += tr[i].went ? 1 : 1000;
    if (tr[i].least < 25 && first[i].kind != "reindeer") {
      CHECK(tr[i].watched, "%s: a %s %.0f m from the rider never looked up", biome(b).key, first[i].kind.c_str(), tr[i].least);
      CHECK(tr[i].went, "%s: a %s %.0f m from the rider never moved off", biome(b).key, first[i].kind.c_str(), tr[i].least);
    }
    if (tr[i].went) CHECK(tr[i].end > tr[i].start - 12, "%s: a %s ran from %.0f to %.0f m off the line", biome(b).key, first[i].kind.c_str(), tr[i].start, tr[i].end);
  }
  for (const auto& kv : went) {
    herdsPassed++, herdsWent += kv.second < 1000;
    CHECK(kv.second < 1000 || kv.second % 1000 == 0, "%s: only some of a herd went", biome(b).key);
  }
  for (const auto& kv : sum)
    std::printf("  %-10s %-9s %3d live, %3d watched, %3d moved off, %3d looked back, %.0f m on\n", biome(b).key, kv.first.c_str(), kv.second[0], kv.second[1], kv.second[2], kv.second[3], gone[kv.first] / std::max(1, kv.second[2]));
  int soaked = 0, trees = 0;
  for (auto& kv : wet) soaked += kv.second;
  for (auto& kv : through) trees += kv.second;
  std::printf("  %-10s %d of %d herds went; heads up %d%% of the time; in water %d, through trunks %d of %d steps\n", biome(b).key, herdsWent, herdsPassed,
              looks ? 100 * ups / looks : 0, soaked, trees, steps);
  CHECK(soaked * 500 <= steps, "%s: %d of %d steps in the water", biome(b).key, soaked, steps);
  CHECK(trees * 200 <= steps, "%s: %d of %d steps through a trunk", biome(b).key, trees, steps);
  CHECK(looks == 0 || (ups * 20 > looks && ups * 5 < looks * 4), "%s: heads up %d%% of the time", biome(b).key, 100 * ups / looks);
  // Drawn, near and in shadow, and put to flight for a picture.
  const auto h = f.herds().seen();
  const Vector3 eye = Vector3Add(h[0].p, {0, 3, -20});
  const Matrix view = MatrixMultiply(MatrixLookAt(eye, h[0].p, {0, 1, 0}), MatrixPerspective(55 * DEG2RAD, 16.0 / 9, 0.1, 3000));
  f.draw(sink, false, eye, view);
  CHECK(sink.morphs > 0, "%s: none drawn", biome(b).key);
  CHECK(f.stir(*st, h[0].kind, h[0].p), "%s: none to stir", biome(b).key);
  bool running = false;
  for (const auto& q : f.herds().seen()) running |= Vector3Length(q.v) > 1;
  CHECK(running, "%s: stirred, but none moving", biome(b).key);
}

}  // namespace

int main(int argc, char** argv) {
  preloadParts();
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty()) testSets(), testPoses();
  const std::pair<BiomeId, std::set<std::string>> all[] = {{BiomeId::Savanna, {"zebra", "gazelle", "giraffe", "elephant"}},
                                                           {BiomeId::Autumn, {"reddeer", "redstag"}},
                                                           {BiomeId::Spring, {"reddeer", "redstag"}},
                                                           {BiomeId::Sakura, {"sika"}},
                                                           {BiomeId::Winter, {"reindeer"}}};
  for (const auto& [b, want] : all)
    if (only.empty() || only == biome(b).key) testRide(b, want, b == BiomeId::Sakura ? 0 : 7);  // (that valley's stage 7 has no deer)
  if (failures) {
    std::printf("%d failed\n", failures);
    return 1;
  }
  std::printf("herds: ok\n");
  return 0;
}

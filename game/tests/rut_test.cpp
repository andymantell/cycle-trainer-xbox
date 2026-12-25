// The ruts the wheels press into snow (rut.h): none on firm ground,
// a road, a bridge or an obstacle; where there is one, its floor under the
// tyre, a channel as deep as the ground gives with its edges raised; the
// shader's twin; and the surface made a little at a time as the bike rolls.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "obstacle.h"
#include "rut.h"
#include "stage.h"
#include "wake.h"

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

static std::unique_ptr<Stage> stageOf(BiomeId b, bool mtb) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 6;
  spec.scenery = int(b) + 1;
  spec.bike = mtb ? 1 : 0;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

static void testShape() {
  RutGround g;
  g.amount = 1, g.depth = 0.062f;
  double floor = 0, rim = 0, was = 0;
  int n = 0;
  for (float s = 0; s < 40; s += 0.05f, n++) {
    floor = std::max(floor, double(std::fabs(rutPressed(g, 0, s))));
    float top = -1, fresh = -1;
    for (float o = 0.05f; o < 0.16f; o += 0.01f) top = std::max({top, rutPressed(g, o, s), rutPressed(g, -o, s)}), fresh = std::max({fresh, rutFresh(g, o, s), rutFresh(g, -o, s)});
    rim += top, was += fresh;
  }
  rim /= n, was /= n;
  std::printf("floor within %.4f m, edges %.3f m over it, %.3f before the wheel\n", floor, rim, was);
  CHECK(floor < 0.002, "a level floor where the tyre ran (%.4f)", floor);
  CHECK(rim > was + 0.005, "what it pushed out stands along the edges: %.3f then %.3f", was, rim);
  CHECK(rim > 0.04, "a true channel: %.3f m deep", rim);
  // As the wheel comes: nothing a tyre's length ahead, all of it at the axle and behind.
  const uint32_t code = RutTrail::wheelCode(100, 102);
  CHECK((code >> 30) == 1, "told from an animal's blend, and a finite float: %08x", code);
  CHECK(RutTrail::pressed(2.3f, code) == 0 && RutTrail::pressed(2.0f, code) == 1 && RutTrail::pressed(0, code) == 1, "pressed as the wheel passes");
  CHECK(RutTrail::pressed(2.1f, code) > 0.3f && RutTrail::pressed(2.1f, code) < 1, "along the tyre's curve");
  CHECK(RutTrail::pressed(4, RutTrail::wheelCode(0, 1e6f)) == 1 && RutTrail::pressed(0, RutTrail::wheelCode(0, -1e6f)) == 0, "long past, and not yet there");
}

// None on a village's lane: it's tarmac, laid along the trail's own line.
static void testVillage() {
  auto st = stageOf(BiomeId::Winter, true);
  int lanes = 0;
  for (const Stretch& v : st->terrain->form.stretches) {
    if (v.kind != Setting::Village) continue;
    float l0, l1, most = 0;
    villageLane(v, &l0, &l1);
    for (float s = l0 - 2; s < l1 + 2; s += 0.5f) most = std::max(most, rutGround(*st, s).amount);
    CHECK(most == 0, "no ruts in the tarmac from %.0f to %.0f (%.2f)", l0, l1, most);
    // Nor the groomed snow's lips, standing through it as strips of snow,
    // nor under the first of the lane's bend away; and back on the trail.
    float lip = 0;
    for (float s = l0 - 9; s < l1 + 9; s += 0.5f)
      for (bool right : {false, true}) lip = std::max(lip, groomedLip(*st->terrain, s, st->road.lead, right));
    CHECK(lip == 0, "no snow standing through the tarmac from %.0f to %.0f (%.2f)", l0, l1, lip);
    CHECK(groomedLip(*st->terrain, l1 + 20, st->road.lead, true) > 0, "the trail's own lips past the village");
    lanes++;
  }
  CHECK(lanes > 0, "a village on the stage tested");
}

static void testStages() {
  {
    auto st = stageOf(BiomeId::Winter, false);
    CHECK(rutGround(*st, 500).amount == 0, "no ruts on a road");
    RutTrail r;
    r.follow(*st, 500, true);
    CHECK(r.chunks() == 0, "nor any surface made there");
  }
  for (BiomeId b : {BiomeId::Winter, BiomeId::Autumn, BiomeId::Rainforest, BiomeId::Canyon}) {
    auto st = stageOf(b, true);
    const Course& c = st->course;
    int soft = 0, n = 0;
    float worst = 0;
    for (float s = 10; s < c.length - 10; s += 1, n++) {
      const RutGround g = rutGround(*st, s);
      if (g.amount <= 0) continue;
      soft++;
      CHECK(!obstacleAt(c, s, 0.5f) && !st->terrain->form.bridgeAt(s, 0.5f), "%s: none on an obstacle or a bridge (%.0f)", biomeKey(b), s);
      CHECK(st->terrain->poolLevelAt(s) < -1e8f, "%s: none under standing water (%.0f)", biomeKey(b), s);
      if (g.amount < 1) continue;
      // The tyre's foot (0.031 over the road's line, settled by kSettle) in the floor, not over it or under the land.
      const float foot = st->road.at(s).pos.y + 0.031f - RutTrail::kSettle;
      CHECK(g.bed <= foot && g.bed > foot - 0.02f, "%s: the tyre stands in the rut at %.0f (%.3f over)", biomeKey(b), s, foot - g.bed);
      worst = std::min(worst, g.bed - TyreTracks::trailTopAt(*st, s));
    }
    std::printf("%s: soft for %d of %d m, floor to trail at worst %.3f m\n", biomeKey(b), soft, n, worst);
    CHECK(worst > -0.03f, "%s: the floor isn't under the ribbon (%.3f)", biomeKey(b), worst);
    if (b == BiomeId::Winter) CHECK(soft > n / 2, "most of a snowy trail gives: %d of %d", soft, n);
    else CHECK(soft == 0, "none in mud, which has its own: %d m", soft);
    // Laid as he rides (a few rows a frame) or all at once: the same.
    float at = 0;
    for (float s = 100; s < c.length - 100 && at == 0; s += 1)
      if (rutGround(*st, s).amount == 1 && rutGround(*st, s + 6).amount == 1) at = s;
    if (at == 0) continue;
    RutTrail whole, bit;
    whole.follow(*st, at + 20, true);
    const auto t0 = std::chrono::steady_clock::now();
    float most = 0;
    int frames = 0;
    for (float s = at - 90; s <= at + 20.001f; s += 0.25f, frames++) {  // (15 m/s at 60 a second)
      const auto t = std::chrono::steady_clock::now();
      bit.follow(*st, s);
      most = std::max(most, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int i = 0; i < 60; i++) bit.follow(*st, at + 20);  // (the furthest length, only just in reach)
    std::printf("%s: %d lengths, %ld triangles; riding %.2f ms a frame, %.2f at most\n", biomeKey(b), whole.chunks(), whole.triangles(), ms / float(frames), most);
    CHECK(whole.chunks() > 0 && whole.chunks() <= 19, "%s: %d lengths", biomeKey(b), whole.chunks());
    CHECK(bit.chunks() == whole.chunks() && bit.triangles() == whole.triangles(), "%s: %d lengths and %ld triangles riding, %d and %ld at once", biomeKey(b),
          bit.chunks(), bit.triangles(), whole.chunks(), whole.triangles());
    gRuts = false;
    bit.follow(*st, at + 20.2f);
    CHECK(bit.chunks() == 0, "--ruts off: gone");
    gRuts = true;
  }
}

int main() {
  preloadParts();
  testShape();
  testStages();
  testVillage();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("ruts: all passed\n");
  return failures ? 1 : 0;
}

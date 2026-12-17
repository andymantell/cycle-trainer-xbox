// The rider's mark on the world (wake.h): the wake's line behind the bike
// and how it fades, and the tyre tracks: on a mountain bike's trail only,
// lying on its surface, none on a bridge or an obstacle, deepest in mud.
#include <cmath>
#include <cstdio>
#include <string>

#include "biome.h"
#include "meshes.h"
#include "obstacle.h"
#include "particles.h"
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

namespace {

std::unique_ptr<Stage> stageOf(BiomeId b, bool mtb, unsigned seed = 7) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = mtb ? 1 : 0;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

void testWake() {
  RiderWake w;
  FrameView f;
  w.put(f, 0);
  CHECK(f.wake[0].w == 0, "no wake before the bike is anywhere");
  // Riding along x at 8 m/s, a frame at a time.
  float t = 0;
  for (int i = 0; i < 300; i++, t += 1.0f / 60) w.follow({t * 8 + 1.1f, 0, 0}, {t * 8, 0, 0}, t);
  w.put(f, t);
  CHECK(f.wake[0].w == 1 && f.wake[1].w == 1, "the bike's wheels push at full strength");
  CHECK(std::fabs(f.wake[0].x - f.wake[1].x - 1.1f) < 0.2f, "front then rear: %.2f %.2f", f.wake[0].x, f.wake[1].x);
  int n = 0;
  for (int i = 2; i < kWakePoints; i++) n += f.wake[i].w > 0;
  CHECK(n >= 8, "a line behind the bike: %d points", n);
  for (int i = 3; i < kWakePoints; i++) {
    CHECK(f.wake[i].w <= f.wake[i - 1].w + 1e-5f, "older is weaker (%d: %.3f after %.3f)", i, f.wake[i].w, f.wake[i - 1].w);
    if (f.wake[i].w > 0)
      CHECK(f.wake[i].x < f.wake[i - 1].x, "and further back (%d)", i);
  }
  CHECK(f.wake[2].x > f.wake[1].x - RiderWake::kSpacing - 0.2f, "the line starts at the rear wheel");
  // Standing still, the plants behind stand up again; the bike's wheels still push.
  w.put(f, t + 10);
  CHECK(f.wake[0].w == 1, "the bike still pushes");
  for (int i = 2; i < kWakePoints; i++) CHECK(f.wake[i].w == 0, "after 10 s the line behind has gone (%d: %.3f)", i, f.wake[i].w);
  // A jump starts afresh.
  w.follow({501.1f, 0, 0}, {500, 0, 0}, t + 11);
  w.put(f, t + 11);
  CHECK(f.wake[3].w == 0, "a jump: no line behind yet");
}

void testTracks() {
  // Road: none.
  {
    auto st = stageOf(BiomeId::Autumn, false);
    CHECK(trackGround(*st, 500).depth == 0, "no tyre tracks on a road");
    TyreTracks tr;
    tr.prime(*st, 400, 480);
    CHECK(tr.triangles() == 0, "a road bike leaves no tracks: %ld", tr.triangles());
  }
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Rainforest, BiomeId::Canyon, BiomeId::Winter, BiomeId::Dunes}) {
    auto st = stageOf(b, true);
    const Course& c = st->course;
    // On the trail's own surface: within a few cm of the riding line (the
    // wheels ride 3 cm over the road's points, which carry the lumps too).
    float worst = 0;
    for (float s = 50; s < c.length - 50; s += 0.37f) {
      if (st->terrain->form.bridgeAt(s, 1.0f)) continue;
      bool obstacle = false;
      for (const Obstacle& o : c.obstacles) obstacle |= s > o.at - 6 && s < o.at + o.length + 6;
      if (obstacle) continue;
      const float d = TyreTracks::trailTopAt(*st, s) - st->road.at(s).pos.y;
      worst = std::max(worst, std::fabs(d + 0.02f));
    }
    std::printf("%s: trail top vs the riding line, worst %.3f m off\n", biomeKey(b), worst);
    CHECK(worst < 0.12f, "%s: the prints lie on the trail (worst %.3f m)", biomeKey(b), worst);
    // None on a bridge or across an obstacle.
    for (const Bridge& br : st->terrain->form.bridges)
      CHECK(trackGround(*st, (br.from + br.to) / 2).depth == 0, "%s: none on a bridge", biomeKey(b));
    for (const Obstacle& o : c.obstacles) CHECK(trackGround(*st, o.at + o.length / 2).depth == 0, "%s: none on an obstacle", biomeKey(b));
    // Laid and kept.
    TyreTracks tr;
    tr.prime(*st, 300, 380);
    std::printf("%s: 80 m of track, %d chunks, %ld triangles\n", biomeKey(b), tr.chunks(), tr.triangles());
    CHECK(tr.chunks() >= 19 && tr.chunks() <= 21, "%s: 80 m in 4 m chunks: %d", biomeKey(b), tr.chunks());
    CHECK(tr.triangles() > 1000 && tr.triangles() < 40000, "%s: a sane size: %ld", biomeKey(b), tr.triangles());
    const int before = tr.chunks();
    for (float s = 380; s < 400; s += 0.13f) tr.follow(*st, s);
    CHECK(tr.chunks() == before + 5, "%s: riding on lays more: %d then %d", biomeKey(b), before, tr.chunks());
    tr.follow(*st, 430);  // a jump
    for (float s = 430; s < 431; s += 0.13f) tr.follow(*st, s);
    CHECK(tr.chunks() == before + 6, "%s: a jump starts a new track: %d", biomeKey(b), tr.chunks());
    CHECK(tr.overflows() == 0, "%s: every stretch fits its chunk: %d didn't", biomeKey(b), tr.overflows());
    // Laid a little at a time (as riding does, by the frame) or all at
    // once, the same print: as many triangles, give or take the strips cut
    // where each call ended.
    for (float step : {0.26f, 0.5f, 1.3f}) {
      TyreTracks bit;
      bit.prime(*st, 300, 300.01f);
      for (float s = 300; s <= 380; s += step) bit.follow(*st, s);
      bit.follow(*st, 380);
      TyreTracks whole;
      whole.prime(*st, 300, 380);
      CHECK(bit.overflows() == 0, "%s: laid by %.2f m: %d didn't fit", biomeKey(b), step, bit.overflows());
      const long tb = bit.triangles(), tw = whole.triangles();
      CHECK(tb >= tw * 98 / 100 && tb <= tw * 115 / 100, "%s: by %.2f m %ld triangles, at once %ld", biomeKey(b), step, tb, tw);
    }
  }
  // Deeper in the rainforest's clay than on the canyon's hard pack.
  auto depthOf = [](BiomeId b) {
    auto st = stageOf(b, true);
    double sum = 0;
    int n = 0;
    for (float s = 50; s < st->course.length - 50; s += 5) {
      const float d = trackGround(*st, s).depth;
      if (d > 0) sum += d, n++;
    }
    return n ? sum / n : 0.0;
  };
  const double wet = depthOf(BiomeId::Rainforest), dry = depthOf(BiomeId::Canyon), snow = depthOf(BiomeId::Winter);
  std::printf("mean print depth: rainforest %.2f, canyon %.2f, winter %.2f\n", wet, dry, snow);
  CHECK(wet > dry + 0.25 && snow > dry + 0.3, "soft ground takes a deeper print");
}

void testParticles() {
  struct Case {
    BiomeId b;
    const char* want;
  } cases[] = {{BiomeId::Canyon, "dust"}, {BiomeId::Rainforest, "mud"}, {BiomeId::Winter, "snow"}, {BiomeId::Dunes, "sand"},
               {BiomeId::Autumn, "leaves"}};
  for (const Case& c : cases) {
    auto st = stageOf(c.b, true);
    // What the trail gives off along it: the biome's own, most of the way.
    int has = 0, n = 0;
    for (float s = 50; s < st->course.length - 50; s += 7, n++) {
      const Particles::Kick k = Particles::kickAt(*st, s);
      const float v = std::string(c.want) == "dust" ? k.dust : std::string(c.want) == "mud" ? k.mud : std::string(c.want) == "snow" ? k.snow
                      : std::string(c.want) == "sand" ? k.sand : k.leaves;
      has += v > 0;
    }
    CHECK(has > n / 2, "%s throws up %s: %d of %d places", biomeKey(c.b), c.want, has, n);
    // Through a puddle standing in the mud: a muddy splash.
    int pools = 0, splashed = 0;
    for (float s = 50; s < st->course.length - 50; s += 0.5f)
      if (st->terrain->poolLevelAt(s) > -1e8f) {
        pools++;
        const Particles::Kick k = Particles::kickAt(*st, s);
        splashed += k.splash > 0 && (k.puddle || k.waterY > -1e8f);
      }
    CHECK(splashed == pools, "%s: every puddle splashes (%d of %d)", biomeKey(c.b), splashed, pools);
    if (pools) std::printf("%s: %d half-metres of puddle\n", biomeKey(c.b), pools);
    // Riding at 8 m/s for 5 s: some in the air, none wild.
    Particles p;
    Particles::Rolling bike;
    bike.on = true, bike.speed = 8;
    float s = 600;
    for (int i = 0; i < 300; i++, s += 8.0f / 60) {
      bike.rear = s, bike.front = s + 1.1f;
      const Vector3 eye = Vector3Add(st->road.at(s - 5).pos, {0, 2, 0});
      p.update(*st, bike, eye, 1.0f / 60, float(i) / 60);
    }
    FrameView f;
    p.put(f, Vector3Add(st->road.at(s - 5).pos, {0, 2, 0}));
    std::printf("%s: %d particles live, %d drawn\n", biomeKey(c.b), p.count(), f.particleCount);
    CHECK(f.particleCount > 10 && f.particleCount <= Particles::kMax, "%s: %d particles", biomeKey(c.b), f.particleCount);
    const Vector3 bikeAt = st->road.at(s).pos;
    for (int i = 0; i < f.particleCount; i++) {
      const ParticleInstance& q = f.particles[i];
      const float d = Vector3Distance({q.pos[0], q.pos[1], q.pos[2]}, bikeAt);
      CHECK(std::isfinite(d) && d < 75, "%s: a particle %.1f m from the bike", biomeKey(c.b), d);
      CHECK(q.size > 0 && q.size < 1.2f && q.col[3] > 0 && q.col[3] <= 1, "%s: size %.3f alpha %.2f", biomeKey(c.b), q.size, q.col[3]);
      if (i > 0) {
        const ParticleInstance& r = f.particles[i - 1];
        const Vector3 e = Vector3Add(st->road.at(s - 5).pos, {0, 2, 0});
        CHECK(Vector3Distance({r.pos[0], r.pos[1], r.pos[2]}, e) >= Vector3Distance({q.pos[0], q.pos[1], q.pos[2]}, e) - 1e-3f,
              "furthest first");
      }
    }
    // Standing still: the bike throws nothing more; it all settles or fades.
    bike.speed = 0;
    for (int i = 0; i < 600; i++) p.update(*st, bike, Vector3Add(st->road.at(s - 5).pos, {0, 2, 0}), 1.0f / 60, 5 + float(i) / 60);
    if (c.b != BiomeId::Autumn) CHECK(p.count() == 0, "%s: standing 10 s, %d still in the air", biomeKey(c.b), p.count());
    else CHECK(p.count() > 20, "autumn: leaves still falling round the camera: %d", p.count());
  }
}

}  // namespace

int main() {
  preloadParts();
  testWake();
  testTracks();
  testParticles();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("wake: all passed\n");
  return failures ? 1 : 0;
}

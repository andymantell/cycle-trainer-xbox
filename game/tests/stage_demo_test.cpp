// The stage the hosts show, without a GPU: it builds, every view puts the
// camera somewhere sensible, each pass draws something through the sink,
// and riding along keeps the rider on the stage.
#include <atomic>
#include <cmath>
#include <cstdio>

#include "stage_demo.h"
#include "stage_draw.h"
#include "view.h"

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

struct Counter : SceneSink {
  long draws = 0, verts = 0;
  bool water = false, ghost = false;
  void draw(const Mesh& m, const Matrix&) override { draws++, verts += m.vertexCount; }
  void setWater(bool on) override { water = water || on; }
  void setSmooth(bool) override {}
  void setGhost(float a) override { ghost = ghost || a > 0; }
};

int main() {
  DemoOptions o;
  CHECK(parseDemoOption("--view", "overview", o) && o.view == ShotView::Overview, "--view");
  CHECK(parseDemoOption("--bike", "mtb", o) && o.mtb, "--bike");
  CHECK(!parseDemoOption("--nope", "1", o), "unknown option taken");
  // --rider-mud: as ridden (on, the default), clean (off), or so much of it.
  CHECK(o.riderMud && o.riderMudAmount < 0, "--rider-mud on by default, as ridden");
  CHECK(parseDemoOption("--rider-mud", "0.8", o) && o.riderMud && std::fabs(o.riderMudAmount - 0.8f) < 1e-6f, "--rider-mud 0.8");
  CHECK(parseDemoOption("--rider-mud", "off", o) && !o.riderMud, "--rider-mud off");
  CHECK(parseDemoOption("--rider-mud", "on", o) && o.riderMud && o.riderMudAmount < 0, "--rider-mud on");
  CHECK(parseDemoOption("--rider-mud", "0", o) && o.riderMud && o.riderMudAmount == 0, "--rider-mud 0");
  o = DemoOptions{};

  LaunchArgs la = parseLaunchArgs("--view cockpit --biome fjord\r\n--s 110\t--perf --nope\n");
  CHECK(la.demo.view == ShotView::Cockpit && la.demo.biome == "fjord" && la.demo.s == 110, "launch args: demo options");
  CHECK(la.perf && la.screen == "ride", "launch args: --perf, screen ride by default");
  CHECK(la.unknown.size() == 1 && la.unknown[0] == "--nope", "launch args: unknown kept");
  CHECK(parseLaunchArgs("--screen menu").screen == "menu", "launch args: --screen");
  CHECK(parseLaunchArgs("--screen menu --pick 0.5").pick == 0.5f && parseLaunchArgs("--screen menu").pick < 0, "launch args: --pick");
  CHECK(parseLaunchArgs("").unknown.empty(), "launch args: empty");

  StageDemo demo;
  std::string err;
  CHECK(demo.build(o, &err), "build: %s", err.c_str());
  if (failures) return 1;
  const float aspect = 16.0f / 9.0f;
  for (ShotView v : {ShotView::Overview, ShotView::Chase, ShotView::Cockpit}) {
    demo.view = v;
    StageShot sh = demo.shot(1920, 1080);
    const Camera3D& c = sh.frame.cam;
    float d = Vector3Distance(c.position, c.target);
    CHECK(d > 0.1f && std::isfinite(d), "view %d: camera %.2f from its target", int(v), d);
    Matrix cvp = viewProjOf(c, aspect);
    Counter scene, shadow;
    demo.draw(sh, scene, Pass::Scene, cvp, cvp);
    demo.draw(sh, shadow, Pass::Shadow, cvp, cvp);  // the sun's matrix doesn't matter here
    CHECK(scene.draws > 20 && scene.verts > 10000, "view %d: scene drew %ld meshes, %ld verts", int(v), scene.draws,
          scene.verts);
    CHECK(shadow.draws > 0, "view %d: nothing in the shadow pass", int(v));
    std::printf("view %d: %ld meshes, %ld verts\n", int(v), scene.draws, scene.verts);
  }
  float s0 = demo.s();
  for (int i = 0; i < 60; i++) demo.advance(1.0f / 60);
  CHECK(demo.s() > s0 + 0.5f && demo.s() < s0 + 20, "rode %.2f m in its first second", demo.s() - s0);
  CHECK(demo.ride().power > 100, "power %.0f W", demo.ride().power);

  {
    // The rider's shadow map sits on the rider wherever the animals are:
    // cows off to one side pulled it away and the shadow went.
    demo.view = ShotView::Chase;
    const StageShot sh = demo.shot(1920, 1080);
    const Matrix cvp = viewProjOf(sh.frame.cam, aspect);
    const Vector3 sun = Vector3Normalize(sh.frame.light.sunDir), at{sh.bike.m12, sh.bike.m13, sh.bike.m14};
    RiderCast cast;
    demo.draw(sh, cast, Pass::Shadow, cvp, cvp);
    size_t riders = 0;
    for (const auto& p : cast.parts) riders += p.rider;
    CHECK(riders > 10, "only %zu of the rider's parts in their shadow map", riders);
    const Vector3 alone = cast.aim(sun, 2.5f);
    CHECK(Vector3Distance(alone, at) < 1.5f, "the rider's shadow map is %.1f m off them", Vector3Distance(alone, at));
    static const Mesh cow{};
    const Vector3 side = Vector3Normalize(Vector3CrossProduct(sun, {0, 1, 0}));
    auto add = [&](Vector3 p) { cast.draw(cow, MatrixTranslate(p.x, p.y, p.z)); };
    for (float d : {30.0f, 45.0f, 60.0f}) add(Vector3Add(at, Vector3Scale(side, d)));
    add(Vector3Add(at, Vector3Scale(side, 1.5f)));  // the dog at their wheel
    add(Vector3Add(at, Vector3Scale(sun, 20)));     // a bird between them and the sun
    const Vector3 herd = cast.aim(sun, 2.5f);
    CHECK(Vector3Distance(alone, herd) < 0.01f, "a herd moved the rider's shadow map %.1f m", Vector3Distance(alone, herd));
    size_t others = 0;
    for (const auto& p : cast.parts) others += !p.rider;
    CHECK(others >= 2 && cast.parts.size() >= riders + 2, "what is near the rider still casts there: %zu", others);
    for (const auto& p : cast.parts) {
      const Vector3 d = Vector3Subtract({p.model.m12, p.model.m13, p.model.m14}, at);
      CHECK(p.rider || Vector3Length(Vector3CrossProduct(d, sun)) < 10, "a far animal is still drawn there");
    }
  }

  {
    // Bird mode: the camera after one kind of bird after another, then on
    // to the next place.
    DemoOptions bo;
    CHECK(parseDemoOption("--bird-mode", "on", bo) && bo.birdMode, "--bird-mode");
    bo.biome = "moor", bo.mtb = true, bo.s = 400, bo.quality = Quality::Low;
    StageDemo birds;
    CHECK(birds.build(bo, &err), "bird mode: %s", err.c_str());
    // Small birds come into the picture (in front of the still camera,
    // within the view's width) and go again.
    int inView = 0, frames = 0, most = 0;
    Vector3 eye0{};
    for (int i = 0; i < 30 * 200 && !birds.wantsNextBirdStage(); i++) {
      birds.advance(1.0f / 30);
      StageShot sh = birds.shot(1920, 1080);
      if (i == 30) {
        eye0 = sh.frame.cam.position;
        // Nothing standing right in front of it.
        const Vector3 f = Vector3Normalize(Vector3Subtract(sh.frame.cam.target, eye0));
        for (const auto& tr : birds.stage().scenery.trees) {
          const float dx = tr.pos.x - eye0.x, dz = tr.pos.z - eye0.z;
          const float along = dx * f.x + dz * f.z, across = std::fabs(dx * f.z - dz * f.x);
          CHECK(!(along > -0.5f && along < 4 && across < tr.girth + 0.8f), "bird mode: a trunk %.1f m in front of the camera", along);
        }
      }
      if (i > 30) CHECK(Vector3Distance(eye0, sh.frame.cam.position) < 0.01f, "bird mode: the camera moved");
      const Vector3 f = Vector3Normalize(Vector3Subtract(sh.frame.cam.target, sh.frame.cam.position));
      int n = 0;
      for (const auto& b : birds.fauna().seen()) {
        const Vector3 d = Vector3Subtract(b.p, sh.frame.cam.position);
        const float along = Vector3DotProduct(d, f);
        // (In the picture, and big enough to see: a robin a few metres off.)
        n += along > 1.0f && b.span / along > 0.025f && Vector3Length(Vector3Subtract(d, Vector3Scale(f, along))) < along * 0.45f;
      }
      frames++;
      inView += n > 0;
      most = std::max(most, n);
    }
    std::printf("bird mode: a bird in the picture %d%% of the time, up to %d at once\n", inView * 100 / std::max(frames, 1), most);
    CHECK(inView * 10 > frames * 6 && most >= 2, "bird mode: birds in the picture only %d of %d frames (at most %d)", inView, frames, most);
    CHECK(birds.wantsNextBirdStage(), "bird mode never moved on");
    const DemoOptions next = birds.nextBirdOptions();
    CHECK(next.biome == "rainforest" && next.birdMode, "after the moor, %s", next.biome.c_str());
  }

  // A ride (not looping) goes on to the next stage, built ahead.
  StageDemo ride;
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 11;
  CHECK(ride.build(spec, false, Quality::Low, ShotView::Chase, &err), "ride: %s", err.c_str());
  ride.trainer().target = 400;
  const float first = ride.stage().course.length;
  float rode = 0;
  for (int i = 0; i < 40000 && ride.stageIndex() == 0; i++) ride.advance(0.1f), rode = ride.ride().distance;
  CHECK(ride.stageIndex() == 1, "on stage %d after %.0f m of a %.0f m stage", ride.stageIndex(), rode, first);
  CHECK(ride.s() < 100, "%.1f m into the next stage", ride.s());
  CHECK(ride.stage().uploaded, "the new stage is on the GPU");

  // The tree line-up (--lineup on): trees along the road, then a normal ride again.
  {
    StageDemo lu;
    DemoOptions lo;
    CHECK(parseDemoOption("--lineup", "on", lo) && lo.lineup, "--lineup");
    lo.biome = "autumn", lo.mtb = true, lo.mode = "rolling";
    CHECK(lu.build(lo, &err), "lineup: %s", err.c_str());
    CHECK(lu.stage().scenery.treeSpots.empty(), "lineup: no scenery trees");
    CHECK(lu.stage().scenery.lineup.size() > 60, "lineup: %zu trees", lu.stage().scenery.lineup.size());
    CHECK(parseDemoOption("--look", "trunk:3", lo), "--look trunk");
  }
  // A clip gliding down a stream sets off at the clip's start, however long
  // the shot stood settling first (it began past the end of the water).
  {
    StageDemo g;
    const DemoOptions go = parseLaunchArgs("--view cockpit --bike mtb --mode rolling --biome moor --seed 4 --s 428 --look glide --still on").demo;
    CHECK(g.build(go, &err), "glide: %s", err.c_str());
    g.place(go);
    const Vector3 from = g.shot(1280, 720).frame.cam.position;
    for (int i = 0; i < 300; i++) g.advance(0.1f);
    CHECK(Vector3Distance(from, g.shot(1280, 720).frame.cam.position) < 0.5f, "a still's glide moved");
    g.hold = false;  // (as a clip's frames are)
    const float drifted = Vector3Distance(from, g.shot(1280, 720).frame.cam.position);
    g.keepRide();
    const float off = Vector3Distance(from, g.shot(1280, 720).frame.cam.position);
    CHECK(drifted > 5 && off < 0.5f, "a glide's clip starts %.1f m from its start (%.1f m before)", off, drifted);
    // The rider stays put, and the water with them.
    const float at = g.s();
    for (int i = 0; i < 100; i++) g.advance(0.1f);
    CHECK(g.s() == at, "the rider rode %.1f m off during a glide", g.s() - at);
  }
  // A stage built again after a clip starts as the first did, so an on/off
  // pair of rides keeps step.
  {
    StageDemo g;
    DemoOptions ro = parseLaunchArgs("--bike mtb --mode rolling --biome fjord --seed 5 --s 1656 --view chase").demo;
    float s[2], v[2];
    for (int k = 0; k < 2; k++) {
      ro.streams = k == 0;
      CHECK(g.build(ro, &err), "pair: %s", err.c_str());
      g.warmUp(60);
      g.keepRide();
      for (int i = 0; i < 90; i++) g.advance(1 / 30.0f);
      s[k] = g.s(), v[k] = g.ride().v;
    }
    CHECK(std::fabs(s[0] - s[1]) < 0.01f && std::fabs(v[0] - v[1]) < 0.01f, "a pair of rides out of step: %.2f and %.2f m, %.2f and %.2f m/s", s[0], s[1], v[0], v[1]);
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

// The GPU probe without a GPU: it goes through every configuration, times
// only the settled frames, and its report works the costs out; and the
// demo stage holds still at the tour's stop and leaves out what a
// configuration says to.
#include <cmath>
#include <cstdio>
#include <string>

#include "gpu_probe.h"
#include "stage_demo.h"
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
  void draw(const Mesh& m, const Matrix&) override { draws++, verts += m.vertexCount; }
  void setWater(bool) override {}
  void setSmooth(bool) override {}
  void setGhost(float) override {}
};

int main() {
  const auto& cfg = probeConfigs();
  CHECK(cfg.size() >= 8, "%d configurations", int(cfg.size()));
  CHECK(cfg[0].sw.scale == 0.7f && cfg[1].sw.scale == 0.5f && cfg[2].sw.scale == 1.0f, "the first three are the resolutions");

  // A made-up GPU: the scene 2 ms + 10 ms per million pixels, the shadow
  // 4 ms (1 without scenery), at 30 fps.
  GpuProbe p;
  CHECK(!p.on() && !p.done() && p.switches().shadows, "off until started");
  p.start("Somewhere: Through the woods", "all");
  int frames = 0, changes = 0, last = -1;
  while (p.on() && frames < 100000) {
    if (p.config() != last) last = p.config(), changes++;
    const ProbeSwitches& sw = p.switches();
    PerfSample s;
    s.frameMs = 33.3f;
    const float mp = 1920 * 1080 / 1e6f * sw.scale * sw.scale;
    s.gpu[kPerfScene] = 2 + 10 * mp;
    s.gpu[kPerfShadow] = !sw.shadows ? 0.0f : sw.shadowScenery ? 4.0f : 1.0f;
    s.gpu[kPerfAo] = 1, s.gpu[kPerfBlur] = 0.2f, s.gpu[kPerfComposite] = 1, s.gpu[kPerfUi] = 0.1f;
    s.gpu[kPerfGpuTotal] = s.gpu[kPerfScene] + s.gpu[kPerfShadow] + 2.3f;
    s.sceneTris = 1000000, s.shadowTris = 700000;
    p.frame(s);
    frames++;
  }
  CHECK(p.done() && !p.on(), "finished after %d frames", frames);
  CHECK(changes == int(cfg.size()), "%d configurations drawn of %d", changes, int(cfg.size()));
  const float want = (GpuProbe::kFirstSettle + float(cfg.size() - 1) * GpuProbe::kSettle + float(cfg.size()) * GpuProbe::kMeasure) / 0.0333f;
  CHECK(std::fabs(float(frames) - want) < float(cfg.size()) * 2 + 2, "%d frames, about %.0f expected", frames, double(want));
  for (size_t i = 0; i < cfg.size(); i++) {
    const GpuProbe::Result& r = p.results()[i];
    const int n = int(GpuProbe::kMeasure / 0.0333f);
    CHECK(std::abs(r.frames - n) <= 2, "config %d timed %d frames, about %d expected", int(i), r.frames, n);
  }
  CHECK(std::fabs(p.results()[4].pass(kPerfShadow) - 1.0) < 1e-3, "no scenery in the shadow maps: %.2f ms", p.results()[4].pass(kPerfShadow));
  PerfSetup su;
  su.width = 1920, su.height = 1080, su.version = "test", su.host = "test", su.quality = "Medium";
  const std::string text = p.text(su);
  CHECK(text.find("scene pass: 2.00 ms whatever the resolution") != std::string::npos, "the fit:\n%s", text.c_str());
  CHECK(text.find("+ 10.00 ms per million pixels") != std::string::npos, "the fit's slope:\n%s", text.c_str());
  CHECK(text.find("no scenery in the shadow maps                            total  -3.00   shadow  -3.00") != std::string::npos, "the saving:\n%s",
        text.c_str());
  CHECK(text.find("Somewhere: Through the woods") != std::string::npos, "the place");

  // A quicker run (--probe-only): the baselines and the ones asked for.
  {
    const std::vector<int> sel = probeSelection("scenery, TAA");
    CHECK(sel.front() == 0 && sel.back() == int(cfg.size()) - 1, "the baselines first and last");
    std::string names;
    for (int i : sel) names += cfg[size_t(i)].name + "; ";
    CHECK(names.find("no scenery in the shadow maps") != std::string::npos && names.find("full-detail scenery twice as far") != std::string::npos &&
              names.find("no temporal antialiasing") != std::string::npos && names.find("no grass") == std::string::npos &&
              names.find("50% resolution") == std::string::npos,
          "chosen: %s", names.c_str());
    CHECK(probeSelection("all").size() == cfg.size(), "all: every one");
    const std::vector<int> core = probeSelection("");
    CHECK(core.size() > 10 && core.size() < cfg.size() / 2, "nothing asked: the core ones, %d of %d", int(core.size()), int(cfg.size()));
    CHECK(core[0] == 0 && core[1] == 1 && core[2] == 2 && core.back() == int(cfg.size()) - 1, "with the resolutions and both baselines");
    CHECK(probeSelection("baseline").size() == 2, "baseline: the two baselines alone");
    {
      std::string t;
      for (int i : probeSelection("trees")) t += cfg[size_t(i)].name + "; ";
      CHECK(t.find("no instanced trees") != std::string::npos && t.find("bark: full-size scans") != std::string::npos &&
                t.find("leaf-by-leaf shadows within 45") != std::string::npos && t.find("no grass") == std::string::npos &&
                t.find("weather:") == std::string::npos,
            "tag trees: %s", t.c_str());
      CHECK(probeSelection("clouds").size() >= 5 && probeSelection("clouds").size() < 10, "tag clouds: %d", int(probeSelection("clouds").size()));
    }
    GpuProbe q;
    q.start("Quick", "no_scenery_in_the_shadow");
    CHECK(q.configs() == 3, "%d configurations", q.configs());
    while (q.on()) {
      PerfSample qs;
      qs.frameMs = 33.3f;
      qs.gpu[kPerfShadow] = q.switches().shadowScenery ? 4.0f : 1.0f;
      qs.gpu[kPerfGpuTotal] = qs.gpu[kPerfShadow] + 10;
      q.frame(qs);
    }
    const std::string qt = q.text(su);
    CHECK(qt.find("per million pixels") == std::string::npos, "no resolutions, no fit:\n%s", qt.c_str());
    CHECK(qt.find("no scenery in the shadow maps                            total  -3.00") != std::string::npos, "the saving:\n%s",
          qt.c_str());
  }

  // The stage: at the Autumn leg's woods, held still, drawing what the
  // configuration says.
  LaunchArgs la = parseLaunchArgs("--probe woods --view chase");
  CHECK(la.demo.probe == "woods" && la.unknown.empty() && la.weld, "launch args: --probe");
  CHECK(!parseLaunchArgs("--weld off --probe woods").weld, "launch args: --weld off");
  StageDemo demo;
  std::string err;
  CHECK(demo.build(la.demo, &err), "build: %s", err.c_str());
  if (failures) return 1;
  CHECK(demo.probe.on(), "the probe starts with the stage");
  CHECK(demo.probe.place() == "Autumn woods: Through the woods", "at the woods: %s", demo.probe.place().c_str());
  CHECK(demo.stage().course.biome == BiomeId::Autumn, "Autumn woods unless told");
  const float s0 = demo.s();
  demo.advance(1.0f);
  CHECK(demo.s() == s0, "the rider holds still (%.1f to %.1f)", double(s0), double(demo.s()));
  auto count = [&](Pass pass) {
    StageShot sh = demo.shot(1920, 1080);
    Matrix cvp = viewProjOf(sh.frame.cam, 16.0f / 9.0f);
    Counter c;
    demo.draw(sh, c, pass, cvp, cvp);
    return c.verts;
  };
  const long sceneAll = count(Pass::Scene), shadowAll = count(Pass::Shadow);
  // The hero rider and bike (some 150k triangles, all drawn whatever the
  // configuration): left out of the share "no scenery" must save.
  const long riderVerts = [&] {
    StageShot sh = demo.shot(1920, 1080);
    Matrix cvp = viewProjOf(sh.frame.cam, 16.0f / 9.0f);
    Counter with, without;
    demo.draw(sh, with, Pass::Scene, cvp, cvp);
    sh.withRider = false;
    demo.draw(sh, without, Pass::Scene, cvp, cvp);
    return with.verts - without.verts;
  }();
  // The far scenery merged by blocks (FarGroups): far fewer draws, and
  // nothing left out (a block's merged layer is all its tiles' far layers).
  {
    StageShot sh = demo.shot(1920, 1080);
    Matrix cvp = viewProjOf(sh.frame.cam, 16.0f / 9.0f);
    Counter on, off;
    demo.draw(sh, on, Pass::Scene, cvp, cvp);
    sh.tune.farGroups = false;
    demo.draw(sh, off, Pass::Scene, cvp, cvp);
    CHECK(demo.stage().scenery.farGroups.count() > 10, "%d far groups", demo.stage().scenery.farGroups.count());
    CHECK(on.draws * 4 < off.draws * 3, "far groups: %ld draws, tile by tile %ld", on.draws, off.draws);
    CHECK(on.verts >= off.verts && on.verts < off.verts * 11 / 10, "vertices: %ld grouped, %ld tile by tile", on.verts, off.verts);
  }
  CHECK(sceneAll > 100000 && shadowAll > 10000, "baseline draws %ld scene, %ld shadow vertices", sceneAll, shadowAll);
  // On through the configurations, checking each leaves out what it says.
  PerfSample s;
  s.frameMs = 100;
  bool sawNoShadows = false, sawNoScenery = false;
  while (demo.probe.on()) {
    const ProbeSwitches& sw = demo.probe.switches();
    if (!sw.shadows) {
      sawNoShadows = true;
      CHECK(count(Pass::Shadow) == 0, "nothing in the shadow maps draws %ld", count(Pass::Shadow));
    }
    if (!sw.sceneScenery) {
      sawNoScenery = true;
      // (The land, the rider and the water's sheet stay: about half of it.)
      CHECK(count(Pass::Scene) - riderVerts < (sceneAll - riderVerts) * 3 / 5, "no scenery: %ld of %ld vertices (and the rider's %ld)",
            count(Pass::Scene) - riderVerts, sceneAll - riderVerts, riderVerts);
      CHECK(count(Pass::Shadow) == shadowAll, "and the shadow maps as before");
    }
    if (!sw.shadowScenery) {
      CHECK(count(Pass::Shadow) < shadowAll, "no scenery in the shadow maps: %ld of %ld", count(Pass::Shadow), shadowAll);
    }
    demo.probe.frame(s);
  }
  CHECK(sawNoShadows && sawNoScenery, "every kind of configuration came up");
  CHECK(count(Pass::Scene) == sceneAll, "all of it again once done");
  demo.advance(1.0f);
  CHECK(demo.s() > s0, "and the rider rides on");
  CHECK(!demo.nextProbeSpot(&err), "one place: no next");

  // Several places: the Alpine summit is on the Alpine road leg, not the first Alpine leg.
  LaunchArgs many = parseLaunchArgs("--probe woods@autumn;summit@alpine --probe-only no_grass");
  CHECK(many.demo.probeOnly == "no_grass" && many.unknown.empty(), "launch args: --probe-only");
  {
    LaunchArgs timed = parseLaunchArgs("--probe woods --probe-time 3");
    CHECK(timed.demo.probeTime == 3.0f && timed.unknown.empty(), "launch args: --probe-time");
    GpuProbe t;
    t.start("Long", "baseline", 3.0f);
    int n = 0;
    while (t.on() && n < 100000) {
      PerfSample ts;
      ts.frameMs = 16.7f;
      ts.gpu[kPerfGpuTotal] = 8;
      t.frame(ts), n++;
    }
    CHECK(std::abs(t.results()[0].frames - 180) <= 2, "--probe-time 3: %d frames timed", t.results()[0].frames);
  }
  StageDemo tour;
  CHECK(tour.build(many.demo, &err), "build: %s", err.c_str());
  CHECK(tour.probe.place() == "Autumn woods: Through the woods" && tour.probe.configs() == 3, "first: %s, %d configurations",
        tour.probe.place().c_str(), tour.probe.configs());
  CHECK(tour.nextProbeSpot(&err) && tour.probe.on(), "then the next: %s", err.c_str());
  CHECK(tour.probe.place().find("Over the summit") != std::string::npos && tour.stage().course.biome == BiomeId::Alpine,
        "at the summit: %s", tour.probe.place().c_str());
  CHECK(!tour.nextProbeSpot(&err), "and no more");
  // The places quoted, as a command line or an args file may give them: the
  // quotes go (they once made the first place "\"woods" and the last biome
  // "rainforest\"", so the probe stood in the wrong places).
  LaunchArgs quoted = parseLaunchArgs("--probe \"woods@spring; muddy@rainforest;waterfall@rainforest\" --probe-only bark");
  CHECK(quoted.demo.probe == "woods@spring; muddy@rainforest;waterfall@rainforest" && quoted.unknown.empty(), "quoted: %s",
        quoted.demo.probe.c_str());
  StageDemo q;
  CHECK(q.build(quoted.demo, &err), "build: %s", err.c_str());
  const char* wantPlace[] = {"Spring woods: Through the woods", "Rainforest: A muddy stretch", "Rainforest: A waterfall"};
  int qi = 0;
  do {
    CHECK(qi < 3 && q.probe.place() == wantPlace[qi], "quoted place %d: %s", qi + 1, q.probe.place().c_str());
    qi++;
  } while (q.nextProbeSpot(&err));
  CHECK(qi == 3, "%d quoted places", qi);
  // An obstacle the tour doesn't stop at: the first of them, close by.
  DemoOptions roots;
  roots.probe = "roots@spring;roots@autumn";
  StageDemo r;
  CHECK(r.build(roots, &err), "build: %s", err.c_str());
  int ri = 0;
  do {
    CHECK(r.probe.place().find("woods: Roots") != std::string::npos, "roots, place %d: %s", ri + 1, r.probe.place().c_str());
    std::printf("%s\n", r.probe.place().c_str());
    ri++;
  } while (r.nextProbeSpot(&err));
  CHECK(ri == 2, "%d places with roots", ri);
  // A biome that isn't one stops the probe with an error (it used to stand in Autumn woods and say nothing).
  DemoOptions wrong;
  wrong.probe = "woods@springtime";
  StageDemo w;
  err.clear();
  CHECK(!w.build(wrong, &err) && err.find("springtime") != std::string::npos, "unknown biome: %s", err.c_str());
  // Every one of the heavy places is found (stage changes can move the tour's stops).
  DemoOptions heavy;
  heavy.probe = "heavy";
  StageDemo h;
  CHECK(h.build(heavy, &err), "build: %s", err.c_str());
  int places = 0;
  do {
    places++;
    CHECK(h.probe.place().find("NOT FOUND") == std::string::npos, "heavy place %d: %s", places, h.probe.place().c_str());
  } while (h.nextProbeSpot(&err));
  CHECK(places == 4, "%d heavy places", places);
  // "stream" stands where there are streams worked out to time (a tour's stop
  // at a bridge is too far short of it: the probe timed no water at all).
  DemoOptions wet;
  wet.probe = "stream@moor";
  StageDemo st;
  CHECK(st.build(wet, &err), "build: %s", err.c_str());
  size_t verts = 0;
  for (int i = 0; i < 200 && verts == 0; i++) {
    st.advance(1 / 30.0f);
    const auto sh = st.shot(1280, 720);
    verts = sh.frame.streams ? sh.frame.streams->verts.size() : 0;
  }
  CHECK(st.probe.place().find("NOT FOUND") == std::string::npos && verts > 1000, "%s: %zu vertices of water", st.probe.place().c_str(), verts);
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("gpu_probe_test: ok\n");
  return failures ? 1 : 0;
}

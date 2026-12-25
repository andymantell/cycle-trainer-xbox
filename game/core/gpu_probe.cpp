#include "gpu_probe.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

const std::vector<ProbeConfig>& probeConfigs() {
  static const std::vector<ProbeConfig> kConfigs = [] {
    std::vector<ProbeConfig> c;
    // (tags: the areas it's about, for --probe-only trees,clouds; tools/probe_for.py)
    auto add = [&](const char* name, const char* tags, void (*change)(ProbeSwitches&)) {
      ProbeConfig p;
      p.name = name;
      p.tags = tags;
      change(p.sw);
      c.push_back(p);
    };
    // (The first three are what text() fits the per-pixel cost from.)
    add("baseline (70% resolution)", "", [](ProbeSwitches&) {});
    add("50% resolution", "res", [](ProbeSwitches& s) { s.scale = 0.5f; });
    add("100% resolution", "res", [](ProbeSwitches& s) { s.scale = 1.0f; });
    add("shadow maps half size", "shadows", [](ProbeSwitches& s) { s.shadowMapScale = 0.5f; });
    add("no scenery in the shadow maps", "shadows scenery", [](ProbeSwitches& s) { s.shadowScenery = false; });
    add("no land in the shadow maps", "shadows land", [](ProbeSwitches& s) { s.shadowLand = false; });
    add("nothing in the shadow maps", "shadows", [](ProbeSwitches& s) { s.shadows = false; });
    add("no scenery in the scene", "scenery trees", [](ProbeSwitches& s) { s.sceneScenery = false, s.grass = false, s.detail = false, s.trees = false; });
    add("no land in the scene", "land", [](ProbeSwitches& s) { s.sceneLand = false; });
    add("no grass", "grass", [](ProbeSwitches& s) { s.grass = false; });
    add("grass as before (tufts, lit as the land)", "grass", [](ProbeSwitches& s) { s.grassNew = false; });
    add("grass: the land under and past it as before", "grass", [](ProbeSwitches& s) { s.grassGround = false; });
    add("grass without the finer leaves close by (as before)", "grass", [](ProbeSwitches& s) { s.grassFine = false; });
    add("grass after the land (as before)", "grass", [](ProbeSwitches& s) { s.grassFirst = false; });
    add("grass drawn a square at a time (as before)", "grass", [](ProbeSwitches& s) { s.grassCull = false; });
    add("no wild flowers", "grass", [](ProbeSwitches& s) { s.flowers = false; });
    add("no detail on the ground", "detail", [](ProbeSwitches& s) { s.detail = false; });
    add("no instanced trees", "trees", [](ProbeSwitches& s) { s.trees = false; });
    add("trunks as before (no boles of modelled bark)", "trees trunks", [](ProbeSwitches& s) { s.boles = false; });
    add("only the instanced plants by a short shader (as before)", "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants; });
    // (In turn, and twice: what one gains is about as much as two readings of the same can differ by.)
    for (const char* turn : {"", ", again"}) {
      const std::string at = std::string(" by a short shader, 100% resolution") + turn;
      add(("only the instanced plants" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants, s.scale = 1.0f; });
      add(("and boulders, walls and far houses" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants | kShortThings, s.scale = 1.0f; });
      add(("and far trees" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants | kShortFar, s.scale = 1.0f; });
      add(("and plants in the tiles" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants | kShortTiles, s.scale = 1.0f; });
      add(("and the land" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.shortShaders = kShortPlants | kShortLand, s.scale = 1.0f; });
      add(("everything" + at).c_str(), "shortshader", [](ProbeSwitches& s) { s.scale = 1.0f; });
    }
    // What keeping the finished ground in memory could save, at best (timing only: the picture is wrong).
    // (Three times round, as the woods' readings wander by half a millisecond.)
    for (const char* turn : {"", ", again", ", third"}) {
      add((std::string("ground worked out every frame, 100% resolution") + turn).c_str(), "groundcost", [](ProbeSwitches& s) { s.scale = 1.0f; });
      add((std::string("ground looked up (timing only), 100% resolution") + turn).c_str(), "groundcost", [](ProbeSwitches& s) { s.groundCost = 2, s.scale = 1.0f; });
      add((std::string("ground for free (timing only), 100% resolution") + turn).c_str(), "groundcost", [](ProbeSwitches& s) { s.groundCost = 1, s.scale = 1.0f; });
    }
    add("ground looked up (timing only)", "groundcost", [](ProbeSwitches& s) { s.groundCost = 2; });
    add("ground for free (timing only)", "groundcost", [](ProbeSwitches& s) { s.groundCost = 1; });
    add("trees' shadows at full detail (as before)", "trees shadows", [](ProbeSwitches& s) { s.treeShadowLevels = 1; });
    add("trees' shadows lighter still (levels at 1/4)", "trees shadows", [](ProbeSwitches& s) { s.treeShadowLevels = 0.25f; });
    add("no boulders (the instanced rocks)", "detail rocks", [](ProbeSwitches& s) { s.boulders = false; });
    add("boulders without moss, lichen or soil", "detail rocks", [](ProbeSwitches& s) { s.rockMoss = false; });
    add("detail levels at 8 and 22 m (as before)", "detail", [](ProbeSwitches& s) { s.detailNear = 8, s.detailLite = 22; });
    add("detail levels at 12 and 30 m", "detail", [](ProbeSwitches& s) { s.detailNear = 12, s.detailLite = 30; });
    add("no rider wake", "rider grass", [](ProbeSwitches& s) { s.wake = false; });
    add("no tyre tracks", "rider land", [](ProbeSwitches& s) { s.tracks = false; });
    add("no ruts", "rider land ruts", [](ProbeSwitches& s) { s.ruts = false; });
    add("no particles", "rider", [](ProbeSwitches& s) { s.particles = false; });
    add("no wildlife", "fauna", [](ProbeSwitches& s) { s.fauna = false; });
    add("grass reach 52 m (as before)", "grass", [](ProbeSwitches& s) { s.grassReach = 52; });
    add("far scenery tile by tile (as before)", "scenery lod", [](ProbeSwitches& s) { s.farGroups = false; });
    add("shadow filter 2x2 (pcf_lite)", "shadows", [](ProbeSwitches& s) { s.pcfLite = true; });
    add("near shadow maps every frame (as before)", "shadows", [](ProbeSwitches& s) { s.nearShadowEvery = 1; });
    add("no cloud shadows (timing only)", "clouds shadows weather", [](ProbeSwitches& s) { s.cloudShadows = false; });
    add("no mean-colour reads (timing only)", "land", [](ProbeSwitches& s) { s.meanReads = false; });
    add("ground: every photo read (as before)", "land reads", [](ProbeSwitches& s) { s.groundReadsEvery = true; });
    add("no rider", "rider", [](ProbeSwitches& s) { s.rider = false; });
    add("no depth pre-pass (as before)", "scenery", [](ProbeSwitches& s) { s.prepass = false; });
    add("upscaling as before (antialiased small, then stretched)", "post res", [](ProbeSwitches& s) { s.upscale = false; });
    add("60% resolution", "res", [](ProbeSwitches& s) { s.scale = 0.6f; });
    add("85% resolution", "res", [](ProbeSwitches& s) { s.scale = 0.85f; });
    add("no temporal antialiasing (TAA)", "post", [](ProbeSwitches& s) { s.taa = false; });
    add("post-processing on the main queue (async compute off)", "post", [](ProbeSwitches& s) { s.async = false; });
    add("no ambient occlusion (AO)", "post", [](ProbeSwitches& s) { s.ao = false; });
    add("no bounced light (GI, as before)", "post", [](ProbeSwitches& s) { s.gi = false; });
    add("bounced light without the canopy map", "post", [](ProbeSwitches& s) { s.canopy = false; });
    add("one shared ground set, no patches (as before)", "land", [](ProbeSwitches& s) { s.scannedGround = false; });
    add("bark: full-size scans without relief", "bark trees", [](ProbeSwitches& s) { s.barkRelief = false; });
    add("bark: the atlases' strips only (as before)", "bark trees", [](ProbeSwitches& s) { s.fullBark = s.barkRelief = false; });
    add("leaf shadows cut out with the 8x filter (as before)", "shadows", [](ProbeSwitches& s) { s.shadowLinearCutout = false; });
    add("the land's shadows through the leaf shader (as before)", "shadows land", [](ProbeSwitches& s) { s.shadowSolidLand = false; });
    add("leaf-by-leaf shadows within 45 m only", "shadows trees", [](ProbeSwitches& s) { s.nearMapDetail = 45; });
    add("leaf-by-leaf shadows within 25 m only", "shadows trees", [](ProbeSwitches& s) { s.nearMapDetail = 25; });
    // (Of the preset's distance: 150 m from the chase camera at Medium.)
    add("full-detail scenery twice as far (as before)", "scenery lod", [](ProbeSwitches& s) { s.lodScale = 2; });
    add("full-detail scenery 2/3 as far", "scenery lod", [](ProbeSwitches& s) { s.lodScale = 2.0f / 3; });
    add("full-detail scenery 1/2 as far", "scenery lod", [](ProbeSwitches& s) { s.lodScale = 0.5f; });
    // The weather's (with --weather: morning has mist, rain all four).
    add("weather: no mist", "weather", [](ProbeSwitches& s) { s.mist = false; });
    add("weather: no wet ground or puddles", "weather water", [](ProbeSwitches& s) { s.wet = false; });
    add("weather: no falling rain", "weather", [](ProbeSwitches& s) { s.rain = false; });
    add("weather: fair-weather clouds", "weather clouds", [](ProbeSwitches& s) { s.cloud = false; });
    add("weather: no front (the sky all one, no rainbow, as before)", "weather clouds front", [](ProbeSwitches& s) { s.front = false; });
    add("weather: none of it", "weather", [](ProbeSwitches& s) { s.mist = s.wet = s.rain = s.cloud = false; });
    add("no light shafts", "post", [](ProbeSwitches& s) { s.shafts = false; });
    add("reflections as before (water's shorter march, the rain's puddles the sky only)", "water", [](ProbeSwitches& s) { s.reflections = false; });
    add("open water as before (no wave spectrum, no surf)", "water", [](ProbeSwitches& s) { s.realWater = false; });
    add("wind as before (trees, grass and water each their own)", "wind trees grass", [](ProbeSwitches& s) { s.oneWind = false; });
    add("streams as before (not worked out; their stones stay)", "water streams", [](ProbeSwitches& s) { s.streams = false; });
    add("clouds as before (no volumetric clouds)", "clouds weather", [](ProbeSwitches& s) { s.clouds = false; });
    add("fog as before (no volumetric fog)", "fog weather light", [](ProbeSwitches& s) { s.fog = false; });
    add("rider and bike as before (no cloth sheen, gloss or metal)", "rider", [](ProbeSwitches& s) { s.riderLook = false; });
    add("no GPU marks (what the log's note of how far the GPU got costs)", "marks", [](ProbeSwitches& s) { s.gpuMarks = 0; });
    add("a GPU mark every eighth draw", "marks", [](ProbeSwitches& s) { s.gpuMarks = 2; });
    add("rider and bike clean (no mud or dust on them)", "rider mud", [](ProbeSwitches& s) { s.riderMud = false; });
    add("with contact shadows (off by default)", "shadows light", [](ProbeSwitches& s) { s.contact = true; });
    add("far land as before (no far cover)", "land far", [](ProbeSwitches& s) { s.farCover = false; });
    add("levels of detail switch at once (as before, no cross-fade)", "lod fade", [](ProbeSwitches& s) { s.lodFade = false; });
    add("cross-fade: not the scenery tiles", "lod fade", [](ProbeSwitches& s) { s.lodFadeParts = 31 & ~1; });
    add("cross-fade: not the trees into impostors", "lod fade", [](ProbeSwitches& s) { s.lodFadeParts = 31 & ~2; });
    add("cross-fade: not the trees' own levels", "lod fade", [](ProbeSwitches& s) { s.lodFadeParts = 31 & ~4; });
    add("cross-fade: not the floor detail's levels", "lod fade", [](ProbeSwitches& s) { s.lodFadeParts = 31 & ~8; });
    add("cross-fade: not in the shadow maps", "lod fade", [](ProbeSwitches& s) { s.lodFadeParts = 31 & ~16; });
    add("shadows as before (220 m far map, no fade)", "shadows fade", [](ProbeSwitches& s) { s.shadowFade = false; });
    add("no GPU culling, nothing in patches (as before)", "cull nanite", [](ProbeSwitches& s) { s.geoCull = 0; });
    add("GPU culling: whole models only, no clusters", "cull", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~2; });
    add("GPU culling: clusters only, no whole models", "cull", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~1; });
    add("GPU culling: shadows that fall out of view kept", "cull", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~4; });
    add("GPU culling: things hidden behind others left out too", "cull", [](ProbeSwitches& s) { s.geoCull = kCullAll; });
    add("GPU culling: shadows under a texel kept", "cull", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~8; });
    add("everything whole, no patches (as before)", "cull patches nanite", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~(kCullPatches | kCullMeshes); });
    add("land, tiles, bike and rider whole (as before)", "cull patches", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~kCullMeshes; });
    add("land, tiles, bike and rider within 2 pixels", "cull patches", [](ProbeSwitches& s) { s.meshError = 2; });
    add("boulders as three whole models (as before)", "cull patches", [](ProbeSwitches& s) { s.geoCull = kCullOn & ~kCullPatches; });
    add("boulders' patches within 1 pixel of the scan", "cull patches", [](ProbeSwitches& s) { s.patchError = 1; });
    add("boulders' patches within 4 pixels", "cull patches", [](ProbeSwitches& s) { s.patchError = 4; });
    add("shadows not held still (trees' full models, the grid from the origin)", "shadows steady", [](ProbeSwitches& s) { s.shadowSteady = false; });
    add("woodland floor as before (no litter under the canopy)", "land floor", [](ProbeSwitches& s) { s.forestFloor = false; });
    add("shade as before (each stage's hand-set sky colour)", "light", [](ProbeSwitches& s) { s.skyLight = false; });
    add("leaves as before (little sun through them)", "light trees", [](ProbeSwitches& s) { s.leafLight = false; });
    add("leaves on flat cards (as before)", "leaves trees", [](ProbeSwitches& s) { s.leafSprays = s.leafEdges = false; });
    add("leaves in clumps, not fluttering", "leaves trees", [](ProbeSwitches& s) { s.leafFlutter = false; });
    add("leaves in clumps to 13 m", "leaves trees", [](ProbeSwitches& s) { s.leafReach = 13; });
    add("leaves in clumps to 35 m", "leaves trees", [](ProbeSwitches& s) { s.leafReach = 35; });
    add("leaves in clumps, cards edge on left in", "leaves trees", [](ProbeSwitches& s) { s.leafEdges = false; });
    add("wet rock and mud mirror only the sky (as before)", "light water", [](ProbeSwitches& s) { s.wetMirrors = false; });
    // (Again at the end: how far the same thing drifts over the run.)
    add("baseline again", "", [](ProbeSwitches&) {});
    for (const char* name : {"baseline (70% resolution)", "50% resolution", "100% resolution", "shadow maps half size",
                             "no scenery in the shadow maps", "nothing in the shadow maps", "no scenery in the scene",
                             "no land in the scene", "no grass", "no detail on the ground", "no instanced trees", "no rider",
                             "no temporal antialiasing (TAA)", "no ambient occlusion (AO)", "no bounced light (GI, as before)",
                             "no light shafts", "clouds as before (no volumetric clouds)", "baseline again"})
      for (ProbeConfig& p : c)
        if (p.name == name) p.core = true;
    return c;
  }();
  return kConfigs;
}

std::vector<int> probeSelection(const std::string& only) {
  const auto& cfg = probeConfigs();
  const int n = int(cfg.size());
  std::vector<int> sel;
  auto lower = [](std::string s) {
    for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return s;
  };
  std::vector<std::string> words;
  std::string w;
  for (char ch : lower(only) + ",") {
    if (ch != ',') {
      w += ch == '_' ? ' ' : ch;  // (launch args split at spaces: "scenery_in_the_shadow")
      continue;
    }
    while (!w.empty() && w.front() == ' ') w.erase(w.begin());
    while (!w.empty() && w.back() == ' ') w.pop_back();
    if (!w.empty()) words.push_back(w);
    w.clear();
  }
  const bool all = words.size() == 1 && words[0] == "all";
  for (int i = 0; i < n; i++) {
    bool in = all || (words.empty() && cfg[size_t(i)].core) || i == 0 || i == n - 1;
    for (const std::string& word : words) {
      const std::string tags = " " + cfg[size_t(i)].tags + " ";
      in = in || lower(cfg[size_t(i)].name).find(word) != std::string::npos || tags.find(" " + word + " ") != std::string::npos;
    }
    if (in) sel.push_back(i);
  }
  return sel;
}

void GpuProbe::start(const std::string& place, const std::string& only, float measure) {
  on_ = true, done_ = false;
  measure_ = measure > 0 ? measure : kMeasure;
  at_ = 0, clock_ = 0;
  place_ = place;
  sel_ = probeSelection(only);
  results_.assign(sel_.size(), Result{});
}

const ProbeSwitches& GpuProbe::switches() const {
  static const ProbeSwitches kBaseline;
  if (!on_) return kBaseline;
  return cfg(at_).sw;
}

void GpuProbe::frame(const PerfSample& s) {
  if (!on_) return;
  const float settle = at_ == 0 ? kFirstSettle : kSettle;
  // (A stall's worth at most: a long frame mustn't eat a whole configuration.)
  clock_ += std::min(s.frameMs, 250.0f) / 1000.0f;
  if (clock_ < settle) return;
  Result& r = results_[size_t(at_)];
  r.frames++;
  r.frameMs += s.frameMs;
  if (s.gpu[kPerfGpuTotal] >= 0) {
    r.gpuFrames++;
    for (int i = 0; i < kPerfPasses; i++) r.gpu[i] += std::max(s.gpu[i], 0.0f);
  }
  r.shadowDraws += s.shadowDraws, r.sceneDraws += s.sceneDraws;
  r.shadowTris += double(s.shadowTris), r.sceneTris += double(s.sceneTris);
  if (clock_ < settle + measure_) return;
  clock_ = 0;
  if (++at_ >= configs()) at_ = 0, on_ = false, done_ = true;
}

std::string GpuProbe::progress() const {
  if (done_) return "GPU probe: done";
  if (!on_) return "";
  char b[160];
  std::snprintf(b, sizeof b, "GPU probe: %d of %d, %s", at_ + 1, configs(), cfg(at_).name.c_str());
  return b;
}

std::string GpuProbe::text(const PerfSetup& su) const {
  std::string out;
  char b[400];
  auto line = [&](const char* s) { out += s, out += "\n"; };
  line("TRAILHEAD GPU PROBE");
  std::snprintf(b, sizeof b, "place: %s", place_.c_str());
  line(b);
  std::snprintf(b, sizeof b, "build: %s   host: %s", su.version.c_str(), su.host.c_str());
  line(b);
  std::snprintf(b, sizeof b, "gpu: %s%s", su.adapter.c_str(), su.warp ? " (WARP, software: timings mean nothing)" : "");
  line(b);
  std::snprintf(b, sizeof b, "picture: %dx%d, quality %s; %s", su.width, su.height, su.quality.c_str(), su.materials.c_str());
  line(b);
  std::snprintf(b, sizeof b,
                "each configuration: the rider held still, %.1f s to settle, then %.1f s timed; one thing changed from the baseline",
                double(kSettle), double(measure_));
  line(b);
  line("");
  line("== CONFIGURATIONS (CSV, GPU ms averaged) ==");
  line("config,frames,frame_avg,gpu_total,gpu_shadow,gpu_scene,gpu_ao+taa,gpu_bloom+blur,gpu_composite,gpu_2d,shadow_draws,scene_draws,"
       "shadow_tris,scene_tris");
  for (int i = 0; i < configs() && i < int(results_.size()); i++) {
    const Result& r = results_[size_t(i)];
    const double n = std::max(r.frames, 1);
    std::snprintf(b, sizeof b, "\"%s\",%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.0f,%.0f,%.0f,%.0f", cfg(i).name.c_str(),
                  r.frames, r.frameMs / n, r.pass(kPerfGpuTotal), r.pass(kPerfShadow), r.pass(kPerfScene), r.pass(kPerfAo),
                  r.pass(kPerfBlur), r.pass(kPerfComposite), r.pass(kPerfUi), r.shadowDraws / n, r.sceneDraws / n,
                  r.shadowTris / n, r.sceneTris / n);
    line(b);
  }
  if (results_.size() < 2 || results_[0].gpuFrames == 0) {
    line("");
    line("(no GPU timings: nothing to work out)");
    return out;
  }
  line("");
  line("== WHAT IT SAYS ==");
  // Per pixel or not: a line through the first three configurations'
  // times against how many pixels each drew (least squares). (Only when
  // the run drew all three resolutions.)
  const bool fitted = configs() >= 3 && sel_[0] == 0 && sel_[1] == 1 && sel_[2] == 2;
  if (fitted) {
    const double full = double(su.width) * double(su.height) / 1e6;
    double x[3], sx = 0;
    for (int i = 0; i < 3; i++) x[i] = full * double(cfg(i).sw.scale) * double(cfg(i).sw.scale), sx += x[i];
    auto fit = [&](int pass, const char* name) {
      double sy = 0, sxy = 0, sxx = 0;
      for (int i = 0; i < 3; i++) {
        const double y = results_[size_t(i)].pass(pass);
        sy += y, sxy += x[i] * y, sxx += x[i] * x[i];
      }
      const double den = 3 * sxx - sx * sx;
      if (std::fabs(den) < 1e-9) return;
      const double slope = (3 * sxy - sx * sy) / den, fixed = (sy - slope * sx) / 3;
      std::snprintf(b, sizeof b,
                    "%s: %.2f ms whatever the resolution (vertices, draws) + %.2f ms per million pixels (%.2f ms at 70%%, %.2f at 100%%)",
                    name, fixed, slope, slope * x[0], slope * x[2]);
      line(b);
    };
    fit(kPerfScene, "scene pass");
    fit(kPerfAo, "ao+taa");
    fit(kPerfGpuTotal, "whole frame");
  }
  line("against the baseline (ms; minus is a saving):");
  const Result& base = results_[0];
  for (int i = fitted ? 3 : 1; i < configs() && i < int(results_.size()); i++) {
    const Result& r = results_[size_t(i)];
    std::snprintf(b, sizeof b, "  %-56s total %+6.2f   shadow %+6.2f   scene %+6.2f   ao+taa %+6.2f", cfg(i).name.c_str(),
                  r.pass(kPerfGpuTotal) - base.pass(kPerfGpuTotal), r.pass(kPerfShadow) - base.pass(kPerfShadow),
                  r.pass(kPerfScene) - base.pass(kPerfScene), r.pass(kPerfAo) - base.pass(kPerfAo));
    line(b);
  }
  return out;
}
